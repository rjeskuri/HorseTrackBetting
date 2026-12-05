"""Is the stack's flag useful on the boards a bettor can still act on? (#1134, epic #1136, the
owner's scope of 2026-12-05): the family `japan-flag-timing-v2` under the evaluation protocol v2,
`horsetrack japan flag-timing freeze --v2|run --v2`. v1 (`flag_timing.py`, `japan-flag-timing-v1`,
protocol 1 at ¥100) stays as frozen and run: its records stay readable and it is not re-run.

The boards are Team-Nave's Win boards in the frame blocks `tn_late_t<k>` (rule 2, #1130 and #1147).
Each has two clocks: its stamp, and the time it can be acted on, stamp + Team-Nave's calibrated lag
(`teamnave.parity.load_lag()`: `lag_s` the nominal arrival, `adverse_lag_s` the adverse one; read
by `run`). The incumbent is #1045's flat `stack_c4_v2_flat_r100q0`, out of fold at T-11 and T-6;
p at k is the latest export at or before post - k (`flag_timing.p_source`: T-11 for k >= 7 and at
k = 15, a look-ahead; T-6 for k <= 6 and at the cutoff D). The null, the starting point: no board
beats the takeout, and the board's rate of change adds nothing.

- The playable boards (owner decisions 2 and 3): T-6, T-3 and T-2 (`PLAYABLE`), each race's k
  block board by its actual stamp offset (post - stamp) and age ((post - k) - stamp). A board
  counts only when `executable`: its win_avail_utc (stamp + lag) + placer_margin_s is before
  post - placer_close_s (即PAT's close; both betting.yaml's), else the race is dropped at k and
  counted, never filled. The curve T-15, T-11 .. T-1 is descriptive only, never ranked: T-1 is too
  late to place, T-15 a look-ahead, the other minutes outside the playable boards. No timing is
  chosen in-sample.
- The rule (owner decision 4, fixed; no threshold is searched): a runner is flagged on a board when
  p x O_final_hat >= 1 + margin (0.05), O_final_hat the random-walk projection of the final Win
  odds from the decision board, win_payout_rate / q_k (Win pays 80%): p / q_k >= 1.05 / 0.8. q_k
  is 1/O normalised over the board's priced runners. #1135's pooled late forecast replaces the
  projection in a later family.
- The board's motion (`board_table`, `timed_table`): a race's distinct Win boards are those its
  blocks name (each block's board and its previous board, by stamp; two blocks naming one stamp
  name one board). velocity is the ln-share change from the previous distinct board per elapsed
  minute, acceleration 2 (velocity - the velocity before) / the minutes from the second previous
  board; NaN without them, never interpolated, never a zero move between two polls of a stamp.
- The pooled rate-of-change stage (`fit_stage`, `oof_stage`, owner decision 5): `models.meta`'s
  conditional logit, the offset ln q_k at coefficient 1, the terms rho (ln p - ln q_k), velocity,
  acceleration and rho x age_s (`STAGE_TERMS`), each race x board its own choice set, pooled over
  the playable boards, fitted per stack fold on the earlier folds' starters on race days at or
  before that fold's train_end (protocol 2's embargo) and predicting the fold out of fold; a race x
  board with a NaN term has no stage p. Its placebo permutes velocity and acceleration within each
  race x board (`permute_within_race`).
- The 26 variants (`variants`): `flag@k` on every k of the curve; `stage@k` and `stage_placebo@k`
  on the playable boards; `update@k->k2` (owner decision 8: the watch flagged on the k board kept
  fixed, bet when still flagged on the k2 board); `timed@D:<scenario>` and `dynamic@D:<scenario>`
  (owner decisions 6 and 7: the flag, and the stage, on the latest distinct board with stamp + lag
  <= D = post - placer_close_s - placer_margin_s, at the nominal and the adverse lag, reported by
  that board's actual stamp offset and age); `watch_confirm@11->6`, #1045's T-11 watch-and-confirm,
  a comparator only.
- Scoring (owner decisions 1 and 9): every bet Win at betting.yaml's flat stake (¥1,000) settled at
  win_dividend, a runner scratched after the decision refunded, with no race-day cap (#1162);
  one-sided meeting-bootstrap bounds; p against cash and the bets a +5% edge needs
  (`nulls.cash_and_power`); both nulls of `research/nulls.py` (the residual permutation within race
  over the spec's seeds with every fit and pick rerun, and the odds-matched draw) on every record
  but the stage placebos; the winner information at ln q_final with its interval (flags, stages,
  stage placebos); the return without the top 1 and top 5 payouts; the bets by year and stack fold.
- History can only kill a lead (owner decision 10): a playable rule that clears cash and both nulls
  is labelled for forward shadow confirmation (`params['history']`), never adopted; every other
  is killed by history, the reason named. The holdout is never opened.

`run(frame, members, *, spec, registry, out_dir)` refuses (`FamilyNotFrozen`) before it reads
anything unless the family is frozen with exactly `family_spec(spec)`; reads the lag (a missing
lag file leaves a failed record); drops every holdout day, the jump races and the races without
both exports before anything is scored; appends one licensed record per variant (Team-Nave is
withheld; a variant that cannot be scored is a failed record) and writes the private report
through `write_report`. `real_inputs` reads the local store column-scoped a year at a time.
Nothing here places or sizes a bet.

The full flat universe (2026-12-05): `debut_v1`, a DEBUT and MAIDEN member, joined v2's members on
2026-12-04, and the v2 stack drops a race any present member lacks (`absent='drop'`), so #1045's
flat incumbent now covers debut and maiden races only (#1180). `export_incumbent` (`horsetrack
japan flag-timing export-incumbent`) refits #1045's flat grid point on v2's members less
`debut_v1` (the owner: JRDB and debut join the stack in #1160) as its own member
`FLAT_INCUMBENT`, never over an existing file; `FLAT_FAMILY` (`flat_spec`; `freeze --v2|run --v2
--family-id japan-flag-timing-v2-flat2`) is this design on it, the first v2 run an exploratory read.
It supersedes `japan-flag-timing-v2-flat`, the same design on the same incumbent, whose frozen body
named a count withheld under D21; that family's records stay in the private registry, its preset
is gone.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.frame.blocks import tn_late
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble, mining, nulls
from horsetrack.countries.japan.research import flag_timing as v1
from horsetrack.countries.japan.research import late_confirm as lc
from horsetrack.countries.japan.research import late_innovation as li
from horsetrack.countries.japan.research import move_interaction as mi
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.teamnave import parity

COUNTRY, TICKET = "japan", 1134
FAMILY = "japan-flag-timing-v2"
KS = tn_late.KS  # 15, 11, 10 .. 1: the descriptive curve's decision minutes
PLAYABLE = (6, 3, 2)  # the playable boards (owner decision 3)
UPDATES = ((6, 3), (6, 2), (3, 2))  # (the watch's k, the update's k2)
SCENARIOS = ("nominal", "adverse")  # Team-Nave's arrival: lag_s, adverse_lag_s
EXPORTS = v1.EXPORTS  # (11, 6): the incumbent's out-of-fold exports
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM  # the comparator's boards, T-11 and T-6
TIMED_SOURCE = 6  # the export whose p the timed and dynamic variants read (out at D)
TOO_LATE, LOOK_AHEAD = min(KS), max(KS)
MARGIN = 0.05  # the owner's target edge
WIN_PAYOUT_RATE = 0.8  # Win pays 80%
STAGE_TERMS = ("rho", "velocity", "acceleration", "rho:age_s")
MOTION_TERMS = ("velocity", "acceleration")  # the stage placebo's permuted inputs
PLACEBO_SEED_OFFSET = 100  # the stage placebo's permutation seed: spec.seed + this
TOPS = (1, 5)  # the return without the top 1 and the top 5 payouts
AGE_TOP_MIN = 10  # the return by age band: whole minutes, this many or more in one band
INCUMBENT = v1.INCUMBENT
# The full flat universe's incumbent (module docstring): #1045's flat grid point on v2's members
# less these, each with why, under its own stack stem, so no file of #1148's is written over
EXCLUDED_MEMBERS = {
    "debut_v1": "a DEBUT and MAIDEN member (#827): with absent='drop' the flat stack keeps only "
    "the races every present member covers, so with it the stack narrows to debut and maiden "
    "races (#1180); the owner (2026-12-05): JRDB and debut join the stack in #1160",
}
NODEBUT_STACK = "stack_c4_v2_nodebut"
INCUMBENT_POINT = (100.0, False)  # #1045's flat incumbent's (ridge, quadratic)
FLAT_INCUMBENT = wc._stem(NODEBUT_STACK, *INCUMBENT_POINT, flat=True)
# `-flat2` supersedes `-flat`, whose frozen body named a count withheld under D21: the same design
# on the same incumbent; `-flat`'s records stay in the private registry
FLAT_FAMILY = f"{FAMILY}-flat2"
PRIOR_V2_READ = (
    "japan-flag-timing-v2 (spec sha256 1471c6f7..., run at b2e8f02 on 2026-12-05): this design on "
    "#1045's flat incumbent as its exports then stood, the debut and maiden flat races only "
    "(#1180; the counts in the private report), seen before this freeze; the design here is "
    "unchanged from it (the same variants, rule, margin, stage, nulls and thresholds), only the "
    "incumbent differs"
)
SUPERSEDED_FLAT_READ = (
    "japan-flag-timing-v2-flat (spec sha256 0d33b708..., run at 62551fe on 2026-12-05): this same "
    "design on this same incumbent, seen before this freeze; superseded by this family because "
    "its frozen body named a count withheld under D21; its records stay in the private registry"
)
MOVE_C = v1.MOVE_C
STAGE_RIDGE = v1.STAGE_RIDGE
SOURCES = v1.SOURCES
POOL, FOLD = mining.POOL, mining.WALK_FORWARD
FOLD_SCHEME = v1.FOLD_SCHEME
KEYS = ("race_id", "horse_id")
_KEY_TYPES = {"race_id": object, "horse_id": object}
CARRIED = (*v1.CARRIED, "surface")
CANDIDATE = ("race_id", "horse_id", "member_fold", "win_odds", "won", "win_dividend")
LEAD = "lead: forward shadow confirmation"
HYPOTHESIS = (
    "the v2 stack's flag, p / q_k >= (1 + margin) / win_payout_rate, beats the takeout on a board "
    "a bettor can still act on (T-6, T-3, T-2, or the latest board out by the placer's cutoff), "
    "and the board's rate of change adds to it; the null, the starting point: no playable board "
    "beats the takeout or either null, and the rate adds nothing"
)

FamilyNotFrozen = wc.FamilyNotFrozen


def not_playable(k: int) -> str | None:
    """Why the k board is descriptive only (None on a playable board)."""
    if k in PLAYABLE:
        return None
    if k == TOO_LATE:
        return (
            f"k = {k}: too late to place (not playable): 即PAT closes at post - placer_close_s, "
            "so the post - 1 board is never an executable input"
        )
    if k == LOOK_AHEAD:
        return (
            f"k = {k}: the T-{WATCH} p is not yet available at post - {k} "
            "(look-ahead, not playable)"
        )
    return f"k = {k}: descriptive only (not playable): the playable boards are T-6, T-3 and T-2"


def ratio_threshold(margin: float, win_payout_rate: float) -> float:
    """p / q_k at which p x (win_payout_rate / q_k) = 1 + margin."""
    return (1.0 + float(margin)) / float(win_payout_rate)


# --------------------------------------------------------------------------- the spec


def _whole(raw: Mapping, key: str) -> int:
    value = raw.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"betting.yaml's {key} must be a whole number above 0: {value!r}")
    return value


def _betting() -> dict[str, int]:
    """betting.yaml's flat stake, 即PAT's close and the placer's margin, read at the call."""
    raw = load_country_yaml(COUNTRY, "betting")
    return {
        "stake_yen": _whole(raw, "flat_stake_yen"),
        "placer_close_s": _whole(raw, "placer_close_s"),
        "placer_margin_s": _whole(raw, "placer_margin_s"),
    }


@dataclass(frozen=True, kw_only=True)
class FlagSpec:
    """The family's pre-registered choices; the stake and the placer's times default to
    betting.yaml's when the spec is made."""

    family_id: str = FAMILY
    ticket: int = TICKET
    margin: float = MARGIN
    win_payout_rate: float = WIN_PAYOUT_RATE
    stake_yen: int | None = None
    placer_close_s: int | None = None
    placer_margin_s: int | None = None
    null_seeds: tuple[int, ...] = nulls.NULL_SEEDS
    odds_edges: tuple[float, ...] = nulls.ODDS_EDGES
    n_boot: int = 1000
    seed: int = TICKET
    stage_ridge: float = STAGE_RIDGE
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    move_c: float = MOVE_C
    incumbent: str = INCUMBENT
    sources: tuple[str, ...] = SOURCES
    # how a non-default incumbent was exported, (key, text or texts) pairs merged into the frozen
    # body's "incumbent", and the earlier reads of this design; none on v2's default spec
    incumbent_export: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    exploratory_reads: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        held = (
            _betting()
            if None in (self.stake_yen, self.placer_close_s, self.placer_margin_s)
            else {}
        )
        for name in ("stake_yen", "placer_close_s", "placer_margin_s"):
            value = held[name] if getattr(self, name) is None else getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number of yen or seconds, got {value!r}")
            object.__setattr__(self, name, value)
        if self.stake_yen <= 0:
            raise ValueError(f"stake_yen must be above 0, got {self.stake_yen}")
        wc.check_nulls(self)
        object.__setattr__(self, "k_grid", tuple(float(k) for k in self.k_grid))
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))
        pairs = tuple(
            (str(k), v if isinstance(v, str) else tuple(str(x) for x in v))
            for k, v in self.incumbent_export
        )
        object.__setattr__(self, "incumbent_export", pairs)
        object.__setattr__(self, "exploratory_reads", tuple(str(r) for r in self.exploratory_reads))
        for name in ("margin", "win_payout_rate", "stage_ridge", "move_c"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not self.k_grid or len(set(self.k_grid)) != len(self.k_grid):
            raise ValueError(f"k_grid must be distinct numbers, at least one: {self.k_grid}")
        if not all(math.isfinite(k) and k > 0 for k in self.k_grid):
            raise ValueError(f"k_grid must be positive numbers: {self.k_grid}")
        if not (math.isfinite(self.margin) and self.margin >= 0):
            raise ValueError(f"margin must be a number of at least 0, got {self.margin}")
        if not 0.0 < self.win_payout_rate <= 1.0:
            raise ValueError(f"win_payout_rate must be in (0, 1], got {self.win_payout_rate}")
        if not (math.isfinite(self.stage_ridge) and self.stage_ridge >= 0):
            raise ValueError(f"stage_ridge must be a number of at least 0, got {self.stage_ridge}")
        for name in ("n_min", "n_boot", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.n_boot < 1 or self.n_min < 1:
            raise ValueError("n_boot and n_min must be positive")
        if "teamnave" not in self.sources or not str(self.family_id).startswith("japan-"):
            raise ValueError("sources must name teamnave (D21) and family_id be a japan- id")

    @property
    def threshold(self) -> float:
        return ratio_threshold(self.margin, self.win_payout_rate)


def flag_spec(**overrides) -> FlagSpec:
    """The family's default spec; `overrides` replace its fields."""
    return FlagSpec(**overrides)


def incumbent_stack() -> ensemble.EnsembleSpec:
    """The full flat universe's stack: v2's flat stack family on v2's members less
    `EXCLUDED_MEMBERS`, under its own stem `NODEBUT_STACK` (absent 'drop', as v2's)."""
    base = ensemble.flat_family(ensemble.ensemble_spec(**ensemble.V2))
    return replace(
        base,
        family_id=f"{ensemble.V2['family_id']}-nodebut{ensemble.FLAT}",
        stack=NODEBUT_STACK,
        members=tuple(m for m in base.members if m not in EXCLUDED_MEMBERS),
    )


def flat_spec(**overrides) -> FlagSpec:
    """`FLAT_FAMILY`: v2's design on the full flat universe's incumbent `FLAT_INCUMBENT`; its body
    says how the incumbent was exported and names the first v2 run as an exploratory read."""
    stack = incumbent_stack()
    ridge, quadratic = INCUMBENT_POINT
    export = (
        ("why", "the full flat universe: #1045's flat grid point on v2's members less debut_v1"),
        ("stack", f"{stack.stack}: v2's flat stack family on these members, absent 'drop'"),
        ("members", stack.members),
        (
            "missing",
            "a member without an out-of-fold export at both checkpoints is left out "
            "(ensemble.present_members); at the export jrdb_v1 had none",
        ),
        *((f"excluded:{m}", why) for m, why in EXCLUDED_MEMBERS.items()),
        (
            "point",
            f"ridge {ridge:g}, quadratic {quadratic} (#1045's flat incumbent's), flat only (jump "
            "races left out, #1065), holdout days dropped before the fit",
        ),
        (
            "folds",
            "the v2 stack's walk-forward folds on the D9-eligible joined windows; "
            "member_train_end each stack fold's train_end (protocol 2's train_ends)",
        ),
        (
            "command",
            "horsetrack japan flag-timing export-incumbent (export_incumbent: watch_confirm's "
            "_prepare and _points at the point, written by ensemble.write_export, never over an "
            "existing file)",
        ),
    )
    base = {
        "family_id": FLAT_FAMILY,
        "incumbent": FLAT_INCUMBENT,
        "incumbent_export": export,
        "exploratory_reads": (PRIOR_V2_READ, SUPERSEDED_FLAT_READ),
    }
    return FlagSpec(**(base | overrides))


PRESETS: dict[str, Callable[[], FlagSpec]] = {FAMILY: flag_spec, FLAT_FAMILY: flat_spec}


def preset_spec(family_id: str = "") -> FlagSpec:
    """The spec of a v2 family by its id (`PRESETS`; empty: `FAMILY`, the default spec)."""
    family_id = family_id or FAMILY
    if family_id not in PRESETS:
        raise ValueError(f"no v2 family {family_id!r} (have {', '.join(PRESETS)})")
    return PRESETS[family_id]()


def variants(spec: FlagSpec | None = None) -> list[tuple[str, str]]:
    """(variant, role) for every variant, in run order."""
    out = [(f"flag@{k}", "flag") for k in KS]
    for k in PLAYABLE:
        out += [(f"stage@{k}", "stage"), (f"stage_placebo@{k}", "stage_placebo")]
    out += [(f"update@{k}->{k2}", "update") for k, k2 in UPDATES]
    for scenario in SCENARIOS:
        out += [(f"timed@D:{scenario}", "timed"), (f"dynamic@D:{scenario}", "dynamic")]
    return out + [(f"watch_confirm@{WATCH}->{CONFIRM}", "comparator")]


def variant_count(spec: FlagSpec) -> int:
    """12 flags, 3 stages and their placebos, 3 updates, 2 timed, 2 dynamic and the comparator."""
    return len(variants(spec))


def _role_k(variant: str, role: str) -> tuple[int | None, int | None, str | None]:
    """(the decision board's k, the watch's k, the arrival scenario) of a variant."""
    if role in ("timed", "dynamic"):
        return None, None, variant.split(":", 1)[1]
    if role in ("update", "comparator"):
        watch, k2 = variant.split("@", 1)[1].split("->")
        return int(k2), int(watch), None
    return int(variant.split("@", 1)[1]), None, None


def family_spec(spec: FlagSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    run = variant_count(spec)
    thr = spec.threshold
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "protocol": {
            "version": 2,
            "tickets": [1141, 1147, 1148, 1162],
            "embargo": wc.EMBARGO_TEXT,
            "scope": "the owner's decisions of 2026-12-04 and 2026-12-05 on #1134",
        },
        "incumbent": {
            "member": f"features/japan/members/{spec.incumbent}-t<11|6>.parquet (flat only)",
            "why": "#1045's frozen flat watch-confirm member, the stack flag the owner asked about",
        }
        | {k: v if isinstance(v, str) else list(v) for k, v in spec.incumbent_export},
        "boards": "frame blocks tn_late_t<k> (#1130, rule 2 of #1147): Team-Nave's Win board "
        "board_available names at post - k + Team-Nave's lag, cutoff post - k; a runner is priced "
        "at k when has_ is 1 and its Win odds positive; q_k = 1/O normalised over the board's "
        "priced runners; a race with none has no board at k: dropped at k and counted, never "
        "filled from another k",
        "clocks": {
            "stamp": "the board's stamp; offset_s = post - stamp, age_s = (post - k) - stamp on a "
            "k board and D - stamp on the timed board",
            "lag": "teamnave.parity.load_lag(), read by run: lag_s the nominal arrival (the k "
            "block's win_avail_utc = stamp + lag_s), adverse_lag_s the adverse one",
            "executable": "a k board counts at a playable k only when win_avail_utc + "
            "placer_margin_s < post - placer_close_s; else the race is dropped at k and counted "
            "(n_not_executable), never filled",
            "cutoff": "D = post - placer_close_s - placer_margin_s",
        },
        "ks": list(KS),
        "playable_ks": list(PLAYABLE),
        "not_playable": {str(k): not_playable(k) for k in KS if k not in PLAYABLE},
        "p_source": {
            "rule": "the latest export at or before post - k: T-11 for 11 >= k >= 7, T-6 for "
            "k <= 6 and at D; k = 15 precedes both and takes T-11 (look-ahead)",
            "map": {str(k): v1.p_source(k) for k in KS},
            "timed": TIMED_SOURCE,
        },
        "margin": spec.margin,
        "win_payout_rate": spec.win_payout_rate,
        "ratio_threshold": thr,
        "projection": "random_walk: O_final_hat = win_payout_rate / q_k from the decision board "
        "(the displayed odds carry breakage, so p x O_k >= 1 + margin is another rule, not "
        "this one); #1135's pooled late forecast replaces it in a later family",
        "rule": f"a runner is flagged on a board when p / q_k >= (1 + margin) / win_payout_rate "
        f"= {thr:.6g}; the margin is fixed by the owner, no threshold is searched, so a fixed "
        "rule bets in every stack fold, the first included",
        "placer_close_s": spec.placer_close_s,
        "placer_margin_s": spec.placer_margin_s,
        "motion": {
            "boards": "a race's distinct Win boards are the boards its blocks name (each block's "
            "board and its previous board, by stamp; two blocks naming one stamp name one board; "
            "a stamp's prices those of the earliest block naming it)",
            "velocity": "(ln q_s - ln q_s1) per elapsed minute (s - s1), s1 the latest distinct "
            "board before the decision board s; NaN without one",
            "acceleration": "2 (velocity - v0) / (s - s2) in minutes, v0 the velocity from s2 to "
            "s1, s2 the distinct board before s1; NaN without three distinct boards",
            "never": "interpolated, filled, or a zero move between two polls of one stamp",
        },
        "stage": {
            "terms": list(STAGE_TERMS),
            "why_age": "age_s enters through rho x age_s: a term constant within a choice set "
            "cancels in the conditional logit",
            "offset": "ln q_k at coefficient 1 (models.meta.fit_meta, form offset)",
            "ridge": spec.stage_ridge,
            "choice_set": "race x board; pooled over the playable boards' executable rows",
            "train": "per stack fold the earlier folds' starters on race days at or before the "
            "fold's train_end (the exports' member_train_end); the first fold has none",
            "missing": "a race x board with a NaN term or offset has no stage p and is not scored",
            "search": "none: the terms, the ridge and no recency weighting are fixed here",
            "placebo": "velocity and acceleration permuted together within each race x board "
            f"(late_innovation._permuted per race x board, seed spec.seed + "
            f"{PLACEBO_SEED_OFFSET}), then the same stage",
        },
        "variants": {
            "run": run,
            "names": [name for name, _ in variants(spec)],
            "flag": "flag@k for every k of ks: the rule on the k board (executable only at a "
            "playable k), p from p_source(k)",
            "stage": "stage@k for k of playable_ks: the rule on p_stage / q_k, p_stage the "
            "pooled stage's out-of-fold p on the k board",
            "update": "update@k->k2 for (6, 3), (6, 2), (3, 2): the watch flagged on the k board "
            "kept fixed, Win on those of it still flagged on the k2 board, on the races with both "
            "executable boards",
            "timed": "timed@D:<scenario>: the rule on the race's latest distinct Win board with "
            "stamp + lag <= D (lag_s or adverse_lag_s; a later board is never read), p the T-6 "
            "export's",
            "dynamic": "dynamic@D:<scenario>: the stage, fitted on the playable boards, re-scored "
            "on that board (its velocity and acceleration from the boards before it); the flag "
            "standing at D is bet",
            "comparator": f"watch_confirm@{WATCH}->{CONFIRM}: #1045's watch-and-confirm, watched "
            f"at T-{WATCH} (p / q_{WATCH} >= k_w, the walk-forward k of k_grid, objective mean, "
            f"under the protocol's train_ends), Win at T-{CONFIRM} when ln q_{CONFIRM} - "
            f"ln q_{WATCH} > move_c; a comparator only",
            "exploratory": 0,
            "searched": run,
        },
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "move_c": spec.move_c,
        "stake_yen": int(spec.stake_yen),
        "research_day_cap_yen": None,
        "bets": f"Win {int(spec.stake_yen)} yen per bet (betting.yaml's flat_stake_yen) settled "
        "at win_dividend, a runner scratched after the decision refunded (mining.win_payout); no "
        "race-day cap and no capped figure (D19 as amended 2026-12-05, #1162)",
        "nulls": {
            "seeds": [int(s) for s in spec.null_seeds],
            "odds_edges": [float(e) for e in spec.odds_edges],
            "placebo_full": "per seed one watch_confirm.placebo_full of the incumbent's p at "
            "T-11 and T-6 (the residual ln p - ln q permuted within race, one permutation at both "
            "exports; q the race's tn_late_t11 / tn_late_t6 board, uniform for a race x export "
            "that board does not price whole), then every variant rerun on those p: every flag, "
            "the stage refitted per fold, every update, timed and dynamic decision and the "
            "comparator's walk-forward k recomputed; its bets on the races its record is scored "
            "on, settled uncapped",
            "odds_matched": "nulls.odds_matched_null: per seed as many runners per (member_fold, "
            "Win odds band of odds_edges) as the variant bet there, drawn uniformly without "
            "replacement from the runners priced on its decision board on the races its record "
            "is scored on, banded on that board's Win odds, settled at win_dividend",
            "p_value": "(1 + #{seed returns >= the variant's return}) / (1 + #{seeds with a "
            "return}); none without a bet",
            "descriptive": "the stage placebos carry no null",
        },
        "bets_needed": {
            "edge": nulls.EDGE,
            "alpha": nulls.ALPHA,
            "power": nulls.POWER,
            "rule": "((z_{1-alpha} + z_power) x sd_per_100 / edge) ** 2 rounded up "
            "(nulls.bets_for_edge), sd_per_100 the per-bet SD of the return per 100 yen",
        },
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
            "displayed": "the bounds shown are the one-sided 5% and 95% quantiles",
        },
        "winner_information": "on the flag (terms rho), stage and stage placebo (the stage's "
        "terms) records: the stage at the offset ln q_final, out of fold under the same "
        "train_ends on the starters, its mean per-race log-loss gain over ln q_final "
        "(late_innovation._per_race) with its one-sided meeting-bootstrap interval",
        "pairings": "variant less against per 100 yen on the races both are scored on, one "
        "meeting bootstrap (member_filter.paired_gain): update@k->k2 against flag@k, stage@k "
        "against stage_placebo@k and flag@k, dynamic@D against timed@D",
        "payout_concentration": "the return without the top 1 and the top 5 payouts, 100 x "
        "(payout less its largest) / stake",
        "stability": "by_year and by_fold: each record's bets and return per year and stack fold",
        "by_offset": "per playable flag, timed and dynamic variant: races and bets by the "
        "decision board's stamp offset in whole minutes, floor((post - stamp) / 60)",
        "by_offset_return": "per playable flag, timed and dynamic variant (DoD 5): races, bets "
        "and return per 100 yen by the decision board's stamp offset in whole minutes and by its "
        f"age band, floor(age_s / 60) whole minutes, {AGE_TOP_MIN} or more in one band",
        "confirmation": "history can only kill a lead: a playable rule is a lead for forward "
        "shadow confirmation when its return per 100 yen is above 100 and its p against cash, "
        "its placebo_full p and its odds-matched p are each below 1 - level; any other is killed "
        "by history; nothing is adopted and the holdout is never opened",
        "universe": "the development flat races (frame surface not 'jump', #1065) with the "
        "incumbent's rows at T-11 and T-6, from Team-Nave's first day (2020-09-26); vendor-gap "
        "races (teamnave.gaps) dropped by real_inputs; labels (won, win_dividend, starter, "
        "ln_q_final, meeting_id) from #811's mining frame, the ones the exports were scored on",
        "holdout": "is_holdout_day days dropped before any read; LockedHoldout never opened",
        "selection": "decision_time; look_ahead at k = 15",
        "report": "private, write_report: coverage by k, the timed boards by scenario, every "
        "variant with its figures, both nulls, the winner information, the pairings, the bets by "
        "stamp offset, the return by stamp offset and age band, stability by year and stack "
        "fold, the history label",
        "sources": list(spec.sources),
        "seed": spec.seed,
        "verdicts": "none: every variant is a ranked or descriptive row (owner reframe, "
        "2026-11-27)",
    } | ({"exploratory_reads": list(spec.exploratory_reads)} if spec.exploratory_reads else {})


def freeze(registry: Registry, spec: FlagSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: FlagSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan flag-timing "
            "freeze --v2` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the boards


def _seconds(values) -> np.ndarray:
    """UTC instants as float seconds since the epoch (exact for whole seconds); NaN missing."""
    stamps = pd.to_datetime(pd.Series(values), utc=True)
    ns = stamps.dt.tz_localize(None).dt.as_unit("ns").to_numpy(dtype="datetime64[ns]")
    raw = ns.view("int64")
    whole = (raw // 1_000_000_000).astype(float) + (raw % 1_000_000_000) / 1e9
    return np.where(np.isnat(ns), np.nan, whole)


def _utc(seconds: np.ndarray) -> pd.Series:
    """Whole seconds since the epoch as UTC timestamps; NaT where NaN."""
    seconds = np.asarray(seconds, dtype=float)
    ok = np.isfinite(seconds)
    whole = np.rint(np.where(ok, seconds, 0.0)).astype(np.int64)
    return pd.Series(pd.to_datetime(whole, unit="s", utc=True)).where(ok)


def _placer(close_s, margin_s) -> tuple[float, float]:
    """The close and the margin, betting.yaml's where None."""
    if close_s is None or margin_s is None:
        held = _betting()
        close_s = held["placer_close_s"] if close_s is None else close_s
        margin_s = held["placer_margin_s"] if margin_s is None else margin_s
    return float(close_s), float(margin_s)


@dataclass(frozen=True)
class _Block:
    priced: np.ndarray  # the runner is priced on the k board
    odds: np.ndarray
    stamp: np.ndarray  # whole seconds, NaN
    avail: np.ndarray  # win_avail_utc in seconds, NaN
    ln_q: np.ndarray  # ln of 1/O over the race's priced runners
    prev_priced: np.ndarray
    prev_odds: np.ndarray
    prev_stamp: np.ndarray


def _export(members: Mapping[int, pd.DataFrame], cp: int) -> pd.DataFrame:
    """The export at cp: keys, member_fold, p and each row's position (`_pos`)."""
    out = v1._export(members, cp)
    return out.assign(_pos=np.arange(len(out), dtype=np.int64))


class _Boards:
    """A frame's Win boards: its k blocks and its races' distinct boards (module docstring)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)
        self.codes, self.n = v1._codes(self.frame)
        self.post = _seconds(self.frame["post_utc"])
        self.blocks = {k: self._block(k) for k in KS}
        self._distinct()

    def _block(self, k: int) -> _Block:
        name = f"tn_late_t{k}"
        odds, priced = v1._priced(self.frame, k)
        stamp = np.rint(_seconds(self.frame[f"{name}_stamp_utc"]))
        priced &= np.isfinite(stamp)
        prev_odds, prev_priced = v1._priced(self.frame, k, "prev_win_odds")
        prev_stamp = np.rint(_seconds(self.frame[f"{name}_prev_stamp_utc"]))
        prev_priced &= np.isfinite(prev_stamp)
        return _Block(
            priced=priced,
            odds=odds,
            stamp=stamp,
            avail=_seconds(self.frame[f"{name}_win_avail_utc"]),
            ln_q=v1._ln_shares(odds, priced, self.codes, self.n),
            prev_priced=prev_priced,
            prev_odds=prev_odds,
            prev_stamp=prev_stamp,
        )

    def _distinct(self) -> None:
        """Every (runner, stamp) the blocks name, its stamp's prices those of the earliest block
        naming it (k descending, a block's board before its previous board), with ln q over the
        race's priced runners on that stamp; and the races' distinct boards by (race, stamp)."""
        rows, stamps, odds = [], [], []
        for k in KS:
            b = self.blocks[k]
            for priced, stamp, price in (
                (b.priced, b.stamp, b.odds),
                (b.prev_priced, b.prev_stamp, b.prev_odds),
            ):
                at = np.flatnonzero(priced)
                rows.append(at)
                stamps.append(stamp[at].astype(np.int64))
                odds.append(price[at])
        i = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        t = np.concatenate(stamps) if stamps else np.zeros(0, dtype=np.int64)
        o = np.concatenate(odds) if odds else np.zeros(0)
        first = ~pd.DataFrame({"i": i, "t": t}).duplicated(keep="first").to_numpy(dtype=bool)
        i, t, o = i[first], t[first], o[first]
        race = self.codes[i] if len(i) else np.zeros(0, dtype=np.int64)
        inverse = 1.0 / o
        total = (
            pd.DataFrame({"race": race, "t": t, "inv": inverse})
            .groupby(["race", "t"], sort=False)["inv"]
            .transform("sum")
            .to_numpy(dtype=float)
        )
        self.i, self.race, self.t, self.odds = i, race, t, o
        self.ln = np.log(inverse / total) if len(i) else np.zeros(0)
        self._runner = pd.MultiIndex.from_arrays([i.astype(np.int64), t.astype(np.int64)])
        boards = pd.DataFrame({"race": race.astype(np.int64), "t": t}).drop_duplicates()
        boards = boards.sort_values(["race", "t"], kind="mergesort")
        self.b_race = boards["race"].to_numpy(dtype=np.int64)
        self.b_t = boards["t"].to_numpy(dtype=np.int64)
        self._board = pd.MultiIndex.from_arrays([self.b_race, self.b_t])

    def _ln_at(self, i: np.ndarray, t: np.ndarray) -> np.ndarray:
        """ln q of runner (frame row) i on its race's board stamped t; NaN where not priced."""
        out = np.full(len(i), np.nan)
        ok = np.isfinite(t)
        if ok.any() and len(self.i):
            query = pd.MultiIndex.from_arrays([i[ok].astype(np.int64), t[ok].astype(np.int64)])
            pos = self._runner.get_indexer(query)
            out[ok] = np.where(pos >= 0, self.ln[np.maximum(pos, 0)], np.nan)
        return out

    def _before(self, race: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per query, the race's latest distinct board before s and the one before that."""
        s1, s2 = np.full(len(s), np.nan), np.full(len(s), np.nan)
        if not len(s) or not len(self.b_t):
            return s1, s2
        query = pd.MultiIndex.from_arrays([race.astype(np.int64), s.astype(np.int64)])
        pos = self._board.get_indexer(query)
        p1, p2 = np.maximum(pos - 1, 0), np.maximum(pos - 2, 0)
        ok1 = (pos >= 1) & (self.b_race[p1] == race)
        ok2 = ok1 & (pos >= 2) & (self.b_race[p2] == race)
        s1[ok1] = self.b_t[p1][ok1]
        s2[ok2] = self.b_t[p2][ok2]
        return s1, s2

    def motion(
        self, i: np.ndarray, s: np.ndarray, ln_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each runner's velocity and acceleration at its race's board stamped s."""
        s1, s2 = self._before(self.codes[i], s)
        ln1, ln2 = self._ln_at(i, s1), self._ln_at(i, s2)
        with np.errstate(invalid="ignore", divide="ignore"):
            velocity = (ln_s - ln1) / ((s - s1) / 60.0)
            before = (ln1 - ln2) / ((s1 - s2) / 60.0)
            acceleration = 2.0 * (velocity - before) / ((s - s2) / 60.0)
        return velocity, acceleration

    def _labels(self, at: np.ndarray) -> pd.DataFrame:
        frame = self.frame
        keep = [c for c in CARRIED if c in frame.columns]
        out = frame.iloc[at][keep].reset_index(drop=True)
        return out.assign(
            race_id=frame["race_id"].astype(str).to_numpy(dtype=object)[at],
            horse_id=frame["horse_id"].astype(str).to_numpy(dtype=object)[at],
        ).astype(_KEY_TYPES)

    def table(self, k: int, exports, *, close_s: float, margin_s: float) -> pd.DataFrame:
        """The k table (`board_table`), with each row's export position `_pos`."""
        b = self.blocks[k]
        at = np.flatnonzero(b.priced)
        s, post, ln_q = b.stamp[at], self.post[at], b.ln_q[at]
        velocity, acceleration = self.motion(at, s, ln_q)
        with np.errstate(invalid="ignore"):
            executable = b.avail[at] + margin_s < post - close_s
        rows = self._labels(at).assign(
            k=k,
            ln_q=ln_q,
            velocity=velocity,
            acceleration=acceleration,
            offset_s=post - s,
            age_s=post - 60.0 * k - s,
            executable=executable,
            win_odds=b.odds[at],
            stamp_utc=_utc(s),
        )
        return _joined(rows, exports[v1.p_source(k)])

    def race_post(self) -> np.ndarray:
        out = np.full(self.n, np.nan)
        out[self.codes] = self.post
        return out

    def timed(self, lag_s: float, exports, *, close_s: float, margin_s: float) -> pd.DataFrame:
        """The timed table (`timed_table`), with each row's export position `_pos`."""
        cutoff = self.race_post() - close_s - margin_s
        ok = np.flatnonzero(self.b_t + float(lag_s) <= cutoff[self.b_race]) if self.n else []
        chosen = np.full(self.n, np.nan)
        if len(ok):
            last = pd.Series(ok).groupby(self.b_race[ok]).last().to_numpy(dtype=np.int64)
            chosen[self.b_race[last]] = self.b_t[last]
        keep = np.flatnonzero(self.t.astype(float) == chosen[self.race]) if len(self.i) else []
        keep = np.asarray(keep, dtype=np.int64)
        keep = keep[np.argsort(self.i[keep], kind="stable")]
        at, s = self.i[keep], self.t[keep].astype(float)
        post = self.post[at]
        velocity, acceleration = self.motion(at, s, self.ln[keep])
        rows = self._labels(at).assign(
            ln_q=self.ln[keep],
            velocity=velocity,
            acceleration=acceleration,
            offset_s=post - s,
            age_s=post - close_s - margin_s - s,
            executable=s + float(lag_s) + margin_s < post - close_s,
            win_odds=self.odds[keep],
            stamp_utc=_utc(s),
        )
        return _joined(rows, exports[TIMED_SOURCE])

    def coverage(self, *, close_s: float, margin_s: float) -> pd.DataFrame:
        """Per k: the races with a board, without one, and with one not out in time."""
        out = []
        for k in KS:
            b = self.blocks[k]
            on = np.bincount(self.codes, weights=b.priced, minlength=self.n) > 0
            with np.errstate(invalid="ignore"):
                late = b.priced & ~(b.avail + margin_s < self.post - close_s)
            late = np.bincount(self.codes, weights=late, minlength=self.n) > 0
            out.append(
                {
                    "k": k,
                    "n_races": int(on.sum()),
                    "n_missing_board": int(self.n - on.sum()),
                    "n_not_executable": int((on & late).sum()),
                }
            )
        return pd.DataFrame(out, columns=["k", "n_races", "n_missing_board", "n_not_executable"])


_FIRST = ("race_id", "horse_id", "member_fold", "p", "ln_q", "r", "rho", "velocity", "acceleration")


def _ratios(p: np.ndarray, ln_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return p / np.exp(ln_q), np.log(p) - ln_q


def _joined(rows: pd.DataFrame, export: pd.DataFrame) -> pd.DataFrame:
    out = rows.merge(export, on=list(KEYS), how="inner", validate="one_to_one")
    r, rho = _ratios(out["p"].to_numpy(dtype=float), out["ln_q"].to_numpy(dtype=float))
    out = out.assign(r=r, rho=rho)
    return out[[*_FIRST, *(c for c in out.columns if c not in _FIRST)]]


def board_table(
    frame: pd.DataFrame,
    members: Mapping[int, pd.DataFrame],
    *,
    k: int,
    close_s: float | None = None,
    margin_s: float | None = None,
) -> pd.DataFrame:
    """One row per runner priced on the k block's board of each race that has one (never filled
    from another k), with p (the `p_source(k)` export's), ln_q, r, rho, velocity, acceleration,
    offset_s, age_s, executable (win_avail_utc + margin_s before post - close_s; None:
    betting.yaml's) and the frame's labels (module docstring)."""
    k = v1._k(k)
    close, margin = _placer(close_s, margin_s)
    exports = {cp: _export(members, cp) for cp in EXPORTS}
    return _Boards(frame).table(k, exports, close_s=close, margin_s=margin).drop(columns="_pos")


def timed_table(
    frame: pd.DataFrame,
    members: Mapping[int, pd.DataFrame],
    *,
    lag_s: float,
    close_s: float | None = None,
    margin_s: float | None = None,
) -> pd.DataFrame:
    """Per race its latest distinct Win board with stamp + lag_s <= D = post - close_s - margin_s
    (a later board is never read): one row per runner priced there with board_table's columns (p
    the T-6 export's, age_s = D - stamp) and stamp_utc; a race without one is absent."""
    close, margin = _placer(close_s, margin_s)
    exports = {TIMED_SOURCE: _export(members, TIMED_SOURCE)}
    boards = _Boards(frame)
    return boards.timed(float(lag_s), exports, close_s=close, margin_s=margin).drop(columns="_pos")


def permute_within_race(table: pd.DataFrame, columns: Sequence[str], *, seed: int) -> pd.DataFrame:
    """`columns` permuted together among the rows of each race (each race x k when the table has
    a `k` column), one permutation per group from `seed` and the group alone
    (`late_innovation._permuted`); every other column and the row order unchanged."""
    columns = list(columns)
    if "k" not in table.columns:
        return li._permuted(table, columns, seed)
    group = (
        table["race_id"].astype(str).to_numpy(dtype=object)
        + "|"
        + table["k"].astype(str).to_numpy(dtype=object)
    )
    moved = li._permuted(
        table[["race_id", "horse_id", *columns]].assign(race_id=group), columns, seed
    )
    out = table.copy()
    for c in columns:
        out[c] = moved[c].to_numpy()
    return out


# --------------------------------------------------------------------------- the stage


def _stage_frame(table: pd.DataFrame, terms: Sequence[str], offset: str) -> pd.DataFrame:
    """The meta frame: the choice set (race, or race x k), won, the offset and every term ("a:b"
    the product of two columns)."""
    columns = {}
    for term in terms:
        if term in table.columns:
            columns[term] = table[term].to_numpy(dtype=float)
        elif ":" in term:
            a, b = term.split(":", 1)
            columns[term] = table[a].to_numpy(dtype=float) * table[b].to_numpy(dtype=float)
        else:
            raise KeyError(f"the table has no term column {term!r}")
    choice = table["race_id"].astype(str).to_numpy(dtype=object)
    if "k" in table.columns:
        choice = choice + "|" + table["k"].astype(str).to_numpy(dtype=object)
    return pd.DataFrame(
        {
            "race_id": choice,
            "won": table["won"].to_numpy(dtype=int),
            meta.Q: table[offset].to_numpy(dtype=float),
            **columns,
        }
    )


def _complete(frame: pd.DataFrame, terms: Sequence[str]) -> np.ndarray:
    """The rows of the choice sets whose every row has a finite offset and terms."""
    values = frame[[*terms, meta.Q]].to_numpy(dtype=float)
    return mi._complete_races(frame["race_id"].to_numpy(), np.isfinite(values).all(axis=1))


def fit_stage(
    table: pd.DataFrame, *, terms: Sequence[str], offset: str = "ln_q", ridge: float = STAGE_RIDGE
) -> meta.MetaFit:
    """The conditional-logit stage on the starters of the complete choice sets (each race x k
    when the table has `k`): the column `offset` at coefficient 1, `.coef` on the term names."""
    terms = list(terms)
    frame = _stage_frame(table, terms, offset)
    keep = mining.starters(table) & _complete(frame, terms)
    return meta.fit_meta(frame.loc[keep], mi._meta_spec(terms, ridge))


@dataclass(frozen=True)
class _Fits:
    """Per stack fold the stage fitted on its readable rows (None where it cannot be)."""

    terms: tuple[str, ...]
    offset: str
    by_fold: dict[str, meta.MetaFit | None]

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Each row's p from its fold's fit; NaN without a fit and over an incomplete set."""
        p = np.full(len(table), np.nan)
        if not len(table):
            return p
        frame = _stage_frame(table, self.terms, self.offset)
        complete = _complete(frame, self.terms)
        folds = table["member_fold"].astype(str).to_numpy(dtype=object)
        offsets = frame[meta.Q].to_numpy(dtype=float)
        for fold in sorted(set(folds)):
            fit = self.by_fold.get(fold)
            test = (folds == fold) & complete
            if fit is None or not test.any():
                continue
            try:
                p[test] = fit.predict(frame.loc[test], np.exp(offsets[test]))
            except ValueError:  # a value the fit cannot read leaves the fold without p
                continue
        return p


def _fold_fits(
    table: pd.DataFrame,
    folds: Sequence[str],
    *,
    terms: Sequence[str],
    train_ends: Mapping,
    offset: str = "ln_q",
    ridge: float = STAGE_RIDGE,
) -> _Fits:
    """For each fold of `folds` the stage fitted on `table`'s starters of the complete choice
    sets in the earlier folds on race days at or before its train_end (`watch_confirm.readable`);
    None for a fold with no such row or a fit that fails."""
    terms = tuple(terms)
    out: dict[str, meta.MetaFit | None] = {}
    if not len(table):
        return _Fits(terms, offset, dict.fromkeys(folds))
    frame = _stage_frame(table, terms, offset)
    usable = _complete(frame, terms) & mining.starters(table)
    labels = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = wc.race_days(table["race_date"])
    spec = mi._meta_spec(list(terms), ridge)
    for fold in sorted({str(f) for f in folds}):
        train = wc.readable(labels, days, fold, train_ends) & usable
        out[fold] = None
        if not train.any():
            continue
        try:
            out[fold] = meta.fit_meta(frame.loc[train], spec)
        except (ValueError, RuntimeError):  # a fold the stage cannot fit has no p
            continue
    return _Fits(terms, offset, out)


def oof_stage(
    table: pd.DataFrame,
    *,
    terms: Sequence[str],
    train_ends: Mapping,
    offset: str = "ln_q",
    ridge: float = STAGE_RIDGE,
) -> np.ndarray:
    """Per member_fold (ISO order) the stage fitted on the earlier folds' starters on race days
    at or before `train_ends[fold]` predicting that fold's rows: each scored choice set sums to 1;
    NaN in the first fold, over a choice set with a NaN term and in a fold the stage cannot fit."""
    folds = sorted(set(table["member_fold"].astype(str))) if len(table) else []
    fits = _fold_fits(table, folds, terms=terms, train_ends=train_ends, offset=offset, ridge=ridge)
    return fits.predict(table)


def _wi_figures(table: pd.DataFrame, p: np.ndarray, spec: FlagSpec, level: float):
    """(mean per-race log-loss gain over ln q_final, its one-sided bounds, races) or None."""
    if not len(table):
        return None
    gains = li._per_race(table, p)
    gains = gains[np.isfinite(gains.to_numpy(dtype=float))]
    if not len(gains):
        return None
    meeting = pd.Series(
        table["meeting_id"].astype(str).to_numpy(dtype=object),
        index=table["race_id"].astype(str).to_numpy(dtype=object),
    )
    meeting = meeting[~meeting.index.duplicated()]
    interval = paired_bootstrap(gains, meeting, n_boot=spec.n_boot, level=level, seed=spec.seed)
    return float(gains.mean()), float(interval.lo), float(interval.hi), len(gains)


# --------------------------------------------------------------------------- the decisions


def _with_p(table: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """`table` with p from `p` (the export's, real or a placebo's) by row position, r and rho."""
    values = np.asarray(p, dtype=float)[table["_pos"].to_numpy(dtype=np.int64)]
    r, rho = _ratios(values, table["ln_q"].to_numpy(dtype=float))
    return table.assign(p=values, r=r, rho=rho)


def _flagged(ratio, threshold: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.asarray(ratio, dtype=float) >= threshold


@dataclass(eq=False)
class _Decision:
    rows: pd.DataFrame  # the runners it could bet on the races it is scored on
    take: np.ndarray  # its bets among them
    params: dict = field(default_factory=dict)
    wi: Callable[[], tuple | None] | None = None


class _World:
    """The development inputs' tables, built once: the k tables, the timed tables per arrival
    scenario, the exports and the folds."""

    def __init__(self, dev: pd.DataFrame, members, spec: FlagSpec, lag) -> None:
        self.close, self.margin = float(spec.placer_close_s), float(spec.placer_margin_s)
        self.boards = _Boards(dev)
        self.exports = {cp: _export(members, cp) for cp in EXPORTS}
        self.p = {cp: e["p"].to_numpy(dtype=float) for cp, e in self.exports.items()}
        kw = dict(close_s=self.close, margin_s=self.margin)
        self.tables = {k: self.boards.table(k, self.exports, **kw) for k in KS}
        self.lags = {"nominal": float(lag.lag_s), "adverse": float(lag.adverse_lag_s)}
        self.timed = {
            s: self.boards.timed(seconds, self.exports, **kw) for s, seconds in self.lags.items()
        }
        labels = {str(f) for e in self.exports.values() for f in e["member_fold"]}
        self.folds = sorted(labels)
        days = wc.race_days(dev["race_date"]) if len(dev) else np.zeros(0, dtype="datetime64[D]")
        self.years = sorted({str(y) for y in days.astype("datetime64[Y]").astype(int) + 1970})

    def null_rows(self) -> pd.DataFrame:
        """The exports' p at T-11 and T-6 with the base the placebo_full residual is taken
        against: ln q on the race's board at that checkpoint, uniform for a race x checkpoint
        that board does not price whole."""
        parts = []
        for cp in EXPORTS:
            export, table = self.exports[cp], self.tables[cp]
            base = np.full(len(export), np.nan)
            base[table["_pos"].to_numpy(dtype=np.int64)] = table["ln_q"].to_numpy(dtype=float)
            codes, n = v1._codes(export)
            bad = np.bincount(codes, weights=~np.isfinite(base), minlength=n) > 0
            size = np.bincount(codes, minlength=n).astype(float)
            base = np.where(bad[codes], -np.log(size[codes]), base)
            parts.append(
                pd.DataFrame(
                    {
                        "race_id": export["race_id"].to_numpy(dtype=object),
                        "horse_id": export["horse_id"].to_numpy(dtype=object),
                        "checkpoint": cp,
                        "p": export["p"].to_numpy(dtype=float),
                        "ln_q_proj": base,
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)


class _Policies:
    """Every variant's decision on a world with the exports' p (the real run's, or a placebo's):
    every fit and pick made here from these p."""

    def __init__(self, world: _World, p: Mapping[int, np.ndarray], spec: FlagSpec, ends) -> None:
        self.world, self.p, self.spec, self.ends = world, p, spec, ends
        self.threshold = spec.threshold
        self._rows: dict = {}
        self._stage: dict = {}
        self._wi: dict = {}

    def rows(self, k: int) -> pd.DataFrame:
        """The k board's runners with p, executable boards only at a playable k."""
        if k not in self._rows:
            table = self.world.tables[k]
            if k in PLAYABLE:
                table = table.loc[table["executable"].to_numpy(dtype=bool)]
            self._rows[k] = _with_p(table.reset_index(drop=True), self.p[v1.p_source(k)])
        return self._rows[k]

    def timed(self, scenario: str) -> pd.DataFrame:
        key = ("timed", scenario)
        if key not in self._rows:
            self._rows[key] = _with_p(self.world.timed[scenario], self.p[TIMED_SOURCE])
        return self._rows[key]

    def pooled(self, placebo: bool) -> pd.DataFrame:
        parts = [self.rows(k) for k in PLAYABLE]
        table = pd.concat(parts, ignore_index=True)
        if placebo:
            seed = self.spec.seed + PLACEBO_SEED_OFFSET
            table = permute_within_race(table, MOTION_TERMS, seed=seed)
        return table

    def stage(self, placebo: bool) -> tuple[pd.DataFrame, _Fits]:
        """The pooled stage's table with its out-of-fold p_stage, and its fits."""
        if placebo not in self._stage:
            table = self.pooled(placebo)
            fits = _fold_fits(
                table, self.world.folds, terms=STAGE_TERMS, train_ends=self.ends,
                ridge=self.spec.stage_ridge,
            )  # fmt: skip
            self._stage[placebo] = (table.assign(p_stage=fits.predict(table)), fits)
        return self._stage[placebo]

    def stage_wi(self, placebo: bool, k: int, level: float):
        """The stage's winner information at ln q_final on the k board."""
        if placebo not in self._wi:
            table, _ = self.stage(placebo)
            starters = table.loc[mining.starters(table)].reset_index(drop=True)
            fits = _fold_fits(
                starters, self.world.folds, terms=STAGE_TERMS, train_ends=self.ends,
                offset="ln_q_final", ridge=self.spec.stage_ridge,
            )  # fmt: skip
            self._wi[placebo] = (starters, fits.predict(starters))
        starters, p = self._wi[placebo]
        at = starters["k"].to_numpy() == k
        return _wi_figures(starters.loc[at].reset_index(drop=True), p[at], self.spec, level)

    def flag_wi(self, k: int, level: float):
        rows = self.rows(k)
        starters = rows.loc[mining.starters(rows)].reset_index(drop=True)
        fits = _fold_fits(
            starters, self.world.folds, terms=("rho",), train_ends=self.ends,
            offset="ln_q_final", ridge=self.spec.stage_ridge,
        )  # fmt: skip
        return _wi_figures(starters, fits.predict(starters), self.spec, level)

    def decision(self, variant: str, role: str, level: float = 0.95) -> _Decision:
        k, watch, scenario = _role_k(variant, role)
        if role == "flag":
            rows = self.rows(k)
            return _Decision(
                rows, _flagged(rows["r"], self.threshold),
                {"p_source": v1.p_source(k), "executable_only": k in PLAYABLE},
                wi=lambda: self.flag_wi(k, level),
            )  # fmt: skip
        if role in ("stage", "stage_placebo"):
            placebo = role == "stage_placebo"
            table, _ = self.stage(placebo)
            at = (table["k"].to_numpy() == k) & np.isfinite(table["p_stage"].to_numpy(dtype=float))
            rows = table.loc[at].reset_index(drop=True)
            ratio = rows["p_stage"].to_numpy(dtype=float) / np.exp(
                rows["ln_q"].to_numpy(dtype=float)
            )
            params = {"p_source": v1.p_source(k), "terms": list(STAGE_TERMS)}
            if placebo:
                params["placebo_seed"] = self.spec.seed + PLACEBO_SEED_OFFSET
                params["permuted"] = list(MOTION_TERMS)
            return _Decision(
                rows, _flagged(ratio, self.threshold), params,
                wi=lambda: self.stage_wi(placebo, k, level),
            )  # fmt: skip
        if role == "update":
            return self._update(watch, k)
        if role == "timed":
            rows = self.timed(scenario)
            return _Decision(rows, _flagged(rows["r"], self.threshold), {"p_source": TIMED_SOURCE})
        if role == "dynamic":
            _, fits = self.stage(False)
            table = self.timed(scenario)
            p = fits.predict(table)
            ok = np.isfinite(p)
            rows = table.loc[ok].assign(p_stage=p[ok]).reset_index(drop=True)
            ratio = rows["p_stage"].to_numpy(dtype=float) / np.exp(
                rows["ln_q"].to_numpy(dtype=float)
            )
            params = {"p_source": TIMED_SOURCE, "terms": list(STAGE_TERMS)}
            return _Decision(rows, _flagged(ratio, self.threshold), params)
        if role == "comparator":
            return self._comparator()
        raise ValueError(f"unknown role {role!r}")

    def _update(self, k: int, k2: int) -> _Decision:
        first, second = self.rows(k), self.rows(k2)
        both = set(first["race_id"]) & set(second["race_id"])
        watched = first.loc[_flagged(first["r"], self.threshold)]
        watch = pd.MultiIndex.from_arrays([watched[c].to_numpy(dtype=object) for c in KEYS])
        rows = second.loc[second["race_id"].isin(list(both)).to_numpy()].reset_index(drop=True)
        held = pd.MultiIndex.from_arrays([rows[c].to_numpy(dtype=object) for c in KEYS])
        take = held.isin(watch) & _flagged(rows["r"], self.threshold)
        return _Decision(rows, np.asarray(take, dtype=bool), {"watch_board": k})

    def _comparator(self) -> _Decision:
        spec = self.spec
        t11 = self.rows(WATCH)
        picks = wc.walk_forward_k(
            t11.assign(ln_q_proj=t11["ln_q"].to_numpy(dtype=float)),
            ks=spec.k_grid, n_min=spec.n_min, objective="mean", n_boot=spec.n_boot,
            seed=spec.seed, train_ends=self.ends,
        )  # fmt: skip
        watch = t11[[*KEYS, "r", "ln_q"]].rename(columns={"r": "r11", "ln_q": "ln_q11"})
        t6 = self.rows(CONFIRM)
        both = set(t11["race_id"]) & set(t6["race_id"])
        rows = t6.loc[t6["race_id"].isin(list(both)).to_numpy()]
        rows = rows.merge(
            watch.astype(_KEY_TYPES), on=list(KEYS), how="left", validate="one_to_one"
        )
        k_w = wc._fold_k(rows["member_fold"], picks)
        rows = rows.loc[np.isfinite(k_w)].reset_index(drop=True)
        k_w = k_w[np.isfinite(k_w)]
        m = rows["ln_q"].to_numpy(dtype=float) - rows["ln_q11"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            take = (rows["r11"].to_numpy(dtype=float) >= k_w) & (m > spec.move_c)
        params = {"k_w": wc._picks_param(picks), "move_c": spec.move_c}
        return _Decision(rows, take, params)

    def bets(self, variant: str, role: str, races: set[str]) -> pd.DataFrame:
        """The variant's bets on `races` (the races its record is scored on)."""
        d = self.decision(variant, role)
        bets = wc._bets(d.rows.loc[d.take], self.spec.stake_yen)
        return bets.loc[bets["race_id"].astype(str).isin(list(races)).to_numpy()]


# --------------------------------------------------------------------------- the scoring


@dataclass(eq=False)
class _Scored:
    variant: str
    role: str
    kept: pd.DataFrame  # its bets, uncapped
    summary: dict
    params: dict
    wi: tuple | None = None
    races: dict[str, str] = field(default_factory=dict)  # race scored -> its meeting
    offsets: dict[str, float] = field(default_factory=dict)  # race scored -> its stamp offset
    ages: dict[str, float] = field(default_factory=dict)  # race scored -> its board's age
    error: str = ""
    pairings: list = field(default_factory=list)
    nulls: dict | None = None


_EMPTY = pd.DataFrame(
    {c: [] for c in ("race_id", "meeting_id", "race_date", "member_fold", "stake", "payout")}
)


def _without_top(bets: pd.DataFrame) -> dict[str, float]:
    if not len(bets):
        return {f"return_without_top{n}": math.nan for n in TOPS}
    pay = np.sort(bets["payout"].to_numpy(dtype=float))[::-1]
    stake = float(bets["stake"].to_numpy(dtype=float).sum())
    return {f"return_without_top{n}": 100.0 * float(pay[n:].sum()) / stake for n in TOPS}


def _by(bets: pd.DataFrame, values: np.ndarray, labels: Sequence[str]) -> dict:
    """{label: {n_bets, return_per_100}} over `labels` (a label without a bet: 0, None)."""
    stake = bets["stake"].to_numpy(dtype=float) if len(bets) else np.zeros(0)
    payout = bets["payout"].to_numpy(dtype=float) if len(bets) else np.zeros(0)
    out = {}
    for label in sorted({*labels, *values}):
        at = values == label
        n = int(at.sum())
        ret = 100.0 * float(payout[at].sum()) / float(stake[at].sum()) if n else None
        out[str(label)] = {"n_bets": n, "return_per_100": ret}
    return out


def _years(bets: pd.DataFrame) -> np.ndarray:
    if not len(bets):
        return np.zeros(0, dtype=object)
    days = wc.race_days(bets["race_date"])
    return (days.astype("datetime64[Y]").astype(int) + 1970).astype(str).astype(object)


def _params(variant: str, role: str, spec: FlagSpec, world: _World) -> dict:
    k, watch, scenario = _role_k(variant, role)
    stake = f"Win ¥{int(spec.stake_yen):,}"
    thr = f"{spec.threshold:.4g}"
    rule = {
        "flag": f"{stake} on every runner with p / q_{k} >= {thr} on the post - {k} board (p the "
        f"T-{v1.p_source(k) if k else ''} export, O_final projected {spec.win_payout_rate:g} / "
        f"q_{k})",
        "stage": f"{stake} on every runner with p_stage / q_{k} >= {thr} on the post - {k} board, "
        "p_stage the pooled rate-of-change stage (ln q_k + rho, velocity, acceleration, "
        "rho x age_s) out of fold",
        "update": f"{stake} on the runners flagged (p / q >= {thr}) on the post - {watch} board, "
        f"the watch kept fixed, still flagged on the post - {k} board",
        "timed": f"{stake} on every runner with p / q >= {thr} on the latest Team-Nave Win board "
        f"out by D = post - {spec.placer_close_s} s - {spec.placer_margin_s} s at the {scenario} "
        "lag (p the T-6 export)",
        "dynamic": f"{stake} on every runner with p_stage / q >= {thr} on the latest Team-Nave Win "
        f"board out by D = post - {spec.placer_close_s} s - {spec.placer_margin_s} s at the "
        f"{scenario} lag, p_stage the pooled stage re-scored on that board",
        "comparator": f"comparator, #1045's watch-and-confirm: watched at T-{WATCH} (p / q_{WATCH} "
        f">= the walk-forward k_w), {stake} at T-{CONFIRM} when ln q_{CONFIRM} - ln q_{WATCH} > "
        f"{spec.move_c:g}",
    }
    if role == "stage_placebo":
        text = "placebo (velocity and acceleration permuted within race x board): " + rule["stage"]
    else:
        text = rule[role]
    why = not_playable(k) if role == "flag" else None
    out = {
        "role": role,
        "k": k,
        "playable": why is None,
        "lookahead": role == "flag" and k == LOOK_AHEAD,
        "kind": "comparator" if role in ("stage_placebo", "comparator") else "rule",
        "selection": "look_ahead" if role == "flag" and k == LOOK_AHEAD else "decision_time",
        "pool": POOL,
        "stake_yen": int(spec.stake_yen),
        "research_day_cap_yen": None,
        "description": text,
        "exploratory_variants": 0,
        "incumbent_member": spec.incumbent,
    }
    if watch is not None:
        out["watch_k"] = watch
    if scenario is not None:
        out |= {"scenario": scenario, "lag_s": world.lags[scenario], "decision": "D"}
    if why is not None:
        out["not_playable"] = why
    return out


def _candidates(rows: pd.DataFrame) -> pd.DataFrame:
    keep = [*CANDIDATE, *([mining.STARTER] if mining.STARTER in rows.columns else [])]
    return rows[keep].reset_index(drop=True)


def _score(variant, role, policies: _Policies, spec, level, world) -> _Scored:
    params = _params(variant, role, spec, world)
    try:
        d = policies.decision(variant, role, level)
        bets = wc._bets(d.rows.loc[d.take], spec.stake_yen).reset_index(drop=True)
        summary = wc._settle(bets, n_boot=spec.n_boot, level=level, seed=spec.seed)
        summary |= nulls.cash_and_power(bets, n_boot=spec.n_boot, seed=spec.seed)
        summary |= _without_top(bets)
        races = d.rows[["race_id", "meeting_id"]].astype(str)
        offsets = dict(zip(races["race_id"], d.rows["offset_s"].to_numpy(dtype=float), strict=True))
        ages = dict(zip(races["race_id"], d.rows["age_s"].to_numpy(dtype=float), strict=True))
        held = None
        if role != "stage_placebo":
            pool = nulls.OddsPool(_candidates(d.rows), spec.odds_edges)
            own = float(summary["return_per_100"])
            held = {"odds_matched": pool.entry(bets, seeds=spec.null_seeds, own=own)}
        params |= d.params | {
            "n_races": int(races["race_id"].nunique()),
            "by_fold": _by(
                bets, bets["member_fold"].astype(str).to_numpy(dtype=object), world.folds
            ),
            "by_year": _by(bets, _years(bets), world.years),
        }
        return _Scored(
            variant, role, bets, summary, params, d.wi() if d.wi else None,
            dict(zip(races["race_id"], races["meeting_id"], strict=True)), offsets, ages,
            nulls=held,
        )  # fmt: skip
    except Exception as exc:  # a variant that cannot be scored is a failed record
        failed = dict(mining._NO_BET) | dict.fromkeys(
            ("p_against_cash", "sd_per_100", "bets_needed")
        )
        return _Scored(variant, role, _EMPTY, failed, params, error=f"{type(exc).__name__}: {exc}")


def _pairs() -> list[tuple[str, str]]:
    out = [(f"update@{k}->{k2}", f"flag@{k}") for k, k2 in UPDATES]
    for k in PLAYABLE:
        out += [(f"stage@{k}", f"stage_placebo@{k}"), (f"stage@{k}", f"flag@{k}")]
    return out + [(f"dynamic@D:{s}", f"timed@D:{s}") for s in SCENARIOS]


def _placebo_null(world: _World, spec: FlagSpec, ends, scored: Mapping[str, _Scored]):
    """#1148's placebo_full null of every scored variant but the stage placebos: per seed one
    `watch_confirm.placebo_full` of the exports' p, then every decision rerun on those p (each
    stage fit and walk-forward k anew), its bets on the races its record is scored on
    (`nulls.placebo_full_runs`); its whole failure as a text."""
    rows = world.null_rows()
    n11 = len(world.exports[WATCH])

    def policies(fake: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame | Exception]]:
        p = fake["p"].to_numpy(dtype=float)
        rerun = _Policies(world, {WATCH: p[:n11], CONFIRM: p[n11:]}, spec, ends)
        for variant, s in scored.items():
            races = set(s.races)
            yield variant, nulls.attempt(lambda v=variant, s=s, r=races: rerun.bets(v, s.role, r))

    try:
        return nulls.placebo_full_runs(rows, policies, seeds=spec.null_seeds)
    except Exception as exc:  # every variant records it
        return f"{type(exc).__name__}: {exc}"


def _history(s: _Scored, level: float) -> str | None:
    """A playable rule's history label (owner decision 10): a lead for forward shadow
    confirmation, or killed by history and why; None for the rest."""
    if s.params.get("kind") != "rule" or s.params.get("playable") is not True:
        return None
    if s.error:
        return "killed: the variant failed"
    alpha = 1.0 - level
    reasons = []
    ret = s.summary.get("return_per_100")
    if not s.summary.get("n_bets") or ret is None or not ret > 100.0:
        reasons.append("no return above 100")
    p = s.summary.get("p_against_cash")
    if p is None or not p < alpha:
        reasons.append("not clear of cash")
    for name in nulls.NAMES:
        held = (s.nulls or {}).get(name) or {}
        if held.get("p_value") is None or not held["p_value"] < alpha:
            reasons.append(f"not clear of the {name} null")
    return LEAD if not reasons else "killed: " + "; ".join(reasons)


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class FlagResult:
    """One row per variant, the coverage by k, the timed boards, the bets by stamp offset, the
    pairings, the report and the run's counts."""

    table: pd.DataFrame
    coverage: pd.DataFrame
    timed: pd.DataFrame
    by_offset: pd.DataFrame
    pairings: pd.DataFrame
    report: Path
    counts: dict


def run(
    frame,
    members,
    *,
    spec: FlagSpec,
    registry: Registry,
    out_dir,
    counts: Mapping[str, int] | None = None,
) -> FlagResult:
    """The family's run (module docstring); `counts`, the inputs' own (`real_inputs`), go into
    the report."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)  # before the frame or the exports are read
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        lag = parity.load_lag()
        return _run(frame, members, spec, registry, out_dir, spec_hash, lag, dict(counts or {}))
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _failed(registry: Registry, spec: FlagSpec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze check."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds={"tn_late": "#1130 rule 2 (#1147)"},
            sources=spec.sources,
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/flag_timing_v2.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _universe(frame: pd.DataFrame, members) -> tuple[pd.DataFrame, dict, dict[str, int]]:
    """The development flat races with the incumbent's rows at T-11 and T-6, those races'
    exports, and the counts."""
    dev, held = wc._development(frame)
    dev, n_jumps = ensemble._flat(dev.reset_index(drop=True), True)
    races = dev["race_id"].astype(str)
    exported = set(races)
    for cp in EXPORTS:
        exported &= set(members[cp]["race_id"].astype(str))
    inside = races.isin(list(exported)).to_numpy()
    dev = dev.loc[inside].reset_index(drop=True)
    own = {
        cp: members[cp]
        .loc[members[cp]["race_id"].astype(str).isin(list(exported)).to_numpy()]
        .reset_index(drop=True)
        for cp in EXPORTS
    }
    counts = {
        "holdout days dropped": held,
        "jump races dropped": int(n_jumps or 0),
        "races without both exports dropped": int(races[~inside].nunique()),
    }
    return dev, own, counts


def _offsets(scored: Mapping[str, _Scored]) -> pd.DataFrame:
    rows = []
    for variant, s in scored.items():
        if s.role not in ("flag", "timed", "dynamic") or s.params.get("playable") is not True:
            continue
        minute = {r: int(math.floor(o / 60.0)) for r, o in s.offsets.items()}
        bets = (
            s.kept["race_id"].astype(str).map(minute).value_counts()
            if len(s.kept)
            else pd.Series(dtype=int)
        )
        races = pd.Series(list(minute.values()), dtype=int).value_counts()
        for m in sorted(races.index):
            rows.append(
                {"variant": variant, "offset_min": int(m), "n_races": int(races[m]),
                 "n_bets": int(bets.get(m, 0))}
            )  # fmt: skip
    return pd.DataFrame(rows, columns=["variant", "offset_min", "n_races", "n_bets"])


def _age_band(age_s: float) -> str:
    minute = int(math.floor(age_s / 60.0))
    return f"{AGE_TOP_MIN}+" if minute >= AGE_TOP_MIN else str(minute)


def _band_order(label: str) -> tuple[bool, int]:
    return label.endswith("+"), int(label.rstrip("+"))


def _offset_returns(scored: Mapping[str, _Scored]) -> pd.DataFrame:
    """Per playable flag, timed and dynamic variant (DoD 5): races, bets and return per 100 yen
    by the decision board's stamp offset (`by` "offset_min", whole minutes) and by its age band
    (`by` "age_min", whole minutes, AGE_TOP_MIN or more in one band); NaN return without a bet."""
    rows = []
    for variant, s in scored.items():
        if s.role not in ("flag", "timed", "dynamic") or s.params.get("playable") is not True:
            continue
        cells = {
            "offset_min": {r: str(int(math.floor(o / 60.0))) for r, o in s.offsets.items()},
            "age_min": {r: _age_band(a) for r, a in s.ages.items() if math.isfinite(a)},
        }
        stake = s.kept["stake"].to_numpy(dtype=float) if len(s.kept) else np.zeros(0)
        payout = s.kept["payout"].to_numpy(dtype=float) if len(s.kept) else np.zeros(0)
        race = s.kept["race_id"].astype(str).to_numpy(dtype=object) if len(s.kept) else []
        for by, cell in cells.items():
            races = pd.Series(list(cell.values()), dtype=object).value_counts()
            at = np.array([cell.get(r) for r in race], dtype=object)
            for label in sorted(races.index, key=_band_order):
                mine = at == label
                n = int(mine.sum())
                ret = (
                    100.0 * float(payout[mine].sum()) / float(stake[mine].sum()) if n else math.nan
                )
                rows.append(
                    {"variant": variant, "by": by, "cell": label, "n_races": int(races[label]),
                     "n_bets": n, "return_per_100": ret}
                )  # fmt: skip
    return pd.DataFrame(
        rows, columns=["variant", "by", "cell", "n_races", "n_bets", "return_per_100"]
    )


def _timed_boards(world: _World) -> pd.DataFrame:
    parts = []
    for scenario in SCENARIOS:
        table = world.timed[scenario].drop_duplicates("race_id")
        parts.append(
            pd.DataFrame(
                {
                    "race_id": table["race_id"].to_numpy(dtype=object),
                    "scenario": scenario,
                    "stamp_utc": table["stamp_utc"].to_numpy(),
                    "offset_s": table["offset_s"].to_numpy(dtype=float),
                    "age_s": table["age_s"].to_numpy(dtype=float),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out["stamp_utc"] = pd.to_datetime(out["stamp_utc"], utc=True)
    return out


def _run(frame, members, spec, registry, out_dir, spec_hash, lag, counts) -> FlagResult:
    dev, own, extra = _universe(frame, members)
    counts = counts | extra
    ends = wc.fold_train_ends(*own.values())
    world = _World(dev, own, spec, lag)
    level = mining._ci_level()
    real = _Policies(world, world.p, spec, ends)
    scored = {v: _score(v, role, real, spec, level, world) for v, role in variants(spec)}
    wins = {v: s for v, s in scored.items() if s.role != "stage_placebo" and not s.error}
    runs = _placebo_null(world, spec, ends, wins)
    for v, s in wins.items():
        mine = {v: (int(s.summary["n_bets"]), float(s.summary["return_per_100"]))}
        entry = nulls.placebo_entries(runs, mine, spec.null_seeds)[v]
        s.nulls = {"placebo_full": entry} | (s.nulls or {})
    out = []
    for variant, against in _pairs():
        gain, n_races = v1._pair(scored[variant], scored[against], spec, level)
        scored[variant].pairings.append((against, gain, n_races))
        out.append(
            {"variant": variant, "against": against, "n_races": n_races, "gain": gain.gain,
             "gain_lo": gain.lo, "gain_hi": gain.hi}
        )  # fmt: skip
    pairings = pd.DataFrame(
        out, columns=["variant", "against", "n_races", "gain", "gain_lo", "gain_hi"]
    )
    for s in scored.values():
        s.params["history"] = _history(s, level)
    sha = mining._commit()
    notes = {ensemble.JUMP_NOTE: str(counts["jump races dropped"])}
    records = [_record(s, spec, spec_hash, sha, level, notes) for s in scored.values()]
    ids = mining._append_all(registry, records)
    cover = world.boards.coverage(close_s=world.close, margin_s=world.margin)
    timed, by_offset, table = _timed_boards(world), _offsets(scored), _table(scored)
    counts |= {
        "development races": int(dev["race_id"].nunique()),
        "meetings": int(dev["meeting_id"].nunique()) if "meeting_id" in dev.columns else 0,
        "variants": len(scored),
        "variants failed": sum(bool(s.error) for s in scored.values()),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(
            spec,
            spec_hash,
            world,
            cover,
            timed,
            by_offset,
            table,
            pairings,
            counts,
            scored,
            _offset_returns(scored),
        ),
        sources=spec.sources,
    )
    return FlagResult(table, cover, timed, by_offset, pairings, report, counts)


def _record(s: _Scored, spec, spec_hash, sha, level, notes) -> RunRecord:
    n = int(s.summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0:
        metrics += [
            FoldMetric(FOLD, "return_per_100", float(s.summary["return_per_100"]),
                       lc._clean(s.summary["ci_lo"]), lc._clean(s.summary["ci_hi"]), n),
            FoldMetric(FOLD, "n_meetings", float(s.summary["n_meetings"]), None, None, n),
        ]  # fmt: skip
        for top in TOPS:
            name = f"return_without_top{top}"
            metrics.append(FoldMetric(FOLD, name, float(s.summary[name]), None, None, n))
    if s.wi is not None:
        value, lo, hi, races = s.wi
        metrics.append(FoldMetric(FOLD, "winner_information", value, lo, hi, races))
    pairings = []
    for against, gain, races in s.pairings:
        pairings.append(
            {"against": against, "rule": f"{s.variant} less {against} per ¥100 on the {races} "
             "races both are scored on (uncapped bets, one meeting bootstrap)"}
        )  # fmt: skip
        if gain.gain is not None:
            name = f"gain_per_100:{against}"
            metrics.append(FoldMetric(FOLD, name, float(gain.gain), gain.lo, gain.hi, races))
    params = s.params | {
        "ci_level": level,
        "ci_sided": "one-sided",
        "spec_hash": spec_hash,
        "pairings": pairings,
        "p_against_cash": s.summary.get("p_against_cash"),
        "sd_per_100": s.summary.get("sd_per_100"),
        "bets_needed": s.summary.get("bets_needed"),
    }
    if s.nulls is not None:
        params["nulls"] = s.nulls
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=s.variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds={"tn_late": "#1130 rule 2 (#1147)", "incumbent": f"{spec.incumbent}-t<11|6>"},
        sources=spec.sources,
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/flag_timing_v2.py",
            "nulls": "research/nulls.py",
            "incumbent": "research/watch_confirm.py",
        },
        params=lc._clean(params),
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes=dict(notes) | ({"error": s.error} if s.error else {}),
    )


def _table(scored: Mapping[str, _Scored]) -> pd.DataFrame:
    rows = []
    for variant, s in scored.items():
        wi = s.wi if s.wi is not None else (math.nan, math.nan, math.nan, 0)
        held = s.nulls or {}
        rows.append(
            {"variant": variant, "role": s.role, "kind": s.params.get("kind"),
             "playable": s.params.get("playable"), "status": "failed" if s.error else "scored",
             **{c: s.summary.get(c) for c in (
                 "n_bets", "n_meetings", "return_per_100", "ci_lo", "ci_hi", "p_against_cash",
                 "sd_per_100", "bets_needed", "return_without_top1", "return_without_top5")},
             "winner_information": wi[0], "wi_lo": wi[1], "wi_hi": wi[2], "wi_races": wi[3],
             **{f"{name}_p": (held.get(name) or {}).get("p_value") for name in nulls.NAMES},
             "history": s.params.get("history"), "error": s.error}
        )  # fmt: skip
    return pd.DataFrame(rows)


def _report(
    spec, spec_hash, world, cover, timed, by_offset, table, pairings, counts, scored, returns
):
    num, fmt = lc._num, mining._fmt
    lines = [
        f"# Flag timing v2: the stack's flag on the boards a bettor can act on (Japan, "
        f"#{spec.ticket})",
        "",
        f"Family `{spec.family_id}` (spec hash `{spec_hash}`), written by `horsetrack japan "
        "flag-timing run --v2"
        f"{'' if spec.family_id == FAMILY else f' --family-id {spec.family_id}'}`, on the "
        f"incumbent `{spec.incumbent}`. Private: built on licensed sources (Team-Nave, JRA-VAN, "
        "JRDB; D21).",
        "",
        *[f"- Exploratory read before this freeze: {r}." for r in spec.exploratory_reads],
        *([""] if spec.exploratory_reads else []),
        "## Hypothesis",
        "",
        HYPOTHESIS + ".",
        "",
        f"The rule: p / q_k >= (1 + {spec.margin:g}) / {spec.win_payout_rate:g} = "
        f"{spec.threshold:.4f}; Win ¥{int(spec.stake_yen):,} a bet, no race-day cap; D = post - "
        f"{spec.placer_close_s} s - {spec.placer_margin_s} s; Team-Nave's lag "
        f"{world.lags['nominal']:g} s nominal, {world.lags['adverse']:g} s adverse. Bounds are "
        "one-sided 5% / 95% (D7).",
        "",
        "## Counts",
        "",
        *[f"- {name}: {value}" for name, value in counts.items()],
        "",
        "## Coverage by k (a race without a board, or with one not out in time, is dropped there)",
        "",
        "| k | playable | races | missing board | not executable |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| T-{r.k} | {'yes' if r.k in PLAYABLE else 'no'} | {r.n_races} | "
            f"{r.n_missing_board} | {r.n_not_executable} |"
            for r in cover.itertuples()
        ],
        "",
        *[f"- {not_playable(k)}: descriptive, never ranked." for k in KS if k not in PLAYABLE],
        "",
        "## The timed boards (the latest out by D)",
        "",
        "| scenario | races | offset median (s) | age median (s) |",
        "| --- | --- | --- | --- |",
    ]
    for scenario in SCENARIOS:
        at = timed.loc[timed["scenario"] == scenario]
        lines.append(
            f"| {scenario} | {len(at)} | {num(at['offset_s'].median(), 0)} | "
            f"{num(at['age_s'].median(), 0)} |"
        )
    lines += [
        "",
        "## Variants (every one a record; every bet uncapped)",
        "",
        "| variant | kind | playable | bets | meetings | return per ¥100 | lo | hi | p vs cash | "
        "bets for +5% | without top 1 | without top 5 | placebo_full p | odds-matched p | "
        "winner information (lo, hi; races) | history | status |",
        "|" + " --- |" * 17,
    ]
    for r in table.itertuples():
        wi = f"{num(r.winner_information, 4)} ({num(r.wi_lo, 4)}, {num(r.wi_hi, 4)}; {r.wi_races})"
        lines.append(
            f"| {r.variant} | {r.kind} | {'yes' if r.playable else 'no'} | {r.n_bets} | "
            f"{r.n_meetings} | {num(r.return_per_100)} | {num(r.ci_lo)} | {num(r.ci_hi)} | "
            f"{fmt(r.p_against_cash)} | {fmt(r.bets_needed)} | {num(r.return_without_top1)} | "
            f"{num(r.return_without_top5)} | {fmt(r.placebo_full_p)} | {fmt(r.odds_matched_p)} | "
            f"{wi} | {r.history or '-'} | {r.status}{': ' + r.error if r.error else ''} |"
        )
    lines += [
        "",
        "## Both nulls (per variant: the mean over the seeds and the p of its own return)",
        "",
        "| variant | placebo_full mean | p | odds-matched mean | p |",
        "| --- | --- | --- | --- | --- |",
    ]
    for variant, s in scored.items():
        if s.nulls is None:
            continue
        cells = []
        for name in nulls.NAMES:
            e = s.nulls.get(name) or {}
            cells += (
                ["error", "-"] if e.get("error") else [fmt(e.get("mean")), fmt(e.get("p_value"))]
            )
        lines.append(f"| {variant} | {' | '.join(cells)} |")
    errors = [
        f"- {variant} {name}: {e['error']}"
        for variant, s in scored.items()
        for name, e in (s.nulls or {}).items()
        if e.get("error")
    ]
    lines += ["", "Null errors:", "", *errors] if errors else []
    lines += [
        "",
        "## Bets by the decision board's stamp offset (whole minutes before the post)",
        "",
        "| variant | offset (min) | races | bets |",
        "| --- | --- | --- | --- |",
        *[
            f"| {r.variant} | {r.offset_min} | {r.n_races} | {r.n_bets} |"
            for r in by_offset.itertuples()
        ],
        "",
        "## Return by the decision board's stamp offset and age (DoD 5; uncapped bets)",
        "",
        "Offset: whole minutes before the post, floor((post - stamp) / 60). Age: whole minutes "
        "from the stamp to the decision time (post - k, or D for the timed and dynamic variants), "
        f"floor(age_s / 60), {AGE_TOP_MIN} or more in one band. Return per ¥100 over the Win "
        f"¥{int(spec.stake_yen):,} bets in the cell.",
        "",
        "| variant | by | cell (min) | races | bets | return per ¥100 |",
        "| --- | --- | --- | --- | --- | --- |",
        *[
            f"| {r.variant} | {'offset' if r.by == 'offset_min' else 'age'} | {r.cell} | "
            f"{r.n_races} | {r.n_bets} | {num(r.return_per_100)} |"
            for r in returns.itertuples()
        ],
        "",
        "## Pairings (variant less against per ¥100, on the races both are scored on)",
        "",
        "| variant | against | races | gain | lo | hi |",
        "| --- | --- | --- | --- | --- | --- |",
        *[
            f"| {r.variant} | {r.against} | {r.n_races} | {num(r.gain)} | {num(r.gain_lo)} | "
            f"{num(r.gain_hi)} |"
            for r in pairings.itertuples()
        ],
        "",
        "## Stability by year and by stack fold (bets, return per ¥100)",
        "",
    ]
    for variant, s in scored.items():
        for key in ("by_year", "by_fold"):
            held = s.params.get(key) or {}
            text = ", ".join(
                f"{label}: {v['n_bets']} ({num(v['return_per_100'])})"
                for label, v in held.items()
                if v["n_bets"]
            )
            lines.append(f"- {variant} {key}: {text or 'no bet'}")
    leads = [v for v, s in scored.items() if s.params.get("history") == LEAD]
    lines += [
        "",
        "## History can only kill a lead",
        "",
        "A playable rule clearing cash and both nulls is a lead for forward shadow confirmation; "
        "history cannot confirm it, and the holdout is never opened. Leads: "
        + (", ".join(leads) if leads else "none")
        + ".",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the inputs

TN_SUFFIXES = ("win_odds", "stamp_utc", "prev_stamp_utc", "prev_win_odds", "win_avail_utc")
MEMBER_COLUMNS = ("race_id", "horse_id", "p", "member_fold", "member_train_end")


def real_inputs(
    end: date | None = None, incumbent: str = INCUMBENT
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], dict[str, int]]:
    """The run's inputs on the local store and their counts: the incumbent's exports (refitted
    when missing, as #1068's: #1045's by move_interaction, `FLAT_INCUMBENT` by
    `export_incumbent`, another a FileNotFoundError), #811's mining frame's labels (the ones the
    exports were scored on) and the master frame's spine, surface and rule-2 tn_late blocks,
    column-scoped a year at a time, kept to the exported races from Team-Nave's first day; every
    holdout day and every vendor-gap race (`teamnave.gaps.vendor_gap`) dropped before anything is
    scored."""
    from horsetrack.countries.japan.frame.load import load_frame
    from horsetrack.countries.japan.research import market_form_run
    from horsetrack.countries.japan.teamnave.fetch import FIRST_DAY
    from horsetrack.countries.japan.teamnave.gaps import vendor_gap

    files = {cp: ensemble._members_dir() / f"{incumbent}-t{cp}.parquet" for cp in EXPORTS}
    if not all(p.exists() for p in files.values()):
        writers = {INCUMBENT: mi._write_incumbent, FLAT_INCUMBENT: export_incumbent}
        if incumbent not in writers:
            folder = files[6].parent
            raise FileNotFoundError(f"no export of {incumbent} at T-11 and T-6 in {folder}")
        writers[incumbent](end)
    members = {
        cp: pd.read_parquet(path, columns=list(MEMBER_COLUMNS)).astype(_KEY_TYPES)
        for cp, path in files.items()
    }
    races = set.intersection(*(set(m["race_id"].astype(str)) for m in members.values()))
    mined, _ = market_form_run.load_frame(end=end or date.today())
    mined = mined.loc[mined["race_id"].astype(str).isin(list(races)).to_numpy()]
    labels = mined[[*KEYS, "race_date", "checkpoint", *v1.LABELS]]
    del mined
    held = {d for d in pd.unique(labels["race_date"]) if is_holdout_day(COUNTRY, mining._as_day(d))}
    holdout = {mining._as_day(d) for d in held}
    labels = labels.loc[~labels["race_date"].isin(list(held)).to_numpy()].astype(_KEY_TYPES)
    labels = labels.sort_values("checkpoint", ascending=False, kind="stable")
    labels = labels.drop_duplicates(list(KEYS))
    years = sorted({mining._as_day(v).year for v in pd.unique(labels["race_date"])})
    columns = ["surface", *(f"tn_late_t{k}_{s}" for k in KS for s in TN_SUFFIXES)]
    parts, gaps = [], 0
    for year in (y for y in years if y >= FIRST_DAY.year):
        part = load_frame([year], columns=columns)
        days = {v: mining._as_day(v) for v in pd.unique(part["race_date"])}
        late = {v for v, d in days.items() if d >= FIRST_DAY and not is_holdout_day(COUNTRY, d)}
        holdout |= {d for d in days.values() if is_holdout_day(COUNTRY, d)}
        keep = part["race_id"].astype(str).isin(list(races)).to_numpy()
        keep &= part["race_date"].isin(list(late)).to_numpy()
        part = part.loc[keep]
        spine = part[["race_id", "race_date", "venue", "race_no"]].drop_duplicates("race_id")
        gap = {
            str(r)
            for r, d, v, n in spine.itertuples(index=False)
            if pd.notna(n) and vendor_gap(mining._as_day(d), str(v), int(n)) is not None
        }
        gaps += len(gap)
        parts.append(part.loc[~part["race_id"].astype(str).isin(list(gap)).to_numpy()])
    if not parts:
        raise ValueError(f"no race of the exports on or after Team-Nave's {FIRST_DAY}")
    frame = pd.concat(parts, ignore_index=True).astype(_KEY_TYPES)
    frame = frame.merge(
        labels.drop(columns=["race_date", "checkpoint"]), on=list(KEYS), how="inner",
        validate="one_to_one",
    )  # fmt: skip
    counts = {
        "holdout days left out of the inputs": len(holdout),
        "vendor-gap races dropped": gaps,
    }
    return frame, members, counts


def _excluded(path: Path) -> bool:
    return any(
        path.name == f"{m}.parquet" or path.name.startswith(f"{m}-t") for m in EXCLUDED_MEMBERS
    )


def export_incumbent(end: date | None = None) -> dict[str, object]:
    """`FLAT_INCUMBENT` at T-11 and T-6 on the local store, written once: a FileExistsError before
    anything is read when either file exists. move_interaction's refit of #1045's flat incumbent
    (`INCUMBENT_POINT`, flat only) on `incumbent_stack()`, whose excluded members' files are never
    read; the holdout days and the jump races dropped before the fit. Returns its counts."""
    stack = incumbent_stack()
    folder = ensemble._members_dir()
    targets = {cp: folder / f"{FLAT_INCUMBENT}-t{cp}.parquet" for cp in stack.checkpoints}
    taken = [str(p) for p in targets.values() if p.exists()]
    if taken:
        raise FileExistsError(f"{FLAT_INCUMBENT} is exported already, never written over: {taken}")
    frame, files, _ = ensemble._real_inputs(end, v2=True)
    files = [p for p in files if not _excluded(Path(p))]
    dev, held = wc._development(frame)
    dev, n_jumps = ensemble._flat(dev, True)
    del frame
    present, missing, levels = wc._prepare(files, dev, stack)
    del dev
    counts: dict[str, object] = {
        "members stacked": ", ".join(present.members),
        **{f"missing {m}": why for m, why in missing.items()},
        "excluded": ", ".join(EXCLUDED_MEMBERS),
        "holdout days left out": held,
        "jump races left out": n_jumps,
    }
    races = {}
    for point in wc._points(levels, present, *INCUMBENT_POINT, write=False, flat=True):
        cp = point.checkpoint
        if point.path != targets[cp]:
            raise ValueError(f"the point's member {point.member} is not {targets[cp].name}")
        wc._refuse_holdout(point.rows)
        ensemble.write_export(point.export, point.path, family_id=stack.family_id, flat_only=True)
        days = wc.race_days(point.rows["race_date"])
        races[cp] = set(point.export["race_id"].astype(str))
        counts |= {
            f"T-{cp} races": len(races[cp]),
            f"T-{cp} race days": len(set(days.tolist())),
            f"T-{cp} days": f"{days.min()} to {days.max()}" if len(days) else "none",
            f"T-{cp} written": str(point.path),
        }
    counts["races at both"] = len(set.intersection(*races.values())) if races else 0
    return counts


# --------------------------------------------------------------------------- the command


def export_incumbent_command(end: str = "") -> list[str]:
    """`horsetrack japan flag-timing export-incumbent`: `export_incumbent`; its echo lines."""
    counts = export_incumbent(date.fromisoformat(end) if end else None)
    return [f"{name}: {value}" for name, value in counts.items()]


def freeze_command(family_id: str = "") -> str:
    """`horsetrack japan flag-timing freeze --v2 [--family-id ID]`: freeze a v2 family's spec
    (`preset_spec`; the default v2 spec without an id); its echo line."""
    from horsetrack.core.eval.registry import default_registry

    spec = preset_spec(family_id)
    return f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}"


def run_command(end: str = "", family_id: str = "") -> list[str]:
    """`horsetrack japan flag-timing run --v2 [--family-id ID]`: the run on the local store; its
    echo lines. FamilyNotFrozen before anything is read unless that family's `freeze` was run."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = preset_spec(family_id)
    _check_frozen(registry, spec)
    frame, members, counts = real_inputs(date.fromisoformat(end) if end else None, spec.incumbent)
    result = run(
        frame, members, spec=spec, registry=registry,
        out_dir=paths.reports_dir() / "flag-timing", counts=counts,
    )  # fmt: skip
    return [
        *(f"{name}: {value}" for name, value in result.counts.items()),
        f"report {result.report}",
    ]
