"""Does the T-11 -> T-6 move confirm the stack's flag, or is it momentum? (#1068, Astra's test 1;
epic #1022; the shared protocol of #1068-#1073.) The family `japan-move-interaction-v3` (v1,
its first run, left no common race; v2 trained without the protocol's embargo; both stay on the
record).

#1045 found that the stack's T-11 flags confirmed by the T-6 move outscored the watch alone, and
that the crowd's move alone (`crowd_move`) did not. The hypothesis: the move validates a
particular model disagreement (r11 = ln(p11 / q_proj11), the stack's T-11 flag) rather than picking
out horses with favourable momentum. The null, the starting point: the interaction r11 x move adds
no return over the additive model or the matched placebo.

The rows are long, one per race x horse x checkpoint (T-11 the watch, T-6 the confirmation) with
the frozen incumbent's out-of-fold stack p (#1045's watch-confirm at ridge 100, no quadratic, the
flat member `stack_c4_v2_flat_r100q0-t<k>`), ln_q_proj, the Win board's win_odds, member_fold,
won, win_dividend, starter and the forecast's feature columns. `move_table` gives one row per
runner on both boards with r11, ln_q_proj6 and three moves, each its own column:

- observed: the change of ln of the normalised 1/O on the boards;
- projected: ln_q_proj(T-6) - ln_q_proj(T-11), which includes the nowcast's own correction;
- unexpected: observed less a forecast of it from the features (OLS with an intercept, a missing
  feature at its training mean), the forecast for a fold fitted on the earlier folds' rows only.

Every fold's forecast and stage train on the earlier folds' rows whose race day is at least the
protocol's embargo (`config/folds.yaml`, 7 days) before the fold's start (`_train_rows`), so a
member's member_train_end is never past the stack fold's train_end.

The designs (`DESIGNS`), each over the incumbent's watch (ratio_11 >= k_w, the T-11 walk-forward k
of `watch_confirm.walk_forward_k`): (a) `fixed_gate`, the incumbent's gate move > c (c = 0.02) on
the move under test; (b) `additive`, a conditional-logit stage ln q_proj6 offset + b_r r11 +
b_m move; (c) `interaction`, (b) plus r11 x move. A stage (`fit_stage`, `models.meta.fit_meta`'s
offset form) is fitted per fold on the earlier folds' rows (`oof_stage`) over every runner of the
races the watch flagged, and bets Win on the watched runners at p_stage / q_proj6 >= its own
walk-forward k (`stage_bets`). Beside them: the incumbent (#1045's watch, m > 0.02 on the
projected move) and its watch-only baseline, each design's matched placebo (#1064's
`placebo_full` on the stack's p, then the whole design), one nested selector (per fold the design
record with the best earlier-folds return), one combined C4 evaluation (design (c) on every runner
of every race, ungated by the watch) and the owner's era and recency variants (`ERA_VARIANTS`,
2026-12-01), each tested against the same design without it.

`run` refuses (`FamilyNotFrozen`) before it reads the rows unless the family is frozen with
exactly `family_spec(spec)`; drops every holdout day's rows (the holdout is never opened); keeps
the races where every runner on both boards has every column (the complete races); scores every
variant on the common eligible races (every real policy available there; a placebo or the
selector without its own walk-forward pick abstains; a descriptive or era variant on the common
races it is available on), each capped at the
¥30,000 race day (`betting.day_cap`) before settlement at the final dividend; appends one
licensed record per variant (role, design, move, era and base in its params, every pairing's gain
as a metric), exports each stage's out-of-fold p as a member under `features/japan/members/` and
writes the private report through `write_report`. `leaderboard_backfill` reads each record as a
Win row and each pairing as a descriptive row. `horsetrack japan move-interaction freeze|run`.
Nothing here places or sizes a bet.

`--protocol 2` (#1141, `move_spec(protocol=2)`): the family `P2_FAMILY`; the forecast and stage
fits keep the fold label less the embargo, and every selection step (k_w, each stage's k, the
selector, the recency half-life) reads only the earlier folds' rows on race days at or before the
stack fold's train_end (the incumbent member's `member_train_end`); bets at betting.yaml's stake
under its day cap; members `move_<design>_<move>_p2-t6`, v3's files left as written.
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
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble, mining, nulls
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain

COUNTRY = "japan"
TICKET = 1068
FAMILY = "japan-move-interaction-v3"  # v1: no common race (`_defines_common`); v2: no embargo
P2_FAMILY = "japan-move-interaction-p2"  # #1141: the evaluation protocol v2's rerun of v3
# #1148: what each protocol-2 selection step maximises (nulls.spec_body's scoring.objective)
P2_OBJECTIVE = (
    "every selection step under protocol.embargo's train_ends: the watch's k_w the k with the "
    "highest return per 100 yen ('mean') of the earlier folds' uncapped Win bets at the "
    "incumbent's T-11 p / q_proj >= k over every T-11 row (watch_confirm.walk_forward_k; each at "
    "win_dividend, a runner scratched after the decision refunded, no day cap), among the ks of "
    "k_grid with at least n_min such bets (the first k on a tie; no k, so no bet in the fold, "
    "without one); each stage's and C4's k the same on its eligible runners at p_stage / "
    "q_proj6 >= k; the selector per stack fold the design record with the highest return per "
    "100 yen of its earlier folds' uncapped bets, among those with at least n_min (the first in "
    "record order on a tie; no pick, so no bet in the fold, when none qualifies); the recency "
    "variant's half-life per fold the h of half_lives with the highest out-of-fold "
    "log-likelihood per race over the earlier folds' races in its scope, the sum of ln p_stage "
    "at each race's winner (a starter that won, p_stage defined under every h) over those "
    "races: a fit of the winner, not a return (the first h on a tie; none, so no p and no bet "
    "in the fold, without such a race); no lower bound, no capped figure"
)
P2_DESCRIPTIVE = (
    "the placebos (role placebo: placebo_full of the incumbent's p, then the whole design) carry "
    "no null; every other Win policy carries both"
)
DESIGNS = ("fixed_gate", "additive", "interaction")
TERMS = {"additive": ("r11", "move"), "interaction": ("r11", "move", "r11:move")}
MOVES = ("observed", "projected", "unexpected")
COUNTED_MOVES = ("observed", "unexpected")
PRIMARY = "observed"  # the move of the 2N + 3 counted candidates and placebos
ERA_VARIANTS = ("era_term", "recency", "effect_x_year")
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM
CHECKPOINTS = (WATCH, CONFIRM)
MOVE_C = 0.02  # the incumbent's confirmation, m > 0.02 (#1045; chosen after reading it: searched)
STAGE_RIDGE = 1.0
HALF_LIVES = (2.0, 4.0)  # seasons; the recency variant's half-life, picked walk-forward
REFORM = date(2014, 6, 7)  # the takeout reform (D10): the era term's pre / post split
REFORM_TERM = "ln_q_proj6:post_reform"
REFORM_FOLLOW_UP = 1100  # the era and recency variants on a history spanning the reform
INCUMBENT = "stack_c4_v2_flat_r100q0"  # #1045's flat grid member at ridge 100, no quadratic
FEATURES = ("ln_q_proj", *mf.FEATURES)  # the forecast's: the T-11 price and the form features
EXPLORED = 873 + 380  # the protocol: #1045's variants read before c = 0.02 was frozen
STAKE, POOL, FOLD = wc.STAKE, wc.POOL, wc.FOLD
FOLD_SCHEME = "walk_forward:stack-folds"
ROLE_KIND = {
    "design": "rule",
    "descriptive": "rule",
    "selector": "rule",
    "c4": "rule",
    "era": "rule",
    "placebo": "comparator",
    "incumbent": "comparator",
}
HYPOTHESIS = (
    "the T-11 -> T-6 move validates the stack's T-11 disagreement with the crowd (r11): the "
    "interaction r11 x move adds out-of-fold return per 100 yen over the additive model with "
    "both main effects and over the matched placebo; the null, the starting point: it adds "
    "nothing and the move is momentum"
)
EVIDENCE_AGAINST = (
    "the interaction adds no outer-fold return over the additive model or the matched placebo, "
    "with an interval narrow enough to exclude a useful gain; a wide interval is unresolved"
)

FamilyNotFrozen = wc.FamilyNotFrozen


def _embargo_days() -> int:
    """The protocol's embargo: config/folds.yaml's embargo_days, the stack folds' own."""
    from horsetrack.core.eval.folds import load_country_scheme

    return int(load_country_scheme(COUNTRY).embargo_days)


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class MoveSpec:
    """The family's pre-registered choices."""

    family_id: str = FAMILY
    ticket: int = TICKET
    designs: tuple[str, ...] = DESIGNS
    features: tuple[str, ...] = FEATURES
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    n_boot: int = 1000
    seed: int = TICKET
    move_c: float = MOVE_C
    ridge: float = STAGE_RIDGE
    half_lives: tuple[float, ...] = HALF_LIVES
    embargo_days: int = field(default_factory=_embargo_days)
    incumbent: str = INCUMBENT
    sources: tuple[str, ...] = field(default=("jravan", "jrdb"))
    protocol: int = 1  # #1141: 2, the embargo in every selection and the played stake and cap
    stake_yen: float = STAKE  # yen a bet (protocol 2: betting.yaml's flat_stake_yen)
    day_cap_yen: int = day_cap.CAP_YEN  # a race day's cap (protocol 2: betting.yaml's)
    null_seeds: tuple[int, ...] = nulls.NULL_SEEDS  # #1148: protocol 2's nulls, frozen there
    odds_edges: tuple[float, ...] = nulls.ODDS_EDGES  # the odds-matched null's Win bands

    def __post_init__(self) -> None:
        wc.check_protocol(self.protocol, self.stake_yen, self.day_cap_yen)
        wc.check_nulls(self)
        designs = tuple(str(d) for d in self.designs)
        if not designs or len(set(designs)) != len(designs) or set(designs) - set(DESIGNS):
            raise ValueError(f"designs must be distinct, at least one, of {DESIGNS}: {designs}")
        object.__setattr__(self, "designs", tuple(d for d in DESIGNS if d in designs))
        features = tuple(str(f) for f in self.features)
        if not features or len(set(features)) != len(features):
            raise ValueError(f"features must be distinct column names, at least one: {features}")
        object.__setattr__(self, "features", features)
        for name in ("k_grid", "half_lives"):
            values = tuple(float(v) for v in getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be distinct numbers, at least one: {values}")
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{name} must be finite and positive: {values}")
            object.__setattr__(self, name, values)
        for name in ("n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        embargo = self.embargo_days
        if isinstance(embargo, bool) or not isinstance(embargo, int) or embargo < 0:
            raise ValueError(f"embargo_days must be a non-negative integer, got {embargo!r}")
        for name in ("move_c", "ridge"):
            if not math.isfinite(float(getattr(self, name))) or float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))


def move_spec(protocol: int = 1, **overrides) -> MoveSpec:
    """The family's default spec; `overrides` replace its fields. `protocol` 2 (#1141): the
    family `P2_FAMILY` (ticket #1141) at the played stake and cap (`watch_confirm.played_stake`):
    every selection step (k_w, a stage's k, the selector, the half-life) under the stack folds'
    train_end; the forecast and stage fits keep the fold label less the embargo."""
    if protocol == 2:
        played = wc.played_stake()
        overrides = {"family_id": P2_FAMILY, "ticket": wc.PROTOCOL_TICKET} | played | overrides
    return MoveSpec(protocol=protocol, **overrides)


def _stem(spec: MoveSpec, design: str, move: str, c4: bool) -> str:
    """A stage's member stem: `move_<design>_<move>_v1` (`move_c4_v1`); protocol 2's `_p2`, its
    stages fitted on the races its own k_w watches, never over v3's files."""
    version = "v1" if spec.protocol == 1 else "p2"
    return f"move_c4_{version}" if c4 else f"move_{design}_{move}_{version}"


def counted_variants(spec: MoveSpec) -> int:
    """The protocol's count: N candidates, N placebos, the incumbent, one nested selector and one
    combined C4 evaluation (the move-definition rows and the era variants counted apart)."""
    return 2 * len(spec.designs) + 3


def _stage_designs(spec: MoveSpec) -> tuple[str, ...]:
    return tuple(d for d in spec.designs if d in TERMS)


def _era_base(spec: MoveSpec) -> str | None:
    """The design the era variants extend: the interaction, else the additive, else none."""
    stages = _stage_designs(spec)
    return stages[-1] if stages else None


def _move_rows(spec: MoveSpec) -> list[str]:
    """The design x move rows beyond the primary move: the second counted move on every design,
    the projected move on the stage designs (the fixed gate on it is the incumbent)."""
    rows = [f"{d}|unexpected" for d in spec.designs]
    return rows + [f"{d}|projected" for d in _stage_designs(spec)]


def family_spec(spec: MoveSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    body = _body(spec)
    if spec.protocol == 2:  # #1141; absent otherwise, so v3's spec is unchanged
        body["supersedes"] = (
            "japan-move-interaction-v3 (kept on the record): its k_w, stage k, selector and "
            "half-life picks read every earlier fold's rows, up to the fold label, past the stack "
            "folds' train_end; here each reads only rows at or before its fold's train_end"
        )
        body["bets"] = (
            f"Win {int(spec.stake_yen)} yen per bet settled at win_dividend, a runner scratched "
            "after the decision refunded (mining.win_payout)"
        )
        body["day_cap"] = (
            f"every bet scored uncapped (#1148); betting.day_cap.cap_bets at "
            f"{int(spec.day_cap_yen)} yen per race day (decided at post - T-k, a race's tickets by "
            "the higher ratio) gives the descriptive capped figures only; the pairings read the "
            "uncapped bets"
        )
        body["members"] = (
            "each stage's out-of-fold p_stage at features/japan/members/"
            "move_<design>_<move>_p2-t6.parquet and move_c4_p2-t6.parquet (v3's _v1 files left "
            "as written), member_fold the stack fold, member_train_end the last training race day"
        )
        body["training_window"] += (
            "; the selection steps (k_w, each stage's k, the selector, the recency half-life) "
            "read only the earlier folds' rows on race days at or before the stack fold's "
            "train_end (the incumbent member's member_train_end)"
        )
        body["pairings"] = body["pairings"].replace("the capped bets", "the uncapped bets (#1148)")
        # #1148: the nulls, uncapped; no bet ledger here
        p2 = nulls.spec_body(spec, objective=P2_OBJECTIVE, descriptive=P2_DESCRIPTIVE, ledger=False)
        body |= wc.protocol_body(spec) | p2
    return body


def _body(spec: MoveSpec) -> dict:
    counted = counted_variants(spec)
    moves = len(_move_rows(spec))
    era = 3 if _era_base(spec) else 0
    run_total = counted + moves + 1 + era
    level = mining._ci_level()
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "evidence_against": EVIDENCE_AGAINST,
        "incumbent": {
            "family": wc.FLAT_FAMILY,
            "member": f"features/japan/members/{spec.incumbent}-t<k>.parquet (flat only, #1065)",
            "rule": "watch at T-11 on p / q_proj >= k_w, k_w each stack fold's walk-forward k "
            "(watch_confirm.walk_forward_k, objective mean, over every T-11 row); Win at T-6 on "
            f"the watched runners with the projected move > {spec.move_c:g}",
            "frozen": "ridge 100, no quadratic, kw walk-forward, c 0.02: no re-sweep",
        },
        "moves": {
            "observed": "ln of 1/win_odds normalised over the race's priced runners on the board, "
            "T-6 less T-11",
            "projected": "ln_q_proj(T-6) - ln_q_proj(T-11)",
            "unexpected": "observed less its forecast: OLS with an intercept on the features (read "
            "on the T-11 row, a missing value at the training mean), fitted per stack fold on the "
            "training window's runners on both boards; none in the first fold",
            "counted": list(COUNTED_MOVES),
            "primary": PRIMARY,
            "descriptive": "projected",
        },
        "features": list(spec.features),
        "r11": "ln(p11 / q_proj11): the incumbent's T-11 log ratio",
        "embargo_days": spec.embargo_days,
        "training_window": "every fold's forecast and stage train on the earlier folds' rows "
        f"whose race day is at most the fold's start less {max(spec.embargo_days, 1)} days "
        "(config/folds.yaml's embargo, as the stack folds' D9 rule: never past a stack fold's "
        "train_end); member_train_end the last such race day",
        "designs": list(spec.designs),
        "design_rules": {
            "fixed_gate": f"Win at T-6 on the watched runners with the move > {spec.move_c:g}; on "
            "the projected move it is the incumbent (that row is the incumbent's)",
            "additive": "conditional logit, offset ln q_proj6 (coefficient 1) + b_r r11 + b_m move",
            "interaction": "additive + b_x r11 x move, both main effects kept",
            "stage": "models.meta.fit_meta, form offset, ridge "
            f"{spec.ridge:g} on every term, per stack fold on the training window's starters of "
            "the races with a watched runner (every runner of those races, so p_stage is over the "
            "field); Win at T-6 on the watched runners at p_stage / q_proj6 >= k, k the stage's "
            "own walk-forward k (k_grid, n_min, mean) over its earlier folds' bets",
        },
        "placebo": "per design on the primary move: watch_confirm.placebo_full (seed) on the "
        "incumbent's p at T-11 and T-6, then the whole design (the watch, r11, the stage and its "
        "k) on the placebo's p; the moves are the crowd's and unchanged",
        "selector": "per stack fold the design record (every design on each counted move) with "
        "the best return per 100 yen over its earlier folds' uncapped bets, among those with at "
        "least n_min of them (the first in record order on a tie); its bets in that fold",
        "c4": "the combined C4 evaluation: the interaction stage on the observed move fitted on "
        "every runner of every complete race and Win on every runner at p_stage / q_proj6 >= its "
        "walk-forward k, ungated by the watch",
        "era_variants": {
            "base": f"{_era_base(spec)}|{PRIMARY}" if _era_base(spec) else None,
            "era_term": "the base design + ln_q_proj6 x post_reform (race_date >= "
            f"{REFORM.isoformat()}) + ln_q_proj6 x year (seasons since the reform, continuous): "
            "a race-constant era term enters a conditional logit only through a runner term, the "
            "price's (as mining's era_pre_reform x ln_q_final); a fold whose training rows "
            "all lie on one side of the reform drops the post_reform term (it would only free the "
            "price's slope) and the record marks the reform contrast unmeasured "
            f"(reform_contrast, #{REFORM_FOLLOW_UP})",
            "recency": "the base design with each training race weighted 0.5 ** (age / h), age in "
            "seasons from the race to the fold's start, h of half_lives picked per fold by the "
            "earlier folds' out-of-fold log-likelihood per race (none without an earlier fold)",
            "effect_x_year": "the base design + the effect under test x year (r11 x move x year "
            "on the interaction, move x year on the additive)",
            "pairing": "each against its base on the races both decide",
        },
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "move_c": spec.move_c,
        "half_lives": list(spec.half_lives),
        "eligibility": "the complete races (every runner on both boards with r11, the ratios, "
        "ln_q_proj6 and the three moves); the common eligible races are those where every real "
        "policy is available (the design records on both counted moves, the incumbent and "
        "watch-only, C4: its fold's k_w, its stage's k and p defined); those, the placebos and "
        "the selector are scored on every common race, a placebo or the selector without its "
        "own walk-forward k or pick in a fold abstaining there (no bet); a descriptive or era "
        "variant is scored on the common races it is available on; availability and abstentions "
        "reported apart",
        "supersedes": "japan-move-interaction-v2 (kept on the record): its forecast and stages "
        "trained up to the day before the fold, without the embargo, so its members' "
        "member_train_end passed the stack folds' train_end; and japan-move-interaction-v1 "
        "(kept): its rule also required the placebos' and the selector's own walk-forward picks, "
        "which left no common race",
        "bets": f"Win {int(STAKE)} yen per bet settled at win_dividend, a runner scratched after "
        "the decision refunded (mining.win_payout)",
        "day_cap": f"betting.day_cap.cap_bets at {day_cap.CAP_YEN} yen per race day before "
        "settlement, decided at post - T-k, a race's tickets by the higher ratio",
        "pairings": "variant less against, per 100 yen, on the races both are scored on, the "
        "capped bets, one meeting bootstrap for both sides (member_filter.paired_gain): every "
        "variant against watch-only, every design against the incumbent, the interaction "
        "against the additive on each move, each candidate against its placebo, each era "
        "variant against its base",
        "bootstrap": {
            "unit": "meeting",
            "level": level,
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "members": "each stage's out-of-fold p_stage (the design records of the stage designs "
        "and C4) at features/japan/members/move_<design>_<move>_v1-t6.parquet and "
        "move_c4_v1-t6.parquet, member_fold the stack fold, member_train_end the last training "
        "race day (inside the training window)",
        "report": "private, write_report: variants, availability and abstentions, pairings, the "
        "stages' coefficients, the picks, stability by year and fold, payout concentration (the "
        "top 5 payouts' share; without them a sensitivity only)",
        "variants": {
            "counted": counted,
            "counted_rule": "2N + 3: the N designs on the primary move, their N placebos, the "
            "incumbent, the selector, C4",
            "move_rows": moves,
            "baseline": 1,
            "era": era,
            "run": run_total,
            "exploratory": EXPLORED,
            "searched": run_total + EXPLORED,
        },
        "selection": "predicted_final@T-6 (watch-only predicted_final@T-11)",
        "holdout": "is_holdout_day days are dropped before any read; LockedHoldout never opened",
        "flat_only": True,
        "sources": list(spec.sources),
        "seed": spec.seed,
        "leaderboard": f"one Win row per variant '{spec.family_id}/<variant>', withheld (D21), "
        "variants searched the family's size plus the exploratory count; one descriptive row "
        "per pairing '<variant>/vs:<against>'",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: MoveSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: MoveSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan "
            "move-interaction freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the moves


def _keys(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    return {c: rows[c].astype(str).to_numpy(dtype=object) for c in ("race_id", "horse_id")}


def _ln_share(board: pd.DataFrame) -> np.ndarray:
    """ln of 1/win_odds normalised over each race's priced rows; NaN where unpriced."""
    inverse = 1.0 / board["win_odds"].to_numpy(dtype=float)
    ok = np.isfinite(inverse) & (inverse > 0)
    race = pd.factorize(board["race_id"].astype(str).to_numpy(dtype=object))[0]
    total = np.bincount(race, weights=np.where(ok, inverse, 0.0), minlength=race.max() + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, np.log(np.where(ok, inverse, 1.0) / total[race]), np.nan)


def _race_days(table: pd.DataFrame) -> np.ndarray | None:
    """Each row's race day as datetime64 (NaT where missing), or None without a race_date."""
    if "race_date" not in table.columns:
        return None
    days = pd.to_datetime(pd.Series(table["race_date"].to_numpy()))
    return days.dt.normalize().to_numpy(dtype="datetime64[ns]")


def _train_rows(
    folds: np.ndarray, days: np.ndarray | None, fold: str, embargo_days: int
) -> np.ndarray:
    """The rows fold `fold` (its start, ISO) trains on: the earlier folds' rows on race days at
    most the fold's start less the embargo (at least a day, as core.eval.folds.walk_forward), so
    never past the stack fold's train_end; without race days, the earlier folds' rows."""
    train = folds < fold
    if days is not None:
        gap = pd.Timedelta(days=max(int(embargo_days), 1))
        train &= days <= np.datetime64(pd.Timestamp(fold) - gap, "ns")
    return train


def _forecast(
    table: pd.DataFrame, features: Sequence[str], embargo_days: int | None = None
) -> np.ndarray:
    """Per fold (member_fold, ISO order) the OLS forecast of the observed move from `features`,
    fitted on the training window's runners (`_train_rows`) with an observed move; NaN in the
    first fold."""
    embargo = _embargo_days() if embargo_days is None else embargo_days
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = _race_days(table)
    x = table[list(features)].to_numpy(dtype=float)
    y = table["observed"].to_numpy(dtype=float)
    out = np.full(len(table), np.nan)
    for fold in sorted(set(folds)):
        train = _train_rows(folds, days, fold, embargo) & np.isfinite(y)
        test = folds == fold
        if not train.any():
            continue
        seen = np.isfinite(x[train])
        count = seen.sum(axis=0)
        total = np.where(seen, x[train], 0.0).sum(axis=0)
        mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)

        def design(block: np.ndarray, mean=mean) -> np.ndarray:
            filled = np.where(np.isfinite(block), block, mean)
            return np.column_stack([np.ones(len(block)), filled])

        coef = np.linalg.lstsq(design(x[train]), y[train], rcond=None)[0]
        out[test] = design(x[test]) @ coef
    return out


def move_table(
    rows: pd.DataFrame, *, features: Sequence[str], embargo_days: int | None = None
) -> pd.DataFrame:
    """One row per runner on both boards (module docstring): watch_confirm._paired's keys,
    outcome columns and ratios, r11, ln_q_proj11, ln_q_proj6, the features (T-11) and the three
    moves; `embargo_days` the forecast's (None: config/folds.yaml's)."""
    features = list(features)
    missing = [c for c in ("win_odds", *features) if c not in rows.columns]
    if missing:
        raise ValueError(f"the rows lack the columns {missing}")
    cp = rows["checkpoint"].to_numpy()
    rows = rows.loc[np.isin(cp, CHECKPOINTS)]
    cp = rows["checkpoint"].to_numpy()
    both = wc._paired(rows).rename(columns={"m": "projected"})
    t11, t6 = rows.loc[cp == WATCH], rows.loc[cp == CONFIRM]
    left = pd.DataFrame(
        {
            **_keys(t11),
            "ln_q_proj11": t11["ln_q_proj"].to_numpy(dtype=float),
            "share11": _ln_share(t11) if len(t11) else np.zeros(0),
            **{f"_f{i}": t11[f].to_numpy(dtype=float) for i, f in enumerate(features)},
        }
    )
    right = pd.DataFrame(
        {
            **_keys(t6),
            "ln_q_proj6": t6["ln_q_proj"].to_numpy(dtype=float),
            "share6": _ln_share(t6) if len(t6) else np.zeros(0),
        }
    )
    key = {"race_id": object, "horse_id": object}
    on = ["race_id", "horse_id"]
    out = both.astype(key).merge(left.astype(key), on=on, how="left", validate="one_to_one")
    out = out.merge(right.astype(key), on=on, how="left", validate="one_to_one")
    out = out.rename(columns={f"_f{i}": f for i, f in enumerate(features)})
    with np.errstate(divide="ignore", invalid="ignore"):
        out["r11"] = np.log(out["ratio_11"].to_numpy(dtype=float))
    out["observed"] = out["share6"].to_numpy(dtype=float) - out["share11"].to_numpy(dtype=float)
    forecast = _forecast(out, features, embargo_days)
    out["unexpected"] = out["observed"].to_numpy(dtype=float) - forecast
    return out.drop(columns=["share11", "share6"])


# --------------------------------------------------------------------------- the stage


def _years(table: pd.DataFrame) -> np.ndarray:
    days = pd.to_datetime(pd.Series(table["race_date"].to_numpy()))
    return ((days - pd.Timestamp(REFORM)).dt.days / 365.25).to_numpy(dtype=float)


def _extra(table: pd.DataFrame, name: str, columns: dict[str, np.ndarray]) -> np.ndarray:
    """An era term's column (`ERA_VARIANTS`' terms)."""
    lnq = table["ln_q_proj6"].to_numpy(dtype=float)
    if name == "ln_q_proj6:post_reform":
        return lnq * (_years(table) >= 0).astype(float)
    if name == "ln_q_proj6:year":
        return lnq * _years(table)
    if name.endswith(":year"):
        return columns[name.removesuffix(":year")] * _years(table)
    raise ValueError(f"no term {name!r}")


def _design_frame(
    table: pd.DataFrame, design: str, move: str, extra: Sequence[str] = ()
) -> tuple[pd.DataFrame, list[str]]:
    if design not in TERMS:
        raise ValueError(f"design must be one of {tuple(TERMS)} for a stage, got {design!r}")
    if move not in table.columns:
        raise ValueError(f"the table has no move column {move!r}")
    r11 = table["r11"].to_numpy(dtype=float)
    mv = table[move].to_numpy(dtype=float)
    columns = {"r11": r11, "move": mv, "r11:move": r11 * mv}
    terms = list(TERMS[design])
    for name in extra:
        columns[name] = _extra(table, name, columns)
        terms.append(name)
    frame = pd.DataFrame(
        {
            "race_id": table["race_id"].astype(str).to_numpy(dtype=object),
            "won": table["won"].to_numpy(dtype=int),
            meta.Q: table["ln_q_proj6"].to_numpy(dtype=float),
            **{t: columns[t] for t in terms},
        }
    )
    return frame, terms


def _meta_spec(terms: Sequence[str], ridge: float) -> meta.MetaSpec:
    return meta.MetaSpec(
        members=list(terms), quadratic=False, segment_cols=[], form="offset", ridge=ridge
    )


def fit_stage(
    table: pd.DataFrame,
    *,
    design: str,
    move: str,
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    weights: np.ndarray | None = None,
) -> meta.MetaFit:
    """The conditional-logit stage on `table`'s starters: ln_q_proj6 the offset, the design's
    terms ("r11", "move", and "r11:move" for the interaction) from the column named by `move`,
    plus `extra` era terms; `weights` one per row (constant within a race) or None."""
    frame, terms = _design_frame(table, design, move, extra)
    keep = mining.starters(table)
    return meta.fit_meta(
        frame.loc[keep],
        _meta_spec(terms, ridge),
        weights=None if weights is None else np.asarray(weights, dtype=float)[keep],
    )


@dataclass(frozen=True)
class _FoldFit:
    fold: str
    coef: dict[str, float]
    se: dict[str, float]
    n_races: int
    train_end: str | None
    error: str = ""
    dropped: tuple[str, ...] = ()  # terms constant over the training rows, left out of the fit


def _complete_races(race: np.ndarray, ok: np.ndarray) -> np.ndarray:
    codes = pd.factorize(race)[0]
    if not len(codes):
        return np.zeros(0, dtype=bool)
    return np.bincount(codes, weights=(~ok).astype(float))[codes] == 0


def _recency(table: pd.DataFrame, fold: str, half_life: float) -> np.ndarray:
    days = pd.to_datetime(pd.Series(table["race_date"].to_numpy()))
    age = (pd.Timestamp(fold) - days).dt.days.to_numpy(dtype=float) / 365.25
    return 0.5 ** (np.maximum(age, 0.0) / float(half_life))


def _oof(
    table: pd.DataFrame,
    design: str,
    move: str,
    *,
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    half_life: float | None = None,
    embargo_days: int | None = None,
) -> tuple[np.ndarray, list[_FoldFit]]:
    """`oof_stage`'s p and each fold's fit (or its error). A fold whose training rows all lie on
    one side of the reform leaves the post_reform term out of its fit (`_FoldFit.dropped`)."""
    frame, terms = _design_frame(table, design, move, extra)
    values = frame[terms + [meta.Q]].to_numpy(dtype=float)
    complete = _complete_races(frame["race_id"].to_numpy(), np.isfinite(values).all(axis=1))
    starter = mining.starters(table)
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = _race_days(table)
    embargo = _embargo_days() if embargo_days is None else embargo_days
    post = None if REFORM_TERM not in terms else _years(table) >= 0
    p = np.full(len(table), np.nan)
    fits: list[_FoldFit] = []
    for i, fold in enumerate(sorted(set(folds))):
        test = (folds == fold) & complete
        if i == 0 or not test.any():
            continue
        train = _train_rows(folds, days, fold, embargo) & complete & starter
        end = (
            None if days is None or not train.any() else str(pd.Timestamp(days[train].max()).date())
        )
        dropped = ()
        if post is not None and train.any() and len(np.unique(post[train])) < 2:
            dropped = (REFORM_TERM,)
        spec = _meta_spec([t for t in terms if t not in dropped], ridge)
        try:
            if not train.any():
                raise ValueError("no earlier race to fit on")
            weights = None if half_life is None else _recency(table.loc[train], fold, half_life)
            fit = meta.fit_meta(frame.loc[train], spec, weights=weights)
            p[test] = fit.predict(frame.loc[test], np.exp(values[test, -1]))
        except (ValueError, RuntimeError) as exc:  # a fold the stage cannot fit has no p
            error = f"{type(exc).__name__}: {exc}"
            fits.append(_FoldFit(fold, {}, {}, 0, end, error, dropped))
            continue
        coef, se = fit.coef.to_dict(), fit.se.to_dict()
        fits.append(_FoldFit(fold, coef, se, fit.n_races, end, dropped=dropped))
    return p, fits


def oof_stage(
    table: pd.DataFrame,
    *,
    design: str,
    move: str,
    extra: Sequence[str] = (),
    ridge: float = STAGE_RIDGE,
    half_life: float | None = None,
    embargo_days: int | None = None,
) -> np.ndarray:
    """Per member_fold the stage fitted on the earlier folds' rows (on race days at most the
    fold's start less `embargo_days`, None config/folds.yaml's) predicting that fold's rows:
    p_stage per row (each race summing to 1), NaN in the first fold, in a race with a missing
    term and in a fold the stage cannot fit."""
    return _oof(
        table,
        design,
        move,
        extra=extra,
        ridge=ridge,
        half_life=half_life,
        embargo_days=embargo_days,
    )[0]


def stage_bets(table: pd.DataFrame, *, k, stake: float = STAKE) -> pd.DataFrame:
    """Win bets of `stake` yen on the rows with p_stage / exp(ln_q_proj6) >= k (a number or one
    per row; a NaN k or p_stage never bets): the rows with stake, payout and refund."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = table["p_stage"].to_numpy(dtype=float) / np.exp(
            table["ln_q_proj6"].to_numpy(dtype=float)
        )
    k = np.broadcast_to(np.asarray(k, dtype=float), (len(table),))
    return wc._bets(table.loc[ratio >= k], stake)


# --------------------------------------------------------------------------- the policies


@dataclass(eq=False)
class _Policy:
    """A variant's uncapped bets over the complete races (with `_by`, the cap's order), the races
    it is available on and its params."""

    variant: str
    role: str
    checkpoint: int
    params: dict
    bets: pd.DataFrame
    avail: np.ndarray
    fits: list[_FoldFit] = field(default_factory=list)
    picks: dict[str, float | None] = field(default_factory=dict)
    member: pd.DataFrame | None = None  # the stage's p_stage rows, for the member export


class _Races:
    """The complete races: their ids, folds and meetings, and each table row's race position."""

    def __init__(self, table: pd.DataFrame) -> None:
        first = table.groupby(table["race_id"].astype(str).to_numpy(dtype=object), sort=True)
        head = first[["member_fold", "meeting_id"]].first()
        self.ids = pd.Index(head.index.astype(object))
        self.fold = head["member_fold"].astype(str).to_numpy(dtype=object)
        self.meeting = head["meeting_id"].astype(str).to_numpy(dtype=object)

    def at(self, frame: pd.DataFrame) -> np.ndarray:
        return self.ids.get_indexer(frame["race_id"].astype(str).to_numpy(dtype=object))

    def by_fold(self, ok: dict[str, bool]) -> np.ndarray:
        return np.array([bool(ok.get(f, False)) for f in self.fold], dtype=bool)

    def mask(self, race_ids) -> np.ndarray:
        out = np.zeros(len(self.ids), dtype=bool)
        at = self.ids.get_indexer(pd.Index(np.asarray(race_ids, dtype=object)).unique())
        out[at[at >= 0]] = True
        return out


def _ok(picks: pd.DataFrame) -> dict[str, bool]:
    pairs = zip(picks["member_fold"], picks["k"], strict=True)
    return {str(f): math.isfinite(float(k)) for f, k in pairs}


def _wf(rows: pd.DataFrame, spec: MoveSpec, train_ends=None) -> pd.DataFrame:
    return wc.walk_forward_k(
        rows,
        ks=spec.k_grid,
        n_min=spec.n_min,
        objective="mean",
        n_boot=spec.n_boot,
        seed=spec.seed,
        train_ends=train_ends,
    )


@dataclass(eq=False)
class _World:
    """One world's watch: the complete races' table, the watched runners, the k_w picks and (#1141,
    protocol 2) the stack folds' train_ends every selection step reads under."""

    table: pd.DataFrame
    watched: np.ndarray
    picks: pd.DataFrame
    races: _Races
    train_ends: dict[str, date] | None = None

    @property
    def kw_ok(self) -> np.ndarray:
        return self.races.by_fold(_ok(self.picks))


def _train_ends(rows: pd.DataFrame, spec: MoveSpec) -> dict[str, date] | None:
    """#1141: protocol 2's fold train_ends from the incumbent member's member_train_end (the stack
    folds' `Fold.train_end`); None under protocol 1."""
    if spec.protocol == 1:
        return None
    if "member_train_end" not in rows.columns:
        raise ValueError("protocol 2 needs the incumbent's member_train_end: the rows have none")
    return wc.fold_train_ends(rows)


def _world(
    rows: pd.DataFrame, table: pd.DataFrame, races: _Races, spec: MoveSpec, train_ends=None
) -> _World:
    """The watch on `rows` (T-11 every row: the incumbent's k_w) over the complete `table`."""
    picks = _wf(rows.loc[rows["checkpoint"].to_numpy() == WATCH], spec, train_ends)
    k_w = wc._fold_k(table["member_fold"], picks)
    watched = table["ratio_11"].to_numpy(dtype=float) >= k_w
    return _World(table, watched, picks, races, train_ends)


def _gate(world: _World, variant: str, role: str, move: str, spec: MoveSpec, params: dict):
    t = world.table
    keep = world.watched & (t[move].to_numpy(dtype=float) > spec.move_c)
    by = t["ratio_6"].to_numpy(dtype=float)[keep]
    bets = wc._bets(t.loc[keep].assign(_by=by), spec.stake_yen)
    return _Policy(variant, role, CONFIRM, params, bets, world.kw_ok, picks=_picks(world.picks))


def _picks(picks: pd.DataFrame) -> dict[str, float | None]:
    return wc._picks_param(picks)


def _stage(
    world: _World,
    variant: str,
    role: str,
    design: str,
    move: str,
    spec: MoveSpec,
    params: dict,
    *,
    extra: Sequence[str] = (),
    recency: bool = False,
    every_race: bool = False,
) -> _Policy:
    """A stage design's policy: fitted on the watch's races (`every_race`: every race, bets on
    every runner) out of fold, Win at p_stage / q_proj6 >= its walk-forward k."""
    t, races = world.table, world.races
    race_ids = t["race_id"].astype(str).to_numpy(dtype=object)
    if every_race:
        scope = np.ones(len(t), dtype=bool)
    else:
        scope = np.isin(race_ids, pd.unique(race_ids[world.watched]))
    sub = t.loc[scope].reset_index(drop=True)
    if recency:
        p, fits, hl_picks = _recency_p(sub, design, move, spec, extra, train_ends=world.train_ends)
        params = params | {"half_life_picks": hl_picks}
    else:
        p, fits = _oof(
            sub, design, move, extra=extra, ridge=spec.ridge, embargo_days=spec.embargo_days
        )
    if REFORM_TERM in extra:
        params = params | _reform_params(fits)
    sub = sub.assign(p_stage=p)
    eligible = np.isfinite(p) & (np.ones(len(sub), bool) if every_race else world.watched[scope])
    elig = sub.loc[eligible]
    picks = _wf(
        elig.assign(p=elig["p_stage"], ln_q_proj=elig["ln_q_proj6"]), spec, world.train_ends
    )
    k = wc._fold_k(elig["member_fold"], picks)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = elig["p_stage"].to_numpy(dtype=float) / np.exp(elig["ln_q_proj6"].to_numpy(float))
    bets = stage_bets(elig.assign(_by=ratio), k=k, stake=spec.stake_yen)
    # available: the fold's k_w (watch) and k defined, and every runner of a scoped race priced
    priced = races.mask(sub.loc[np.isfinite(p), "race_id"])
    scoped = races.mask(sub["race_id"])
    avail = races.by_fold(_ok(picks)) & (priced | ~scoped)
    if not every_race:
        avail &= world.kw_ok
    member = sub.loc[np.isfinite(p), ["race_id", "horse_id", "member_fold", "p_stage"]]
    train_end = {f.fold: f.train_end for f in fits}
    member = member.assign(member_train_end=member["member_fold"].astype(str).map(train_end))
    return _Policy(
        variant,
        role,
        CONFIRM,
        params | {"k_picks": _picks(picks)},
        bets,
        avail,
        fits=fits,
        picks=_picks(picks),
        member=member,
    )


def _reform_params(fits: list[_FoldFit]) -> dict:
    """The era term's record params: the folds whose training rows all lay on one side of the
    reform (the post_reform term left out) and whether any fold measured the reform contrast."""
    dropped = sorted(f.fold for f in fits if REFORM_TERM in f.dropped)
    measured = any(REFORM_TERM in f.coef for f in fits if not f.error)
    note = (
        "measured"
        if measured
        else "unmeasured: the post-reform dummy is constant over every fold's training rows, so "
        "the term was left out and only ln q_proj6 x year was fitted; not a reform-era test "
        f"(#{REFORM_FOLLOW_UP})"
    )
    return {"reform_term_dropped_folds": dropped, "reform_contrast": note}


def _recency_p(
    sub, design, move, spec, extra, *, train_ends=None
) -> tuple[np.ndarray, list[_FoldFit], dict]:
    """The recency variant's p: per fold the half-life with the best out-of-fold log-likelihood
    per race over the earlier folds (none, so no p, without an earlier fold); with `train_ends`
    (#1141) over the earlier folds' races on days at or before the fold's train_end only."""
    runs = {
        h: _oof(
            sub,
            design,
            move,
            extra=extra,
            ridge=spec.ridge,
            half_life=h,
            embargo_days=spec.embargo_days,
        )
        for h in spec.half_lives
    }
    folds = sub["member_fold"].astype(str).to_numpy(dtype=object)
    winner = sub["won"].to_numpy(dtype=bool) & mining.starters(sub)
    order = sorted(set(folds))
    scored = np.logical_and.reduce([np.isfinite(p) for p, _ in runs.values()])
    if train_ends is not None:
        return _recency_embargoed(sub, runs, spec, folds, order, scored & winner, train_ends)
    ll = {h: {} for h in runs}
    for fold in order:
        at = (folds == fold) & scored & winner
        n = len(pd.unique(sub["race_id"].to_numpy()[at]))
        for h, (p, _) in runs.items():
            ll[h][fold] = (float(np.log(p[at]).sum()), n)
    p = np.full(len(sub), np.nan)
    picks: dict[str, float | None] = {}
    fits: list[_FoldFit] = []
    for i, fold in enumerate(order):
        earlier = order[:i]
        races = sum(ll[spec.half_lives[0]][f][1] for f in earlier)
        if not races:
            picks[fold] = None
            continue
        score = {h: sum(ll[h][f][0] for f in earlier) / races for h in runs}
        best = max(spec.half_lives, key=lambda h: (score[h], -spec.half_lives.index(h)))
        picks[fold] = best
        at = folds == fold
        p[at] = runs[best][0][at]
        fits += [f for f in runs[best][1] if f.fold == fold]
    return p, fits, picks


def _recency_embargoed(sub, runs, spec, folds, order, winners, train_ends):
    """#1141: `_recency_p` with each fold's half-life scored on the earlier folds' winners on race
    days at or before its train_end (`watch_confirm.readable`), per race over those races."""
    days = wc.race_days(sub["race_date"])
    race_ids = sub["race_id"].to_numpy()
    p = np.full(len(sub), np.nan)
    picks: dict[str, float | None] = {}
    fits: list[_FoldFit] = []
    for fold in order:
        at = wc.readable(folds, days, fold, train_ends) & winners
        races = len(pd.unique(race_ids[at]))
        if not races:
            picks[fold] = None
            continue
        score = {h: float(np.log(runs[h][0][at]).sum()) / races for h in runs}
        best = max(spec.half_lives, key=lambda h: (score[h], -spec.half_lives.index(h)))
        picks[fold] = best
        here = folds == fold
        p[here] = runs[best][0][here]
        fits += [f for f in runs[best][1] if f.fold == fold]
    return p, fits, picks


def _selector(
    candidates: list[_Policy], races: _Races, spec: MoveSpec, *, train_ends=None
) -> _Policy:
    """Per fold the candidate with the best earlier-folds uncapped return per 100 yen (at least
    n_min bets; the first on a tie) and its bets in that fold; with `train_ends` (#1141) only the
    earlier folds' bets on race days at or before the fold's train_end."""
    order = sorted(set(races.fold))
    parts, picks, ok = [], {}, {}
    avail = np.zeros(len(races.ids), dtype=bool)
    for fold in order:
        best, best_score = None, -math.inf
        for c in candidates:
            folds = c.bets["member_fold"].astype(str).to_numpy(dtype=object)
            days = wc.race_days(c.bets["race_date"]) if train_ends is not None else None
            earlier = c.bets.loc[wc.readable(folds, days, fold, train_ends)]
            if len(earlier) < spec.n_min:
                continue
            score = mining.per_100(earlier)
            if math.isfinite(score) and score > best_score:
                best, best_score = c, score
        picks[fold] = None if best is None else best.variant
        ok[fold] = best is not None
        if best is None:
            continue
        folds = best.bets["member_fold"].astype(str).to_numpy(dtype=object)
        parts.append(best.bets.loc[folds == fold])
        avail |= races.by_fold({fold: True}) & best.avail
    bets = pd.concat(parts, ignore_index=True) if parts else candidates[0].bets.iloc[0:0]
    params = {
        "candidates": [c.variant for c in candidates],
        "selector_picks": picks,
        "description": "per stack fold the design record with the best return per ¥100 over "
        f"its earlier folds' bets (>= {spec.n_min}), Win ¥100 on its bets in that fold",
    }
    return _Policy("selector", "selector", CONFIRM, params, bets, avail)


# --------------------------------------------------------------------------- scoring


@dataclass(eq=False)
class _Scored:
    policy: _Policy
    scored: np.ndarray  # the races it is scored on
    kept: pd.DataFrame  # its capped bets there
    summary: dict
    error: str = ""
    pairings: list[tuple[str, Gain, int]] = field(default_factory=list)
    nulls: dict | None = None  # #1148: a protocol-2 Win policy's two nulls


def _inside(policy: _Policy, scored: np.ndarray, races: _Races) -> pd.DataFrame:
    """The policy's bets on the races it is scored on."""
    bets = policy.bets
    return bets.loc[scored[races.at(bets)]] if len(bets) else bets


def _score(policy: _Policy, scored: np.ndarray, races: _Races, spec, level, pool=None) -> _Scored:
    """Settle one variant on its scored races; protocol 2 (#1148): every bet scored, the capped
    figures descriptive (one the cap cannot order fails no variant, `nulls.descriptive_cap`), and
    with `pool` (the runners at its decision checkpoint on those races) a Win policy's
    odds-matched null."""
    p2, held = spec.protocol == 2, None
    try:
        inside = _inside(policy, scored, races)
        capped = (nulls.descriptive_cap if p2 else day_cap.cap_bets)(
            inside,
            checkpoint=policy.checkpoint,
            ratio=inside["_by"].to_numpy(dtype=float),
            cap_yen=spec.day_cap_yen,
        )
        if p2:
            kept = inside.reset_index(drop=True)
            summary = nulls.uncapped_summary(
                inside, capped, n_boot=spec.n_boot, level=level, seed=spec.seed
            )
            if pool is not None:
                own = float(summary["return_per_100"])
                held = {"odds_matched": pool.entry(kept, seeds=spec.null_seeds, own=own)}
        else:
            kept = capped.bets.reset_index(drop=True)
            summary = wc._settle(kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
            summary |= mining.cap_figures(inside, capped)
    except Exception as exc:  # a variant that cannot be settled is a failed record
        failed = dict(mining._NO_BET) | mining.NO_CAP | (nulls.NO_P2 if p2 else {})
        return _Scored(
            policy, scored, policy.bets.iloc[0:0], failed, f"{type(exc).__name__}: {exc}"
        )
    summary["races_available"] = int(policy.avail.sum())
    summary["races_scored"] = int(scored.sum())
    summary["races_bet"] = int(kept["race_id"].nunique()) if len(kept) else 0
    summary["abstentions"] = summary["races_scored"] - summary["races_bet"]
    return _Scored(policy, scored, kept, summary, nulls=held)


def _pair(a: _Scored, b: _Scored, races: _Races, spec, level) -> tuple[Gain, int]:
    """a less b per 100 yen on the races both are scored on (each side's capped bets there)."""
    both = a.scored & b.scored
    if not both.any() or a.error or b.error:
        return Gain(None, None, None), 0
    meetings = pd.Index(sorted(set(races.meeting[both])))
    sums = []
    for side in (b, a):
        kept = side.kept.loc[both[races.at(side.kept)]] if len(side.kept) else side.kept
        frame = pd.DataFrame(
            {
                "meeting": kept["meeting_id"].astype(str).to_numpy(dtype=object),
                "stake": kept["stake"].to_numpy(dtype=float),
                "payout": kept["payout"].to_numpy(dtype=float),
            }
        )
        sums.append(
            frame.groupby("meeting")[["stake", "payout"]].sum().reindex(meetings, fill_value=0.0)
        )
    rows = zip(
        meetings,
        sums[0]["stake"],
        sums[0]["payout"],
        sums[1]["stake"],
        sums[1]["payout"],
        strict=True,
    )
    return paired_gain(rows, seed=spec.seed, n_boot=spec.n_boot, level=level), int(both.sum())


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class MoveResult:
    """One row per variant (`table`), the pairings, the report, the members written and the
    run's counts."""

    table: pd.DataFrame
    pairings: pd.DataFrame
    report: Path
    members: dict[str, Path]
    counts: dict[str, int]


def _describe(design: str, move: str, spec: MoveSpec) -> str:
    watch = "watch the stack's T-11 p / q_proj >= the walk-forward k_w"
    if design == "fixed_gate":
        gate = f"the {move} move > {spec.move_c:g}"
        return f"{watch}; Win ¥100 at T-6 on the watched runners with {gate}"
    terms = "r11 + move" + (" + r11 x move" if design == "interaction" else "")
    return (
        f"{watch}; a conditional logit ln q_proj6 offset + {terms} ({move} move) fitted on "
        "earlier folds; Win ¥100 at T-6 on the watched runners at p_stage / q_proj6 >= its "
        "walk-forward k"
    )


def _policies(rows: pd.DataFrame, spec: MoveSpec) -> tuple[list[_Policy], _Races, pd.DataFrame]:
    """Every variant's policy, the complete races and the move table."""
    full = move_table(rows, features=spec.features, embargo_days=spec.embargo_days)
    need = ["r11", "ratio_6", "ln_q_proj6", *MOVES]
    ok = np.isfinite(full[need].to_numpy(dtype=float)).all(axis=1)
    complete = _complete_races(full["race_id"].astype(str).to_numpy(dtype=object), ok)
    table = full.loc[complete].reset_index(drop=True)
    races = _Races(table)
    ends = _train_ends(rows, spec)
    real = _world(rows, table, races, spec, ends)
    out, eras = _real_policies(real, spec)
    fake_rows = wc.placebo_full(rows, seed=spec.seed)
    fake = move_table(fake_rows, features=spec.features, embargo_days=spec.embargo_days)
    fake = fake.loc[fake["race_id"].isin(races.ids)].reset_index(drop=True)
    placebo = _world(fake_rows, fake, races, spec, ends)
    for design in spec.designs:
        params = {
            "design": design,
            "move": PRIMARY,
            "description": "placebo (the stack's residual permuted within race, #1064): "
            + _describe(design, PRIMARY, spec),
        }
        variant = f"placebo|{design}|{PRIMARY}"
        if design == "fixed_gate":
            out.append(_gate(placebo, variant, "placebo", PRIMARY, spec, params))
        else:
            out.append(_stage(placebo, variant, "placebo", design, PRIMARY, spec, params))
    return out + eras, races, table


def _real_policies(real: _World, spec: MoveSpec) -> tuple[list[_Policy], list[_Policy]]:
    """Every policy but the placebos on one world's watch, each fit and pick made on its rows:
    (the incumbent and watch-only, the design records, the selector and C4; the era variants).
    The real run's world, and each seed's `placebo_full` world of the null (#1148)."""
    races, ends, table = real.races, real.train_ends, real.table
    out: list[_Policy] = []
    picks = _picks(real.picks)
    out.append(
        _Policy(
            "incumbent|watch_only",
            "incumbent",
            WATCH,
            {
                "incumbent": "watch_only",
                "k_w_picks": picks,
                "description": "#1045's watch "
                "alone: Win ¥100 at T-11 on every runner with p / q_proj >= the walk-forward k_w",
            },
            wc._bets(
                table.loc[real.watched].assign(_by=table["ratio_11"].to_numpy(float)[real.watched]),
                spec.stake_yen,
            ),
            real.kw_ok,
        )
    )
    inc = _gate(
        real,
        "incumbent|watch_confirm",
        "incumbent",
        "projected",
        spec,
        {
            "incumbent": "watch_confirm",
            "k_w_picks": picks,
            "description": "#1045's incumbent: " + _describe("fixed_gate", "projected", spec),
        },
    )
    out.append(inc)
    candidates: list[_Policy] = []
    for move in MOVES:
        for design in spec.designs:
            if design == "fixed_gate" and move == "projected":
                continue  # the incumbent's own row
            role = "descriptive" if move == "projected" else "design"
            params = {"design": design, "move": move, "description": _describe(design, move, spec)}
            if design == "fixed_gate":
                policy = _gate(
                    real, f"{design}|{move}", role, move, spec, params | {"k_w_picks": picks}
                )
            else:
                policy = _stage(real, f"{design}|{move}", role, design, move, spec, params)
            out.append(policy)
            if role == "design":
                candidates.append(policy)
    out.append(_selector(candidates, races, spec, train_ends=ends))
    out.append(
        _stage(
            real,
            "c4|interaction|observed",
            "c4",
            "interaction",
            "observed",
            spec,
            {
                "design": "interaction",
                "move": "observed",
                "description": "combined C4: a conditional logit ln q_proj6 offset + r11 + move + "
                "r11 x move (observed move) fitted on every runner of earlier folds; Win ¥100 at "
                "T-6 on every runner at p_stage / q_proj6 >= its walk-forward k (no watch)",
            },
            every_race=True,
        )
    )
    by_era: list[_Policy] = []
    base = _era_base(spec)
    if base is not None:
        effect = "r11:move:year" if base == "interaction" else "move:year"
        eras = {
            "era_term": dict(extra=("ln_q_proj6:post_reform", "ln_q_proj6:year")),
            "recency": dict(recency=True),
            "effect_x_year": dict(extra=(effect,)),
        }
        for era, how in eras.items():
            params = {
                "era": era,
                "base": f"{base}|{PRIMARY}",
                "design": base,
                "description": f"{era}: "
                + _describe(base, PRIMARY, spec)
                + {
                    "era_term": ", + ln q_proj6 x post-reform and x year",
                    "recency": ", training races weighted by recency (half-life walk-forward)",
                    "effect_x_year": f", + {effect.replace(':', ' x ')}",
                }[era],
            }
            by_era.append(_stage(real, f"era|{era}", "era", base, PRIMARY, spec, params, **how))
    return out, by_era


def _placebo_null(rows, races: _Races, spec: MoveSpec, scored: dict) -> dict | str:
    """#1148: the placebo_full null of every Win policy: per seed one `placebo_full` of the
    incumbent's p at T-11 and T-6 (`rows`), the move table and the watch on it, then every policy
    of `_real_policies` refitted and repicked on that world (each k_w, stage fit, stage k,
    selector pick and half-life anew), its bets on the races its record is scored on, settled
    uncapped (`nulls.placebo_full_runs`); its whole failure as a text."""
    ends = _train_ends(rows, spec)

    def policies(fake_rows: pd.DataFrame):
        fake = move_table(fake_rows, features=spec.features, embargo_days=spec.embargo_days)
        fake = fake.loc[fake["race_id"].isin(races.ids)].reset_index(drop=True)
        main, eras = _real_policies(_world(fake_rows, fake, races, spec, ends), spec)
        for policy in (*main, *eras):
            if policy.variant in scored:
                yield policy.variant, _inside(policy, scored[policy.variant].scored, races)

    try:
        return nulls.placebo_full_runs(rows, policies, seeds=spec.null_seeds)
    except Exception as exc:  # every Win policy records it
        return f"{type(exc).__name__}: {exc}"


def _pool(rows, races: _Races, scored: np.ndarray, checkpoint: int, spec) -> nulls.OddsPool:
    """#1148: the odds-matched null's candidates: every runner at `checkpoint` on the races
    `scored` marks, with its board Win price."""
    at = rows.loc[
        (rows["checkpoint"].to_numpy() == checkpoint)
        & rows["race_id"].astype(str).isin(races.ids[scored]).to_numpy()
    ]
    keep = ["race_id", "horse_id", "member_fold", wc.WIN_ODDS, "won", "win_dividend"]
    keep += [mining.STARTER] if mining.STARTER in at.columns else []
    return nulls.OddsPool(at[keep].reset_index(drop=True), spec.odds_edges)


def _defines_common(policy: _Policy) -> bool:
    """Whether the variant's availability defines the common eligible races: the real policies,
    the design records on both counted moves, the incumbent and watch-only, C4. (v1 also counted
    the placebos and the selector, whose own walk-forward picks can be undefined for want of
    earlier bets; that left no common race.)"""
    return policy.role in ("design", "incumbent", "c4")


def _on_common(policy: _Policy) -> bool:
    """Whether the variant is scored on every common race: the defining ones, the placebos and
    the selector (abstaining where their own pick is undefined); a descriptive or era variant is
    scored on the common races it is available on."""
    return _defines_common(policy) or policy.role in ("placebo", "selector")


def run(rows, *, spec: MoveSpec, registry: Registry, out_dir: Path | str) -> MoveResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)  # before the rows are read
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        return _run(rows, spec, registry, out_dir, spec_hash)
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _run(rows, spec, registry, out_dir, spec_hash) -> MoveResult:
    dev, held = wc._development(rows)
    dev = dev.loc[np.isin(dev["checkpoint"].to_numpy(), CHECKPOINTS)].reset_index(drop=True)
    level = mining._ci_level()
    policies, races, table = _policies(dev, spec)
    defining = [p.avail for p in policies if _defines_common(p)]
    common = np.logical_and.reduce(defining) if defining else races.by_fold({})
    scored = {}
    p2 = spec.protocol == 2
    for policy in policies:
        mask = common if _on_common(policy) else common & policy.avail
        win = p2 and policy.role != "placebo"  # #1148: a Win policy's odds-matched null
        pool = _pool(dev, races, mask, policy.checkpoint, spec) if win else None
        scored[policy.variant] = _score(policy, mask, races, spec, level, pool)
    if p2:  # #1148: the placebo_full null of every Win policy, each refitted per seed
        wins = {v: s for v, s in scored.items() if s.policy.role != "placebo" and not s.error}
        runs = _placebo_null(dev, races, spec, wins)
        for v, s in wins.items():
            own = {v: (int(s.summary["n_bets"]), float(s.summary["return_per_100"]))}
            entry = nulls.placebo_entries(runs, own, spec.null_seeds)[v]
            s.nulls = {"placebo_full": entry} | (s.nulls or {})
    pairs = _pairings(spec, scored)
    rows_out = []
    for variant, against in pairs:
        if variant not in scored or against not in scored:
            continue
        gain, n = _pair(scored[variant], scored[against], races, spec, level)
        scored[variant].pairings.append((against, gain, n))
        rows_out.append(
            {
                "variant": variant,
                "against": against,
                "gain": gain.gain,
                "gain_lo": gain.lo,
                "gain_hi": gain.hi,
                "races": n,
            }
        )
    pairings = pd.DataFrame(
        rows_out, columns=["variant", "against", "gain", "gain_lo", "gain_hi", "races"]
    )
    members = _export(policies, spec)
    sha = mining._commit()
    records = [_record(s, spec, spec_hash, sha, level) for s in scored.values()]
    ids = mining._append_all(registry, records)
    table_out = _table(scored)
    counts = {
        "holdout days dropped": held,
        "runners on both boards": len(table),
        "complete races": len(races.ids),
        "common eligible races": int(common.sum()),
        "folds": len(set(races.fold)),
        "variants": len(scored),
        "variants counted (2N + 3)": counted_variants(spec),
        "variants failed": int((table_out["status"] == "failed").sum()),
        "members written": len(members),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, spec_hash, scored, pairings, table, counts),
        sources=spec.sources,
    )
    return MoveResult(table_out, pairings, report, members, counts)


def _pairings(spec: MoveSpec, scored: dict[str, _Scored]) -> list[tuple[str, str]]:
    out = []
    for variant, s in scored.items():
        if variant != "incumbent|watch_only":
            out.append((variant, "incumbent|watch_only"))
        if s.policy.role in ("design", "descriptive"):
            out.append((variant, "incumbent|watch_confirm"))
    for move in MOVES:
        if {"additive", "interaction"} <= set(spec.designs):
            out.append((f"interaction|{move}", f"additive|{move}"))
    for design in spec.designs:
        out.append((f"{design}|{PRIMARY}", f"placebo|{design}|{PRIMARY}"))
    for variant, s in scored.items():
        if s.policy.role == "era":
            out.append((variant, s.policy.params["base"]))
    return out


def _export(policies: list[_Policy], spec: MoveSpec) -> dict[str, Path]:
    """Each stage design record's and C4's out-of-fold p_stage as a member (module docstring)."""
    out = {}
    for policy in policies:
        if policy.member is None or policy.role not in ("design", "c4") or policy.member.empty:
            continue
        design, move = policy.params["design"], policy.params["move"]
        stem = _stem(spec, design, move, policy.role == "c4")
        name = f"{stem}-t{CONFIRM}"
        m = policy.member
        export = pd.DataFrame(
            {
                "race_id": m["race_id"].astype(str).to_numpy(dtype=object),
                "horse_id": m["horse_id"].astype(str).to_numpy(dtype=object),
                "member": name,
                "logp": np.log(m["p_stage"].to_numpy(dtype=float)),
                "p": m["p_stage"].to_numpy(dtype=float),
                "member_fold": m["member_fold"].astype(str).to_numpy(dtype=object),
                "member_train_end": pd.to_datetime(m["member_train_end"]).to_numpy(
                    dtype="datetime64[ns]"
                ),
            }
        )
        path = ensemble._members_dir() / f"{name}.parquet"
        out[name] = ensemble.write_export(export, path, family_id=spec.family_id, flat_only=True)
    return out


def _clean(value):
    """A params value as plain JSON (NaN as None)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _record(s: _Scored, spec: MoveSpec, spec_hash: str, sha: str, level: float) -> RunRecord:
    p, summary = s.policy, s.summary
    n = int(summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0:
        metrics += [
            FoldMetric(
                FOLD,
                "return_per_100",
                float(summary["return_per_100"]),
                _clean(summary["ci_lo"]),
                _clean(summary["ci_hi"]),
                n,
            ),
            FoldMetric(FOLD, "n_meetings", float(summary["n_meetings"]), None, None, n),
            FoldMetric(FOLD, "n_refunds", float(summary["n_refunds"]), None, None, n),
        ]
    pairings = []
    for against, gain, races in s.pairings:
        pairings.append(
            {
                "against": against,
                "rule": f"{p.variant} less {against} per ¥100 on the {races} "
                f"races both are scored on ({'uncapped' if spec.protocol == 2 else 'capped'} "
                "bets, one meeting bootstrap)",
            }
        )
        if gain.gain is not None:
            metrics.append(
                FoldMetric(
                    FOLD, f"gain_per_100:{against}", float(gain.gain), gain.lo, gain.hi, races
                )
            )
    params = (
        {
            "role": p.role,
            "rule": p.variant.split("|")[0],
            "checkpoint": int(p.checkpoint),
            "kind": ROLE_KIND[p.role],
            "selection": f"predicted_final@T-{int(p.checkpoint)}",
            "pool": POOL,
            "stake_yen": int(spec.stake_yen),
            "ci_level": level,
            "incumbent_member": spec.incumbent,
            "exploratory_variants": EXPLORED,
            "spec_hash": spec_hash,
            "on_common_races": _on_common(p),  # scored on the common races, not its own subset
            **{
                k: summary[k]
                for k in ("races_available", "races_scored", "races_bet", "abstentions")
                if k in summary
            },
            "pairings": pairings,
        }
        | p.params
        | wc.cap_params(spec, summary, cap_yen=spec.day_cap_yen)
        | ({"nulls": s.nulls} if s.nulls is not None else {})
    )
    if "description" in params:
        params["description"] = wc.stake_text(params["description"], spec.stake_yen)
    if spec.protocol == 2:
        params["protocol"] = 2
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=p.variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=spec.sources,
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/move_interaction.py",
            "incumbent": "research/watch_confirm.py",
            "stage": "models/meta.py",
        },
        params=_clean(params),
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes=nulls.record_notes(s.summary, s.error),
    )


def _failed(registry: Registry, spec: MoveSpec, spec_hash: str, error: str) -> None:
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
            sources=spec.sources,
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/move_interaction.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _table(scored: dict[str, _Scored]) -> pd.DataFrame:
    rows = []
    for variant, s in scored.items():
        rows.append(
            {
                "variant": variant,
                "role": s.policy.role,
                "status": "failed" if s.error else "scored",
                **s.summary,
                "error": s.error,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the report

_fmt = mining._fmt


def _by(kept: pd.DataFrame, key: np.ndarray) -> list[tuple[str, int, float]]:
    if kept.empty:
        return []
    frame = pd.DataFrame(
        {
            "key": key,
            "stake": kept["stake"].to_numpy(float),
            "payout": kept["payout"].to_numpy(float),
        }
    )
    sums = frame.groupby("key", sort=True)[["stake", "payout"]].agg(["sum", "count"])
    return [
        (str(k), int(r[("stake", "count")]), 100.0 * r[("payout", "sum")] / r[("stake", "sum")])
        for k, r in sums.iterrows()
    ]


def _concentration(kept: pd.DataFrame, top: int = 5) -> tuple[float, float]:
    if kept.empty:
        return math.nan, math.nan
    pay = np.sort(kept["payout"].to_numpy(dtype=float))[::-1]
    total, stake = pay.sum(), kept["stake"].to_numpy(dtype=float).sum()
    share = float(pay[:top].sum() / total) if total > 0 else math.nan
    return share, 100.0 * float(pay[top:].sum()) / float(stake)


def _report(spec, spec_hash, scored, pairings, table, counts) -> str:
    lines = [
        f"# Move interaction: {spec.family_id} (#{spec.ticket})",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- incumbent member: {spec.incumbent} (flat); spec hash {spec_hash}; seed {spec.seed}; "
        f"n_boot {spec.n_boot}",
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- variants searched: {counts['variants']} run + {EXPLORED} exploratory (#1045)",
        "",
        "## The forecast of the observed move (unexpected = observed - forecast), per fold",
        "",
        "| fold | runners | var observed | var unexpected | R^2 |",
        "|---|---|---|---|---|",
    ]
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    for fold in sorted(set(folds)):
        at = folds == fold
        obs, unx = table["observed"].to_numpy(float)[at], table["unexpected"].to_numpy(float)[at]
        vo, vu = float(np.var(obs)), float(np.var(unx))
        lines.append(
            f"| {fold} | {int(at.sum())} | {_fmt(vo)} | {_fmt(vu)} | "
            f"{_fmt(1 - vu / vo if vo > 0 else math.nan)} |"
        )
    p2 = spec.protocol == 2
    lines += [
        "",
        "## Every variant ("
        + (
            "every bet uncapped, protocol 2, #1148; capped: the race-day cap's, descriptive"
            if p2
            else "capped at the race day"
        )
        + ", on its scored races)",
        "",
        "| variant | role | status | available | scored | bet | abstained | bets | meetings | "
        f"return | lo | hi | {'capped' if p2 else 'uncapped'} | days capped | dropped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    beside = "return_per_100_capped" if p2 else "return_per_100_uncapped"
    for variant, s in scored.items():
        m = s.summary
        lines.append(
            f"| {variant} | {s.policy.role} | {'failed' if s.error else 'scored'} | "
            f"{m.get('races_available', 0)} | {m.get('races_scored', 0)} | {m.get('races_bet', 0)} "
            f"| {m.get('abstentions', 0)} | {int(m['n_bets'])} | {int(m['n_meetings'])} | "
            f"{_fmt(m['return_per_100'])} | {_fmt(m['ci_lo'])} | {_fmt(m['ci_hi'])} | "
            f"{_fmt(m[beside])} | {nulls.count_text(m['cap_days_bound'])} | "
            f"{nulls.count_text(m['cap_tickets_dropped'])} |"
        )
    if p2:  # #1148
        wins = [(v, s.summary, s.nulls) for v, s in scored.items() if s.nulls is not None]
        lines += nulls.report_lines(wins)
    lines += [
        "",
        "## Pairings (variant less against per ¥100, one-sided meeting-bootstrap bounds)",
        "",
        "| variant | against | races | gain | lo | hi |",
        "|---|---|---|---|---|---|",
    ]
    for r in pairings.itertuples(index=False):
        lines.append(
            f"| {r.variant} | {r.against} | {r.races} | {_fmt(r.gain)} | "
            f"{_fmt(r.gain_lo)} | {_fmt(r.gain_hi)} |"
        )
    lines += ["", "## The stages' coefficients (each fold's fit on its earlier folds)", ""]
    for variant, s in scored.items():
        for f in s.policy.fits:
            if f.error:
                lines.append(f"- {variant} {f.fold}: {f.error}")
                continue
            terms = ", ".join(f"{t} {_fmt(c)} (se {_fmt(f.se.get(t))})" for t, c in f.coef.items())
            left_out = f"; left out (constant): {', '.join(f.dropped)}" if f.dropped else ""
            lines.append(
                f"- {variant} {f.fold} ({f.n_races} races, to {f.train_end}): {terms}{left_out}"
            )
        if "reform_contrast" in s.policy.params:
            lines.append(f"- {variant} reform contrast: {s.policy.params['reform_contrast']}")
    lines += ["", "## Picks per fold (k_w, k, the selector's, the half-life)", ""]
    for variant, s in scored.items():
        for name in ("k_w_picks", "k_picks", "selector_picks", "half_life_picks"):
            picks = s.policy.params.get(name)
            if picks:
                text = ", ".join(f"{f}: {_fmt(k)}" for f, k in picks.items())
                lines.append(f"- {variant} {name}: {text}")
    lines += [
        "",
        "## Stability by year and by fold (return per ¥100, bets)",
        "",
    ]
    for variant, s in scored.items():
        if not _on_common(s.policy) or s.kept.empty:
            continue
        years = pd.to_datetime(pd.Series(s.kept["race_date"].to_numpy())).dt.year.astype(str)
        by_year = ", ".join(f"{k}: {_fmt(v)} ({n})" for k, n, v in _by(s.kept, years.to_numpy()))
        by_fold = ", ".join(
            f"{k}: {_fmt(v)} ({n})"
            for k, n, v in _by(s.kept, s.kept["member_fold"].astype(str).to_numpy(dtype=object))
        )
        lines += [f"- {variant} by year: {by_year}", f"- {variant} by fold: {by_fold}"]
    lines += [
        "",
        "## Payout concentration (the top 5 payouts; without them a sensitivity only)",
        "",
        "| variant | top-5 share of payout | return without the top 5 |",
        "|---|---|---|",
    ]
    for variant, s in scored.items():
        share, without = _concentration(s.kept)
        lines.append(f"| {variant} | {_fmt(share)} | {_fmt(without)} |")
    failed = [(v, s.error) for v, s in scored.items() if s.error]
    if failed:
        lines += ["", "## Failed variants", ""] + [f"- {v}: {e}" for v, e in failed]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the inputs


def _incumbent_files(spec: MoveSpec) -> dict[int, Path]:
    folder = ensemble._members_dir()
    return {cp: folder / f"{spec.incumbent}-t{cp}.parquet" for cp in CHECKPOINTS}


def _write_incumbent(end: date | None) -> None:
    """#1045's flat grid member at ridge 100, no quadratic, refitted out of fold through
    watch_confirm's machinery and written (`<stack>_flat_r100q0-t<k>`), when it is not on disk."""
    frame, files, _ = ensemble._real_inputs(end, v2=True)
    watch = wc.flat_watch_spec()
    dev, _ = wc._development(frame)
    dev, _ = ensemble._flat(dev, True)
    del frame
    present, _, levels = wc._prepare(files, dev, watch.stack)
    del dev
    for _ in wc._points(levels, present, 100.0, False, flat=True):
        pass


def _board(years: Sequence[int], race_ids: set[str]) -> pd.DataFrame:
    """The master frame's spine (venue, race_no, horse_no, post_utc) and board_t11 / board_t6
    Win odds per runner of `race_ids`, column-scoped a year at a time."""
    from horsetrack.countries.japan.frame.spec import frame_dir

    root = frame_dir() / "runners"
    parts = []
    for year in years:
        spine = pq.read_table(
            root / "spine" / f"{year}.parquet",
            columns=["race_id", "horse_id", "venue", "race_no", "horse_no", "post_utc"],
        ).to_pandas()
        spine = spine.loc[spine["race_id"].astype(str).isin(race_ids)]
        for cp in CHECKPOINTS:
            name = f"board_t{cp}"
            board = pq.read_table(
                root / name / f"{year}.parquet", columns=["race_id", "horse_id", f"{name}_win_odds"]
            ).to_pandas()
            board = board.astype({"race_id": object, "horse_id": object})
            spine = spine.astype({"race_id": object, "horse_id": object}).merge(
                board, on=["race_id", "horse_id"], how="left", validate="one_to_one"
            )
        parts.append(spine)
    return pd.concat(parts, ignore_index=True)


def real_rows(spec: MoveSpec, end: date | None = None) -> pd.DataFrame:
    """The run's rows on the local store: the incumbent's flat member at T-11 and T-6 (refitted
    when missing), #811's mining frame (ln_q_proj, outcomes, starters, the form features) and the
    master frame's boards and spine."""
    from horsetrack.countries.japan.research import market_form_run

    files = _incumbent_files(spec)
    if not all(p.exists() for p in files.values()):
        _write_incumbent(end)
    parts = []
    columns = ["race_id", "horse_id", "p", "member_fold"]
    if spec.protocol == 2:  # #1141: the stack folds' train_end, every selection step's embargo
        columns.append("member_train_end")
    for cp, path in files.items():
        member = pd.read_parquet(path, columns=columns)
        parts.append(member.assign(checkpoint=cp))
    members = pd.concat(parts, ignore_index=True).astype({"race_id": object, "horse_id": object})
    races = set(members["race_id"].astype(str))
    frame, _ = market_form_run.load_frame(end=end or date.today())
    wanted = [
        "race_id",
        "horse_id",
        "race_date",
        "meeting_id",
        "checkpoint",
        "won",
        "win_dividend",
        "ln_q_proj",
        mining.STARTER,
        *[f for f in spec.features if f != "ln_q_proj"],
    ]
    frame = frame.loc[frame["race_id"].astype(str).isin(races), wanted]
    frame = frame.astype({"race_id": object, "horse_id": object})
    rows = frame.merge(
        members, on=["race_id", "horse_id", "checkpoint"], how="inner", validate="one_to_one"
    )
    del frame
    years = sorted({mining._as_day(v).year for v in pd.unique(rows["race_date"])})
    board = _board(years, races)
    rows = rows.merge(board, on=["race_id", "horse_id"], how="left", validate="many_to_one")
    cp = rows["checkpoint"].to_numpy()
    odds = np.where(
        cp == WATCH,
        rows["board_t11_win_odds"].to_numpy(float),
        rows["board_t6_win_odds"].to_numpy(float),
    )
    return rows.drop(columns=["board_t11_win_odds", "board_t6_win_odds"]).assign(win_odds=odds)


# --------------------------------------------------------------------------- the command

move_interaction_app = typer.Typer(
    no_args_is_help=True,
    help="#1068: does the T-6 move confirm the stack's flag (r11 x move) or is it momentum?",
)


@move_interaction_app.command("freeze")
def freeze_command(protocol: int = wc.PROTOCOL_OPTION) -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = move_spec(protocol)
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@move_interaction_app.command("run")
def run_command(
    end: str = typer.Option(
        "", help="Last race day of the mining frame (YYYY-MM-DD); default today."
    ),
    protocol: int = wc.PROTOCOL_OPTION,
) -> None:
    """Score every design, placebo, incumbent, selector, C4 and era variant on the incumbent's
    flat member, record one run per variant and write the private report; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    spec = move_spec(protocol)
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    rows = real_rows(spec, date.fromisoformat(end) if end else None)
    result = run(
        rows, spec=spec, registry=registry, out_dir=paths.reports_dir() / "move-interaction"
    )
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
