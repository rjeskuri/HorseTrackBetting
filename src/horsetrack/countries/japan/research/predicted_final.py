"""The rule families re-measured on the nowcast's predicted final board at T-10, T-5, T-2 (#713).

The owner's workflow fills cards at T-10, narrows at T-5 and bets at T-2. At each checkpoint k
(`CHECKPOINTS`) the board at post - k is projected to the final with the shadow nowcast, the same
projector as the shadow page's ladder (`board.shadow_feed._projector`, `project_board`): each
WIN, PLACE (low figure) and Wide (low figure) price O becomes round(max(1, exp(ln O + mu(k, b))),
2), b its band on the nowcast's cut points and mu the cell mean, linear in tau between grid
neighbours. Each rule (`RULES`) reads its conditions on that projection (`select`); every ticket
stakes 100 yen and is settled at the race's real final dividends. A rule whose conditions read a
board the v0 nowcast does not project (exacta, Quinella, Trio, Trifecta, bracket boards) is a row
at every checkpoint, unmeasured (`NOT_PROJECTED`): the T-k exotic board is not a predicted final.

`run_study` takes the races (`RaceInput`) and the nowcast as arguments; it refuses
(`FamilyNotFrozen`) before it reads a race unless every family of `FAMILIES` is frozen in the
registry with `family_spec`, drops every holdout day (`is_holdout_day`; the holdout is never
opened), and gives per (rule, checkpoint) the return per 100 yen with the D7 meeting bootstrap,
the pick stability from T-10 (`pick_stability`) and the nowcast's accuracy against the random walk
by pool and band (`accuracy_table`). It writes the private report through `write_report` (an
out_dir inside the repository is refused before anything is written) and appends one registry
record per (family, checkpoint) whose metrics carry every rule; `leaderboard_backfill` reads them
as one leaderboard row per (rule, checkpoint), selection `predicted_final@T-k`. D21: the figures
are JRA-VAN-derived and stay under the data directory. Reading the store and the logs into
`RaceInput`s is separate (`predicted_final_inputs`).

The re-run (#798, owner decision 3b) is `run_study` with the v2 keywords (`V2`): one frozen family
per v1 family (`family_specs(**V2)`, prefix `japan-713-predicted-final-v2`), the history
checkpoints T-11 and T-6, and per race the fit of its own walk-forward fold (`nowcast_for`,
`models.v0.nowcast_folds.FoldNowcasts.nowcast_for` of the variant the spec names) in place of one
shared nowcast; a race `nowcast_for` has no fit for (KeyError: before 2020-Q1, or a fold without a
fit) is not scored. The defaults are v1's: its families, spec hash and records are unchanged.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import typer

from horsetrack.core import config, env
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.leaderboard import PREDICTED_FINAL_SELECTIONS
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _sha256,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.board.shadow_feed import _low, _projector
from horsetrack.countries.japan.board.snapshot import HISTORY_CHECKPOINTS, RaceBoard
from horsetrack.countries.japan.models.v0.nowcast import NowcastV0, band_of
from horsetrack.countries.japan.research import exacta_rules, pool_scan, spread_scan
from horsetrack.countries.japan.studies import cross_pool_run

COUNTRY, TICKET, HYPOTHESIS_ID, STUDY = "japan", 713, "P713", "predicted-final"
FAMILY_PREFIX = "japan-713-predicted-final"
SOURCES = ("jravan", "jra")  # JRA-VAN odds history and our logged development days
FOLD_SCHEME = "in-sample:development-days"
CHECKPOINTS = (10, 5, 2)  # minutes before the post: T-10 fill, T-5 narrow, T-2 bet
STAKE = spread_scan.STAKE  # yen per ticket
DEFAULT_SEED, DEFAULT_N_BOOT = 20261129, 1000
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
QUINELLA, BRACKET = "QUINELLA", "BRACKET_QUINELLA"  # projected when the nowcast has cells (#795)
PROJECTED_POOLS = (WIN, PLACE, WIDE)
NOT_PROJECTED = "pool not projected by the v0 nowcast"
DEVELOPMENT = "development"
REPORT_BUILD = "report"
# The re-run on per-fold nowcasts at the history checkpoints (#798); `V2` holds its keywords.
V2_FAMILY_PREFIX = f"{FAMILY_PREFIX}-v2"
V2_FOLD_SCHEME = "walk_forward:quarter:expanding:embargo7"
V2_TICKET = 798
V2 = {
    "family_prefix": V2_FAMILY_PREFIX,
    "checkpoints": HISTORY_CHECKPOINTS,
    "fold_scheme": V2_FOLD_SCHEME,
    "ticket": V2_TICKET,
}
V2_NOWCAST_VARIANT = "full-era"  # models.v0.nowcast_folds.FULL_ERA: D10 as amended (#804)


class FamilyNotFrozen(RuntimeError):
    """A family of `FAMILIES` is not frozen with `family_spec`: nothing was read or written."""


def selection_label(checkpoint_min: int) -> str:
    """The leaderboard selection of a rule read on the projection from the board at T-k: v1's
    checkpoints and the history checkpoints T-11 and T-6 (#798)."""
    label = f"predicted_final@T-{checkpoint_min}"
    known = (*CHECKPOINTS, *HISTORY_CHECKPOINTS)
    if checkpoint_min not in known or label not in PREDICTED_FINAL_SELECTIONS:
        raise ValueError(f"no checkpoint T-{checkpoint_min} (have {known})")
    return label


# --------------------------------------------------------------------------- races and boards


@dataclass(frozen=True)
class RaceInput:
    """One development race: its card, the observed board at each checkpoint, the final board
    and its `dividends` rows (race_id, pool, combination, dividend per 100 yen, is_refund)."""

    race_id: str
    race_date: date
    meeting_id: str
    race_class: str
    surface: str
    boards: Mapping[int, RaceBoard]
    final: RaceBoard | None
    paid: pd.DataFrame
    brackets: Mapping[int, int] = field(default_factory=dict)


def project_board(board: RaceBoard, *, nowcast: NowcastV0, checkpoint_min: float) -> RaceBoard:
    """The board at post - k projected to the final by the ladder's projector (module docstring):
    WIN, PLACE and Wide low figures, the same keys; the high figures are not projected (None). A
    price the nowcast cannot project (a cell it lacks) is left off the projection. Quinella and
    bracket pairs (#795) are projected the same way when the nowcast has cells for their pool, and
    left as the board had them when it has none."""
    project = _projector(SimpleNamespace(nowcast=nowcast))
    tau = float(checkpoint_min)

    def one(pool: str, figure: Any) -> float | None:
        odds = _low(figure)
        return None if odds is None else project(pool, odds, tau, 0)

    win = {h: p for h, o in board.win.items() if (p := one(WIN, o)) is not None}
    place = {h: (p, None) for h, f in board.place.items() if (p := one(PLACE, f)) is not None}
    wide = {k: (p, None) for k, f in board.wide.items() if (p := one(WIDE, f)) is not None}
    pairs = {}
    for pool, prices in ((QUINELLA, board.quinella), (BRACKET, board.bracket)):
        if any(key[0] == pool for key in nowcast.cells):
            pairs[pool] = {k: p for k, o in prices.items() if (p := one(pool, o)) is not None}
        else:
            pairs[pool] = prices
    return replace(
        board,
        win=win,
        place=place,
        wide=wide,
        quinella=pairs[QUINELLA],
        bracket=pairs[BRACKET],
        final=False,
    )


def _ranked(board: RaceBoard) -> list[int]:
    """The horses by ascending Win price, ties by the lower horse number."""
    return sorted(board.win, key=lambda h: (board.win[h], h))


def _lows(board: RaceBoard, pool: str) -> dict[tuple[int, ...], float]:
    """(combination) -> low figure of a projected pool."""
    if pool == WIN:
        return {(h,): float(o) for h, o in board.win.items()}
    if pool == PLACE:
        return {(h,): float(f[0]) for h, f in board.place.items() if f and f[0] is not None}
    return {tuple(k): float(f[0]) for k, f in board.wide.items() if f and f[0] is not None}


def _tickets(pool: str, combos: Iterable[tuple[int, ...]]) -> TicketSet | None:
    found = tuple(sorted(set(combos)))
    return TicketSet(pool, found) if found else None


# --------------------------------------------------------------------------- the rules

Picker = Callable[[RaceBoard, RaceInput], "TicketSet | None"]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    family_id: str
    ticket: int  # the source study's ticket as #713 names it
    pool: str
    description: str
    unmeasured: str | None = None  # why no projected board can read it
    pick: Picker | None = field(default=None, compare=False, repr=False)


def _spread(spread_id: str) -> Picker:
    def pick(board: RaceBoard, race: RaceInput) -> TicketSet | None:
        try:
            return spread_scan.expand(spread_id, _ranked(board), brackets=race.brackets)
        except ValueError:  # fewer ranks than the spread's top rank, or a bracket unknown
            return None

    return pick


# #430 (N1, scan v6): each pool's odds-band edges; Place and Wide band on the low figure.
N1_BANDS = {
    WIN: (2, 3, 5, 10, 20, 50),
    PLACE: (1.2, 1.5, 2, 3, 5, 10),
    WIDE: (2, 5, 10, 20, 50, 100),
    "QUINELLA": (5, 10, 20, 50, 100, 300),
    "FORECAST": (10, 20, 50, 100, 300, 1000),
    "TRIO": (10, 30, 100, 300, 1000, 3000),
}
N1_RACE_CELLS = (
    "all",
    *(f"fav:{f}" for f in ("le1.9", "2.0-2.9", "3.0-4.9", "ge5.0")),
    *(f"field:{f}" for f in ("le4", "5-10", "11-14", "15-18")),
)


def _n1_cells(pool: str) -> tuple[str, ...]:
    bands = (f"band:{b}" for b in pool_scan._band_labels(N1_BANDS[pool]))
    return (N1_RACE_CELLS[0], *bands, *N1_RACE_CELLS[1:])


def _race_cells(board: RaceBoard, race: RaceInput) -> frozenset[str]:
    """#430's favourite and field cells of the race on the projected Win board."""
    ranked = _ranked(board)
    if not ranked:
        return frozenset()
    try:
        cells = pool_scan.race_cells(
            race_class=race.race_class,
            field_size=len(ranked),
            fav_odds=board.win[ranked[0]],
            pool_total=0.0,
            pool_edges=(0.0, 0.0),
            surface=race.surface,
            venue="",
        )
    except ValueError:  # an unknown class or a field outside 1-18: no segment cell
        return frozenset({"all"})
    return frozenset(c for c in cells if c == "all" or c.startswith(("fav:", "field:")))


def _n1(pool: str, cell: str) -> Picker:
    kind, _, level = cell.partition(":")

    def pick(board: RaceBoard, race: RaceInput) -> TicketSet | None:
        prices = _lows(board, pool)
        if kind == "band":
            edges = N1_BANDS[pool]
            return _tickets(pool, (c for c, o in prices.items() if _band(o, edges) == level))
        if cell not in _race_cells(board, race):
            return None
        return _tickets(pool, prices)

    return pick


def _band(odds: float, edges: tuple) -> str:
    return pool_scan.odds_band(odds, edges)


E15_FAV_MAX = 1.5  # #83's step 2: behind a favourite at or under 1.5


def _e15(board: RaceBoard, race: RaceInput) -> TicketSet | None:
    ranked = _ranked(board)
    if len(ranked) < 3 or board.win[ranked[0]] > E15_FAV_MAX:
        return None
    return _tickets(PLACE, ((ranked[1],), (ranked[2],)))


def _l4(kind: str) -> Picker:
    def pick(board: RaceBoard, race: RaceInput) -> TicketSet | None:
        ranked = _ranked(board)
        if len(ranked) < 3:
            return None
        top = tuple(ranked[:3])
        if kind == "trifecta":
            return _tickets("TIERCE", [top])
        if kind == "trio":
            return _tickets("TRIO", [tuple(sorted(top))])
        return _tickets("TIERCE", itertools.permutations(top))

    return pick


def _favourite(board: RaceBoard, race: RaceInput) -> TicketSet | None:
    ranked = _ranked(board)
    return _tickets(WIN, [(ranked[0],)]) if ranked else None


FAMILY_N8 = f"{FAMILY_PREFIX}-n8"
FAMILY_X435 = f"{FAMILY_PREFIX}-x435"
FAMILY_L82 = f"{FAMILY_PREFIX}-l82"
FAMILY_E131 = f"{FAMILY_PREFIX}-e131"
FAMILY_N1 = f"{FAMILY_PREFIX}-n1"


def _rules() -> dict[str, Rule]:
    rules: list[Rule] = []
    for spread_id, spread in spread_scan.SPREADS.items():
        rules.append(
            Rule(
                f"n8:{spread_id}",
                FAMILY_N8,
                503,
                spread.pool,
                f"#503's spread {spread_id} on the projected Win popularity ranks",
                pick=_spread(spread_id),
            )
        )
    for variant in cross_pool_run.VARIANTS:
        pools = ("QUINELLA",) if variant == cross_pool_run.PAIR_VARIANT else cross_pool_run.POOLS
        for pool, chosen in itertools.product(pools, cross_pool_run.SELECTIONS):
            rules.append(
                Rule(
                    f"x435:{variant}:{pool}:{chosen}",
                    FAMILY_X435,
                    435,
                    pool,
                    f"#435's {variant} scorer, {chosen} in {pool}: reads the T-k Quinella board",
                    NOT_PROJECTED,
                )
            )
    rules.append(
        Rule(
            "x435:offset:normalised:WIN:top1",
            FAMILY_X435,
            435,
            WIN,
            "#435's offset:normalised Win top1 (the market alone): the projected Win favourite",
            pick=_favourite,
        )
    )
    owner = config.load_country_yaml(COUNTRY, "avoidance")
    for pool, key in (("TRIO", "l1_threshold_trio"), ("QUINELLA", "l1_threshold_quinella")):
        for x in owner[key]:
            rules.append(
                Rule(
                    f"l1:{pool}:threshold_{x}",
                    FAMILY_L82,
                    82,
                    pool,
                    f"L1: every set priced under {x} in {pool}, else its ordered synthetic: reads "
                    f"the T-k {pool} board",
                    NOT_PROJECTED,
                )
            )
    for kind, pool, text in (
        ("trifecta", "TIERCE", "the market-order TIERCE (projected Win ranks 1-2-3)"),
        ("trio", "TRIO", "the TRIO on the market-order three (L4's trio comparator)"),
        ("box", "TIERCE", "the six TIERCE orders of the market-order three (L4's box)"),
    ):
        rule_id = f"l4:{pool}:market-order-{kind}"
        rules.append(Rule(rule_id, FAMILY_L82, 82, pool, f"L4: {text}", pick=_l4(kind)))
    for member in exacta_rules.MEMBERS:
        name = exacta_rules.variant(*member)
        rules.append(
            Rule(
                f"e2:FORECAST:{name}",
                FAMILY_E131,
                131,
                "FORECAST",
                f"#131's E2 member {name}: reads the T-k exacta board's ratio to Harville",
                NOT_PROJECTED,
            )
        )
    rules.append(
        Rule(
            "e15:PLACE:ranks2-3:fav-le1.5",
            FAMILY_E131,
            131,
            PLACE,
            "E15 step 2: Place on projected Win ranks 2 and 3 behind a favourite at or under 1.5",
            pick=_e15,
        )
    )
    for pool in pool_scan.POOLS:
        for cell in _n1_cells(pool):
            projected = pool in PROJECTED_POOLS
            rules.append(
                Rule(
                    f"n1:{pool}:{cell}",
                    FAMILY_N1,
                    430,
                    pool,
                    f"#430's flat box on every {pool} combination in {cell} of the projected board",
                    None if projected else NOT_PROJECTED,
                    _n1(pool, cell) if projected else None,
                )
            )
    return {rule.rule_id: rule for rule in rules}


RULES: dict[str, Rule] = _rules()
FAMILIES: dict[str, tuple[str, ...]] = {
    family: tuple(r for r, rule in RULES.items() if rule.family_id == family)
    for family in (FAMILY_N8, FAMILY_X435, FAMILY_L82, FAMILY_E131, FAMILY_N1)
}


def select(rule_id: str, board: RaceBoard, *, race: RaceInput) -> TicketSet | None:
    """The tickets `rule_id` buys read on `board` (the projected board); None buys nothing.
    ValueError for a rule no projected board can read (`Rule.unmeasured`)."""
    rule = RULES[rule_id]
    if rule.pick is None:
        raise ValueError(f"{rule_id} is unmeasured: {rule.unmeasured}")
    return rule.pick(board, race)


# --------------------------------------------------------------------------- the spec


def _level() -> float:
    boot = config.load_country_yaml(COUNTRY, "scoring")["bootstrap"]
    if boot["cluster_unit"] != "meeting" or boot["sided"] != "one-sided":
        raise ValueError(f"the study implements meeting clusters, one-sided; scoring.yaml: {boot}")
    return float(boot["level"])


def _common_spec() -> dict[str, Any]:
    return {
        "study": STUDY,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "sources": list(SOURCES),
        "hypothesis": "some pre-registered rule, read on the nowcast's predicted final board at "
        "T-10, T-5 or T-2, returns more than its stake at the real final dividends; the null, the "
        "starting point: none beats the takeout",
        "checkpoints_min": list(CHECKPOINTS),
        "selection_labels": [selection_label(k) for k in CHECKPOINTS],
        "projection": "per checkpoint k the observed board at post - k (RaceBoard) projected to "
        "the final by board/shadow_feed.py _projector with the nowcast "
        "models/japan/v0/current.json names at run time (NowcastV0): O -> "
        "round(max(1.0, exp(ln O + mu(k, b))), 2), b = band_of(O, nowcast.bands), mu the cell "
        "mean at tau k, linear in tau between the grid's neighbouring taus; WIN, PLACE low and "
        "Wide low figures; Win not renormalised; tau is k, not each row's fetch age; a price "
        "whose cell the fit lacks leaves the projection",
        "nowcast_provenance": "the fit id is on each record's data_builds after its '@' (a refit "
        "is another run of the same variants)",
        "selection": "each rule's conditions read on the projected board only; ranks by ascending "
        "projected Win price, ties to the lower horse number; the card (class, surface, "
        "brackets) from the race",
        "unmeasured_rules": f"a rule whose conditions read a board the v0 nowcast does not "
        f"project (exacta, Quinella, Trio, Trifecta, bracket) is a row at every checkpoint, "
        f"unmeasured: '{NOT_PROJECTED}'; the T-k exotic board is never carried forward as a "
        "predicted final",
        "stake_yen_per_ticket": STAKE,
        "settlement": "each ticket returns its pool's paying dividends rows of its combination "
        "(dead heats and Wide pay several), its stake on an is_refund row, else 0 "
        "(spread_scan._settle); a race without a dividends row of the rule's pool is no bet",
        "metrics": {
            "return_per_100": "100 x returned / staked over the rule's bets; none without a bet",
            "n_bets": "races bought; n_tickets their tickets; n_meetings their meetings",
            "ci": "D7 meeting bootstrap over the rule's own meetings: rng.multinomial(m, uniform) "
            "per replicate, numpy default_rng(seed) per row, the ratio's (1 - level) and level "
            "quantiles x 100, one-sided each; none under two meetings",
            "level": _level(),
            "run_of_record": {"seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT},
            "pick_stability": "a pick is (race, combination); the share of the T-10 picks still "
            "picked at T-5 and at T-2, each apart; none when T-10 picked nothing",
            "accuracy": "every WIN, PLACE and Wide combination priced on both the T-k and the "
            "final board (low figures): per (k, pool, band of the T-k price on the nowcast's "
            "bands) n, mean |ln projected - ln final| and the random walk's mean "
            "|ln O_t - ln final|",
        },
        "data": "development race days with a time series: JRA-VAN odds history and our logged "
        "development days; is_holdout_day days are dropped and LockedHoldout is never opened",
        "ticket_numbers": "#82 names the L-rules, whose code and registry family are #81's "
        "(studies/avoidance.py); #131 names E2 and E15, E15's code being #83's "
        "(studies/coplacer.py); #435's code is studies/cross_pool_run.py; #503 "
        "research/spread_scan.py; #430 research/pool_scan.py's cells",
        "left_out": [
            "L5: report only, not a bet",
            "L4 same-bracket: card only, the projection never enters",
            "#435's offset:calibrated and its other offset rows: a D4 calibration fit, not a "
            "board reading",
            "#430's class, surface, venue and pool-size cells and the class crosses: card or "
            "final-pool cuts the projection does not change",
            "#83's step 1 and step 3 (descriptive and pricing, not selections)",
        ],
        "leaderboard": "one row per (rule, checkpoint): rule the rule id, segment 'all', "
        "selection predicted_final@T-k, withheld (D21); a rule without a bet unmeasured",
        "verdicts": "none: every rule x checkpoint is a ranked row (owner reframe, 2026-11-27)",
    }


def _checkpoint_text(checkpoints: Sequence[int]) -> str:
    names = [f"T-{k}" for k in checkpoints]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def _rerun_spec(*, checkpoints: tuple[int, ...], fold_scheme: str, ticket: int) -> dict[str, Any]:
    """v1's study spec with what a re-run on per-fold nowcasts (#798) changes."""
    first, later = checkpoints[0], checkpoints[1:]
    spec = _common_spec()
    spec.update(
        {
            "ticket": ticket,
            "reruns": f"#{TICKET}'s families and rules as frozen (spec hash {spec_hash()}); their "
            "in-sample rows stay on record (owner decision 3b, 2026-11-29)",
            "hypothesis": "some pre-registered rule, read on its walk-forward fold's predicted "
            f"final board at {_checkpoint_text(checkpoints)}, returns more than its stake at the "
            "real final dividends; the null, the starting point: none beats the takeout",
            "checkpoints_min": list(checkpoints),
            "selection_labels": [selection_label(k) for k in checkpoints],
            "fold_scheme": fold_scheme,
            "folds": asdict(load_country_scheme(COUNTRY)),
            "nowcast": {
                "variant": V2_NOWCAST_VARIANT,
                "fits": f"models/japan/v0/folds/{V2_NOWCAST_VARIANT}/manifest.json (#794's "
                "nowcast-fit --folds): one fit per scored quarterly fold at its embargoed "
                "train_end, its grid the history ages 11 and 6",
                "per_race": "each race is projected with the fit of the fold whose test window "
                "holds its day (FoldNowcasts.nowcast_for); a race in no fitted fold (before "
                "2020-Q1, or in a fold without a fit) is not scored",
                "era": "pre-2014 races add training only, through the era term (the owner's "
                "answer on #798; D10 as amended, #804)",
            },
            "projection": "per checkpoint k the board named T-k (RaceBoard) projected to the "
            "final by board/shadow_feed.py _projector with the race's fold fit (NowcastV0): O -> "
            "round(max(1.0, exp(ln O + mu(k, b))), 2), b = band_of(O, nowcast.bands), mu the "
            "cell mean at tau k; WIN, PLACE low and Wide low figures; Win not renormalised; a "
            "price whose cell the fit lacks leaves the projection",
            "nowcast_provenance": "each record's params nowcast_fit_ids lists, sorted, the fit id "
            "of every fold that projected a race; its data_builds nowcast names their sha256",
            "boards": "a JRA-VAN day file (research/predicted_final_inputs.race_inputs): the board "
            "named T-k is board.snapshot.history_checkpoint under the lag file "
            "(reports/jravan-board-lag.json): the latest rows stamped at or before post - k and "
            "outside post_close_min, available at stamp + lag_s, so no post-close capture is a "
            "checkpoint board (owner decision 3a); a logged development day missing from the "
            "JRA-VAN export: live_checkpoint at now = post - k from its compacted day file; the "
            "final board each combination's latest row (is_final_capture); class, surface and "
            "meeting from the source's races table, dividends (every pool) from its dividends "
            "table, brackets from its runners table",
            "data": "the JRA-VAN day files and the logged development days missing from them, "
            "from the first fold's test start; is_holdout_day days are never opened and "
            "LockedHoldout is never opened",
        }
    )
    stability = (
        f"a pick is (race, combination); the share of the T-{first} picks still picked at "
        f"{' and at '.join(f'T-{k}' for k in later)}, each apart; none when T-{first} picked "
        "nothing"
    )
    spec["metrics"] = {**spec["metrics"], "pick_stability": stability}
    return spec


def _rules_spec(v1_family: str) -> dict[str, dict[str, Any]]:
    return {
        r: {
            "ticket": RULES[r].ticket,
            "pool": RULES[r].pool,
            "rule": RULES[r].description,
            "unmeasured": RULES[r].unmeasured,
        }
        for r in FAMILIES[v1_family]
    }


def family_spec(family_id: str) -> dict[str, Any]:
    """The plain-JSON spec `family_id` is frozen with: its rules and the study's rules."""
    if family_id not in FAMILIES:
        raise KeyError(f"unknown family {family_id!r} (have {sorted(FAMILIES)})")
    return {"family_id": family_id, "rules": _rules_spec(family_id), **_common_spec()}


def _version_family(v1_family: str, family_prefix: str) -> str:
    """`japan-713-predicted-final-<x>` under another prefix: `<family_prefix>-<x>`."""
    return family_prefix + v1_family.removeprefix(FAMILY_PREFIX)


def family_specs(
    *,
    family_prefix: str = FAMILY_PREFIX,
    checkpoints: Sequence[int] = CHECKPOINTS,
    fold_scheme: str = FOLD_SCHEME,
    ticket: int = TICKET,
) -> dict[str, dict[str, Any]]:
    """The plain-JSON spec of every family of a version, by family id: v1's with the defaults
    (`family_spec`), else one re-run family per v1 family under `family_prefix`, with the same
    rules on per-fold nowcasts (#798; `V2` gives its keywords)."""
    checkpoints = tuple(checkpoints)
    version = (family_prefix, checkpoints, fold_scheme, ticket)
    if version == (FAMILY_PREFIX, CHECKPOINTS, FOLD_SCHEME, TICKET):
        return {family: family_spec(family) for family in FAMILIES}
    if family_prefix == FAMILY_PREFIX:
        raise ValueError(f"a re-run takes a family prefix of its own, not v1's {FAMILY_PREFIX!r}")
    common = _rerun_spec(checkpoints=checkpoints, fold_scheme=fold_scheme, ticket=ticket)
    out = {}
    for family in FAMILIES:
        family_id = _version_family(family, family_prefix)
        out[family_id] = {
            "family_id": family_id,
            "v1_family_id": family,
            "rules": _rules_spec(family),
            **common,
        }
    return out


def spec_hash() -> str:
    return _spec_hash({family: family_spec(family) for family in FAMILIES})


def _check_frozen(registry: Registry, specs: Mapping[str, dict[str, Any]]) -> None:
    for family_id, spec in specs.items():
        if registry.frozen_spec_hash(family_id) != _spec_hash(spec):
            flag = "" if family_id in FAMILIES else " --v2"
            raise FamilyNotFrozen(
                f"{family_id} is not frozen with its spec: run `horsetrack japan predicted-final "
                f"freeze{flag}` first; nothing was read"
            )


# --------------------------------------------------------------------------- the maths


def _kept(picks: Mapping[int, set], checkpoints: Sequence[int]) -> tuple[int, dict[int, int]]:
    """How many picks the first checkpoint made, and how many of them each later one kept."""
    base = set(picks.get(checkpoints[0], ()))
    return len(base), {k: len(base & set(picks.get(k, ()))) for k in checkpoints[1:]}


def pick_stability(
    picks: Mapping[int, set], checkpoints: Sequence[int] = CHECKPOINTS
) -> dict[int, float | None]:
    """The share of the first checkpoint's picks (T-10) still picked at each later one (T-5, T-2);
    None when the first picked none."""
    n, kept = _kept(picks, checkpoints)
    return {k: kept[k] / n if n else None for k in checkpoints[1:]}


ACCURACY_COLUMNS = ["checkpoint_min", "pool", "band", "n", "log_error", "log_error_rw"]


def accuracy_table(examples: pd.DataFrame) -> pd.DataFrame:
    """One row per (checkpoint_min, pool, band) of `examples` (checkpoint_min, pool, band, odds_t,
    odds_projected, odds_final): n, the mean |ln projected - ln final| and the random walk's mean
    |ln odds_t - ln final|."""
    if examples.empty:
        return pd.DataFrame(columns=ACCURACY_COLUMNS)
    final = np.log(examples["odds_final"].to_numpy(dtype=float))
    frame = pd.DataFrame(
        {
            "checkpoint_min": examples["checkpoint_min"].to_numpy(dtype=np.int64),
            "pool": examples["pool"].astype(str).to_numpy(dtype=object),
            "band": examples["band"].to_numpy(dtype=np.int64),
            "err": np.abs(np.log(examples["odds_projected"].to_numpy(dtype=float)) - final),
            "rw": np.abs(np.log(examples["odds_t"].to_numpy(dtype=float)) - final),
        }
    )
    out = frame.groupby(["checkpoint_min", "pool", "band"], sort=True).agg(
        n=("err", "size"), log_error=("err", "mean"), log_error_rw=("rw", "mean")
    )
    out = out.reset_index().sort_values(
        ["checkpoint_min", "pool", "band"], ascending=[False, True, True], kind="stable"
    )
    return out.reset_index(drop=True)[ACCURACY_COLUMNS]


def _examples(
    board: RaceBoard, projected: RaceBoard, final: RaceBoard | None, k: int, bands
) -> list[tuple]:
    if final is None:
        return []
    out = []
    for pool in PROJECTED_POOLS:
        now, proj, fin = _lows(board, pool), _lows(projected, pool), _lows(final, pool)
        for key in sorted(now.keys() & proj.keys() & fin.keys()):
            o, y = now[key], fin[key]
            if o > 0 and y > 0:
                out.append((k, pool, band_of(o, bands), o, proj[key], y))
    return out


def _bootstrap(
    by_meeting: Mapping[str, list[float]], *, seed: int, n_boot: int, level: float
) -> tuple[float | None, float | None]:
    """The ratio's one-sided bounds per 100 yen over the meetings; none under two meetings."""
    if len(by_meeting) < 2:
        return None, None
    names = sorted(by_meeting)
    back = np.array([by_meeting[m][1] for m in names])
    cost = np.array([by_meeting[m][0] for m in names])
    m = len(names)
    w = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=n_boot).astype(float)
    ratio = 100.0 * (w @ back) / (w @ cost)
    lo, hi = np.quantile(ratio, [1 - level, level])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- the run


@dataclass
class StudyResult:
    rows: list[dict[str, Any]]
    stability: dict[str, dict[int, float | None]]
    accuracy: pd.DataFrame
    report_path: Path
    run_ids: dict[str, str]
    counts: dict[str, int]


def _row(
    rule: Rule, k: int, bets: list[tuple], *, family_id: str, seed: int, n_boot: int, level: float
) -> dict:
    by_meeting: dict[str, list[float]] = {}
    for meeting, cost, ret, _ in bets:
        acc = by_meeting.setdefault(meeting, [0.0, 0.0])
        acc[0], acc[1] = acc[0] + cost, acc[1] + ret
    staked = float(sum(b[1] for b in bets))
    returned = float(sum(b[2] for b in bets))
    lo, hi = _bootstrap(by_meeting, seed=seed, n_boot=n_boot, level=level)
    note = rule.unmeasured or (None if bets else "no bet on the projected boards")
    return {
        "rule_id": rule.rule_id,
        "family_id": family_id,
        "ticket": rule.ticket,
        "pool": rule.pool,
        "checkpoint_min": k,
        "selection": selection_label(k),
        "n_bets": len(bets),
        "n_tickets": int(sum(b[3] for b in bets)),
        "n_meetings": len(by_meeting),
        "staked_yen": staked,
        "returned_yen": returned,
        "return_per_100": 100.0 * returned / staked if staked > 0 else None,
        "ci_lo": lo,
        "ci_hi": hi,
        "note": note,
    }


NO_FOLD = "race: in no fitted fold, not scored"


def run_study(
    *,
    races: Iterable[RaceInput],
    registry: Registry,
    out_dir: Path | str,
    nowcast: NowcastV0 | None = None,
    nowcast_for: Callable[[date], NowcastV0] | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
    sources: tuple[str, ...] = SOURCES,
    checkpoints: Sequence[int] = CHECKPOINTS,
    family_prefix: str = FAMILY_PREFIX,
    fold_scheme: str = FOLD_SCHEME,
    ticket: int = TICKET,
) -> StudyResult:
    """Score every rule at every checkpoint on the development races (module docstring): with
    `nowcast`, one fit for every race (v1); with `nowcast_for`, each race's own fold's fit, a race
    it raises KeyError for not scored (#798). The families are `family_specs` of the version the
    other keywords name."""
    if (nowcast is None) == (nowcast_for is None):
        raise TypeError("run_study takes one of nowcast (one fit) and nowcast_for (per race)")
    checkpoints = tuple(checkpoints)
    specs = family_specs(
        family_prefix=family_prefix, checkpoints=checkpoints, fold_scheme=fold_scheme, ticket=ticket
    )
    _check_frozen(registry, specs)
    out_dir = Path(out_dir)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository; write under the data dir")
    family_of = {family: _version_family(family, family_prefix) for family in FAMILIES}
    level = _level()
    measured = [rule for rule in RULES.values() if rule.pick is not None]
    bets: dict[tuple[str, int], list[tuple]] = defaultdict(list)
    based: Counter = Counter()  # rule -> first-checkpoint picks, summed race by race
    kept: Counter = Counter()  # (rule, k) -> those still picked at T-k
    examples: list[tuple] = []
    counts: Counter = Counter()
    scored: list[str] = []
    fits: set[str] = set()
    for race in races:
        if is_holdout_day(COUNTRY, race.race_date):
            counts["race: holdout day, dropped"] += 1
            continue
        model = nowcast
        if nowcast_for is not None:
            try:
                model = nowcast_for(race.race_date)
            except KeyError:
                counts[NO_FOLD] += 1
                continue
        own = race.paid.loc[race.paid["race_id"].to_numpy() == race.race_id]
        paid = spread_scan._paid(own)
        scored.append(race.race_id)
        picks: dict[tuple[str, int], set] = defaultdict(set)  # a pick names its race
        for k in checkpoints:
            board = race.boards.get(k)
            if board is None:
                counts[f"race: no board at T-{k}"] += 1
                continue
            projected = project_board(board, nowcast=model, checkpoint_min=k)
            fits.add(model.fit_id or "unidentified")
            examples += _examples(board, projected, race.final, k, model.bands)
            for rule in measured:
                tickets = rule.pick(projected, race)
                if tickets is None or not tickets.combinations or tickets.pool not in paid:
                    continue
                settled = spread_scan._settle(tickets, paid)
                bets[(rule.rule_id, k)].append(
                    (race.meeting_id, settled.cost, settled.ret, tickets.n_tickets)
                )
                picks[(rule.rule_id, k)].update(
                    (race.race_id, tuple(int(h) for h in c)) for c in tickets.combinations
                )
        for rule in measured:  # pick_stability over every race, without holding every pick
            n, still = _kept(
                {k: picks.get((rule.rule_id, k), set()) for k in checkpoints}, checkpoints
            )
            based[rule.rule_id] += n
            kept.update({(rule.rule_id, k): m for k, m in still.items()})
    counts["race: scored"] = len(scored)
    rows = [
        _row(
            rule,
            k,
            bets.get((rule.rule_id, k), []),
            family_id=family_of[rule.family_id],
            seed=seed,
            n_boot=n_boot,
            level=level,
        )
        for rule in RULES.values()
        for k in checkpoints
    ]
    stability = {
        r: {k: kept[(r, k)] / based[r] if based[r] else None for k in checkpoints[1:]}
        for r in RULES
    }
    accuracy = accuracy_table(
        pd.DataFrame(
            examples,
            columns=["checkpoint_min", "pool", "band", "odds_t", "odds_projected", "odds_final"],
        )
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    digest = _spec_hash(specs)
    fingerprint = _sha256(_canonical(sorted(scored)))[:16]
    report_path = out_dir / f"predicted-final-japan-{digest[:12]}-{stamp}.md"
    if nowcast is not None:
        fit_ids = [nowcast.fit_id or "unidentified"]
        nowcast_build = f"nowcast-v0@{fit_ids[0]}"
        components = {"projector": "board.shadow_feed._projector", "nowcast": "models.v0.NowcastV0"}
        extra: dict[str, Any] = {}
    else:
        fit_ids = sorted(fits)
        nowcast_build = f"nowcast-v0-folds@{_sha256(_canonical(fit_ids))[:16]}"
        components = {
            "projector": "board.shadow_feed._projector",
            "nowcast": "models.v0.nowcast_folds.FoldNowcasts.nowcast_for",
        }
        extra = {"nowcast_fit_ids": fit_ids}
    version = {"checkpoints": checkpoints, "ticket": ticket, "fold_scheme": fold_scheme}
    text = _report(rows, stability, accuracy, counts, fit_ids, digest, seed, n_boot, **version)
    write_report(report_path, text, sources=sources)
    builds = {
        "nowcast": nowcast_build,
        "races": f"race-inputs@{fingerprint}",
        REPORT_BUILD: f"predicted-final-report@{report_path.name}",
    }
    run_ids = {}
    git_sha = _git_sha()
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}  # run, not variant
    for family_id in specs:
        for k in checkpoints:
            mine = [
                row for row in rows if row["family_id"] == family_id and row["checkpoint_min"] == k
            ]
            record = _record(
                family_id,
                k,
                mine,
                stability,
                builds,
                git_sha,
                sources,
                level,
                components=components,
                extra=extra,
                **version,
            )
            run_ids[f"{family_id}@T-{k}"] = registry.append(replace(record, notes=notes))
    return StudyResult(rows, stability, accuracy, report_path, run_ids, dict(counts))


def _record(
    family_id: str,
    k: int,
    rows: list[dict],
    stability: Mapping[str, Mapping[int, float | None]],
    builds: dict[str, str],
    git_sha: str,
    sources: tuple[str, ...],
    level: float,
    *,
    checkpoints: tuple[int, ...],
    ticket: int,
    fold_scheme: str,
    components: dict[str, str],
    extra: Mapping[str, Any],
) -> RunRecord:
    first = checkpoints[0]
    metrics = []
    for row in rows:
        rule_id = row["rule_id"]
        if row["return_per_100"] is not None:
            n = row["n_bets"]
            metrics += [
                FoldMetric(
                    DEVELOPMENT,
                    f"return_per_100[{rule_id}]",
                    row["return_per_100"],
                    row["ci_lo"],
                    row["ci_hi"],
                    n,
                ),
                FoldMetric(DEVELOPMENT, f"n_meetings[{rule_id}]", row["n_meetings"], None, None, n),
                FoldMetric(DEVELOPMENT, f"n_tickets[{rule_id}]", row["n_tickets"], None, None, n),
                FoldMetric(DEVELOPMENT, f"staked_yen[{rule_id}]", row["staked_yen"], None, None, n),
            ]
        share = stability[rule_id].get(k) if k != first else None
        if share is not None:
            name = f"stability_from_t{first}[{rule_id}]"
            metrics.append(FoldMetric(DEVELOPMENT, name, share, None, None, 0))
    rules = {
        row["rule_id"]: {
            "pool": row["pool"],
            "ticket": row["ticket"],
            "unmeasured": RULES[row["rule_id"]].unmeasured,
        }
        for row in rows
    }
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=family_id,
        variant=selection_label(k),
        ticket=ticket,
        git_sha=git_sha,
        data_builds=dict(builds),
        sources=tuple(sources),
        fold_scheme=fold_scheme,
        components=dict(components),
        params={
            "checkpoint_min": k,
            "selection": selection_label(k),
            "stake_yen": STAKE,
            "ci_level": level,
            "rules": rules,
            **extra,
        },
        metrics=tuple(metrics),
        status="scored" if any(row["return_per_100"] is not None for row in rows) else "failed",
    )


# --------------------------------------------------------------------------- the report


def _num(value: float | None, digits: int = 1) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _report(
    rows,
    stability,
    accuracy,
    counts,
    fit_ids,
    digest,
    seed,
    n_boot,
    *,
    checkpoints,
    ticket,
    fold_scheme,
) -> str:
    measured = [r for r in rows if r["return_per_100"] is not None]
    rerun = ticket != TICKET
    first, later = checkpoints[0], checkpoints[1:]
    if rerun:
        title = f"Japan, #{ticket}: #{TICKET} re-run on walk-forward fold nowcasts"
        fits = f"fold scheme `{fold_scheme}`; {len(fit_ids)} fold nowcast fits (ids on the records)"
        board = "its walk-forward fold's predicted final board"
        scope = [
            f"Each race is projected with its own fold's fit of the {V2_NOWCAST_VARIANT} nowcast. "
            "Only races in a fitted fold's test window (2020-Q1 on) are scored, so there are "
            f"fewer than in #{TICKET}'s in-sample run, whose rows stay on record beside these. The "
            "checkpoint boards are the JRA-VAN history boards at stamp + lag, none post-close.",
            "",
        ]
        alternatives = [
            f"One shared nowcast (#{TICKET}'s): it was fitted on the days it scored. The reform "
            f"variant: the frozen spec names {V2_NOWCAST_VARIANT} (D10 as amended, #804).",
            "",
        ]
    else:
        title, fits = f"Japan, #{TICKET}", f"nowcast fit `{fit_ids[0]}`"
        board, scope, alternatives = "the nowcast's predicted final board", [], []
    lines = [
        f"# Predicted-final re-measure of the rule families ({title})",
        "",
        "Private: built on JRA-VAN (D21). Never commit this file.",
        "",
        f"- spec hash `{digest}`; {fits}; seed {seed}, {n_boot} bootstrap replicates",
        *(f"- {name}: {value}" for name, value in sorted(counts.items())),
        "",
        "## Hypothesis",
        "",
        f"Some pre-registered rule, read on {board} at {_checkpoint_text(checkpoints)}, returns "
        "more than its stake at the real final dividends. The null (none does) is the starting "
        "point.",
        "",
        "## Variants tried",
        "",
        *scope,
        f"{len(RULES)} rules x {len(checkpoints)} checkpoints = {len(rows)} rows, {len(measured)} "
        "with a bet; every row, failures and unmeasured rules included:",
        "",
        "| Rule | Family | T-k | Bets | Tickets | Meetings | Staked | Returned | Per 100 | CI | "
        "Note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        ci = "—" if r["ci_lo"] is None else f"[{_num(r['ci_lo'])}, {_num(r['ci_hi'])}]"
        lines.append(
            f"| `{r['rule_id']}` | {r['family_id']} | {r['checkpoint_min']} | {r['n_bets']} | "
            f"{r['n_tickets']} | {r['n_meetings']} | {r['staked_yen']:.0f} | "
            f"{r['returned_yen']:.0f} | {_num(r['return_per_100'])} | {ci} | {r['note'] or ''} |"
        )
    lines += [
        "",
        "## Pick stability",
        "",
        f"Share of the T-{first} picks (race, combination) still picked at "
        f"{' and at '.join(f'T-{k}' for k in later)}.",
        "",
        f"| Rule | {' | '.join(f'T-{first} to T-{k}' for k in later)} |",
        f"| --- | {' | '.join('---' for _ in later)} |",
        *(
            f"| `{rule}` | {' | '.join(_num(s[k], 3) for k in later)} |"
            for rule, s in stability.items()
            if later and s[later[0]] is not None
        ),
        "",
        "## Nowcast accuracy",
        "",
        "Mean absolute log error of the projected against the final price, and of the random walk "
        "(the T-k price itself), by checkpoint, pool and band of the T-k price.",
        "",
        "| T-k | Pool | Band | n | Projected | Random walk |",
        "| --- | --- | --- | --- | --- | --- |",
        *(
            f"| {a['checkpoint_min']} | {a['pool']} | {a['band']} | {a['n']} | "
            f"{_num(a['log_error'], 4)} | {_num(a['log_error_rw'], 4)} |"
            for a in accuracy.to_dict("records")
        ),
        "",
        "## Alternatives rejected and why",
        "",
        *alternatives,
        "Carrying the T-k exotic boards forward as a predicted final: it is not one, so rules "
        f"that read them are unmeasured ('{NOT_PROJECTED}'). See the frozen spec's left_out.",
        "",
        "## What this rules out",
        "",
        "Read the rows above against the null; nothing is adopted or rejected (D19).",
        "",
        "## Leaderboard rows",
        "",
        "One row per rule x checkpoint, selection predicted_final@T-k, withheld (D21).",
        "",
        "## Follow-ups filed",
        "",
        "None from this run.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

predicted_final_app = typer.Typer(
    no_args_is_help=True, help="#713: the rule families on the nowcast's predicted final board."
)


@predicted_final_app.command("freeze")
def freeze_command(
    v2: bool = typer.Option(False, "--v2", help="The #798 re-run's families instead of #713's."),
) -> None:
    """Freeze every family's spec in the japan registry (irreversible; again is a no-op)."""
    registry = default_registry(COUNTRY)
    specs = family_specs(**V2) if v2 else family_specs()
    for family_id, spec in specs.items():
        typer.echo(f"frozen {family_id} {registry.freeze_family(family_id, spec)}")
    typer.echo(f"spec_hash={_spec_hash(specs)}")


@predicted_final_app.command("run")
def run_command(
    v2: bool = typer.Option(False, "--v2", help="The #798 re-run (the only run this command has)."),
) -> None:
    """Run #798's re-run over the JRA-VAN day files and the logged development days they lack,
    recording one run per (family, checkpoint) in the japan registry and writing the private
    report; `freeze --v2` first. #713's in-sample run is on record and is not run again."""
    from horsetrack.countries.japan.board.snapshot import BoardLagUnknown
    from horsetrack.countries.japan.research.predicted_final_inputs import run_v2

    if not v2:
        typer.echo("only the #798 re-run runs here: pass --v2", err=True)
        raise typer.Exit(2)
    try:
        result, inputs = run_v2()
    except (FamilyNotFrozen, BoardLagUnknown, FileNotFoundError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    for name, value in sorted({**inputs, **result.counts}.items()):
        typer.echo(f"{name}: {value}")
    typer.echo(f"records={len(result.run_ids)} report={result.report_path}")
