"""The co-placer (E15) refinement family, pre-registered (#1028; epic #1022).

E15 is Place on the Win ranks 2 and 3 behind a favourite at or under 1.5 (#83's step 2, #713 and
#798's rule `e15:PLACE:ranks2-3:fav-le1.5`). `GRID` refines it over the favourite threshold, the
ranks bought and a stack filter k; plain E15 is `CoplacerSpec(1.5, (2, 3), None)` and `pick` picks
on it exactly what #798's rule picks. `pick` ranks the Win board by ascending price (ties to the
lower horse number), fires when the favourite is at or under fav_max and every rank of the spec is
priced, and buys one Place ticket on each; with k, a runner stays only when its model Place chance
is at least k x the crowd's.

`run_study` (family `FAMILY`, rows `predicted_final@T-k`): #798's races at T-11 and T-6, each
board projected by its own fold's nowcast (`predicted_final.project_board`). The crowd's Place
chances are `plans.crowd_chances` on the projection, the model's `plans.model_chances` of the
frozen stack's out-of-fold p (`<stem>-t<k>`), both with the fold's ordering fit. Every ticket stakes
100 yen at the final Place dividends as #713 settles them (`spread_scan._settle`, refunds the stake
back); a race without a Place dividend row is no bet. The k-None variants need no p and no
ordering, so they bet every race #798's E15 bets; a filtered variant and its placebo twin (the
stack's p shuffled within the race) bet only where the filter can be read. Each real variant but
plain E15 is paired with plain E15 on the races plain E15 bet (`member_filter.paired_gain`).

`run_10am` (family `FAMILY_10AM`, rows `decision_time`): the k-None grid on JRDB's 10am Win board
(`studies.jrdb_board.board_10am`, #84's reader, at each race's decision time and the latest of
#84's release lags), settled at the final Place dividends as #84 settles them (a refund row or a
runner the store marks scratched pays the stake back). Its selection reads the 10am figures alone.

Both refuse (`FamilyNotFrozen`) before they read anything unless their family is frozen with its
spec (`freeze`: the main family on the stack whose live fit current.json's "ensemble" entry
names), refuse an out_dir inside the repository, drop holdout days (the holdout is never opened),
append one licensed record per variant (a no-bet variant a failed record; a run that breaks after
the freeze one failed 'run' record), write a private report through `write_report` and the bet
ledger (#1023) under `$HORSETRACK_DATA_DIR/reports/ledgers`. `leaderboard_backfill` reads each
record as one row and each pairing as a descriptive row '<option>/vs-plain-e15'.

`horsetrack japan coplacer-refine freeze|run|run-10am`. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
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
from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.board.snapshot import RaceBoard, load_decision_grid
from horsetrack.countries.japan.models.v0.loader import current_pointer
from horsetrack.countries.japan.models.v0.nowcast import NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.research import bet_ledger, plans_run, spread_scan
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain
from horsetrack.countries.japan.studies import jrdb_board
from horsetrack.countries.japan.studies.board_vs_final import release_lags

COUNTRY, TICKET, HYPOTHESIS_ID, STUDY = "japan", 1028, "P1028", "coplacer-refine"
FAMILY = "japan-coplacer-refine-v1"
FAMILY_10AM = "japan-coplacer-refine-10am-v1"
CHECKPOINTS = (11, 6)
SOURCES = pf.SOURCES  # JRA-VAN boards and dividends, our logged days
SOURCES_10AM = jrdb_board.SOURCES  # JRDB's 10am board, the store's dividends and runners
FOLD_SCHEME = pf.V2_FOLD_SCHEME
FOLD_SCHEME_10AM = jrdb_board.SCHEME
POOL = "PLACE"
STAKE = float(pf.STAKE)
DEFAULT_SEED, DEFAULT_N_BOOT = 20261201, 1000
E15_RULE = "e15:PLACE:ranks2-3:fav-le1.5"
FAV_MAXES = (1.3, 1.4, 1.5, 1.6, 1.8, 2.0)
RANK_SETS = ((2, 3), (2, 3, 4), (2,), (3,))
KS = (None, 1.0, 1.1, 1.25)
PAIRING = "vs-plain-e15"
PLACEBO = "placebo: the stack's p shuffled among the runners of each race"
NO_BET = "no bet"
TEN_AM_LAG_MIN = max(release_lags(jrdb_board.CONFIG["board"]))  # #84's latest release
TEN_AM_TZ = jrdb_board.CONFIG["board"]["tz"]


class FamilyNotFrozen(pf.FamilyNotFrozen):
    """The family is not frozen with its spec: nothing was read or written."""


# --------------------------------------------------------------------------- the grid and pick


@dataclass(frozen=True)
class CoplacerSpec:
    """One variant: the favourite's price at or under `fav_max`, Place on the Win `ranks`, and
    with `k` a runner kept only at model Place chance >= k x the crowd's."""

    fav_max: float
    ranks: tuple[int, ...]
    k: float | None

    def __post_init__(self) -> None:
        ranks = tuple(int(r) for r in self.ranks)
        if not ranks or min(ranks) < 1 or len(set(ranks)) != len(ranks):
            raise ValueError(f"ranks must be distinct ranks of at least 1, got {self.ranks!r}")
        if self.k is not None and not self.k > 0:
            raise ValueError(f"k must be None or positive, got {self.k!r}")
        object.__setattr__(self, "ranks", ranks)


GRID: tuple[CoplacerSpec, ...] = tuple(
    CoplacerSpec(f, r, k) for f in FAV_MAXES for r in RANK_SETS for k in KS
)
PLAIN = CoplacerSpec(1.5, (2, 3), None)
UNFILTERED = tuple(s for s in GRID if s.k is None)


def _choose(
    spec: CoplacerSpec,
    win: Mapping[int, float],
    model: Mapping[tuple, float] | None,
    crowd: Mapping[tuple, float] | None,
) -> tuple[int, ...]:
    ranked = sorted(win, key=lambda h: (win[h], h))
    if not ranked or win[ranked[0]] > spec.fav_max or max(spec.ranks) > len(ranked):
        return ()
    chosen = [int(ranked[r - 1]) for r in spec.ranks]
    if spec.k is not None:
        model, crowd = model or {}, crowd or {}
        chosen = [
            h
            for h in chosen
            if (h,) in model and (h,) in crowd and model[(h,)] >= spec.k * crowd[(h,)]
        ]
    return tuple(sorted(chosen))


def pick(
    spec: CoplacerSpec,
    board: RaceBoard,
    *,
    model_place: Mapping[tuple, float] | None = None,
    crowd_place: Mapping[tuple, float] | None = None,
) -> TicketSet | None:
    """The Place tickets `spec` buys on `board` (module docstring); None when it buys nothing.
    The chances are keyed `{(h,): chance}` as `plans.model_chances` and `crowd_chances` key them
    and are read only when `spec.k` is set."""
    chosen = _choose(spec, board.win, model_place, crowd_place)
    return TicketSet(POOL, tuple((h,) for h in chosen)) if chosen else None


def _name(spec: CoplacerSpec) -> str:
    k = "-" if spec.k is None else f"{spec.k:g}"
    return f"fav{spec.fav_max:g}|ranks{'-'.join(str(r) for r in spec.ranks)}|k{k}"


def variant_id(spec: CoplacerSpec, checkpoint: int | None, *, placebo: bool = False) -> str:
    """'fav<x>|ranks<r>|k<k>@T-<k>' ('@10am' for the 10am family), 'placebo:' before a twin."""
    base = f"{_name(spec)}@{'10am' if checkpoint is None else f'T-{checkpoint}'}"
    return f"placebo:{base}" if placebo else base


def rule_text(spec: CoplacerSpec, *, board: str, placebo: bool = False) -> str:
    ranks = ", ".join(str(r) for r in spec.ranks)
    text = (
        f"Place ¥100 on Win rank(s) {ranks} of {board} behind a favourite at or under "
        f"{spec.fav_max:g}"
    )
    if spec.k is not None:
        text += f", each kept at model Place chance >= {spec.k:g} x the crowd's"
    return f"placebo, the stack's p shuffled within the race: {text}" if placebo else text


# --------------------------------------------------------------------------- the pre-registration


def _grid_spec(grid: Iterable[CoplacerSpec]) -> list[dict]:
    return [{"fav_max": s.fav_max, "ranks": list(s.ranks), "k": s.k} for s in grid]


def _plain(spec: dict) -> dict:
    return json.loads(json.dumps(spec))  # tuples to lists: what the registry stores


def family_spec(stack: str) -> dict:
    """The main family's plain-JSON spec on the stack whose member stem is `stack` (its export's
    members `<stack>-t11` and `<stack>-t6`), frozen before any scored read."""
    if not isinstance(stack, str) or not stack.strip() or "/" in stack:
        raise ValueError(f"the stack must be a member stem, got {stack!r}")
    return _plain(
        {
            "family_id": FAMILY,
            "study": STUDY,
            "ticket": TICKET,
            "hypothesis_id": HYPOTHESIS_ID,
            "sources": list(SOURCES),
            "hypothesis": "some refinement of E15 (its favourite threshold, its ranks or a stack "
            "filter k), read on its walk-forward fold's predicted final board at T-11 or T-6, "
            "returns more than its stake at the real final Place dividends, and more than plain "
            "E15 on the races plain E15 bets, beyond the same filter on a shuffled p; the null, "
            "the starting point: no variant beats the takeout or plain E15",
            "grid": _grid_spec(GRID),
            "plain_e15": {
                "variant": _grid_spec([PLAIN])[0],
                "equals": f"#798's rule {E15_RULE} (predicted_final._e15): the same picks on "
                "every board",
            },
            "pick": "the projected Win board's runners by ascending price, ties to the lower "
            "horse number; fires when the favourite is at or under fav_max and every rank of "
            "ranks is priced; one Place ticket per rank; with k a runner stays only when both its "
            "model and its crowd Place chance exist and model >= k x crowd",
            "stack": {
                "member": stack,
                "rows": [f"{stack}-t{k}" for k in CHECKPOINTS],
                "chosen": "the export of the family whose live fit current.json's 'ensemble' "
                "entry names at freeze (the fit file's 'member'); a later pointer does not move "
                "this family: a rerun on another stack is a new family",
                "read": "plans_run.load_stack: features/japan/members/<member>-t<k>.parquet "
                "numbered from processed/jravan/runners.parquet; only <member>-t<k> at T-k",
                "out_of_fold": "every stack row of a race read has member_fold and a "
                "member_train_end before the race day, else the run is refused "
                "(stacking.InvalidProvenance)",
                "runners": "the stack's p (finite, positive) of the runners on the T-k board, "
                "renormalised by shadow_values.model_probabilities",
            },
            "chances": {
                "model": "plans.model_chances('PLACE', p, ordering, starters=priced plus "
                "scratched on the T-k board, brackets=the race's)",
                "crowd": "plans.crowd_chances('PLACE', projected board, ordering): the ordering "
                "on the projected Win q, the places for the field at the start of sales",
                "ordering": "OrderingFolds.for_date of #797's per-fold fits "
                "(plans_run.load_ordering_folds: the manifest created last), never the in-sample "
                "fit behind current.json",
            },
            "nowcast": {
                "variant": pf.V2_NOWCAST_VARIANT,
                "per_race": "FoldNowcasts.nowcast_for: the fit of the fold whose test window "
                "holds the race day",
            },
            "projection": "predicted_final.project_board of the board named T-k with the race's "
            "fold fit (#798's)",
            "checkpoints_min": list(CHECKPOINTS),
            "selection_labels": [pf.selection_label(k) for k in CHECKPOINTS],
            "races": "#798's: predicted_final_inputs.race_inputs over v2_day_files from the "
            "first nowcast fold's test start (the JRA-VAN day file, else a logged day's), under "
            "the lag file; a race is scored when its fold has a nowcast fit (KeyError: not "
            "scored) and it has a PLACE dividends row (else no bet)",
            "filter_universe": "a variant with k and its placebo twin are read at T-k only on "
            "races whose fold has an ordering fit (KeyError: not read) and where the stack has "
            "p for a runner on the T-k board; elsewhere they make no bet. The k-None variants "
            "read neither, so plain E15 bets every race #798's E15 rule bets",
            "fold_scheme": FOLD_SCHEME,
            "folds": asdict(load_country_scheme(COUNTRY)),
            "stake_yen_per_ticket": STAKE,
            "settlement": "each Place ticket returns its paying dividends row per 100 yen, its "
            "stake on an is_refund row, else 0 (spread_scan._settle, as #713)",
            "metrics": {
                "return_per_100": "100 x returned / staked over the variant's bets; none "
                "without a bet (an unmeasured row, a failed record)",
                "n_bets": "races bought; n_tickets their tickets; n_meetings their meetings",
                "ci": "D7 meeting bootstrap (predicted_final._bootstrap): one-sided, none under "
                "two meetings",
                "level": pf._level(),
                "run_of_record": {"seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT},
            },
            "pairing": "each real variant but plain E15 against plain E15 at the same "
            "checkpoint, on the races plain E15 bet (for a variant with k those where its filter "
            "was read, #716's convention): 100 x returned / staked of the variant's bets there "
            "less plain E15's over all of them, one meeting bootstrap for both sides "
            "(member_filter.paired_gain); none when the variant staked nothing there",
            "placebo": "every variant with k again with the stack's p permuted among the T-k "
            "runners of each race (plans_run._shuffled: numpy default_rng([seed, first 8 bytes "
            "of sha256(race_id), k])); kind comparator, no pairing; a k-None variant reads no p "
            "and has no twin",
            "ledger": f"every ticket of every variant and twin, #1023's columns "
            f"{list(bet_ledger.LEDGER_COLUMNS)}, at reports/ledgers/<family_id>-<spec_hash[:12]>"
            ".parquet under the data directory; option_id '<family>/<variant>', checkpoint k",
            "holdout": "is_holdout_day days are dropped before their fold is asked; "
            "LockedHoldout is never opened",
            "failures": "a variant without a bet is a failed record and an unmeasured row; a run "
            "that breaks after the freeze appends one failed record 'run'",
            "leaderboard": "one row per variant x checkpoint '<family>/<variant>', placebo twins "
            "as comparators, selection predicted_final@T-k, withheld (D21); one descriptive row "
            f"per pairing '<variant>/{PAIRING}'",
            "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
        }
    )


def family_spec_10am() -> dict:
    """The 10am family's plain-JSON spec: the k-None grid on JRDB's 10am Win board."""
    grid = load_decision_grid()
    return _plain(
        {
            "family_id": FAMILY_10AM,
            "study": STUDY,
            "ticket": TICKET,
            "hypothesis_id": HYPOTHESIS_ID,
            "sources": list(SOURCES_10AM),
            "hypothesis": "some refinement of E15 (its favourite threshold or its ranks), "
            "selected on JRDB's 10am Win board at the decision time, returns more than its stake "
            "at the real final Place dividends, and more than plain E15 on the races plain E15 "
            "bets; the null, the starting point: none beats the takeout or plain E15",
            "grid": _grid_spec(UNFILTERED),
            "plain_e15": _grid_spec([PLAIN])[0],
            "pick": "the main family's pick on the 10am Win board (no stack filter): runners by "
            "ascending 10am price, ties to the lower horse number; a runner without a 10am "
            "figure is not on the board",
            "board": {
                "reader": "studies.jrdb_board.board_10am (#84's reader, unchanged) on "
                "jrdb_post_race's key columns and sed_win_odds_10am and sed_place_odds_10am only",
                "release": f"race_date 10:00 on the {TEN_AM_TZ} clock + release_lag_min",
                "release_lag_min": TEN_AM_LAG_MIN,
                "release_rule": "the latest of #84's release lags (config/jrdb_board.yaml "
                "release_lags_min): one lag, not a lag grid; a runner released after the race's "
                "decision time is not on its board",
                "decision_time": f"jrdb_board.decision_times: races.post_utc minus D2's primary "
                f"{grid.primary} minutes (config/decision.yaml); a race without one has no board",
                "never": "SED's final columns (sed_win_odds, sed_place_odds_low), "
                "runners.win_odds, TYB, KYI or any final-odds table",
            },
            "races": "development race days of the price era as #84 reads them (status 'run'), "
            "holdout days dropped before anything is read; a race is bet when its 10am board "
            "prices a runner by its decision time and it has a PLACE dividends row",
            "fold_scheme": FOLD_SCHEME_10AM,
            "stake_yen_per_ticket": STAKE,
            "settlement": "jrdb_board.settle_place (#84's): the PLACE dividend per 100 yen, 0 "
            "unplaced, the stake back on a refund row or a runner the store marks scratched",
            "metrics": {
                "return_per_100": "100 x returned / staked over the variant's bets",
                "ci": "D7 meeting bootstrap (predicted_final._bootstrap), one-sided",
                "level": pf._level(),
                "run_of_record": {"seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT},
            },
            "pairing": "each variant but plain E15 against plain E15 at 10am on the races plain "
            "E15 bet (member_filter.paired_gain)",
            "ledger": "#1023's columns, checkpoint the decision time's minutes before the post "
            f"({grid.primary}); option_id '<family>/<variant>'",
            "holdout": "is_holdout_day days dropped before anything is read; LockedHoldout is "
            "never opened",
            "leaderboard": "one row per variant '<family>/<variant>', selection decision_time, "
            f"withheld (D21); one descriptive row per pairing '<variant>/{PAIRING}'",
            "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
        }
    )


def live_stack() -> str:
    """The member stem of the stack whose live fit current.json's "ensemble" entry names."""
    pointer = current_pointer()
    current = json.loads(pointer.read_text(encoding="utf-8"))
    entry = current.get("ensemble") if isinstance(current, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("fit"), str):
        raise ValueError(f"{pointer} has no 'ensemble' entry naming a live fit")
    fit = json.loads((pointer.parent / Path(entry["fit"]).name).read_text(encoding="utf-8"))
    member = fit.get("member") if isinstance(fit, dict) else None
    if not isinstance(member, str) or not member.strip():
        raise ValueError(f"the live fit {entry['fit']} names no member")
    return member


def freeze(registry: Registry) -> dict[str, str]:
    """Freeze both families (the main one on `live_stack()`); their spec hashes by family."""
    stack = live_stack()
    return {
        FAMILY: registry.freeze_family(FAMILY, family_spec(stack)),
        FAMILY_10AM: registry.freeze_family(FAMILY_10AM, family_spec_10am()),
    }


def frozen_stack(registry: Registry) -> str:
    """The stack the main family's frozen spec names; FamilyNotFrozen unless it is frozen with
    exactly `family_spec` of that stack."""
    spec = registry.frozen_spec(FAMILY)
    named = spec.get("stack") if isinstance(spec, dict) else None
    stack = named.get("member") if isinstance(named, dict) else None
    try:
        same = registry.frozen_spec_hash(FAMILY) == _spec_hash(family_spec(stack))
    except ValueError:
        same = False
    if not same:
        raise FamilyNotFrozen(
            f"{FAMILY} is not frozen with its spec: run `horsetrack japan coplacer-refine freeze` "
            "first; nothing was read"
        )
    return stack


def _check_frozen_10am(registry: Registry) -> str:
    held = registry.frozen_spec_hash(FAMILY_10AM)
    if held is None or held != _spec_hash(family_spec_10am()):
        raise FamilyNotFrozen(
            f"{FAMILY_10AM} is not frozen with its spec: run `horsetrack japan coplacer-refine "
            "freeze` first; nothing was read"
        )
    return held


def _refuse_repo(out_dir: Path | str) -> Path:
    out_dir = Path(out_dir)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository; write under the data dir")
    return out_dir


# --------------------------------------------------------------------------- the tally


@dataclass
class _Tally:
    """Each (spec, checkpoint, placebo)'s bets (meeting, staked, returned, tickets), each (spec,
    checkpoint)'s paired races (meeting, plain staked, plain returned, staked, returned), counts."""

    bets: dict[tuple, list[tuple]] = field(default_factory=lambda: defaultdict(list))
    paired: dict[tuple, list[tuple]] = field(default_factory=lambda: defaultdict(list))
    counts: Counter = field(default_factory=Counter)
    scored: set[str] = field(default_factory=set)
    nowcast_fits: set[str] = field(default_factory=set)
    ordering_fits: set[str] = field(default_factory=set)
    used_p: Any = field(default_factory=hashlib.sha256)


def _settle_race(
    tally: _Tally,
    race_key: tuple[str, date, str],
    checkpoint: int | None,
    picks: Mapping[tuple[CoplacerSpec, bool], tuple[int, ...]],
    paid_one: Callable[[int], float],
    *,
    family_id: str,
    ledger_k: int,
    readable: Callable[[CoplacerSpec], bool],
) -> list[tuple]:
    """Settle one race's picks at one checkpoint into `tally`; its ledger rows."""
    race_id, race_date, meeting = race_key
    rows, settled = [], {}
    for (spec, placebo), horses in picks.items():
        if not horses:
            continue
        paid = [float(paid_one(h)) for h in horses]
        settled[(spec, placebo)] = (STAKE * len(horses), math.fsum(paid))
        tally.bets[(spec, checkpoint, placebo)].append(
            (meeting, STAKE * len(horses), math.fsum(paid), len(horses))
        )
        option = f"{family_id}/{variant_id(spec, checkpoint, placebo=placebo)}"
        for h, value in zip(horses, paid, strict=True):
            row = (race_id, race_date, meeting, ledger_k, POOL, str(h), STAKE, value, placebo)
            rows.append((family_id, option, *row))
    plain = settled.get((PLAIN, False))
    if plain is not None:
        for spec in GRID if checkpoint is not None else UNFILTERED:
            if spec != PLAIN and readable(spec):
                cost, ret = settled.get((spec, False), (0.0, 0.0))
                tally.paired[(spec, checkpoint)].append((meeting, *plain, cost, ret))
    return rows


def _score(
    races: Iterable[pf.RaceInput],
    stack: Mapping[str, list[tuple]],
    stem: str,
    *,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    seed: int,
    ledger: Callable[[pd.DataFrame], Any],
) -> _Tally:
    tally = _Tally()
    counts = tally.counts
    for race in races:
        if is_holdout_day(COUNTRY, race.race_date):
            counts["race: holdout day, dropped"] += 1
            continue
        own = stack.get(race.race_id, [])
        plans_run._check_out_of_fold(race, own, stem)
        try:
            nowcast = nowcast_for(race.race_date)
        except KeyError:
            counts[pf.NO_FOLD] += 1
            continue
        try:
            ordering = ordering_for(race.race_date)
        except KeyError:
            ordering = None
            counts["race: no ordering fit for its fold, filter not read"] += 1
        paid = spread_scan._paid(race.paid.loc[race.paid["race_id"].to_numpy() == race.race_id])
        if POOL not in paid:
            counts["race: no Place dividend row, no bet"] += 1
            continue
        tally.scored.add(race.race_id)

        def paid_one(h: int, paid=paid) -> float:
            return float(spread_scan._settle(TicketSet(POOL, ((h,),)), paid).ret)

        rows: list[tuple] = []
        for k in CHECKPOINTS:
            board = race.boards.get(k)
            if board is None:
                counts[f"race: no board at T-{k}"] += 1
                continue
            projected = pf.project_board(board, nowcast=nowcast, checkpoint_min=k)
            tally.nowcast_fits.add(nowcast.fit_id or "unidentified")
            p = {
                h: v
                for kk, h, v, _, _ in own
                if kk == k and h in board.win and math.isfinite(v) and v > 0
            }
            readable = ordering is not None and bool(p)
            model = crowd = twin = None
            if readable:
                tally.ordering_fits.add(ordering.fit_id)
                tally.used_p.update(
                    _canonical(
                        [race.race_id, k, sorted([h, repr(v)] for h, v in p.items())]
                    ).encode()
                )
                drawn = len(set(board.win) | set(board.scratched))
                crowd = plans.crowd_chances(POOL, projected, ordering)
                model = plans.model_chances(
                    POOL, p, ordering, starters=drawn, brackets=race.brackets
                )
                shuffled = plans_run._shuffled(p, seed=seed, race_id=race.race_id, k=k)
                twin = plans.model_chances(
                    POOL, shuffled, ordering, starters=drawn, brackets=race.brackets
                )
            elif not p:
                counts[f"race: no stack p at T-{k}, filter not read"] += 1
            picks = {}
            for spec in GRID:
                if spec.k is None:
                    picks[(spec, False)] = _choose(spec, projected.win, None, None)
                elif readable:
                    picks[(spec, False)] = _choose(spec, projected.win, model, crowd)
                    picks[(spec, True)] = _choose(spec, projected.win, twin, crowd)
            rows += _settle_race(
                tally,
                (race.race_id, race.race_date, race.meeting_id),
                k,
                picks,
                paid_one,
                family_id=FAMILY,
                ledger_k=k,
                readable=lambda s, readable=readable: s.k is None or readable,
            )
        if rows:
            ledger(pd.DataFrame(rows, columns=list(bet_ledger.LEDGER_COLUMNS)))
    counts["race: scored"] = len(tally.scored)
    return tally


# --------------------------------------------------------------------------- rows and records


def _row(tally: _Tally, spec: CoplacerSpec, k: int | None, placebo: bool, **boot) -> dict:
    bets = tally.bets.get((spec, k, placebo), [])
    by_meeting: dict[str, list[float]] = {}
    for meeting, cost, ret, _ in bets:
        acc = by_meeting.setdefault(meeting, [0.0, 0.0])
        acc[0], acc[1] = acc[0] + cost, acc[1] + ret
    staked = float(sum(b[1] for b in bets))
    returned = float(sum(b[2] for b in bets))
    lo, hi = pf._bootstrap(by_meeting, **boot)
    gain = Gain(None, None, None)
    paired = tally.paired.get((spec, k), [])
    if not placebo and spec != PLAIN:
        gain = paired_gain(paired, **boot)
    return {
        "spec": spec,
        "variant": variant_id(spec, k, placebo=placebo),
        "checkpoint_min": k,
        "placebo": placebo,
        "n_bets": len(bets),
        "n_tickets": int(sum(b[3] for b in bets)),
        "n_meetings": len(by_meeting),
        "staked_yen": staked,
        "returned_yen": returned,
        "return_per_100": 100.0 * returned / staked if staked > 0 else None,
        "ci_lo": lo,
        "ci_hi": hi,
        "gain": gain.gain,
        "gain_lo": gain.lo,
        "gain_hi": gain.hi,
        "n_paired": len(paired) if gain.gain is not None else 0,
    }


def _metrics(row: Mapping[str, Any]) -> tuple[FoldMetric, ...]:
    n = row["n_bets"]
    out = []
    if row["return_per_100"] is not None:
        value, lo, hi = row["return_per_100"], row["ci_lo"], row["ci_hi"]
        out.append(FoldMetric(pf.DEVELOPMENT, "return_per_100", value, lo, hi, n))
        out += [
            FoldMetric(pf.DEVELOPMENT, name, float(row[name]), None, None, n)
            for name in ("n_meetings", "n_tickets", "staked_yen", "returned_yen")
        ]
    if row["gain"] is not None:
        gain, lo, hi = row["gain"], row["gain_lo"], row["gain_hi"]
        out.append(FoldMetric(pf.DEVELOPMENT, "gain_per_100", gain, lo, hi, row["n_paired"]))
    return tuple(out)


def _record(row, *, family_id, board, params, builds, sources, fold_scheme, components, notes):
    spec: CoplacerSpec = row["spec"]
    placebo = row["placebo"]
    note = PLACEBO if placebo else None
    fields = {
        "fav_max": spec.fav_max,
        "ranks": list(spec.ranks),
        "k": spec.k,
        "placebo": placebo,
        "pool": POOL,
        "kind": "comparator" if placebo else "rule",
        "rule": rule_text(spec, board=board, placebo=placebo),
        "stake_yen": STAKE,
        **({"note": note} if note else {}),
        **params,
    }
    if not placebo and spec != PLAIN:
        fields["pairing"] = {
            "against": variant_id(PLAIN, row["checkpoint_min"]),
            "rule": f"{rule_text(spec, board=board)}, less plain E15's return per ¥100 on the "
            "races plain E15 bet",
            "races": "the races plain E15 bet"
            + (", where the filter was read" if spec.k is not None else ""),
        }
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=family_id,
        variant=row["variant"],
        ticket=TICKET,
        git_sha=_git_sha() or "unknown",
        data_builds=dict(builds),
        sources=tuple(sources),
        fold_scheme=fold_scheme,
        components=dict(components),
        params=fields,
        metrics=_metrics(row),
        status="scored" if row["return_per_100"] is not None else "failed",
        notes=dict(notes),
    )


def _failed(registry: Registry, family_id: str, sources, fold_scheme: str, error: str) -> None:
    """One failed record 'run' for a run that broke after the freeze check."""
    registry.append(
        RunRecord(
            hypothesis_id=HYPOTHESIS_ID,
            family_id=family_id,
            variant="run",
            ticket=TICKET,
            git_sha=_git_sha() or "unknown",
            data_builds={},
            sources=tuple(sources),
            fold_scheme=fold_scheme,
            components={},
            params={"error": error},
            metrics=(),
            status="failed",
            notes={"run_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")},
        )
    )


@dataclass
class StudyResult:
    rows: list[dict[str, Any]]
    report_path: Path
    ledger_path: Path
    run_ids: dict[str, str]
    counts: dict[str, Any]


# --------------------------------------------------------------------------- the main run


def run_study(
    *,
    races: Iterable[pf.RaceInput],
    stack: pd.DataFrame,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    registry: Registry,
    out_dir: Path | str,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> StudyResult:
    """Score every variant at T-11 and T-6 on #798's races (module docstring)."""
    stem = frozen_stack(registry)
    out_dir = _refuse_repo(out_dir)
    spec_hash = registry.frozen_spec_hash(FAMILY)
    try:
        with bet_ledger.open_ledger(family_id=FAMILY, spec_hash=spec_hash) as writer:
            rows = plans_run._stack_rows(stack, plans_run.PlanFamily(stack=stem))
            tally = _score(
                races,
                rows,
                stem,
                nowcast_for=nowcast_for,
                ordering_for=ordering_for,
                seed=seed,
                ledger=writer.add,
            )
            result = _finish_main(tally, stem, spec_hash, registry, out_dir, seed, n_boot, writer)
    except (FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, FAMILY, SOURCES, FOLD_SCHEME, f"{type(exc).__name__}: {exc}")
        raise
    return result


def _finish_main(tally, stem, spec_hash, registry, out_dir, seed, n_boot, writer) -> StudyResult:
    boot = {"seed": seed, "n_boot": n_boot, "level": pf._level()}
    rows = [
        _row(tally, spec, k, placebo, **boot)
        for spec in GRID
        for k in CHECKPOINTS
        for placebo in ((False, True) if spec.k is not None else (False,))
    ]
    fits = {"nowcast": sorted(tally.nowcast_fits), "ordering": sorted(tally.ordering_fits)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = out_dir / f"{FAMILY}-{spec_hash[:12]}-{stamp}.md"
    counts = {**dict(tally.counts), "ledger tickets": writer.rows}
    write_report(
        report_path,
        _report(FAMILY, stem, rows, counts, fits, spec_hash, seed, n_boot, writer.path),
        sources=SOURCES,
    )
    builds = {
        "nowcast": f"nowcast-v0-folds@{_sha256(_canonical(fits['nowcast']))[:16]}",
        "ordering": f"ordering-folds@{_sha256(_canonical(fits['ordering']))[:16]}",
        "races": f"race-inputs@{_sha256(_canonical(sorted(tally.scored)))[:16]}",
        "model": f"{stem}@{tally.used_p.hexdigest()[:16]}",
        pf.REPORT_BUILD: f"coplacer-refine-report@{report_path.name}",
    }
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}
    run_ids = {}
    for row in rows:
        k = row["checkpoint_min"]
        record = _record(
            row,
            family_id=FAMILY,
            board="the projected Win board",
            params={
                "checkpoint_min": k,
                "selection": pf.selection_label(k),
                "model": f"{stem}-t{k}",
                "ci_level": boot["level"],
                "nowcast_fit_ids": fits["nowcast"],
                "ordering_fit_ids": fits["ordering"],
                "spec_hash": spec_hash,
            },
            builds=builds,
            sources=SOURCES,
            fold_scheme=FOLD_SCHEME,
            components={
                "projector": "board.shadow_feed._projector",
                "nowcast": "models.v0.nowcast_folds.FoldNowcasts.nowcast_for",
                "ordering": "models.v0.ordering.OrderingFolds.for_date",
                "chances": "betting.plans.model_chances, crowd_chances",
                "model": stem,
            },
            notes=notes,
        )
        run_ids[row["variant"]] = registry.append(record)
    return StudyResult(rows, report_path, writer.path, run_ids, counts)


def run_history(
    *,
    registry: Registry | None = None,
    out_dir: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[StudyResult, dict[str, Any]]:
    """The run of record on the local store: #798's day files, the per-fold nowcasts, #797's
    per-fold ordering fits and the frozen stack's export (plans_run's readers)."""
    from horsetrack.countries.japan.board.snapshot import load_board_lag
    from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds
    from horsetrack.countries.japan.research import predicted_final_inputs as pfi

    registry = default_registry(COUNTRY) if registry is None else registry
    stem = frozen_stack(registry)
    out_dir = paths.reports_dir() / STUDY if out_dir is None else out_dir
    _refuse_repo(out_dir)
    try:
        lag = load_board_lag()
        nowcasts = load_folds(pf.V2_NOWCAST_VARIANT)
        orderings, manifest = plans_run.load_ordering_folds()
        stack, unnumbered = plans_run.load_stack(stem)
        files, held = pfi.v2_day_files(min(fold.test_start for fold in nowcasts.folds))
    except Exception as exc:
        _failed(registry, FAMILY, SOURCES, FOLD_SCHEME, f"{type(exc).__name__}: {exc}")
        raise
    result = run_study(
        races=(race for path in files for race in pfi.race_inputs(path, lag=lag)),
        stack=stack,
        nowcast_for=nowcasts.nowcast_for,
        ordering_for=orderings.for_date,
        registry=registry,
        out_dir=out_dir,
        seed=seed,
        n_boot=n_boot,
    )
    inputs = {
        "day files": len(files),
        "holdout days left out": held,
        "ordering folds manifest": manifest,
        "stack rows without a store runner, left out": unnumbered,
    }
    return result, inputs


# --------------------------------------------------------------------------- the 10am run


def _development(frame: pd.DataFrame) -> pd.DataFrame:
    days = {v: pd.Timestamp(v).date() for v in pd.unique(frame["race_date"])}
    held = [v for v, d in days.items() if is_holdout_day(COUNTRY, d)]
    return frame.loc[~frame["race_date"].isin(held).to_numpy()] if held else frame


def read_10am() -> dict[str, pd.DataFrame]:
    """`jrdb_board.read_development`'s frames, column-scoped to what the 10am family reads: no
    SED final column and no final Win odds are read at all."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from horsetrack.core.eval.holdout import split_off
    from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START, read_store_table

    out = {}
    for name, columns in (
        ("runners", jrdb_board.RUNNER_COLUMNS),
        ("races", jrdb_board.RACE_COLUMNS),
        ("jrdb_post_race", [*jrdb_board.KEY_COLUMNS, *jrdb_board.TEN_AM_COLUMNS.values()]),
    ):
        table = read_store_table(
            name, columns=columns, start=PRICE_ERA_START, end=date.max, touches_price=True
        )
        out[name], _ = split_off(table.to_pandas(date_as_object=False), "race_date", COUNTRY)
    ids = pa.array(out["races"]["race_id"].astype(str).unique())
    dataset = ds.dataset(paths.processed_dir("jra") / "dividends.parquet", format="parquet")
    out["dividends"] = dataset.to_table(
        columns=jrdb_board.DIVIDEND_COLUMNS,
        filter=(ds.field("pool") == pa.scalar(POOL)) & ds.field("race_id").isin(ids),
    ).to_pandas()
    return out


def run_10am(
    *,
    data: Mapping[str, pd.DataFrame],
    registry: Registry,
    out_dir: Path | str,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> StudyResult:
    """The k-None grid selected on JRDB's 10am board at each race's t (module docstring)."""
    spec_hash = _check_frozen_10am(registry)
    out_dir = _refuse_repo(out_dir)
    try:
        with bet_ledger.open_ledger(family_id=FAMILY_10AM, spec_hash=spec_hash) as writer:
            tally, primary = _score_10am(data, writer.add)
            result = _finish_10am(
                tally, primary, spec_hash, registry, out_dir, seed, n_boot, writer
            )
    except (FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        _failed(registry, FAMILY_10AM, SOURCES_10AM, FOLD_SCHEME_10AM, error)
        raise
    return result


def _score_10am(data: Mapping[str, pd.DataFrame], ledger) -> tuple[_Tally, int]:
    tally, primary = _Tally(), load_decision_grid().primary
    races = _development(data["races"])
    keys = [*jrdb_board.KEY_COLUMNS, *jrdb_board.TEN_AM_COLUMNS.values()]
    post = _development(data["jrdb_post_race"][keys])
    runners = _development(data["runners"][["race_id", "race_date", "horse_no", "is_scratched"]])
    dividends = data["dividends"]
    ids = set(races["race_id"].astype(str))
    keep = dividends["race_id"].astype(str).isin(ids).to_numpy()
    if "pool" in dividends.columns:
        keep = keep & (dividends["pool"].astype(str) == POOL).to_numpy()
    paid_rows = dividends.loc[keep, jrdb_board.DIVIDEND_COLUMNS]
    tally.counts["race: holdout day, dropped"] = len(
        set(data["races"]["race_id"].astype(str)) - ids
    )
    t = jrdb_board.decision_times(races, primary)
    con = duckdb.connect(":memory:")
    try:  # the board's connection holds the keys and the two 10am columns, no final figure
        con.register("jrdb_post_race", jrdb_board._arrow(post))
        rules = {"release_lag_min": TEN_AM_LAG_MIN, "tz": TEN_AM_TZ}
        board = jrdb_board.board_10am(con, list(t.index), rules=rules, decision_utc=t)
    finally:
        con.close()
    win = board.loc[board["pool"].astype(str).to_numpy() == "WIN"]
    settled = jrdb_board.settle_place(win[["race_id", "horse_no"]], runners, paid_rows)
    value = {
        (str(r), int(h)): float(v)
        for r, h, v in zip(
            settled["race_id"], settled["horse_no"], settled["return_per_100"], strict=True
        )
    }
    card = races.assign(race_id=races["race_id"].astype(str)).set_index("race_id")
    for race_id, part in win.groupby(win["race_id"].astype(str).to_numpy(), sort=True):
        race_id = str(race_id)
        prices = dict(zip(part["horse_no"].astype(int), part["odds"].astype(float), strict=True))
        if any(math.isnan(value[(race_id, h)]) for h in prices):
            tally.counts["race: no Place dividend row, no bet"] += 1
            continue
        tally.scored.add(race_id)
        day = pd.Timestamp(card.at[race_id, "race_date"]).date()
        meeting = str(card.at[race_id, "meeting_id"])
        picks = {(spec, False): _choose(spec, prices, None, None) for spec in UNFILTERED}
        rows = _settle_race(
            tally,
            (race_id, day, meeting),
            None,
            picks,
            lambda h, race_id=race_id: value[(race_id, h)] * STAKE / 100.0,
            family_id=FAMILY_10AM,
            ledger_k=primary,
            readable=lambda s: True,
        )
        if rows:
            ledger(pd.DataFrame(rows, columns=list(bet_ledger.LEDGER_COLUMNS)))
    tally.counts["race: decision time"] = len(t)
    tally.counts["race: 10am board by its decision time"] = int(win["race_id"].nunique())
    tally.counts["race: scored"] = len(tally.scored)
    return tally, primary


def _finish_10am(tally, primary, spec_hash, registry, out_dir, seed, n_boot, writer):
    boot = {"seed": seed, "n_boot": n_boot, "level": pf._level()}
    rows = [_row(tally, spec, None, False, **boot) for spec in UNFILTERED]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = out_dir / f"{FAMILY_10AM}-{spec_hash[:12]}-{stamp}.md"
    counts = {**dict(tally.counts), "ledger tickets": writer.rows}
    text = _report(FAMILY_10AM, None, rows, counts, {}, spec_hash, seed, n_boot, writer.path)
    write_report(report_path, text, sources=SOURCES_10AM)
    builds = {
        "races": f"jrdb-10am-races@{_sha256(_canonical(sorted(tally.scored)))[:16]}",
        pf.REPORT_BUILD: f"coplacer-refine-report@{report_path.name}",
    }
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}
    run_ids = {}
    for row in rows:
        record = _record(
            row,
            family_id=FAMILY_10AM,
            board="JRDB's 10am Win board at the decision time",
            params={
                "selection": "decision_time",
                "decision_min": primary,
                "release_lag_min": TEN_AM_LAG_MIN,
                "ci_level": boot["level"],
                "spec_hash": spec_hash,
            },
            builds=builds,
            sources=SOURCES_10AM,
            fold_scheme=FOLD_SCHEME_10AM,
            components={
                "board": "studies.jrdb_board.board_10am",
                "settlement": "studies.jrdb_board.settle_place",
            },
            notes=notes,
        )
        run_ids[row["variant"]] = registry.append(record)
    return StudyResult(rows, report_path, writer.path, run_ids, counts)


# --------------------------------------------------------------------------- the report


def _bounds(lo: float | None, hi: float | None) -> str:
    return "—" if lo is None or hi is None else f"[{pf._num(lo)}, {pf._num(hi)}]"


def _report(family, stem, rows, counts, fits, spec_hash, seed, n_boot, ledger) -> str:
    measured = sum(1 for r in rows if r["return_per_100"] is not None)
    where = (
        f"stack `{stem}`; {len(fits['nowcast'])} nowcast and {len(fits['ordering'])} ordering "
        "fold fits (ids on the records)"
        if stem
        else f"JRDB's 10am board, release lag {TEN_AM_LAG_MIN:g} min"
    )
    lines = [
        f"# The co-placer refinement family (Japan, #{TICKET}): `{family}`",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- spec hash `{spec_hash}`; {where}; seed {seed}, {n_boot} bootstrap replicates",
        f"- ledger: {ledger}",
        *(f"- {name}: {value}" for name, value in sorted(counts.items())),
        "",
        f"## Every variant ({len(rows)} rows, {measured} with a bet)",
        "",
        "Return per ¥100 at the final Place dividends with D7's one-sided meeting-bootstrap "
        "bounds; the gain is the variant less plain E15 on the races plain E15 bet.",
        "",
        "| Variant | Bets | Tickets | Meetings | Staked | Returned | Per 100 | CI | Gain | "
        "Gain CI | Paired races |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['variant']}` | {r['n_bets']} | {r['n_tickets']} | {r['n_meetings']} | "
            f"{r['staked_yen']:.0f} | {r['returned_yen']:.0f} | {pf._num(r['return_per_100'])} "
            f"| {_bounds(r['ci_lo'], r['ci_hi'])} | {pf._num(r['gain'])} | "
            f"{_bounds(r['gain_lo'], r['gain_hi'])} | {r['n_paired']} |"
        )
    lines += ["", "Nothing is adopted or rejected (D19): every row is a leaderboard row.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

coplacer_refine_app = typer.Typer(
    no_args_is_help=True, help="#1028: the co-placer (E15) refinement family."
)


@coplacer_refine_app.command("freeze")
def freeze_command() -> None:
    """Freeze both families' specs in the japan registry, the main one on the stack the live
    pointer names (irreversible; again is a no-op)."""
    try:
        hashes = freeze(default_registry(COUNTRY))
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    for family, spec_hash in hashes.items():
        typer.echo(f"frozen {family} {spec_hash}")


def _echo(result: StudyResult, inputs: Mapping[str, Any]) -> None:
    for name, value in sorted({**inputs, **result.counts}.items()):
        typer.echo(f"{name}: {value}")
    typer.echo(f"records={len(result.run_ids)} report={result.report_path}")
    typer.echo(f"ledger={result.ledger_path}")


@coplacer_refine_app.command("run")
def run_command() -> None:
    """Score every variant at T-11 and T-6 on the local store, one record per variant and twin,
    the private report and the bet ledger; `freeze` first."""
    try:
        result, inputs = run_history()
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    _echo(result, inputs)


@coplacer_refine_app.command("run-10am")
def run_10am_command() -> None:
    """Score the k-None grid on JRDB's 10am board, one record per variant, the private report
    and the bet ledger; `freeze` first."""
    registry = default_registry(COUNTRY)
    try:
        _check_frozen_10am(registry)
        try:
            data = read_10am()
        except Exception as exc:  # a run that breaks after the freeze check is a record
            error = f"{type(exc).__name__}: {exc}"
            _failed(registry, FAMILY_10AM, SOURCES_10AM, FOLD_SCHEME_10AM, error)
            raise
        out_dir = paths.reports_dir() / f"{STUDY}-10am"
        result = run_10am(data=data, registry=registry, out_dir=out_dir)
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    _echo(result, {})
