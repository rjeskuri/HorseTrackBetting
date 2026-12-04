"""One plan per race for /best, from the plan family's leaderboard rows and the live ensemble
(ticket #820, epic #790).

Rules (docs/specs/board-feed.md, "Plans"):
- The checkpoint is `best_bets.checkpoint_for` of the minutes from now to the projected board's
  post (decision.yaml's primary_min the final minute); the rows read are T-11's at T-11 and T-6's
  at T-6 and at the final checkpoint, as for best bets.
- Candidates (`candidates`): the leaderboard rows of a `japan-plans-*` family at that checkpoint's
  selection (`predicted_final@T-k`), kind "rule" (no placebo comparator), not descriptive, with a
  shrunk return, n >= 100 and n_meetings >= 20, whose option id names a plan variant
  '<family>/<pool>|cover<n>|k<k>@T-<k>' with an upside (k): a pure-cover variant is not a plan
  here. A cover + upside variant counts only when its shrunk return is strictly above that of the
  eligible upside-only row of the same segment, pool, k and checkpoint; without that row it does
  not count.
- A segment row (#1033: its `segment` 'column:value' pairs joined by '&', not 'all', as
  `research.leaderboard_backfill` writes a segment plan family's) is a candidate only for a race
  whose `research.race_types.segment_labels` (the card's race_class and surface, the projected
  board) match every pair, and only when `models.ensemble_segments` has the entry of those pairs:
  it was scored on that segment stack's p, so its tickets are built from that entry's fit, never
  the all-race one. Every other row reads the all-race `models.ensemble`. A segment row with an
  unreadable segment is never a candidate.
- p is `ensemble_live.ensemble_p` on the race's member inputs with the row's entry's fit, at q the
  projected board's 1/Win odds over its Win runners. The plan is the candidate of the highest
  shrunk return (option id on a tie) whose `betting.plans.build_plan` buys something on the
  projected board: the model's chances from `plans.model_chances` on p with `models.ordering`, the
  crowd's from `plans.crowd_chances`, the board's Win runners the starters, the card's brackets. A
  candidate whose entry is missing or whose p raises `MissingInput` is passed over.
- The cost is the plan's tickets x betting.yaml's `flat_stake_yen`, read at every call.
- A jump race has no plan, whatever the rows say: "flat only (owner 2026-12-01)" (#1051).
- No plan: a reason instead (no eligible row, no ensemble in the pointer, no member inputs,
  `MissingInput`'s own text when no candidate bought and one raised it, or no candidate buying on
  the board).

Information only: nothing here places a bet; the flat stake prices the plan, it sizes nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from horsetrack.core.eval.leaderboard import LeaderboardRow
from horsetrack.countries.japan.bets.log import load_limits
from horsetrack.countries.japan.betting import plans
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.best_bets import (
    MIN_MEETINGS,
    MIN_N,
    T6,
    _horses,
    checkpoint_for,
)
from horsetrack.countries.japan.board.ensemble_live import MissingInput, ensemble_p
from horsetrack.countries.japan.board.snapshot import WIN, RaceBoard
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research import race_types

FAMILY_PREFIX = "japan-plans-"
RULE_KIND = "rule"
ALL_RACES = "all"  # a leaderboard row's segment when it is scored on every race
JUMP = "jump"  # `jra.official_card._surface`'s value for a jump race
FLAT_ONLY = "flat only (owner 2026-12-01)"
_VARIANT = re.compile(
    r"(?P<pool>[A-Z_]+)\|cover(?P<cover>-|[1-9]\d*)\|k(?P<k>-|\d+(?:\.\d+)?)@T-(?P<cp>\d+)"
)


def variant_of(row: LeaderboardRow) -> plans.PlanSpec | None:
    """The (pool, cover_n, k) of a plan row's option id, or None when it names no plan variant
    (a placebo twin, a pairing row, another family's option)."""
    _, _, variant = row.option_id.partition("/")
    found = _VARIANT.fullmatch(variant)
    if found is None or found["pool"] not in plans.POOLS:
        return None
    cover = None if found["cover"] == "-" else int(found["cover"])
    k = None if found["k"] == "-" else float(found["k"])
    return plans.PlanSpec(found["pool"], cover, k)


def _eligible(row: LeaderboardRow, selection: str) -> bool:
    shrunk = row.shrunk_per_100
    return (
        str(row.family_id).startswith(FAMILY_PREFIX)
        and row.selection == selection
        and row.kind == RULE_KIND
        and not row.descriptive
        and shrunk is not None
        and math.isfinite(shrunk)
        and row.n is not None
        and row.n >= MIN_N
        and row.n_meetings is not None
        and row.n_meetings >= MIN_MEETINGS
    )


def candidates(
    rows: Iterable[LeaderboardRow], measured: int
) -> list[tuple[LeaderboardRow, plans.PlanSpec]]:
    """The plan rows that may be the plan at T-`measured` (11 or 6; module docstring), by shrunk
    return descending, option id on a tie."""
    selection = pf.selection_label(measured)
    found: dict[str, tuple[LeaderboardRow, plans.PlanSpec]] = {}
    for row in rows:
        if row.option_id in found or not _eligible(row, selection):
            continue
        spec = variant_of(row)
        if spec is None or spec.k is None or not row.option_id.endswith(f"@T-{measured}"):
            continue
        found[row.option_id] = (row, spec)
    upside_only = {
        (row.segment, spec.pool, spec.k): float(row.shrunk_per_100)
        for row, spec in found.values()
        if spec.cover_n is None
    }
    out = []
    for row, spec in found.values():
        if spec.cover_n is not None:
            against = upside_only.get((row.segment, spec.pool, spec.k))
            if against is None or not float(row.shrunk_per_100) > against:
                continue
        out.append((row, spec))
    out.sort(key=lambda e: (-float(e[0].shrunk_per_100), e[0].option_id))
    return out


def _segment_pairs(row: LeaderboardRow) -> dict[str, str] | None:
    """A segment row's {column: value} from its 'column:value&...' segment; None when it is
    unreadable (a part without both sides)."""
    pairs = {}
    for part in str(row.segment).split("&"):
        column, sep, value = part.partition(":")
        if not (sep and column.strip() and value.strip()):
            return None
        pairs[column.strip()] = value.strip()
    return pairs


def _entries(
    rows: Iterable[LeaderboardRow], labels: Mapping[str, str], models: ShadowModels | None
) -> tuple[list[LeaderboardRow], dict[str, Any]]:
    """The rows that may be this race's (an all-race row, or a segment row whose pairs the race's
    `labels` match and whose segment entry the pointer has) and option id -> the live entry each
    reads (None for an all-race row without `models.ensemble`)."""
    segments = list((getattr(models, "ensemble_segments", None) or {}).values())
    kept, entry_of = [], {}
    for row in rows:
        if row.segment == ALL_RACES:
            entry = None if models is None else models.ensemble
        else:
            pairs = _segment_pairs(row)
            if pairs is None or any(labels.get(c) != v for c, v in pairs.items()):
                continue
            entry = next((e for e in segments if dict(getattr(e, "segment", ())) == pairs), None)
            if entry is None:  # scored on a segment stack the pointer lacks: never the all-race p
                continue
        kept.append(row)
        entry_of.setdefault(row.option_id, entry)
    return kept, entry_of


def _plan(
    row: LeaderboardRow,
    spec: plans.PlanSpec,
    keys: list[tuple[str, str]],
    *,
    provisional: bool,
    names: Mapping[int, str] | None,
) -> dict[str, Any]:
    flat = load_limits().flat_stake_yen
    return {
        "pool": spec.pool,
        "cover_n": spec.cover_n,
        "k": spec.k,
        "option_id": row.option_id,
        "family_id": row.family_id,
        "selection": row.selection,
        "shrunk_per_100": row.shrunk_per_100,
        "return_per_100": row.return_per_100,
        "ci_lo": row.ci_lo,
        "ci_hi": row.ci_hi,
        "ci_level": row.ci_level,
        "n": row.n,
        "n_unit": row.n_unit,
        "n_meetings": row.n_meetings,
        "variants_searched": row.variants_searched,
        "provisional": bool(provisional),
        "tickets": [
            {"pool": pool, "combination": c, "horses": _horses(pool, c, dict(names or {}))}
            for pool, c in keys
        ],
        "cost_yen": None if flat is None else len(keys) * int(flat),
    }


def _none(reason: str) -> dict[str, Any]:
    return {"plan": None, "reason": reason}


def race_plan(
    race: pf.RaceInput,
    *,
    rows: Iterable[LeaderboardRow],
    board: RaceBoard,
    models: ShadowModels | None,
    now: datetime,
    inputs: pd.DataFrame | None = None,
    names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """{"plan": {...}, "reason": None} or {"plan": None, "reason": <text>} for the race on its
    projected `board` (module docstring)."""
    if race.surface == JUMP:
        return _none(FLAT_ONLY)
    if board.post_utc is None:
        return _none("no post time")
    minutes = (board.post_utc - now) / timedelta(minutes=1)
    final_min = snapshot.load_decision_grid().primary
    k = checkpoint_for(minutes, final_min=final_min)
    measured = T6 if minutes <= final_min else k
    card = {"race_class": race.race_class, "surface": race.surface}
    kept, entry_of = _entries(rows, race_types.segment_labels(card, board), models)
    found = candidates(kept, measured)
    if not found:
        return _none(f"no plan row eligible at T-{measured}")
    found = [(row, spec) for row, spec in found if entry_of[row.option_id] is not None]
    if not found:
        return _none("no ensemble in the model pointer")
    if inputs is None:
        return _none("no member inputs for this race")
    starters = sorted(int(h) for h in board.win)
    if not starters:
        return _none("no Win runner on the board")
    q_proj = {h: 1.0 / float(board.win[h]) for h in starters}
    p_of: dict[int, Any] = {}  # id(entry) -> its p, or the MissingInput it raised

    def p_for(entry: Any) -> Any:
        if id(entry) not in p_of:
            try:
                p_of[id(entry)] = ensemble_p(inputs, entry.fit, q_proj=q_proj)
            except MissingInput as missing:
                p_of[id(entry)] = missing
        return p_of[id(entry)]

    ordering = models.ordering
    drawn = len(set(board.win) | set(board.scratched))
    brackets = dict(race.brackets or {})  # none with 8 or fewer drawn: no bracket quinella
    models_of: dict[int, dict[str, dict]] = {}  # id(entry) -> pool -> the model's chances
    crowd: dict[str, dict] = {}

    def chances(entry: Any, p: Any, pool: str) -> dict[str, dict]:
        model = models_of.setdefault(id(entry), {})
        for wanted in (WIN, pool):  # the cover ranks the starters by the model's Win chance
            if wanted not in model:
                model[wanted] = plans.model_chances(
                    wanted, p, ordering, starters=drawn, brackets=brackets or None
                )
            if wanted not in crowd:
                crowd[wanted] = plans.crowd_chances(wanted, board, ordering)
        return model

    missing = None
    for row, spec in found:
        entry = entry_of[row.option_id]
        p = p_for(entry)
        if isinstance(p, MissingInput):
            missing = missing or p
            continue
        model = chances(entry, p, spec.pool)
        tickets = plans.build_plan(
            spec, model=model, crowd=crowd, starters=starters, brackets=brackets
        )
        if tickets is None:
            continue
        keys = [(tickets.pool, ",".join(str(h) for h in c)) for c in tickets.combinations]
        return {
            "plan": _plan(row, spec, keys, provisional=entry.provisional, names=names),
            "reason": None,
        }
    if missing is not None:
        return _none(str(missing))
    return _none(f"no eligible plan buys on this board at T-{measured}")
