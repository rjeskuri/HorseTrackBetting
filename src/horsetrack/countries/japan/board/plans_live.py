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
  eligible upside-only row of the same pool, k and checkpoint; without that row it does not count.
- p is `ensemble_live.ensemble_p` on the race's member inputs, at q the projected board's 1/Win
  odds over its Win runners. The plan is the candidate of the highest shrunk return (option id on
  a tie) whose `betting.plans.build_plan` buys something on the projected board: the model's
  chances from `plans.model_chances` on p with `models.ordering`, the crowd's from
  `plans.crowd_chances`, the board's Win runners the starters, the card's brackets.
- The cost is the plan's tickets x betting.yaml's `flat_stake_yen`, read at every call.
- A jump race has no plan, whatever the rows say: "flat only (owner 2026-12-01)" (#1051).
- No plan: a reason instead (no eligible row, no ensemble in the pointer, no member inputs,
  `MissingInput`'s own text, or no candidate buying on the board).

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

FAMILY_PREFIX = "japan-plans-"
RULE_KIND = "rule"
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
        (spec.pool, spec.k): float(row.shrunk_per_100)
        for row, spec in found.values()
        if spec.cover_n is None
    }
    out = []
    for row, spec in found.values():
        if spec.cover_n is not None:
            against = upside_only.get((spec.pool, spec.k))
            if against is None or not float(row.shrunk_per_100) > against:
                continue
        out.append((row, spec))
    out.sort(key=lambda e: (-float(e[0].shrunk_per_100), e[0].option_id))
    return out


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
    found = candidates(rows, measured)
    if not found:
        return _none(f"no plan row eligible at T-{measured}")
    entry = None if models is None else models.ensemble
    if entry is None:
        return _none("no ensemble in the model pointer")
    if inputs is None:
        return _none("no member inputs for this race")
    starters = sorted(int(h) for h in board.win)
    if not starters:
        return _none("no Win runner on the board")
    try:
        p = ensemble_p(inputs, entry.fit, q_proj={h: 1.0 / float(board.win[h]) for h in starters})
    except MissingInput as missing:
        return _none(str(missing))

    ordering = models.ordering
    drawn = len(set(board.win) | set(board.scratched))
    brackets = dict(race.brackets or {})  # none with 8 or fewer drawn: no bracket quinella
    model: dict[str, dict] = {}
    crowd: dict[str, dict] = {}

    def chances(pool: str) -> None:
        if pool not in model:
            model[pool] = plans.model_chances(
                pool, p, ordering, starters=drawn, brackets=brackets or None
            )
        if pool not in crowd:
            crowd[pool] = plans.crowd_chances(pool, board, ordering)

    chances(WIN)  # the cover ranks the starters by the model's Win chance
    for row, spec in found:
        chances(spec.pool)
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
    return _none(f"no eligible plan buys on this board at T-{measured}")
