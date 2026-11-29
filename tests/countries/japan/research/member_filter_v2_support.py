"""Synthetic inputs and reference maths shared by #799's tests: test_member_filter_v2.py and
test_leaderboard_backfill.py's v2 member-filter rows test.

#716's member filter re-run on #713 v2's per-fold projected boards at T-11 and T-6. The races, the
per-fold nowcasts (held in a real `FoldNowcasts`), the boards and the dividends are #798's
(`predicted_final_v2_support`, imported as `S`); this module adds made-up member predictions and
recomputes the filter from first principles: each race's T-k Win board projected with its own
fold's fit (`S.ref_project`), the crowd's q normalised over that projection, the three reference
rules picking on it (`S.ref_select`), every leg of a ticket needing p_member / q >= k, and the
settlement at the race's dividends (`S.ref_return`). Nothing here calls `member_filter`; the
member ids are read from its `MEMBERS` registry by ticket only, at call time. Every price,
dividend, fit and prediction is made up (D21).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import predicted_final_v2_support as S

from horsetrack.core.eval.registry import Registry

# --------------------------------------------------------------------------- the two versions

V1_PREFIX = "japan-716-member-filter"
V2_PREFIX = "japan-716-member-filter-v2"
V1_FOLD_SCHEME = S.V1_FOLD_SCHEME
V2_FOLD_SCHEME = S.V2_FOLD_SCHEME
V1_CHECKPOINTS = S.V1_CHECKPOINTS
V2_CHECKPOINTS = S.V2_CHECKPOINTS
V1_TICKET, V2_TICKET = 716, 799
K_GRID = (1.0, 1.25, 1.5, 2.0)
# The keyword arguments a v2 run (and its specs) takes; the defaults are v1's.
V2 = {
    "family_prefix": V2_PREFIX,
    "checkpoints": V2_CHECKPOINTS,
    "fold_scheme": V2_FOLD_SCHEME,
    "ticket": V2_TICKET,
}
V1 = {
    "family_prefix": V1_PREFIX,
    "checkpoints": V1_CHECKPOINTS,
    "fold_scheme": V1_FOLD_SCHEME,
    "ticket": V1_TICKET,
}
SEED, N_BOOT = S.SEED, S.N_BOOT
DATA_VAR = S.DATA_VAR


def v2_family_of(v1_family: str) -> str:
    """`japan-716-member-filter-<member>-<x>` -> `japan-716-member-filter-v2-<member>-<x>`."""
    assert v1_family.startswith(V1_PREFIX + "-"), v1_family
    return V2_PREFIX + v1_family.removeprefix(V1_PREFIX)


def label(k: int) -> str:
    return f"predicted_final@T-{k}"


# --------------------------------------------------------------------------- the members

RULES = (S.FAV, S.BAND, S.EXACTA)
POOL_OF = S.POOL_OF
WIN = S.WIN
# A is #438's member and covers every scored race; B is #87's and covers A1 and B1 only, with no
# p for B1's horse 3. C (#92) has no predictions in the run; J (#715) is registered unavailable.
MEMBER_TICKET = {"A": 438, "B": 87, "C": 92, "J": 715}
# Each member's p_member / q at T-6, q the crowd's on the race's T-6 board projected with its own
# fold's fit; no ratio sits on a k of K_GRID.
RATIOS = {
    "A": {
        "A1": {1: 0.9, 2: 1.6, 3: 1.2, 4: 2.3, 5: 0.8, 6: 1.1},
        "A2": {1: 1.1, 2: 1.3, 3: 0.7, 4: 2.2, 5: 0.95, 6: 1.4},
        "B1": {1: 1.7, 2: 1.05, 3: 1.35, 4: 0.6, 5: 1.2, 6: 2.1},
        "C1": {1: 1.3, 2: 0.8, 3: 1.9, 4: 1.15, 5: 1.6, 6: 0.5},
    },
    "B": {
        "A1": {1: 1.4, 2: 1.1, 3: 2.1, 4: 0.5, 5: 0.5, 6: 1.3},
        "B1": {1: 1.6, 2: 1.3, 4: 0.9, 5: 1.1, 6: 1.2},
    },
}
# Every unscored race (before 2020-Q1, in a fold without a fit, a holdout day a fitted fold
# covers) carries 99,990-yen dividends and both members rate each of its runners far above the
# crowd: scoring any one of them moves every total below.
UNSCORED_P = 0.95


def member(label_: str) -> str:
    from horsetrack.countries.japan.research import member_filter as mf

    return sorted(m for m, v in mf.MEMBERS.items() if v.ticket == MEMBER_TICKET[label_])[0]


def ref_q(win: Mapping[int, float]) -> dict[int, float]:
    inv = {h: 1.0 / o for h, o in win.items()}
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()}


def projected_win(name: str, k: int, fold: str | None) -> dict[int, float]:
    """The race's T-k Win board projected with `fold`'s fit; the observed board for None."""
    board = S.WIN_BOARDS[name][S.V2_BOARDS_AT[k]]
    if fold is None:
        return dict(board)
    return {h: S.ref_project(fold, WIN, o, k) for h, o in board.items()}


P_MEMBER: dict[str, dict[str, dict[int, float]]] = {
    lab: {
        name: {
            h: r * ref_q(projected_win(name, 6, S.FOLD_ASSIGN[name]))[h] for h, r in ratios.items()
        }
        for name, ratios in by_race.items()
    }
    for lab, by_race in RATIOS.items()
}
for _lab in P_MEMBER:
    for _name in S.UNSCORED:
        P_MEMBER[_lab][_name] = dict.fromkeys(S.WIN_BOARDS[_name][0], UNSCORED_P)


def predictions() -> dict:
    """member id -> race id -> horse -> p_member, for A and B."""
    return {
        member(lab): {S.race_id(name): dict(p) for name, p in by_race.items()}
        for lab, by_race in P_MEMBER.items()
    }


DROP = object()  # a declaration field left out
FIT_OF = {"A": "oof-438-synthetic-folds-a", "B": "oof-87-synthetic-folds-b"}


def declaration(lab: str, **changes) -> dict:
    out = {"fit_id": FIT_OF[lab], "out_of_fold": True, "final_board_inputs": False, **changes}
    return {k: v for k, v in out.items() if v is not DROP}


def provenances() -> dict:
    return {member(lab): declaration(lab) for lab in P_MEMBER}


# --------------------------------------------------------------------------- reference maths

NONE = (0, 0, 0, 0.0, 0.0, None)


def ref_totals(
    rule: str,
    lab: str,
    k: float,
    ck: int,
    *,
    picks_on: Mapping[str, str | None] = S.FOLD_ASSIGN,
    q_on: Mapping[str, str | None] | str = S.FOLD_ASSIGN,
    races=S.SCORED,
) -> tuple:
    """(n_bets, n_tickets, n_meetings, staked, returned, gain) of rule x member x k at T-ck.

    Each race of `races` picks on its T-ck board projected with the fold `picks_on` gives it (a
    race given None is not scored); q is read on the board projected with the fold `q_on` gives
    it, or on the observed board when `q_on == "observed"`. The gain is the combination's return
    per 100 less the rule's on the races the member covers where the rule bought."""
    pool = POOL_OF[rule]
    bets = tickets = 0
    staked = returned = base_staked = base_returned = 0.0
    meetings = set()
    for name in races:
        fold = picks_on[name]
        if fold is None:
            continue
        p = P_MEMBER[lab].get(name)
        if p is None:
            continue
        picks = S.ref_select(rule, projected_win(name, ck, fold))
        if not picks:
            continue
        paid = S.paid_of(name)
        base_staked += 100.0 * len(picks)
        base_returned += S.ref_return(paid, pool, picks)
        q_fold = None if q_on == "observed" else q_on[name]
        q = ref_q(projected_win(name, ck, q_fold))
        kept = {t for t in picks if all(h in p and p[h] / q[h] >= k for h in t)}
        if kept:
            bets, tickets = bets + 1, tickets + len(kept)
            staked += 100.0 * len(kept)
            returned += S.ref_return(paid, pool, kept)
            meetings.add(S.meeting_id(name))
    gain = None
    if staked > 0:
        gain = 100.0 * returned / staked - 100.0 * base_returned / base_staked
    return (bets, tickets, len(meetings), staked, returned, gain)


def ref_table(**options) -> dict[tuple[str, str, float, int], tuple]:
    return {
        (rule, lab, k, ck): ref_totals(rule, lab, k, ck, **options)
        for rule in RULES
        for lab in RATIOS
        for k in K_GRID
        for ck in V2_CHECKPOINTS
    }


def same(a, b, tol: float = 1e-9) -> bool:
    return all(
        (x is None and y is None)
        or (x is not None and y is not None and abs(x - y) <= tol * max(1.0, abs(y)))
        for x, y in zip(a, b, strict=True)
    )


def same_table(a: Mapping, b: Mapping) -> bool:
    return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)


RIGHT = ref_table()


def _check_reference() -> None:
    """The fixture tells the readings apart: every alternative below gives another table."""
    measured = [key for key, v in RIGHT.items() if v[0]]
    assert len(measured) >= 12, measured
    for fold in ("2020Q1", "2020Q2", "2020Q4"):
        shared = dict.fromkeys(S.SCORED, fold)
        assert not same_table(ref_table(picks_on=shared, q_on=shared), RIGHT), fold
        # q alone read on one shared fold's projection, the picks on each race's own
        assert not same_table(ref_table(q_on=shared), RIGHT), f"q on {fold}"
    swapped = {**S.FOLD_ASSIGN, "A1": "2020Q2", "A2": "2020Q2", "B1": "2020Q1"}
    assert not same_table(ref_table(picks_on=swapped, q_on=swapped), RIGHT)
    assert not same_table(ref_table(q_on=swapped), RIGHT)
    assert not same_table(ref_table(q_on="observed"), RIGHT), "q on the observed board"
    leaked = {**S.FOLD_ASSIGN, "PRE": "2020Q1", "Q3": "2020Q2", "HELD": "2026Q4"}
    everything = (*S.SCORED, *S.UNSCORED)
    assert not same_table(ref_table(picks_on=leaked, q_on=leaked, races=everything), RIGHT)
    # k, the member and the checkpoint each move some value
    for rule in RULES:
        assert len({RIGHT[(rule, "A", k, 6)][:5] for k in K_GRID}) >= 2, rule
    assert any(RIGHT[(r, "A", k, 6)] != RIGHT[(r, "B", k, 6)] for r in RULES for k in K_GRID)
    assert any(RIGHT[(r, m, k, 11)] != RIGHT[(r, m, k, 6)] for r in RULES for m in RATIOS
               for k in K_GRID)  # fmt: skip


_check_reference()


# --------------------------------------------------------------------------- registries


def temp_registry(root: Path) -> Registry:
    return S.temp_registry(root)


def files_under(folder: Path) -> list[Path]:
    return S.files_under(folder)
