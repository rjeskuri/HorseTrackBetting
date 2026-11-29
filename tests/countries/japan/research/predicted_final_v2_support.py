"""Synthetic inputs and reference maths shared by #798's tests: test_predicted_final_v2.py,
test_predicted_final_inputs.py and test_leaderboard_backfill.py's v2 rows test.

Nothing here calls the code under test: of `research.predicted_final` only v1's `RaceInput`
dataclass is used (to hold the synthetic races), and `predicted_final_inputs` is never imported.
It builds made-up per-fold nowcasts (`models.v0.nowcast.NowcastV0`, landed) held in a real
`models.v0.nowcast_folds.FoldNowcasts` (#794, landed), hand-written boards (`RaceBoard`) and
dividends, and recomputes the ladder projection, the three reference rules and their settlement
from first principles. Every price, dividend and fit is made up (D21).
"""

from __future__ import annotations

import itertools
import math
from bisect import bisect_right
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.board.snapshot import DecisionGrid, RaceBoard
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.nowcast_folds import FoldFit, FoldNowcasts

UTC = timezone.utc
DATA_VAR = "HORSETRACK_DATA_DIR"
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"

# --------------------------------------------------------------------------- the two versions

V1_PREFIX = "japan-713-predicted-final"
V2_PREFIX = "japan-713-predicted-final-v2"
V1_FOLD_SCHEME = "in-sample:development-days"
V2_FOLD_SCHEME = "walk_forward:quarter:expanding:embargo7"
V1_CHECKPOINTS = (10, 5, 2)
V2_CHECKPOINTS = (11, 6)
V1_TICKET, V2_TICKET = 713, 798
V1_SUFFIXES = ("n8", "x435", "l82", "e131", "n1")  # one v2 family per v1 family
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
NOWCAST_VARIANTS = ("reform", "full-era")  # models.v0.nowcast_folds.VARIANTS
SEED, N_BOOT = 20261129, 60


def v2_family_of(v1_family: str) -> str:
    """`japan-713-predicted-final-<x>` -> `japan-713-predicted-final-v2-<x>`."""
    assert v1_family.startswith(V1_PREFIX + "-"), v1_family
    return V2_PREFIX + v1_family.removeprefix(V1_PREFIX)


def label(k: int) -> str:
    return f"predicted_final@T-{k}"


# --------------------------------------------------------------------------- the nowcasts

BANDS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # band = cut points at or below the odds: 0..6
# mu(fold, pool, tau, band) = FOLD_SIGN[fold] * DIRECTION[pool][band] * BASE[tau]: WIN band 1
# (2-5) lengthens and band 2 (5-10) shortens under a positive sign, the other way under a negative
# one, so two runners priced 4.6 and 5.4 swap places between folds.
DIRECTION = {
    WIN: (0.5, 1.0, -1.0, 0.5, 1.0, 0.0, 0.0),
    PLACE: (-0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0),
    WIDE: (0.5,) * 7,
}
FOLD_BASE = {11: 0.40, 6: 0.20}  # the fold fits' grid is the history ages (11, 6)
V1_BASE = {10: 0.30, 5: 0.15, 2: 0.05}  # a v1 (one-shot) nowcast's grid
FOLD_SIGN = {"2020Q1": 1.0, "2020Q2": -1.0, "2020Q4": 0.5, "2026Q4": 0.8}
NO_FIT = "2020Q3"  # a fold whose fit failed: nowcast_for raises KeyError inside its window
# (test_start, test_end, train_end) of each synthetic fold
FOLD_WINDOWS = {
    "2020Q1": (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 24)),
    "2020Q2": (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 24)),
    NO_FIT: (date(2020, 7, 1), date(2020, 9, 30), date(2020, 6, 23)),
    "2020Q4": (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 23)),
    "2026Q4": (date(2026, 10, 1), date(2026, 12, 31), date(2026, 9, 23)),
}


def fit_id(fold: str) -> str:
    return f"synthetic-fold-{fold}"


V1_FIT_ID = "synthetic-one-shot-713"


def make_nowcast(base: Mapping[int, float], sign: float, fit: str) -> NowcastV0:
    taus = tuple(sorted(base, reverse=True))
    grid = DecisionGrid(minutes=taus, primary=min(taus))
    cells = {
        (pool, tau, band): DriftCell(
            pool, tau, band, 40, sign * DIRECTION[pool][band] * base[tau], 0.3
        )
        for pool in DIRECTION
        for tau in taus
        for band in range(len(BANDS) + 1)
    }
    sigma0 = {(pool, tau): 0.3 for pool in DIRECTION for tau in taus}
    return NowcastV0(BANDS, grid, 50.0, ("2019-12-01",), sigma0, cells, fit)


def fold_nowcast(fold: str) -> NowcastV0:
    return make_nowcast(FOLD_BASE, FOLD_SIGN[fold], fit_id(fold))


def v1_nowcast() -> NowcastV0:
    return make_nowcast(V1_BASE, 1.0, V1_FIT_ID)


def fold_nowcasts() -> FoldNowcasts:
    """A real FoldNowcasts holding the synthetic folds (NO_FIT without a model)."""
    folds = []
    for fold, (start, end, train_end) in FOLD_WINDOWS.items():
        model = None if fold == NO_FIT else fold_nowcast(fold)
        error = "ValueError: synthetic fold without a fit" if model is None else None
        folds.append(FoldFit(fold, start, end, train_end, (), (), model, {}, error))
    return FoldNowcasts("full-era", tuple(folds))


def as_day(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    return value


class NowcastSpy:
    """`nowcast_for` that records each date it is asked for and answers from `folds`."""

    def __init__(self, folds: FoldNowcasts) -> None:
        self.folds = folds
        self.asked: list[date] = []

    def __call__(self, race_date) -> NowcastV0:
        self.asked.append(as_day(race_date))
        return self.folds.nowcast_for(race_date)


def fold_of(day: date) -> str | None:
    """The fitted fold whose test window holds `day`; None outside every fitted fold."""
    for fold, (start, end, _) in FOLD_WINDOWS.items():
        if start <= day <= end:
            return None if fold == NO_FIT else fold
    return None


# --------------------------------------------------------------------------- reference maths


def ref_band(odds: float) -> int:
    return bisect_right(BANDS, odds)


def ref_project(fold: str, pool: str, odds: float, k: int) -> float:
    """The ladder projection of a T-k price under the fold's fit: grid cell k exactly."""
    mu = FOLD_SIGN[fold] * DIRECTION[pool][ref_band(odds)] * FOLD_BASE[k]
    return round(max(1.0, math.exp(math.log(odds) + mu)), 2)


FAV = "x435:offset:normalised:WIN:top1"  # the projected Win favourite
BAND = "n1:WIN:band:5-10"  # every Win runner projected in [5, 10)
EXACTA = "n8:exacta:2-4/1"  # projected ranks 2-4 first, the projected favourite second
POOL_OF = {FAV: "WIN", BAND: "WIN", EXACTA: "FORECAST"}
ORDERED = {"FORECAST", "TIERCE"}


def ref_select(rule: str, win: Mapping[int, float]) -> set[tuple[int, ...]]:
    ranked = sorted(win, key=lambda h: (win[h], h))
    if rule == FAV:
        return {(ranked[0],)} if ranked else set()
    if rule == BAND:
        return {(h,) for h, o in win.items() if 5.0 <= o < 10.0}
    if rule == EXACTA:
        return {(ranked[i], ranked[0]) for i in (1, 2, 3)} if len(ranked) >= 4 else set()
    raise KeyError(rule)


def ref_return(paid: list[tuple[str, str, float]], pool: str, tickets) -> float:
    paying: dict[tuple[str, tuple[int, ...]], float] = {}
    for p, text, dividend in paid:
        combo = tuple(int(x) for x in text.split(","))
        key = (p, combo if p in ORDERED else tuple(sorted(combo)))
        paying[key] = paying.get(key, 0.0) + float(dividend)
    total = 0.0
    for t in tickets:
        total += paying.get((pool, t if pool in ORDERED else tuple(sorted(t))), 0.0)
    return total


# --------------------------------------------------------------------------- the study's races

# name: (race day, venue, race no, class, surface)
CARD = {
    "A1": (date(2020, 2, 15), "NAK", 1, "MAIDEN", "turf"),  # fold 2020Q1
    "A2": (date(2020, 3, 21), "NAK", 2, "C1", "dirt"),  # fold 2020Q1, another meeting
    "B1": (date(2020, 5, 16), "TOK", 1, "MAIDEN", "turf"),  # fold 2020Q2: A1's boards
    "C1": (date(2020, 11, 7), "KYO", 3, "C2", "turf"),  # fold 2020Q4
    "PRE": (date(2019, 11, 2), "TOK", 1, "MAIDEN", "turf"),  # before 2020-Q1: no scored fold
    "Q3": (date(2020, 8, 8), "NII", 1, "MAIDEN", "turf"),  # its fold has no fit
}
_AFTER = [date(2026, 11, 28) + timedelta(days=i) for i in range(30)]
HELD_DAY = next(d for d in _AFTER if is_holdout_day("japan", d))
assert FOLD_WINDOWS["2026Q4"][0] <= HELD_DAY <= FOLD_WINDOWS["2026Q4"][1]
CARD["HELD"] = (HELD_DAY, "TOK", 1, "MAIDEN", "turf")  # a holdout day inside a fitted fold
SCORED = ("A1", "A2", "B1", "C1")
UNSCORED = ("PRE", "Q3", "HELD")
PLANTED = 99_990.0  # every dividend of an unscored race: it would move every total

# WIN boards at T-11, T-6 and the final (0)
WIN_BOARDS: dict[str, dict[int, dict[int, float]]] = {
    "A1": {
        11: {1: 4.6, 2: 5.4, 3: 6.5, 4: 9.0, 5: 14.0, 6: 30.0},
        6: {1: 4.4, 2: 5.6, 3: 6.2, 4: 8.5, 5: 15.0, 6: 32.0},
        0: {1: 5.0, 2: 4.2, 3: 6.0, 4: 8.0, 5: 15.0, 6: 33.0},
    },
    "A2": {
        11: {1: 1.8, 2: 3.9, 3: 7.5, 4: 12.0, 5: 22.0, 6: 55.0},
        6: {1: 1.85, 2: 3.7, 3: 8.0, 4: 11.0, 5: 24.0, 6: 50.0},
        0: {1: 1.9, 2: 3.6, 3: 7.8, 4: 11.5, 5: 23.0, 6: 52.0},
    },
    "C1": {
        11: {1: 2.6, 2: 3.4, 3: 5.2, 4: 9.6, 5: 18.0, 6: 40.0},
        6: {1: 2.8, 2: 3.1, 3: 5.6, 4: 9.2, 5: 19.0, 6: 42.0},
        0: {1: 2.9, 2: 3.0, 3: 5.8, 4: 9.0, 5: 20.0, 6: 41.0},
    },
}
for _name in ("B1", *UNSCORED):
    WIN_BOARDS[_name] = WIN_BOARDS["A1"]
FINISH = {"A1": (2, 1, 4), "A2": (3, 1, 2), "B1": (2, 1, 4), "C1": (1, 2, 3)}
FINISH.update(dict.fromkeys(UNSCORED, (2, 1, 4)))
SCALE = {"A1": 1.0, "A2": 1.0, "B1": 1.9, "C1": 1.0}  # B1 pays otherwise than A1


def _yen(value: float) -> float:
    return float(10 * round(value))


def paid_of(name: str) -> list[tuple[str, str, float]]:
    """(pool, combination text, dividend per 100 yen) of the race's paying rows."""
    w1, w2, w3 = FINISH[name]
    fin = WIN_BOARDS[name][0]
    s = SCALE.get(name, 1.0)
    rows = [
        (WIN, str(w1), _yen(fin[w1] * 10 * s)),
        *((PLACE, str(h), _yen((1 + (fin[h] - 1) / 4) * 10 * s)) for h in (w1, w2, w3)),
        ("FORECAST", f"{w1},{w2}", _yen(fin[w1] * fin[w2] * 8 * s)),
        ("QUINELLA", ",".join(map(str, sorted((w1, w2)))), _yen(fin[w1] * fin[w2] * 4 * s)),
        *(
            (WIDE, f"{a},{b}", _yen((1 + fin[a] * fin[b] / 5) * 10 * s))
            for a, b in itertools.combinations(sorted((w1, w2, w3)), 2)
        ),
        ("TRIO", ",".join(map(str, sorted((w1, w2, w3)))), _yen(fin[w1] * fin[w2] * fin[w3] * s)),
        ("TIERCE", f"{w1},{w2},{w3}", _yen(fin[w1] * fin[w2] * fin[w3] * 5 * s)),
    ]
    if name in UNSCORED:
        rows = [(p, c, PLANTED) for p, c, _ in rows]
    return rows


def race_id(name: str) -> str:
    day, venue, no, _, _ = CARD[name]
    return f"jra:{day.isoformat()}:{venue}:{no:02d}"


def meeting_id(name: str) -> str:
    day, venue, *_ = CARD[name]
    return f"jra:{day.isoformat()}:{venue}"


def post_of(name: str) -> datetime:
    day, _, no, _, _ = CARD[name]
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(minutes=30 * no)


def place_of(win: Mapping[int, float]) -> dict[int, tuple[float, float]]:
    return {
        h: (round(1.0 + (w - 1.0) / 4.0, 2), round(1.0 + (w - 1.0) / 2.5, 2))
        for h, w in win.items()
    }


def wide_of(win: Mapping[int, float]) -> dict[tuple[int, int], tuple[float, float]]:
    out = {}
    for a, b in itertools.combinations(sorted(h for h in win if h <= 4), 2):
        lo = round(1.0 + win[a] * win[b] / 5.0, 2)
        out[(a, b)] = (lo, round(lo * 1.6, 2))
    return out


def make_board(name: str, source_k: int, at_k: int) -> RaceBoard:
    """The race's WIN board `source_k` (11, 6 or 0 = final) as the observed board at post - at_k,
    with Place and Wide boards derived from it."""
    post = post_of(name)
    win = WIN_BOARDS[name][source_k]
    at = post - timedelta(minutes=at_k)
    return RaceBoard(
        race_id=race_id(name),
        post_utc=post,
        at_utc=at,
        capture_utc=at,
        final=source_k == 0,
        win=dict(win),
        place=place_of(win),
        wide=wide_of(win),
        totals={WIN: 12_000_000.0, PLACE: 5_000_000.0, WIDE: 4_000_000.0},
        scratched=frozenset(),
    )


V2_BOARDS_AT = {11: 11, 6: 6}  # checkpoint -> the WIN_BOARDS key observed there
V1_BOARDS_AT = {10: 11, 5: 6, 2: 6}  # v1's checkpoints read the same synthetic boards


def make_race(name: str, *, boards_at: Mapping[int, int] = V2_BOARDS_AT):
    from horsetrack.countries.japan.research import predicted_final as pf

    day, _, _, race_class, surface = CARD[name]
    rows = paid_of(name)
    paid = pd.DataFrame(
        {
            "race_id": [race_id(name)] * len(rows),
            "pool": [p for p, _, _ in rows],
            "combination": [c for _, c, _ in rows],
            "dividend": [float(d) for _, _, d in rows],
            "is_refund": [False] * len(rows),
        }
    )
    return pf.RaceInput(
        race_id=race_id(name),
        race_date=day,
        meeting_id=meeting_id(name),
        race_class=race_class,
        surface=surface,
        boards={k: make_board(name, src, k) for k, src in boards_at.items()},
        final=make_board(name, 0, 0),
        paid=paid,
        brackets={h: h for h in WIN_BOARDS[name][0]},
    )


def study_races() -> list:
    return [make_race(n) for n in ("PRE", "A1", "HELD", "A2", "Q3", "B1", "C1")]


def ref_totals(assign: Mapping[str, str | None], races=SCORED) -> dict[tuple[str, int], tuple]:
    """(rule, k) -> (n_bets, n_tickets, n_meetings, staked, returned) when each race of `races`
    is projected with the fold `assign` gives it (a race assigned None is not scored)."""
    out = {}
    for rule in POOL_OF:
        for k in V2_CHECKPOINTS:
            bets = tickets = 0
            staked = returned = 0.0
            meetings = set()
            for name in races:
                fold = assign[name]
                if fold is None:
                    continue
                board = WIN_BOARDS[name][V2_BOARDS_AT[k]]
                projected = {h: ref_project(fold, WIN, o, k) for h, o in board.items()}
                picks = ref_select(rule, projected)
                if not picks:
                    continue
                bets, tickets = bets + 1, tickets + len(picks)
                staked += 100.0 * len(picks)
                returned += ref_return(paid_of(name), POOL_OF[rule], picks)
                meetings.add(meeting_id(name))
            out[(rule, k)] = (bets, tickets, len(meetings), staked, returned)
    return out


def ref_accuracy(
    assign: Mapping[str, str | None], races=SCORED
) -> dict[tuple[int, str, int], tuple]:
    """(k, pool, band of the T-k price) -> (n, mean |ln projected - ln final|, mean |ln T-k -
    ln final|) over every WIN, PLACE and Wide combination priced on both boards."""
    cells: dict[tuple[int, str, int], list] = {}
    for name in races:
        fold = assign[name]
        if fold is None:
            continue
        final = make_board(name, 0, 0)
        for k in V2_CHECKPOINTS:
            board = make_board(name, V2_BOARDS_AT[k], k)
            lows = {
                WIN: (board.win, final.win),
                PLACE: (
                    {h: f[0] for h, f in board.place.items()},
                    {h: f[0] for h, f in final.place.items()},
                ),
                WIDE: (
                    {c: f[0] for c, f in board.wide.items()},
                    {c: f[0] for c, f in final.wide.items()},
                ),
            }
            for pool, (now, fin) in lows.items():
                for key in now.keys() & fin.keys():
                    o, y = now[key], fin[key]
                    p = ref_project(fold, pool, o, k)
                    cells.setdefault((k, pool, ref_band(o)), []).append(
                        (abs(math.log(p) - math.log(y)), abs(math.log(o) - math.log(y)))
                    )
    return {
        key: (len(v), sum(e for e, _ in v) / len(v), sum(r for _, r in v) / len(v))
        for key, v in cells.items()
    }


FOLD_ASSIGN = {name: fold_of(CARD[name][0]) for name in CARD}
assert [FOLD_ASSIGN[n] for n in SCORED] == ["2020Q1", "2020Q1", "2020Q2", "2020Q4"]
assert FOLD_ASSIGN["PRE"] is None and FOLD_ASSIGN["Q3"] is None
assert FOLD_ASSIGN["HELD"] == "2026Q4"  # a fit exists: only the holdout rule drops it


# --------------------------------------------------------------------------- registries


def temp_registry(root: Path) -> Registry:
    return Registry(root / "registry" / "japan.jsonl", holdout_log=root / "holdout_log.jsonl")


def files_under(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []
