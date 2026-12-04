"""Ticket #1073: confirming the stack's flag again at T-3 and T-2 on our own logged days (Astra's
test 10; epic #1022's shared protocol of #1068-#1073).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.late_confirm``:

Constants
- ``UPDATES == (3.0, 2.0)``: the N = 2 fixed extensions of the incumbent, each one update at
  post - k after the incumbent's T-6 decision (the prior decision, always T-6).
- ``AGE_COLUMNS``: a mapping pool -> column name, with at least the keys "WIN", "PLACE",
  "QUINELLA" and "BRACKET_QUINELLA" (the logs' pool names); names are the coder's.
- ``INPUT_COLUMNS``: the update's model-input columns, holding at least ``innovation``,
  ``updated`` and every ``AGE_COLUMNS`` value, plus the cross-pool disagreement and pool growth
  columns (names and formulas the coder's; at least two more).
- ``FamilyNotFrozen``: an exception class.

Boards by fetch availability
- ``update_inputs(race, *, k) -> DataFrame``, pure. ``race`` a ``late_window.RaceLog`` (one race's
  rows as logged, docs/specs/odds-log.md, and its post time). Every pool's board at post - k is
  `late_window.board_at`'s: the latest capture whose rows of that pool were fetched (fetched_utc,
  else snapshot_utc) at or before post - k, pool by pool. A capture fetched after post - k is not
  on the board at T-k, whatever its snapshot time or page clock (`frame/blocks/logs.py`'s late
  board, which takes rows fetched up to the post, is never used). One row per runner priced on
  the Win board at post - k: race_id, horse_no (int), k (float), win_odds (the runner's price on
  that board) and every INPUT_COLUMNS column:
  - ``updated`` (bool): the Win board at post - k carries a later page clock (source_update_utc)
    than the Win board at post - 6;
  - ``innovation``: ln q_k - ln q_6, q = 1/O normalised over the runners priced on its own Win
    board, when updated; NaN when not (the same capture, or a new capture showing the same page
    clock): a capture with no update is never a zero move. An updated board whose shares did not
    change has innovation 0.0;
  - ``AGE_COLUMNS[pool]``: (post - k) less the page clock of that pool's board at post - k, in
    minutes (``late_window.Board.page_age_min``); NaN when the pool has no board then.

Coverage and operational availability (reported separately from the scored comparison)
- ``coverage(races, *, updates=UPDATES) -> DataFrame``: ``races`` an iterable of RaceLog. Over
  the races with a Win board at post - 6, one row per k of ``updates`` with k, n_races (those
  races), n_meetings (their distinct race day x venue, the venue the third field of the race id
  ``jra:<YYYY-MM-DD>:<VENUE>:<NN>``), n_updated (those whose Win board at post - k is updated in
  the sense above), n_updated_meetings (the distinct meetings of the updated races) and
  availability (n_updated / n_races).

The family
- ``confirm_spec(**overrides)``: the frozen spec dataclass, fields (at least) ``family_id``
  (a ``japan-`` id), ``updates`` (default UPDATES), ``min_meetings``, ``min_updates``,
  ``n_boot`` and ``seed``.
- ``variant_count(spec) == 2 * len(spec.updates) + 3`` (N extensions, N matched placebos, the
  incumbent, one nested selector, one combined C4): 7 by default.
- ``family_spec(spec) -> dict``: plain JSON with ``"variants": {"run": variant_count(spec)}``,
  differing with every field above; ``freeze(registry, spec) -> str``.
- ``run(rows, races, *, spec, registry, out_dir)``: ``rows`` the incumbent's rows, one per race x
  horse x checkpoint (11 and 6) with race_id (the logs' race id), horse_no (the logs' runner
  number), horse_id, meeting_id, race_date, member_fold, checkpoint, p (the frozen incumbent's
  out-of-fold stack p), ln_q_proj, win_odds, won, win_dividend and starter; rows of races we did
  not log (the JRA-VAN history) are among them. ``races`` the logged RaceLogs. Refuses with
  ``FamilyNotFrozen`` before it touches ``rows`` or ``races``, with nothing recorded or written,
  unless ``spec.family_id`` is frozen with exactly ``family_spec(spec)``. Drops every holdout
  day (rows and logs; the holdout is never opened). Compares the incumbent (T-6) with each
  extension on the same logged races only (logger coverage is never mixed with the history).
  Appends one record per variant to ``spec.family_id``, params "role" one of "extension",
  "placebo", "incumbent", "selector", "c4"; "k" (the update minute) on an extension or placebo;
  "n_races" (the logged races compared) on the incumbent and every extension; on every
  extension "n_updates" and "n_meetings" (``coverage``'s n_updated and n_updated_meetings at its
  k over the run's development logged races) and "resolved" (n_updates >= spec.min_updates and
  n_meetings >= spec.min_meetings; too few to resolve is an outcome, never an error). Writes the
  private report under ``out_dir``. Returns a result with ``report`` (its path), ``coverage``
  (``coverage``'s table over the development logged races) and ``pairings`` (a DataFrame:
  variant, against, n_races, gain, gain_lo, gain_hi; one row per extension against the
  incumbent).

Every value is made up; registries are temp files and the data directory a temp directory.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import late_window as lw

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
FINAL = "最終オッズ"
WIN, PLACE, QN, BQ = "WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA"
LOGGED_POOLS = (WIN, PLACE, QN)  # no bracket page is ever logged in these fixtures
TOTAL = "__pool__"
UPDATES = (3.0, 2.0)
ROLES = {"extension", "placebo", "incumbent", "selector", "c4"}
TAKE = 0.8


def lc():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import late_confirm as module

    return module


# --------------------------------------------------------------------------- synthetic logs


@dataclass(frozen=True)
class Capture:
    """One logged capture: its pages fetched `fetch_min` minutes before the post (per pool
    `pool_fetch` when given), its snapshot `snap_lag_s` before its Win fetch, its page clock
    `clock_min` minutes before the post (default 40 s before the Win fetch; none on a final
    page)."""

    fetch_min: float
    win: dict  # horse number -> Win price
    clock_min: float | None = None
    pools: tuple = LOGGED_POOLS
    pool_fetch: dict = field(default_factory=dict)
    snap_lag_s: float = 3.0
    final: bool = False

    def fetch_of(self, pool: str) -> float:
        return self.pool_fetch.get(pool, self.fetch_min)

    def clock(self) -> float | None:
        if self.final:
            return None
        return self.fetch_min + 40 / 60 if self.clock_min is None else self.clock_min


def pool_prices(win: dict, pools: tuple) -> dict[str, dict[str, float]]:
    horses = sorted(win)
    out: dict[str, dict[str, float]] = {}
    if WIN in pools:
        out[WIN] = {str(h): win[h] for h in horses}
    if PLACE in pools:
        out[PLACE] = {str(h): round(1.0 + (win[h] - 1.0) / 3.5, 1) for h in horses}
    if QN in pools:
        out[QN] = {
            f"{a},{b}": round(1.0 + 0.45 * win[a] * win[b], 1) for a, b in combinations(horses, 2)
        }
    return out


@dataclass(frozen=True)
class Race:
    race_id: str
    post: datetime
    captures: tuple

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def meeting(self) -> tuple[str, str]:
        parts = self.race_id.split(":")
        return parts[1], parts[2]

    def capture_rows(self, c: Capture) -> list[dict]:
        fetch_at = self.post - timedelta(minutes=c.fetch_min)
        snap = fetch_at - timedelta(seconds=c.snap_lag_s)
        clock = None if c.final else self.post - timedelta(minutes=c.clock())
        local = (clock or fetch_at).astimezone(JST)
        state = FINAL if c.final else f"{local.hour}時{local.minute}分現在オッズ"
        total = 2_500_000.0 if c.final else round(1_000_000.0 * (1 + 0.1 * (12 - c.fetch_min)))
        rows = []
        for pool, board in pool_prices(c.win, c.pools).items():
            fetched = self.post - timedelta(minutes=c.fetch_of(pool))
            base = {
                "snapshot_utc": snap.isoformat(),
                "race_id": self.race_id,
                "source_update_utc": None if clock is None else clock.isoformat(),
                "pool": pool,
                "fetched_utc": fetched.isoformat(),
                "page_state": state,
                "status_raw": None,
            }
            for combination, odds in board.items():
                row = {**base, "combination": combination, "odds": odds}
                if pool == PLACE:
                    row["odds_hi"] = round(odds * 1.6, 1)
                rows.append(row)
            if pool in (WIN, PLACE):
                rows.append({**base, "combination": TOTAL, "odds": None, "investment": total})
        return rows

    def log(self) -> lw.RaceLog:
        rows = [row for c in self.captures for row in self.capture_rows(c)]
        return lw.RaceLog(
            race_id=self.race_id, race_date=self.day, post_utc=self.post, rows=pd.DataFrame(rows)
        )


def at(day: date, hh: int, mm: int) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC)


def race_id(day: date, venue: str, no: int) -> str:
    return f"jra:{day.isoformat()}:{venue}:{no:02d}"


# --------------------------------------------------------------------------- reference rules


def board_capture(race: Race, pool: str, k: float) -> Capture | None:
    """The capture whose `pool` page is the latest fetched at or before post - k: the
    availability rule applied to the fixture's own schedule, independent of the code."""
    eligible = [
        c for c in race.captures if not c.final and pool in c.pools and c.fetch_of(pool) >= k - 1e-9
    ]
    return min(eligible, key=lambda c: c.fetch_of(pool)) if eligible else None


def is_updated(race: Race, k: float) -> bool:
    ref, now = board_capture(race, WIN, 6.0), board_capture(race, WIN, k)
    return ref is not None and now is not None and now.clock() < ref.clock() - 1e-9


def ln_q(win: dict) -> dict[int, float]:
    total = sum(1.0 / o for o in win.values())
    return {h: math.log((1.0 / o) / total) for h, o in win.items()}


def own_coverage(races: list[Race], updates=UPDATES) -> dict[float, dict]:
    with_t6 = [r for r in races if board_capture(r, WIN, 6.0) is not None]
    out = {}
    for k in updates:
        updated = [r for r in with_t6 if is_updated(r, k)]
        out[float(k)] = {
            "n_races": len(with_t6),
            "n_meetings": len({r.meeting for r in with_t6}),
            "n_updated": len(updated),
            "n_updated_meetings": len({r.meeting for r in updated}),
            "availability": len(updated) / len(with_t6) if with_t6 else math.nan,
        }
    return out


def odds_of(rng: np.random.Generator, n: int) -> dict[int, float]:
    q = rng.dirichlet(np.full(n, 1.5))
    return {h: round(max(TAKE / float(q[h - 1]), 1.1), 1) for h in range(1, n + 1)}


def reversed_odds(win: dict) -> dict:
    horses = sorted(win)
    return {h: win[horses[-1 - i]] for i, h in enumerate(horses)}


def by_horse(got: pd.DataFrame) -> dict[int, pd.Series]:
    assert not got["horse_no"].duplicated().any(), "one row per runner"
    return {int(row["horse_no"]): row for _, row in got.iterrows()}


def missing(value) -> bool:
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def inputs(race: Race, k: float) -> pd.DataFrame:
    got = lc().update_inputs(race.log(), k=k)
    assert set(got["race_id"].astype(str)) <= {race.race_id}
    assert np.allclose(got["k"].astype(float), k), "the k column"
    return got


# --------------------------------------------------------------------------- the spec


def test_the_family_counts_2n_plus_3_variants():
    """Pre-registration: two fixed extensions (one update at T-3, one at T-2), each with its
    matched placebo, the incumbent, one nested selector and one combined C4: 2N + 3 = 7, and
    fewer with fewer updates; the frozen spec names its updates and thresholds."""
    module = lc()
    assert tuple(float(k) for k in module.UPDATES) == UPDATES
    default = module.confirm_spec()
    assert str(default.family_id).startswith("japan-")
    assert tuple(float(k) for k in default.updates) == UPDATES
    assert module.variant_count(default) == 7
    assert module.family_spec(default)["variants"]["run"] == 7
    for updates in ((3.0,), (2.0,), (3.0, 2.0)):
        spec = module.confirm_spec(updates=updates)
        assert module.variant_count(spec) == 2 * len(updates) + 3, updates
        assert module.family_spec(spec)["variants"]["run"] == 2 * len(updates) + 3, updates
    base = module.family_spec(module.confirm_spec(seed=1))
    for change in (
        {"seed": 2},
        {"updates": (3.0,)},
        {"min_meetings": default.min_meetings + 7},
        {"min_updates": default.min_updates + 7},
    ):
        assert module.family_spec(module.confirm_spec(**({"seed": 1} | change))) != base, change

    columns = set(module.INPUT_COLUMNS)
    assert {"WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA"} <= set(module.AGE_COLUMNS)
    needed = {"innovation", "updated", *module.AGE_COLUMNS.values()}
    assert needed <= columns, needed - columns
    assert len(columns - needed) >= 2, "no cross-pool disagreement or pool growth input"


# --------------------------------------------------------------------------- boards by fetch time


def straddle_race(seed: int, lag_s: float) -> tuple[Race, dict[str, Capture]]:
    """A race whose boards at T-3 and T-2 each have a capture taken before post - k (snapshot and
    page clock earlier) but fetched `lag_s` seconds after it, priced in reverse; and a capture
    whose Win page is in before T-3 but whose Place and Quinella pages come after T-3."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 11))
    day = date(2026, 11, 7)
    rid = race_id(day, "TOK", int(rng.integers(1, 12)))
    post = at(day, 4, 25)
    c6 = Capture(6.2, odds_of(rng, n))
    c4 = Capture(3.6, odds_of(rng, n), pool_fetch={PLACE: 2.95, QN: 2.95})
    s3 = Capture(3.0 - lag_s / 60, reversed_odds(odds_of(rng, n)), clock_min=3.0 + 20 / 60,
                 pools=(WIN, QN), snap_lag_s=lag_s + 6.0)  # fmt: skip
    c25 = Capture(2.6, odds_of(rng, n))
    s2 = Capture(2.0 - lag_s / 60, reversed_odds(odds_of(rng, n)), clock_min=2.0 + 20 / 60,
                 pools=(WIN, QN), snap_lag_s=lag_s + 6.0)  # fmt: skip
    final = Capture(-1.0, odds_of(rng, n), final=True)
    race = Race(rid, post, (Capture(11.2, odds_of(rng, n)), c6, c4, s3, c25, s2, final))
    return race, {"c6": c6, "c4": c4, "s3": s3, "c25": c25, "s2": s2}


def assert_board(got: pd.DataFrame, race: Race, k: float) -> None:
    """Every row at k against the fixture's own availability rule."""
    module = lc()
    win = board_capture(race, WIN, k)
    ref = board_capture(race, WIN, 6.0)
    rows = by_horse(got)
    assert set(rows) == set(win.win), f"T-{k}: runners {sorted(rows)}"
    updated = is_updated(race, k)
    now, before = ln_q(win.win), ln_q(ref.win)
    for h, row in rows.items():
        assert float(row["win_odds"]) == pytest.approx(win.win[h]), f"T-{k} horse {h} price"
        assert bool(row["updated"]) is updated, f"T-{k} horse {h} updated"
        if updated:
            assert float(row["innovation"]) == pytest.approx(now[h] - before[h], abs=1e-9)
        else:
            assert missing(row["innovation"]), f"T-{k} horse {h}: no update but a move"
        for pool, column in module.AGE_COLUMNS.items():
            board = board_capture(race, pool, k)
            if board is None:
                assert missing(row[column]), f"T-{k} {pool}: no board but an age"
            else:
                want = board.clock() - k
                assert float(row[column]) == pytest.approx(want, abs=1e-6), f"T-{k} {pool} age"


@pytest.mark.parametrize("lag_s", [1.0, 4.0, 20.0])
def test_a_board_fetched_after_post_minus_k_is_not_available_at_t_k(lag_s):
    """Boards are reconstructed by fetch time, pool by pool: a capture snapped and stamped before
    post - k but fetched after it is not on the T-k board (logs.py's assembled board would take
    it), and a Quinella or Place page fetched after post - k is not either, even when its
    capture's Win page was in time."""
    race, c = straddle_race(1073 + int(lag_s), lag_s)
    for k in UPDATES:
        assert_board(inputs(race, k), race, k)

    # the hand values the rule above stands for
    t3 = by_horse(inputs(race, 3.0))
    ages = lc().AGE_COLUMNS
    for h, row in t3.items():
        assert float(row["win_odds"]) == pytest.approx(c["c4"].win[h]), "T-3 is c4's Win page"
    assert any(c["s3"].win[h] != c["c4"].win[h] for h in t3), "premise: s3 is priced apart"
    some = next(iter(t3.values()))
    assert float(some[ages[WIN]]) == pytest.approx(c["c4"].clock() - 3.0, abs=1e-6)
    # c4's Place and Quinella pages came after T-3: those boards are still c6's at T-3
    assert float(some[ages[QN]]) == pytest.approx(c["c6"].clock() - 3.0, abs=1e-6)
    assert float(some[ages[PLACE]]) == pytest.approx(c["c6"].clock() - 3.0, abs=1e-6)
    assert missing(some[ages[BQ]]), "no bracket page was logged: its age is missing, not 0"
    t2 = by_horse(inputs(race, 2.0))
    for h, row in t2.items():
        assert float(row["win_odds"]) == pytest.approx(c["c25"].win[h]), "T-2 is c25's Win page"


@pytest.mark.parametrize("lag_s", [1.0, 4.0, 20.0])
def test_an_update_fetched_late_counts_only_from_when_it_was_fetched(lag_s):
    """A race whose only capture after T-6 straddles T-3 (snapped and stamped before, fetched
    after): no update at T-3 (the T-6 board stands, no move), an update at T-2 (it is in by
    then)."""
    rng = np.random.default_rng(int(lag_s) + 7)
    n = 9
    day = date(2026, 11, 8)
    c6 = Capture(6.3, odds_of(rng, n))
    s3 = Capture(3.0 - lag_s / 60, odds_of(rng, n), clock_min=3.0 + 20 / 60,
                 snap_lag_s=lag_s + 6.0)  # fmt: skip
    race = Race(race_id(day, "KYO", 5), at(day, 5, 5),
                (c6, s3, Capture(-1.0, odds_of(rng, n), final=True)))  # fmt: skip
    t3 = by_horse(inputs(race, 3.0))
    for h, row in t3.items():
        assert float(row["win_odds"]) == pytest.approx(c6.win[h]), "T-3 read a late fetch"
        assert not bool(row["updated"]) and missing(row["innovation"]), h
    t2 = by_horse(inputs(race, 2.0))
    now, before = ln_q(s3.win), ln_q(c6.win)
    for h, row in t2.items():
        assert bool(row["updated"]), h
        assert float(row["innovation"]) == pytest.approx(now[h] - before[h], abs=1e-9), h
    for k in UPDATES:
        assert_board(inputs(race, k), race, k)


# --------------------------------------------------------------------------- no update vs zero


def test_no_update_is_distinct_from_a_zero_move():
    """A capture with no update (no capture since T-6, or a new capture showing the T-6 page
    clock) has updated False and a missing innovation; an updated board whose prices did not
    change has updated True and an innovation of exactly zero; a moved board its own move."""
    rng = np.random.default_rng(10730)
    day = date(2026, 11, 14)
    cases = {}
    for no, case in enumerate(("none", "same clock", "zero", "moved"), start=1):
        n = int(rng.integers(6, 12))
        odds6 = odds_of(rng, n)
        c6 = Capture(6.4, odds6, clock_min=6.9)
        later = {
            "none": (),
            "same clock": (Capture(4.0, odds6, clock_min=6.9),),
            "zero": (Capture(4.0, odds6, clock_min=4.5),),
            "moved": (Capture(4.0, odds_of(rng, n), clock_min=4.5),),
        }[case]
        final = Capture(-1.0, odds_of(rng, n), final=True)
        cases[case] = Race(race_id(day, "HAN", no), at(day, 2 + no, 15), (c6, *later, final))

    for k in UPDATES:
        for case, race in cases.items():
            rows = by_horse(inputs(race, k))
            assert rows, f"{case}: no rows at T-{k}"
            for h, row in rows.items():
                if case in ("none", "same clock"):
                    assert not bool(row["updated"]), (case, k, h)
                    assert missing(row["innovation"]), f"{case} T-{k}: no update read as a move"
                elif case == "zero":
                    assert bool(row["updated"]), (case, k, h)
                    assert not missing(row["innovation"]), "a measured zero move went missing"
                    assert float(row["innovation"]) == pytest.approx(0.0, abs=1e-12)
            if case == "moved":
                moved = [abs(float(r["innovation"])) for r in rows.values()]
                assert all(bool(r["updated"]) for r in rows.values())
                assert max(moved) > 0.01, "premise: the moved board moved"
            assert_board(inputs(race, k), race, k)

    # coverage counts the updates, never the captures without one
    table = lc().coverage([race.log() for race in cases.values()])
    got = {float(r["k"]): r for _, r in table.iterrows()}
    for k in UPDATES:
        assert int(got[k]["n_races"]) == 4
        assert int(got[k]["n_updated"]) == 2, f"T-{k}: a capture with no update counted"


# --------------------------------------------------------------------------- coverage


def coverage_races() -> list[Race]:
    """Two days x two venues: updated before T-3 (and so at T-2), updated only between T-3 and
    T-2, no capture after T-6, a new capture with the T-6 page clock, a capture fetched just
    after T-3, and a race the logger joined after T-6 (no T-6 board: not compared)."""
    rng = np.random.default_rng(1731)
    d1, d2 = date(2026, 10, 17), date(2026, 10, 18)

    def race(day, venue, no, pattern):
        n = int(rng.integers(7, 12))
        odds = [odds_of(rng, n) for _ in range(4)]
        first = Capture(6.5, odds[0], clock_min=7.0)
        later = {
            "both": (Capture(3.8, odds[1]), Capture(2.3, odds[2])),
            "late only": (Capture(2.4, odds[1]),),
            "none": (),
            "same clock": (Capture(3.5, odds[0], clock_min=7.0),),
            "straddle": (Capture(2.95, odds[1], clock_min=3.4, snap_lag_s=10.0),),
            "joined late": (),
        }[pattern]
        captures = (Capture(4.4, odds[3]),) if pattern == "joined late" else (first, *later)
        final = Capture(-1.0, odds_of(rng, n), final=True)
        return Race(race_id(day, venue, no), at(day, 1 + no, 35), (*captures, final))

    return [
        race(d1, "TOK", 1, "both"),
        race(d1, "TOK", 2, "none"),
        race(d1, "KYO", 1, "late only"),
        race(d2, "TOK", 1, "same clock"),
        race(d2, "TOK", 2, "straddle"),
        race(d2, "KYO", 1, "joined late"),
        race(d2, "KYO", 2, "none"),
    ]


def test_coverage_reports_races_meetings_and_fresh_boards_per_update():
    """Coverage and the number of meetings, and the operational availability (the share of the
    compared races with a fresh board in time), per update, by fetch time."""
    races = coverage_races()
    table = lc().coverage([race.log() for race in races])
    want = own_coverage(races)
    # the hand values the reference stands for
    assert want[3.0] | {"availability": 0} == {
        "n_races": 6, "n_meetings": 4, "n_updated": 1, "n_updated_meetings": 1, "availability": 0
    }  # fmt: skip
    assert want[2.0]["n_updated"] == 3 and want[2.0]["n_updated_meetings"] == 3

    assert len(table) == len(UPDATES)
    got = {float(r["k"]): r for _, r in table.iterrows()}
    assert set(got) == set(UPDATES)
    for k, expected in want.items():
        for column, value in expected.items():
            assert float(got[k][column]) == pytest.approx(value), (k, column)

    # fewer updates asked, fewer rows
    one = lc().coverage([race.log() for race in races], updates=(2.0,))
    assert [float(k) for k in one["k"]] == [2.0]


# --------------------------------------------------------------------------- the run world

FOLDS = ("2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01")
LOGGED_FOLDS = FOLDS[-2:]
HOLDOUT_DAYS = (date(2026, 11, 29), date(2026, 12, 1))
VENUES = ("TOK", "KYO")
RACES_PER_VENUE = 4
PATTERNS = ("both", "late only", "none", "same clock", "straddle", "both", "late only")


def fold_days(fold: str) -> list[date]:
    start = date.fromisoformat(fold)
    days = [start + timedelta(days=d) for d in (5, 12)]
    if fold == FOLDS[-1]:
        days += list(HOLDOUT_DAYS)
    return days


def log_norm(x: np.ndarray) -> np.ndarray:
    top = x.max()
    return x - top - math.log(float(np.exp(x - top).sum()))


def as_odds(board: np.ndarray) -> dict[int, float]:
    return {h: round(max(TAKE / math.exp(v), 1.1), 1) for h, v in enumerate(board, start=1)}


def odds_ln_q(odds: dict[int, float]) -> np.ndarray:
    q = np.array([1.0 / odds[h] for h in sorted(odds)])
    return np.log(q / q.sum())


@dataclass
class World:
    rows: pd.DataFrame
    races: list[Race]  # every logged race, holdout days included

    def dev_races(self) -> list[Race]:
        return [r for r in self.races if r.day not in HOLDOUT_DAYS]


def make_world(seed: int = 1073) -> World:
    """Six monthly folds of 2 days x 2 venues x 4 races; the last two folds logged (every TOK
    race and KYO's first two), plus two holdout days in the last. A planted model signal s leans
    the stack's p, the late moves and the winner; a holdout winner pays 1,000,000 yen."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    races: list[Race] = []
    count = 0
    for fold in FOLDS:
        for day in fold_days(fold):
            for venue in VENUES:
                for no in range(1, RACES_PER_VENUE + 1):
                    n = 8
                    rid = race_id(day, venue, no)
                    post = at(day, 1 + no, 5 + 20 * VENUES.index(venue))
                    s = rng.normal(0.0, 1.0, n)
                    b11 = log_norm(rng.normal(0.0, 0.9, n))
                    b6 = log_norm(b11 + 0.15 * s + rng.normal(0.0, 0.08, n))
                    b3 = log_norm(b6 + 0.15 * s + rng.normal(0.0, 0.06, n))
                    b2 = log_norm(b3 + 0.05 * s + rng.normal(0.0, 0.04, n))
                    bf = log_norm(b2 + rng.normal(0.0, 0.03, n))
                    o = {cp: as_odds(b) for cp, b in ((11, b11), (6, b6), (3, b3), (2, b2))}
                    final_odds = as_odds(bf)
                    winner = int(np.argmax(bf + 0.6 * s + rng.gumbel(size=n)))
                    held = day in HOLDOUT_DAYS
                    for cp in (11, 6):
                        lnq = odds_ln_q(o[cp])
                        p = np.exp(log_norm(lnq + 0.6 * s))
                        for i in range(n):
                            h = i + 1
                            rows.append(
                                {
                                    "race_id": rid,
                                    "horse_no": h,
                                    "horse_id": f"{rid}-h{h:02d}",
                                    "meeting_id": f"{day.isoformat()}:{venue}",
                                    "race_date": day,
                                    "member_fold": fold,
                                    "checkpoint": cp,
                                    "p": float(p[i]),
                                    "ln_q_proj": float(lnq[i]),
                                    "win_odds": float(o[cp][h]),
                                    "won": i == winner,
                                    "win_dividend": (
                                        (1_000_000.0 if held else round(100 * final_odds[h], -1))
                                        if i == winner
                                        else math.nan
                                    ),
                                    "starter": True,
                                }
                            )
                    if fold not in LOGGED_FOLDS or (venue == "KYO" and no > 2):
                        continue
                    pattern = PATTERNS[count % len(PATTERNS)]
                    count += 1
                    early = (Capture(11.2, o[11]), Capture(6.3, o[6]))
                    later = {
                        "both": (Capture(3.7, o[3]), Capture(2.4, o[2])),
                        "late only": (Capture(2.5, o[2]),),
                        "none": (),
                        "same clock": (Capture(3.7, o[6], clock_min=6.3 + 40 / 60),),
                        "straddle": (Capture(3.0 - 5 / 60, o[3], clock_min=3.3, snap_lag_s=12.0),),
                    }[pattern]
                    if no == 4 and venue == "TOK" and day == fold_days(fold)[0]:
                        early = (Capture(4.6, o[3]),)  # the logger joined after T-6
                        later = ()
                    final = Capture(-1.0, final_odds, final=True)
                    races.append(Race(rid, post, (*early, *later, final)))
    frame = pd.DataFrame(rows).astype({"horse_no": "int64", "checkpoint": "int64", "won": "bool"})
    return World(rows=frame, races=races)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def run_spec(**overrides):
    fields = dict(min_meetings=1, min_updates=1, n_boot=50, seed=1073)
    return lc().confirm_spec(**(fields | overrides))


@dataclass
class _Run:
    spec: object
    registry: Registry
    result: object
    data_dir: Path

    def records(self) -> list:
        return [r for r in self.registry.records() if r.family_id == self.spec.family_id]


def _do_run(root: Path, world: World, spec) -> _Run:
    module = lc()
    registry = new_registry(root)
    data_dir = root / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module.freeze(registry, spec)
        result = module.run(
            world.rows,
            [race.log() for race in world.races],
            spec=spec,
            registry=registry,
            out_dir=data_dir / "reports",
        )
    return _Run(spec, registry, result, data_dir)


@pytest.fixture(scope="module")
def world() -> World:
    out = make_world()
    for day in HOLDOUT_DAYS:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in set(out.rows["race_date"]) - set(HOLDOUT_DAYS):
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    want = own_coverage(out.dev_races())
    for k in UPDATES:
        assert want[k]["n_updated_meetings"] >= 2, f"premise: updates at T-{k} in 2+ meetings"
        assert want[k]["n_updated"] < want[k]["n_races"], "premise: some races without update"
    assert want[3.0]["n_updated"] != want[2.0]["n_updated"], "premise: coverage differs by k"
    return out


@pytest.fixture(scope="module")
def runs(world, tmp_path_factory):
    """The run with thresholds every update clears, and with one no logged sample can."""
    resolvable = _do_run(tmp_path_factory.mktemp("resolvable"), world, run_spec())
    too_few = _do_run(
        tmp_path_factory.mktemp("too_few"), world, run_spec(min_meetings=10**6, min_updates=10**6)
    )
    return {"resolvable": resolvable, "too_few": too_few}


# --------------------------------------------------------------------------- the run


class _Untouchable:
    """Rows or logs a refused run must not touch."""

    def __getattr__(self, name):
        raise AssertionError(f"the run read .{name} before checking the frozen spec")

    def __getitem__(self, key):
        raise AssertionError("the run read [...] before checking the frozen spec")

    def __len__(self):
        raise AssertionError("the run read len() before checking the frozen spec")

    def __iter__(self):
        raise AssertionError("the run iterated before checking the frozen spec")


@pytest.mark.parametrize("case", ("never frozen", "frozen with another spec"))
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """Pre-registration: `run` refuses with FamilyNotFrozen unless the family is frozen with
    exactly this spec, before it touches the rows or the logs, with no record appended and no
    file written."""
    module = lc()
    spec = run_spec()
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        registry.freeze_family(spec.family_id, module.family_spec(run_spec(seed=1)))
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                _Untouchable(),
                _Untouchable(),
                spec=spec,
                registry=registry,
                out_dir=data_dir / "reports",
            )
    assert [r for r in registry.records() if r.family_id == spec.family_id] == []
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def test_every_variant_is_a_record(runs):
    """DoD: one record per variant (the T-3 and T-2 extensions, a placebo each, the incumbent,
    the nested selector and the combined C4), whether or not the sample resolves anything."""
    for name, run in runs.items():
        records = run.records()
        assert len(records) == lc().variant_count(run.spec) == 7, (name, len(records))
        assert len({r.variant for r in records}) == 7, f"{name}: a variant recorded twice"
        roles = Counter(r.params.get("role") for r in records)
        assert roles == {"extension": 2, "placebo": 2, "incumbent": 1, "selector": 1, "c4": 1}, (
            name,
            roles,
        )
        for role in ("extension", "placebo"):
            ks = sorted(float(r.params.get("k")) for r in records if r.params.get("role") == role)
            assert ks == sorted(UPDATES), (name, role, ks)
        report = Path(run.result.report)
        assert report.is_file() and report.is_relative_to(run.data_dir / "reports"), name


def test_t3_and_t2_are_compared_with_t6_on_the_same_logged_races(runs, world):
    """The incumbent (T-6) and each extension are scored on one common set of logged races: the
    same count for all three, never more than the development races we logged with a T-6 board
    (rows of races we did not log, and holdout days, never enter), and each extension is paired
    with the incumbent."""
    run = runs["resolvable"]
    records = run.records()
    incumbent = [r for r in records if r.params.get("role") == "incumbent"]
    extensions = [r for r in records if r.params.get("role") == "extension"]
    assert len(incumbent) == 1 and len(extensions) == 2
    n_races = int(incumbent[0].params["n_races"])
    logged = own_coverage(world.dev_races())[3.0]["n_races"]
    unlogged = world.rows["race_id"].nunique() - len(world.races)
    assert unlogged > logged, "premise: most rows are of races we never logged"
    assert 0 < n_races <= logged, f"the incumbent compared on {n_races} races, {logged} logged"

    pairings = run.result.pairings
    for record in extensions:
        assert int(record.params["n_races"]) == n_races, f"T-{record.params['k']}: other races"
        hit = pairings.loc[
            (pairings["variant"].astype(str) == record.variant)
            & (pairings["against"].astype(str) == incumbent[0].variant)
        ]
        assert len(hit) == 1, f"no single pairing of {record.variant} against the incumbent"
        assert int(hit.iloc[0]["n_races"]) == n_races
        for column in ("gain", "gain_lo", "gain_hi"):
            assert column in hit.columns, column


def test_coverage_and_meetings_are_reported_and_too_few_is_an_outcome(runs, world):
    """The run reports coverage per update over its development logged races (holdout days
    dropped), each extension carries its updates and meetings, and a sample too small for the
    spec's thresholds is recorded as unresolved rather than refused."""
    want = own_coverage(world.dev_races())
    for name, run in runs.items():
        table = run.result.coverage
        got = {float(r["k"]): r for _, r in table.iterrows()}
        assert set(got) == set(UPDATES), name
        for k, expected in want.items():
            for column, value in expected.items():
                assert float(got[k][column]) == pytest.approx(value), (name, k, column)
        for record in run.records():
            if record.params.get("role") != "extension":
                continue
            k = float(record.params["k"])
            assert int(record.params["n_updates"]) == want[k]["n_updated"], (name, k)
            assert int(record.params["n_meetings"]) == want[k]["n_updated_meetings"], (name, k)
            assert bool(record.params["resolved"]) is (name == "resolvable"), (name, k)


def test_holdout_days_never_reach_the_report(runs, world):
    """D14: the logged holdout races are in the input but nowhere in the report, and the
    holdout is never opened (LockedHoldout.open raises during the runs)."""
    held = {r.race_id for r in world.races if r.day in HOLDOUT_DAYS}
    assert held, "premise: holdout races were logged"
    for name, run in runs.items():
        report = Path(run.result.report).read_text(encoding="utf-8")
        named = [rid for rid in held if rid in report]
        assert not named, f"{name}: the report names holdout races {named[:3]}"
        day_names = [d.isoformat() for d in HOLDOUT_DAYS if d.isoformat() in report]
        assert not day_names, f"{name}: the report names holdout days {day_names}"
