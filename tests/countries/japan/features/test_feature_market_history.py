"""The history stream of the concept `market` on stamps without fetch times (#1325, owner's answer
2026-12-08: Team-Nave first). No stamp is quarantined for a disagreement Team-Nave can settle:

- where the carriers price a stamp differently, Team-Nave's board is the board, taken whole (no
  price is filled in from JRA-VAN);
- where Team-Nave's polls of a stamp differ, its board is the highest-`seq` poll, taken whole,
  whatever the order of the file's rows;
- JRA-VAN's registration stands only where Team-Nave holds no board of the stamp (a board is the
  priced combinations of a stamp), and its registrations are merged as before: two prices for one
  combination are no board.

Synthetic data only (market_synth.py). Each race has a Win stamp T-6 both carriers price as OLD
and a stamp T-4 holding the case; at T-3 the board is T-4's (age 60 s), t5 still T-6's. A stamp
both carriers price equally is pinned by test_feature_market.py, as is the logged path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.features.registry import Reason
from horsetrack.countries.japan.features.store import build_concept
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Race, combo_page, runner_page

YEAR = 2021
HELD = date(2021, 11, 20)  # stood in as the one holdout day; no race of this module is on it
FIT = 1e-4  # the Harville fit recovers ln p to this

OLD = (2.0, 3.0, 6.0)  # T-6, both carriers
JV = (2.5, 3.5, 5.0)
NAVE = (3.2, 2.4, 5.5)
POLL_1 = (2.2, 3.6, 5.0)
POLL_2 = (2.8, 2.9, 4.4)  # horse 1 up, horses 2 and 3 down from POLL_1
POLL_3 = (2.4, 3.3, 4.7)  # between the two: neither the highest nor the lowest price


@dataclass(frozen=True)
class Case:
    jv: tuple | None  # JRA-VAN's T-4 prices (None: horse not on its board); None: no board
    nave: tuple  # Team-Nave's polls of T-4, in `seq` order
    expect: tuple  # the board at d, None for a horse it does not price


REVERSED = "polls differ, rows in reverse seq order"
CASES = {
    "carriers disagree": Case(JV, (NAVE,), NAVE),
    "nave lacks a horse jravan prices": Case(JV, ((2.4, 3.6, None),), (2.4, 3.6, None)),
    "nave prices a horse jravan lacks": Case((2.5, 3.5, None), (NAVE,), NAVE),
    "polls differ": Case(None, (POLL_1, POLL_2), POLL_2),
    "polls differ, jravan equal to the first": Case(POLL_1, (POLL_1, POLL_2), POLL_2),
    REVERSED: Case(JV, (POLL_1, POLL_2, POLL_3), POLL_3),
    "last poll lacks a horse": Case(None, (POLL_1, (2.8, 2.9, None)), (2.8, 2.9, None)),
    "nave holds no board of the stamp": Case(JV, (), JV),
    "nave's poll prices nothing": Case(JV, ((None, None, None),), JV),
}


def win_page(race: Race, minutes: int, odds: Sequence[float | None]):
    """A Win page; a None horse is left off, unless the page prices nothing at all."""
    absent = [h for h, o in enumerate(odds, start=1) if o is None]
    return runner_page(
        "WIN", race.t(minutes), odds, absent=absent if len(absent) < len(odds) else ()
    )


def win_race(number: int, jv: tuple | None, nave: tuple) -> Race:
    post = f"{9 + number // 2}:{number % 2 * 30:02d}"
    race = Race(f"jra:2021-05-01:TOK:{number:02d}", post, 3, number)
    race.jv = [win_page(race, 6, OLD)]
    race.tn = [win_page(race, 6, OLD), *(win_page(race, 4, odds) for odds in nave)]
    if jv is not None:
        race.jv.append(win_page(race, 4, jv))
    return race


WIN_RACES = {name: win_race(i, c.jv, c.nave) for i, (name, c) in enumerate(CASES.items(), 1)}
# JRA-VAN registering the T-4 stamp with two prices (board_t2 is rewritten below): with Team-Nave
# holding the stamp, and without.
SPLIT_WITH_NAVE = win_race(10, JV, (NAVE,))
SPLIT_ALONE = win_race(11, JV, ())

# Wide, eight runners, priced from Harville strengths: A8 at an older stamp, then a stamp polled
# twice (B8, then C8). "early": that stamp is more than an hour before the post, where only the
# latest exotic board is kept; "late": inside the hour.
A8 = (0.20, 0.24, 0.16, 0.12, 0.10, 0.08, 0.06, 0.04)
B8 = (0.25, 0.22, 0.14, 0.13, 0.09, 0.08, 0.05, 0.04)
C8 = (0.32, 0.18, 0.15, 0.11, 0.08, 0.07, 0.05, 0.04)


def wide_page(race: Race, minutes: int, p: Sequence[float]):
    low, high = ({legs: k / q for legs, q in ms.wide(p).items()} for k in (0.75, 1.5))
    return combo_page("QUINELLA_PLACE", race.t(minutes), low, high)


def wide_race(number: int, older: int, polled: int) -> Race:
    race = Race(f"jra:2021-05-01:NAK:{number:02d}", f"1{number}:00", 8, 20 + number)
    race.jv = [runner_page("WIN", race.t(polled), [0.8 / x for x in A8])]
    race.tn = [
        wide_page(race, older, A8),
        wide_page(race, polled, B8),
        wide_page(race, polled, C8),
    ]
    return race


WIDE_RACES = {"early": wide_race(1, 90, 70), "late": wide_race(2, 20, 8)}
RACES = (*WIN_RACES.values(), SPLIT_WITH_NAVE, SPLIT_ALONE, *WIDE_RACES.values())


def reverse_polls(root: Path, race: Race) -> None:
    """Team-Nave's Win rows of `race` rewritten highest `seq` first (values unchanged)."""
    path = ms.tn_path(root, "TAN", YEAR)
    rows = pq.read_table(path).to_pylist()
    mine = [i for i, r in enumerate(rows) if r["race_id"] == race.race_id]
    turned = sorted((rows[i] for i in mine), key=lambda r: -r["seq"])
    for i, row in zip(mine, turned, strict=True):
        rows[i] = row
    pq.write_table(pa.Table.from_pylist(rows, TN_SCHEMA), path)


def split_registration(root: Path, races: Sequence[Race]) -> None:
    """board_t2 registers each race's T-4 Win stamp at another price for horse 1 than board_t3."""
    path = syn.frame_path(root, "runners", "board_t2", f"{YEAR}.parquet")
    table = pq.read_table(path)
    ids = np.array(table.column("race_id").to_pylist())
    name = "board_t2_win_odds"
    odds = table.column(name).to_numpy(zero_copy_only=False).copy()
    for race in races:
        row = np.flatnonzero((ids == race.race_id) & np.isclose(odds, JV[0]))
        assert len(row) == 1, "board_t2 should hold the T-4 board"
        odds[row] = JV[0] + 1.0
    i = table.schema.get_field_index(name)
    field = table.schema.field(i)
    column = pa.array(odds, field.type, from_pandas=True)
    pq.write_table(table.set_column(i, field, column), path)


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory):
    """(race_id, horse_id) -> the row of `market` built at T-3 on this module's races."""
    root = (tmp_path_factory.mktemp("market-history") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        ms.write_world(root, RACES)
        reverse_polls(root, WIN_RACES[REVERSED])
        split_registration(root, (SPLIT_WITH_NAVE, SPLIT_ALONE))
        build_concept("market", "T-3", YEAR)
        yield syn.by_key(syn.read_store(root, "market", "T-3", YEAR))


def ln_shares(odds: Sequence[float | None]) -> dict[int, float]:
    inv = {h: 1.0 / float(np.float32(o)) for h, o in enumerate(odds, start=1) if o is not None}
    total = sum(inv.values())
    return {h: math.log(v / total) for h, v in inv.items()}


def check_win(rows: dict, race: Race, board: Sequence[float | None], age: float) -> None:
    """t3 holds `board` (aged `age` s at d), t5 the T-6 board."""
    at_d, before = ln_shares(board), ln_shares(OLD)
    for h in (1, 2, 3):
        row = rows[race.key(h)]
        assert row["win_ln_share_t5"] == pytest.approx(before[h], abs=1e-6)
        assert row["win_board_age_s"] == pytest.approx(age)
        if h in at_d:
            assert row["win_ln_share_t3"] == pytest.approx(at_d[h], abs=1e-6), h
        else:
            assert syn.isnull(row["win_ln_share_t3"]), h
            assert row["win_ln_share_t3__reason"] == Reason.NOT_PUBLISHED.value


@pytest.mark.parametrize("name", CASES)
def test_the_board_at_d_of_a_stamp_without_fetch_times(rows: dict, name: str) -> None:
    check_win(rows, WIN_RACES[name], CASES[name].expect, 60.0)


def test_team_naves_board_settles_a_stamp_jravan_registered_two_ways(rows: dict) -> None:
    check_win(rows, SPLIT_WITH_NAVE, NAVE, 60.0)


def test_jravan_alone_registering_a_stamp_two_ways_still_gives_no_board(rows: dict) -> None:
    check_win(rows, SPLIT_ALONE, OLD, 180.0)


@pytest.mark.parametrize("when", WIDE_RACES)
def test_an_exotic_stamp_polled_two_ways_holds_its_last_poll(rows: dict, when: str) -> None:
    race = WIDE_RACES[when]
    for h in range(1, 9):
        got = rows[race.key(h)]["xp_wide_ln_implied_d"]
        assert got == pytest.approx(math.log(C8[h - 1]), abs=FIT), h
