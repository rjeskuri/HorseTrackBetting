"""JRDB 10am-board proxies for the floor and co-placer rules (ticket #84, epic #72; 08 §5.4 step 2,
§4 E14, E15).

Contract pinned here (`horsetrack.countries.japan.studies.jrdb_board`). Where the ticket left a
choice open, the test-author's choice is marked (*).

- `board_10am(con, race_ids, *, rules, decision_utc=None) -> pd.DataFrame`: JRDB's pre-race board
  of `race_ids` from the store table `jrdb_pre_race` in the DuckDB connection `con`, read through
  `core.store.asof.read_asof` at the JRDB release time. Columns `race_id`, `horse_id`, `odds` and
  `available_utc` (the ticket's; (*) others may follow them), at most one row per runner, only for
  the requested races. The board is TYB's `tyb_win_odds` taken at `tyb_odds_time` ("HHMM" on the
  clock of `rules["tz"]` on `race_date`), the board #103's `board_vs_final.jrdb_board` reads.
  availability.yaml has no release-time rule for it (its `tyb_` columns are labels), so by the
  owner's amendment of 2026-11-27 the release time is a counted variant: (*) `rules` is #103's
  rule, `{"tz": ..., "release_lag_min": minutes}`; a row is released at its odds time plus the lag,
  and `available_utc` is that instant, timezone-aware. (*) `decision_utc` is `jrdb_board`'s: a
  Series of timezone-aware instants indexed by race_id, each race's own t. A runner is on the
  board at t only if available_utc <= its race's t (the boundary included); a race without a t has
  no board; without `decision_utc` the board is read as of now. A row without a release time (no
  odds time, or one that is not a clock time) is on no board. `odds` is never filled from another
  price (the store's final `runners.win_odds`, a `final_odds` table, KYI's `kyi_base_odds`): a
  runner without TYB odds is absent or null.
- (*) `select_10am(con, race_ids, *, rules, decision_utc=None) -> pd.DataFrame`: the picks made on
  `board_10am`'s board (same arguments), one row per selected runner: `hypothesis_id` ("E14" or
  "E15"), `race_id`, and the runner as `horse_no` or `horse_id`. Other columns are allowed; a
  `variant` column, if there is one, groups the picks of each variant.
  - E14, heavy-favourite Place: the board's unique favourite when it is heavy. The cut-off is the
    frozen spec's; these tests only bound it: a favourite at or under 1.1 (#82's floor) with five
    or more runners priced is heavy, one at 1.6 or over is not, and no pick is priced above 1.5.
  - E15 step 2, #83's `step2_selections` on this board: five or more runners priced on the board,
    a unique favourite at or under 1.5 (within 1e-9), then the runners ranked 2 and 3 by board WIN
    odds (rank = 1 + the runners priced strictly shorter).
  The selection reads the JRDB board only. Removing the final-odds tables (`final_odds`, the
  store's `runners` with their final win_odds) or the dividends from `con`, or reordering the
  final odds, leaves the picks unchanged.
- `run_study(out_dir) -> dict` on the store under `$HORSETRACK_DATA_DIR/processed/jra` (races,
  runners, dividends, jrdb_pre_race, meetings; the store's own column names and types):
  - both specs, E14's and E15's, are frozen in `default_registry("japan")` before any store row is
    read, (*) as two families: here the store appears only once two families are frozen, every
    freeze line comes before every run line, and E14's and E15's records are in different
    families. Each frozen spec names the sources 'netkeiba' and 'jrdb'. A family already frozen
    with another spec stops the run with `FamilyAlreadyFrozen` and no record;
  - development rows only: a race on a holdout day is never selected or scored, and the holdout
    is never opened;
  - every record has ticket 84 and 'netkeiba' and 'jrdb' among its sources. Each 10am record
    names its release-time assumption under a `components` or `params` key that says "release" or
    "lag", so the assumption is part of the variant (counted);
  - the Japan private leaderboard (`leaderboard_build.build_rows`, from the registry through
    docs/specs/leaderboard.md's convention or an adapter) holds, for E14 and for E15, a measured
    PLACE row selected at the decision time ('decision_time'), withheld (D21). Its return per ¥100
    is the mean final Place dividend (yen per 100, 0 when unplaced) of the 10am picks; it is never
    the value a board read after t, a holdout race, a board filled from the final price or a
    selection on the final price would give. E14 also has a measured 'look_ahead' row (selected at
    the final);
  - every file under `out_dir` is written through `write_report` with 'jrdb' among its sources,
    and the report (.md) with 'netkeiba' and 'jrdb'. An `out_dir` inside the repository raises
    `LicensedOutputInRepo` and nothing is written there;
  - the committed registry summary (`registry.summary_dir("japan")`, redirected here) has each
    family's file with `WITHHELD_LABEL` and no figure, and nothing in the repository's summary or
    leaderboard folders changes.

All data is synthetic: tables shaped like the store's, with no JRDB file or value. Expected picks
and returns come from the fixture prices and the reference rules written below, never from the
code under test. No date but one is in the Japan holdout; that one race is the holdout case.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import env
from horsetrack.core.eval import holdout as holdout_mod
from horsetrack.core.eval import leaderboard as leaderboard_mod
from horsetrack.core.eval import registry as registry_mod
from horsetrack.core.eval import reports as reports_mod
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import (
    WITHHELD_LABEL,
    FamilyAlreadyFrozen,
    Registry,
    default_registry,
    summary_stem,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.core.store import schemas
from horsetrack.core.store.tables import ARROW_TYPES
from horsetrack.countries.japan.research import leaderboard_build, pool_depth
from horsetrack.countries.japan.studies import avoidance, avoidance_price, board_vs_final, coplacer
from horsetrack.countries.japan.studies import jrdb_board as study
from horsetrack.countries.japan.studies.jrdb_board import board_10am, run_study, select_10am

JST = ZoneInfo("Asia/Tokyo")
TZ = "Asia/Tokyo"
EPS = 1e-9
BOARD_COLUMNS = ("race_id", "horse_id", "odds", "available_utc")
HYPOTHESES = ("E14", "E15")


def rules_for(lag: float) -> dict:
    return {"tz": TZ, "release_lag_min": lag}


def released_at(day: date, hhmm: str, lag_min: float) -> pd.Timestamp:
    """race_date at the HHMM wall-clock time in Tokyo, as a UTC instant, plus the release lag."""
    clock = datetime.combine(day, time(int(hhmm[:2]), int(hhmm[2:])), tzinfo=JST)
    return pd.Timestamp(clock.astimezone(timezone.utc) + timedelta(minutes=lag_min))


def put(con, name: str, frame: pd.DataFrame, casts: dict[str, str]) -> None:
    """A real DuckDB table `name` from a pandas frame, the named columns cast to a DuckDB type."""
    con.register("_frame", frame)
    replaced = ", ".join(f'CAST("{c}" AS {kind}) AS "{c}"' for c, kind in casts.items())
    con.execute(f'CREATE TABLE "{name}" AS SELECT * REPLACE ({replaced}) FROM _frame')
    con.unregister("_frame")


def other_price(board: tuple, i: int) -> float:
    """A price for runner i that is not its board price: the next runner's board price (40 + i
    where that one is unpriced), nudged when it happens to equal runner i's own."""
    src = board[(i + 1) % len(board)]
    value = 40.0 + i if src is None else float(src)
    if board[i] is not None and math.isclose(value, board[i]):
        value += 0.3
    return value


def put_board_store(con, races, finals: Mapping[str, tuple] | None = None) -> pd.DataFrame:
    """The store's `jrdb_pre_race` (its key columns, KYI's day-before odds, TYB's odds time, board
    and fetch time), `runners` with the final Win odds, a jravan-shaped `final_odds` table and the
    PLACE `dividends`, for `races`: (race_id, race_date, tyb_odds_time or None, board), the board a
    tuple of WIN odds by horse number, None where TYB prices no odds. Final odds come from `finals`
    or `other_price`; KYI's differ from both. Returns one row per runner."""
    finals = finals or {}
    rows = []
    for k, (race_id, day, odds_time, board) in enumerate(races):
        venue, race_no = race_id.split(":")[2:]
        final = finals.get(race_id) or tuple(other_price(board, i) for i in range(len(board)))
        for i, odds in enumerate(board):
            rows.append(
                {
                    "jurisdiction": "jra",
                    "race_id": race_id,
                    "race_date": day,
                    "horse_no": i + 1,
                    "horse_id": f"2019{k:03d}{i + 1:03d}",
                    "race_key": f"{venue}{day:%y}{race_no}",
                    "jrdb_horse_id": f"j{k:03d}{i + 1:03d}",
                    "matched_by": "id",
                    "kyi_base_odds": round(final[i] * 1.5 + 0.2, 1),
                    "tyb_odds_time": odds_time or "0000",
                    "tyb_win_odds": np.nan if odds is None else float(odds),
                    "tyb_fetched_utc": None,
                    "final": float(final[i]),
                }
            )
    frame = pd.DataFrame(rows)
    frame["race_id"] = frame["race_id"].astype(object)
    frame["horse_id"] = frame["horse_id"].astype(object)
    frame["tyb_fetched_utc"] = pd.to_datetime(frame["tyb_fetched_utc"], utc=True)
    pre_race = frame.drop(columns=["final"])
    casts = {
        "race_date": "DATE",
        "horse_no": "BIGINT",
        "tyb_odds_time": "VARCHAR",
        "tyb_win_odds": "DOUBLE",
        "tyb_fetched_utc": "TIMESTAMPTZ",
    }
    put(con, "jrdb_pre_race", pre_race, casts)
    con.execute("UPDATE jrdb_pre_race SET tyb_win_odds = NULL WHERE isnan(tyb_win_odds)")
    for race_id, _, odds_time, _ in races:
        if odds_time is None:
            con.execute(
                "UPDATE jrdb_pre_race SET tyb_odds_time = NULL WHERE race_id = ?", [race_id]
            )
    runners = frame[["race_id", "race_date", "horse_no", "horse_id", "final"]].rename(
        columns={"final": "win_odds"}
    )
    put(con, "runners", runners, {"race_date": "DATE", "horse_no": "BIGINT"})
    final_odds = frame[["race_id", "race_date"]].assign(
        pool="WIN", combination=frame["horse_no"].astype(str).astype(object), odds=frame["final"]
    )
    put(con, "final_odds", final_odds, {"race_date": "DATE"})
    paid = frame.loc[frame["horse_no"] <= 3, ["race_id", "horse_no"]]
    dividends = pd.DataFrame(
        {
            "jurisdiction": "jra",
            "race_id": paid["race_id"].astype(object),
            "pool": "PLACE",
            "combination": paid["horse_no"].astype(str).astype(object),
            "dividend": 150.0,
            "is_refund": False,
        }
    )
    put(con, "dividends", dividends, {"dividend": "DOUBLE"})
    return frame


def as_utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    assert stamp.tzinfo is not None, f"{value!r} must be timezone-aware"
    return stamp.tz_convert("UTC")


# ---------------------------------------------------------------------------------------------
# The board at t: read as of the JRDB release time, never from another price
# ---------------------------------------------------------------------------------------------

# race_id, race_date, tyb_odds_time, runners, t: minutes after the race's release at the lag (an
# int, so the race keeps that relation to its board whatever the lag), a JST clock time that does
# not move with the lag (a str "HHMM"), or "missing" (the race has no decision time).
RELEASE_RACES = [
    ("jra:2025-06-01:TOK:01", date(2025, 6, 1), "1000", 6, 30),
    ("jra:2025-06-01:TOK:02", date(2025, 6, 1), "1000", 5, 0),  # released exactly at t
    ("jra:2025-06-01:TOK:03", date(2025, 6, 1), "1005", 4, -1),  # released a minute after t
    ("jra:2025-06-01:TOK:04", date(2025, 6, 1), "1000", 4, "1020"),  # lag 45 misses this t
    ("jra:2025-06-01:TOK:05", date(2025, 6, 1), None, 4, "1500"),  # no odds time: never released
    ("jra:2025-06-01:TOK:06", date(2025, 6, 1), "1075", 4, "1500"),  # not a clock time
    ("jra:2025-06-01:TOK:07", date(2025, 6, 1), "1000", 4, "missing"),  # no t: no board
    ("jra:2025-06-08:KYO:01", date(2025, 6, 8), "0855", 5, 5),  # 23:55 UTC the day before
    ("jra:2025-06-08:KYO:12", date(2025, 6, 8), "1000", 4, 30),  # in the table, not requested
]
NOT_REQUESTED = "jra:2025-06-08:KYO:12"
UNKNOWN = "jra:2025-06-08:KYO:99"  # requested, in no table
NO_ODDS = ("jra:2025-06-01:TOK:01", 3)  # TYB prices no odds for this runner
CLOCK_TIMES = {"1000", "1005", "0855"}
LAGS = (0, 10, 45)


def release_boards(seed: int = 84) -> list[tuple]:
    rng = np.random.default_rng(seed)
    races = []
    for race_id, day, odds_time, n, _ in RELEASE_RACES:
        board = tuple(round(float(rng.uniform(1.5, 60.0)), 1) for _ in range(n))
        if race_id == NO_ODDS[0]:
            board = tuple(None if h == NO_ODDS[1] else o for h, o in enumerate(board, start=1))
        races.append((race_id, day, odds_time, board))
    return races


def decision_times(lag: float, zone: str) -> pd.Series:
    """Each race's own t (RELEASE_RACES' last field), in `zone`; a "missing" race is left out."""
    ids, stamps = [], []
    for race_id, day, odds_time, _, t in RELEASE_RACES:
        if t == "missing":
            continue
        if isinstance(t, str):
            when = released_at(day, t, 0)
        else:
            when = released_at(day, odds_time, lag) + pd.Timedelta(minutes=t)
        ids.append(race_id)
        stamps.append(when.tz_convert(zone))
    return pd.Series(stamps, index=pd.Index(ids, dtype=object))


@pytest.mark.parametrize("decision", ["UTC", "Asia/Tokyo", "now"])
@pytest.mark.parametrize("lag", LAGS, ids=[f"lag{m}" for m in LAGS])
def test_the_10am_board_is_read_as_of_the_jrdb_release_time(lag, decision):
    requested = [r[0] for r in RELEASE_RACES if r[0] != NOT_REQUESTED] + [UNKNOWN]
    con = duckdb.connect(":memory:")
    try:
        store = put_board_store(con, release_boards())
        if decision == "now":
            got = board_10am(con, requested, rules=rules_for(lag))
        else:
            t = decision_times(lag, decision)
            got = board_10am(con, requested, rules=rules_for(lag), decision_utc=t)
    finally:
        con.close()

    assert set(BOARD_COLUMNS) <= set(got.columns), f"columns {list(got.columns)}"
    keys = [(str(r), str(h)) for r, h in zip(got["race_id"], got["horse_id"], strict=True)]
    assert len(keys) == len(set(keys)), "one row per runner at most"
    assert {r for r, _ in keys} <= set(requested) - {UNKNOWN}, "only the requested races"
    at = dict(zip(keys, range(len(got)), strict=True))

    t_of = (
        {} if decision == "now" else {r: as_utc(v) for r, v in decision_times(lag, "UTC").items()}
    )
    expected = {}
    for row in store.itertuples(index=False):
        if row.race_id == NOT_REQUESTED or (row.race_id, int(row.horse_no)) == NO_ODDS:
            continue
        if row.tyb_odds_time not in CLOCK_TIMES:
            continue
        when = released_at(row.race_date, row.tyb_odds_time, lag)
        if decision != "now" and (row.race_id not in t_of or when > t_of[row.race_id]):
            continue
        expected[(row.race_id, row.horse_id)] = (row.tyb_win_odds, when)
    # The fixture's own cases: TOK:01 (one runner unpriced), TOK:02 at the boundary, KYO:01, and
    # TOK:04 unless the lag passes its fixed t; as of now every race with a clock time.
    want = {"now": 5 + 5 + 4 + 4 + 4 + 5}.get(decision, 5 + 5 + 5 + (4 if lag < 20 else 0))
    assert len(expected) == want

    for key, (odds, when) in expected.items():
        assert key in at, f"{key}: released at {when}, by its race's t, so it is on the board"
        row = got.iloc[at[key]]
        assert float(row["odds"]) == pytest.approx(odds), f"{key}: the board's own TYB odds"
        stamp = as_utc(row["available_utc"])
        assert stamp == when, f"{key}: available {stamp}, released {when}"

    others = {(r.race_id, r.horse_id): r for r in store.itertuples(index=False)}
    for key in set(at) - set(expected):
        value = got.iloc[at[key]]["odds"]
        source = others[key]
        assert pd.isna(value), (
            f"{key} is not released by its t (or has no TYB odds), yet reads {value} "
            f"(final {source.final}, KYI {source.kyi_base_odds})"
        )


# ---------------------------------------------------------------------------------------------
# The selection: E14 and E15 step 2 on the 10am board, never on the final odds
# ---------------------------------------------------------------------------------------------

D1, D2 = date(2025, 6, 1), date(2025, 6, 8)
SELECT_RACES = [
    # fav 1.1; ranks 2-3 are horses 4 and 2
    ("jra:2025-06-01:TOK:01", D1, "1000", (1.1, 6.0, 8.4, 3.6, 15.0, 22.0, 40.0, 70.0)),
    # fav 2.4: neither
    ("jra:2025-06-01:TOK:02", D1, "1000", (5.5, 2.4, 3.9, 7.0, 11.0, 18.0, 30.0, 66.0)),
    # fav exactly 1.5: E15's boundary, in
    ("jra:2025-06-01:TOK:03", D1, "1000", (3.8, 9.0, 12.0, 5.5, 20.0, 31.0, 1.5, 45.0)),
    # fav 1.6: neither
    ("jra:2025-06-01:TOK:04", D1, "1000", (1.6, 4.4, 5.1, 8.8, 13.0, 19.0, 27.0, 50.0)),
    # four runners priced: no E15
    ("jra:2025-06-01:TOK:05", D1, "1000", (1.05, 4.0, None, 6.5, None, None, 9.0, None)),
    # two favourites at 1.4: no E15
    ("jra:2025-06-01:TOK:06", D1, "1000", (6.0, 1.4, 8.0, 10.0, 15.0, 1.4, 25.0, 40.0)),
    # released a minute after t: no board
    ("jra:2025-06-08:KYO:01", D2, "1000", (1.05, 3.3, 5.0, 7.0, 12.0, 18.0, 26.0, 44.0)),
    # fav 1.0; ranks 2-3 are horses 2 and 3
    ("jra:2025-06-08:KYO:02", D2, "1000", (12.0, 7.5, 9.1, 15.0, 22.0, 1.0, 30.0, 48.0)),
    # no TYB board at all
    ("jra:2025-06-08:KYO:03", D2, None, (None,) * 8),
    # five runners priced: Place sold; ranks 2-3 are horses 4 and 2
    ("jra:2025-06-08:KYO:04", D2, "1000", (1.1, 4.0, None, 3.0, 9.5, None, 14.0, None)),
]
LATE_RACE = "jra:2025-06-08:KYO:01"
SELECT_LAG = 10
# Final prices that would pick other horses (the default for the rest is `other_price`).
SELECT_FINALS = {
    "jra:2025-06-01:TOK:01": (2.6, 5.0, 9.0, 1.3, 14.0, 21.0, 41.0, 72.0),
    "jra:2025-06-01:TOK:02": (5.0, 2.6, 4.2, 1.05, 12.0, 17.0, 29.0, 60.0),
    "jra:2025-06-01:TOK:04": (2.0, 4.0, 1.1, 9.0, 12.0, 20.0, 26.0, 55.0),
    "jra:2025-06-08:KYO:02": (11.0, 1.5, 8.0, 16.0, 20.0, 2.5, 33.0, 50.0),
    "jra:2025-06-08:KYO:03": (1.05, 5.0, 6.0, 9.0, 14.0, 22.0, 31.0, 60.0),
}


def priced(board: tuple) -> dict[int, float]:
    return {h: float(o) for h, o in enumerate(board, start=1) if o is not None}


def win_ranks(prices: Mapping[int, float]) -> dict[int, int]:
    return {h: 1 + sum(1 for q in prices.values() if q < p - EPS) for h, p in prices.items()}


def favourites(prices: Mapping[int, float]) -> list[int]:
    fav = min(prices.values())
    return [h for h, p in prices.items() if abs(p - fav) <= EPS]


def e15_reference(prices: Mapping[int, float]) -> set[int]:
    """#83's step 2 on one board: five or more priced, a unique favourite at or under 1.5, ranks
    2 and 3."""
    if len(prices) < 5:
        return set()
    favs = favourites(prices)
    if len(favs) != 1 or prices[favs[0]] > 1.5 + EPS:
        return set()
    return {h for h, r in win_ranks(prices).items() if r in (2, 3)}


def e14_reference(prices: Mapping[int, float]) -> set[int] | None:
    """The heavy favourite of one board where any cut-off in [1.1, 1.5] agrees; None where the
    frozen cut-off (or Place's sale on four priced runners, or a tie) decides."""
    if not prices:
        return set()
    favs = favourites(prices)
    fav = prices[favs[0]]
    if fav >= 1.6 - EPS:
        return set()
    if fav <= 1.1 + EPS and len(favs) == 1 and len(prices) >= 5:
        return set(favs)
    return None


def select_times() -> pd.Series:
    """t per race: 15:00 JST, except LATE_RACE's, a minute before its board's release."""
    ids, stamps = [], []
    for race_id, day, odds_time, _ in SELECT_RACES:
        if race_id == LATE_RACE:
            when = released_at(day, odds_time, SELECT_LAG) - pd.Timedelta(minutes=1)
        else:
            when = released_at(day, "1500", 0)
        ids.append(race_id)
        stamps.append(when)
    return pd.Series(stamps, index=pd.Index(ids, dtype=object))


def pick_sets(frame: pd.DataFrame, horse_of: Mapping) -> dict[tuple[str, str], set]:
    """{(hypothesis_id, variant or ""): {(race_id, horse_no)}} of a select_10am frame."""
    assert {"hypothesis_id", "race_id"} <= set(frame.columns), list(frame.columns)
    assert {"horse_no", "horse_id"} & set(frame.columns), "the runner as horse_no or horse_id"
    out: dict[tuple[str, str], set] = {}
    for row in frame.to_dict("records"):
        race = str(row["race_id"])
        if "horse_no" in row and not pd.isna(row["horse_no"]):
            horse = int(row["horse_no"])
        else:
            horse = horse_of[(race, str(row["horse_id"]))]
        key = (str(row["hypothesis_id"]), str(row.get("variant", "")))
        out.setdefault(key, set()).add((race, horse))
    return out


def board_references() -> tuple[set, set, set]:
    """The picks the 10am board makes: E15's, E14's where the cut-off cannot matter, and the races
    where it can (E14 not pinned there)."""
    e14, e15, open_races = set(), set(), set()
    for race_id, _, odds_time, board in SELECT_RACES:
        prices = {} if race_id == LATE_RACE or odds_time is None else priced(board)
        e15 |= {(race_id, h) for h in e15_reference(prices)}
        heavy = e14_reference(prices)
        if heavy is None:
            open_races.add(race_id)
        else:
            e14 |= {(race_id, h) for h in heavy}
    return e14, e15, open_races


WAYS = ["final_odds", "runners", "dividends", "all three", "reordered"]


@pytest.mark.parametrize("way", WAYS)
def test_selection_never_reads_final_odds(way):
    races = [r[0] for r in SELECT_RACES]
    t = select_times()
    con = duckdb.connect(":memory:")
    try:
        store = put_board_store(con, SELECT_RACES, SELECT_FINALS)
        before = select_10am(con, races, rules=rules_for(SELECT_LAG), decision_utc=t)
        if way == "reordered":  # the final favourite becomes the longest price, and so on
            con.execute("UPDATE runners SET win_odds = 1.0 + 100.0 / win_odds")
            con.execute("UPDATE final_odds SET odds = 1.0 + 100.0 / odds")
        else:
            dropped = ["final_odds", "runners", "dividends"] if way == "all three" else [way]
            for name in dropped:
                con.execute(f'DROP TABLE "{name}"')
        after = select_10am(con, races, rules=rules_for(SELECT_LAG), decision_utc=t)
    finally:
        con.close()

    horse_of = {(r.race_id, r.horse_id): int(r.horse_no) for r in store.itertuples(index=False)}
    picks, again = pick_sets(before, horse_of), pick_sets(after, horse_of)
    assert again == picks, f"the selection moved once {way} changed: {picks} -> {again}"

    e14, e15, open_races = board_references()
    finals = {
        r[0]: priced(SELECT_FINALS.get(r[0]) or tuple(other_price(r[3], i) for i in range(8)))
        for r in SELECT_RACES
    }
    on_final = {(r, h) for r, prices in finals.items() for h in e15_reference(prices)}
    assert on_final != e15, "the fixture must tell a final-price selection apart"
    assert e14 and e15

    groups = {h: [s for (hyp, _), s in picks.items() if hyp == h] for h in HYPOTHESES}
    assert groups["E14"] and groups["E15"], f"both hypotheses select: {sorted(picks)}"
    for chosen in groups["E15"]:
        assert chosen == e15, f"E15 step 2 on the 10am board: want {sorted(e15)}"
    prices_of = {r[0]: priced(r[3]) for r in SELECT_RACES}
    for chosen in groups["E14"]:
        pinned = {(r, h) for r, h in chosen if r not in open_races}
        assert pinned == e14, f"E14 on the 10am board: want {sorted(e14)}, got {sorted(pinned)}"
        for race, horse in chosen:  # where the cut-off decides, only a favourite at <= 1.5
            prices = prices_of[race]
            assert horse in favourites(prices) and prices[horse] <= 1.5 + EPS, (race, horse)


# ---------------------------------------------------------------------------------------------
# The run: a synthetic store that appears only once both specs are frozen
# ---------------------------------------------------------------------------------------------


def first_holdout_day() -> date:
    day = date(2026, 11, 28)
    while not is_holdout_day("japan", day):
        day += timedelta(days=1)
    return day


@dataclass(frozen=True)
class RunRace:
    race_id: str
    post: str  # post_time_local, "H:MM" on the JST clock of the race date
    odds_time: str | None  # tyb_odds_time
    board: tuple  # tyb_win_odds by horse number
    final: tuple  # runners.win_odds by horse number
    finish: tuple  # horse numbers in finishing order
    place: tuple  # the PLACE dividends (yen per 100) of finish[0], finish[1], finish[2]

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    def paid(self, horse: int) -> int:
        return dict(zip(self.finish[:3], self.place, strict=True)).get(horse, 0)


M1, M2 = "jra:2025-05-04:TOK", "jra:2025-05-11:NAK"
M3, M4 = "jra:2025-05-18:KYO", "jra:2025-05-25:TOK"
ALL8 = tuple(range(1, 9))
# Heavy 10am favourites (at or under 1.1, so E14 and E15 both select).
HEAVY = [
    RunRace(
        f"{M1}:02",
        "13:00",
        "1000",
        (1.1, 5.2, 8.4, 3.6, 15.0, 22.0, 40.0, 70.0),
        (2.6, 4.8, 9.0, 1.3, 13.0, 25.0, 38.0, 80.0),
        (1, 4, 6, 2, 3, 5, 7, 8),
        (110, 180, 460),
    ),
    RunRace(
        f"{M1}:03",
        "13:35",
        "1000",
        (6.1, 1.05, 4.4, 9.9, 3.1, 30.0, 18.0, 55.0),
        (5.0, 2.2, 4.0, 11.0, 1.2, 33.0, 20.0, 60.0),
        (3, 7, 2, 1, 4, 5, 6, 8),
        (240, 520, 100),
    ),
    RunRace(
        f"{M2}:01",
        "12:50",
        "1000",
        (7.0, 3.3, 1.1, 12.0, 4.6, 25.0, 16.0, 48.0),
        (6.0, 3.0, 2.7, 13.0, 1.3, 24.0, 17.0, 50.0),
        (5, 2, 8, 3, 1, 4, 6, 7),
        (110, 170, 890),
    ),
    RunRace(
        f"{M3}:01",
        "15:00",
        "1000",
        (9.0, 14.0, 6.2, 1.0, 21.0, 3.9, 44.0, 2.8),
        (8.0, 15.0, 1.6, 5.5, 20.0, 4.5, 40.0, 3.2),
        (4, 8, 1, 6, 2, 3, 5, 7),
        (110, 150, 300),
    ),
    RunRace(
        f"{M4}:02",
        "12:20",
        "1000",
        (4.1, 2.9, 19.0, 7.7, 1.05, 12.0, 33.0, 61.0),
        (1.4, 3.2, 18.0, 7.0, 4.4, 11.0, 35.0, 65.0),
        (5, 1, 2, 3, 4, 6, 7, 8),
        (110, 160, 140),
    ),
    RunRace(
        f"{M3}:03",
        "16:00",
        "1000",
        (5.0, 11.0, 3.5, 8.0, 17.0, 26.0, 1.1, 39.0),
        (4.0, 10.0, 1.2, 9.0, 18.0, 25.0, 3.0, 41.0),
        (3, 7, 4, 1, 2, 5, 6, 8),
        (200, 120, 350),
    ),
]
# 10am favourites at 1.8 or longer: neither selects (two of them have a heavy final favourite).
LIGHT = [
    RunRace(
        f"{M1}:04",
        "14:10",
        "1000",
        (2.2, 4.0, 6.5, 8.0, 12.0, 20.0, 35.0, 60.0),
        (1.05, 6.0, 7.0, 9.0, 14.0, 21.0, 30.0, 50.0),
        (2, 1, 3, 4, 5, 6, 7, 8),
        (150, 110, 200),
    ),
    RunRace(
        f"{M2}:02",
        "13:25",
        "1000",
        (3.0, 1.8, 5.0, 7.5, 11.0, 19.0, 28.0, 66.0),
        (2.5, 2.0, 6.0, 1.1, 10.0, 18.0, 30.0, 70.0),
        (1, 3, 2, 4, 5, 6, 7, 8),
        (130, 210, 120),
    ),
    RunRace(
        f"{M3}:02",
        "15:35",
        "1000",
        (2.6, 3.4, 5.8, 9.0, 13.0, 17.0, 32.0, 58.0),
        (3.0, 3.1, 6.0, 8.5, 12.0, 18.0, 30.0, 60.0),
        (2, 1, 4, 3, 5, 6, 7, 8),
        (140, 130, 330),
    ),
    RunRace(
        f"{M4}:03",
        "12:55",
        "1000",
        (5.5, 1.9, 3.7, 8.8, 12.5, 20.0, 31.0, 57.0),
        (5.0, 2.1, 3.5, 9.0, 13.0, 21.0, 30.0, 59.0),
        (3, 2, 1, 4, 5, 6, 7, 8),
        (170, 120, 190),
    ),
]
# The first race of a day goes off before the 10am board exists: it is released after every t.
LATE = RunRace(
    f"{M4}:01",
    "9:55",
    "1000",
    (1.05, 6.0, 4.0, 9.0, 13.0, 20.0, 30.0, 55.0),
    (2.4, 2.2, 3.9, 8.0, 12.0, 19.0, 29.0, 52.0),
    (1, 3, 2, 4, 5, 6, 7, 8),
    (290, 350, 410),
)
# No TYB board at all; its final favourite is heavy.
NO_BOARD = RunRace(
    f"{M2}:03",
    "14:00",
    None,
    (None,) * 8,
    (1.05, 5.0, 6.0, 9.0, 14.0, 22.0, 31.0, 60.0),
    ALL8,
    (110, 190, 230),
)
HOLDOUT_DAY = first_holdout_day()
HOLDOUT = RunRace(
    f"jra:{HOLDOUT_DAY.isoformat()}:TOK:11", "15:40", "1000",
    (1.05, 3.0, 4.5, 9.0, 13.0, 20.0, 30.0, 55.0),
    (1.1, 3.2, 4.4, 9.5, 12.0, 21.0, 31.0, 50.0), ALL8, (990, 990, 990),
)  # fmt: skip
RUN_RACES = [*HEAVY, *LIGHT, LATE, NO_BOARD, HOLDOUT]
DEVELOPMENT = [r for r in RUN_RACES if r is not HOLDOUT]
assert not any(is_holdout_day("japan", r.day) for r in DEVELOPMENT)


def mean_paid(picks: list[tuple[RunRace, int]]) -> float:
    """The mean final Place dividend per ¥100 staked of one-unit tickets on `picks`."""
    return sum(race.paid(h) for race, h in picks) / len(picks)


def picks_on(races, board_of, e14_cut: float | None = None) -> dict[str, list]:
    """E14 (at `e14_cut`, else the cut-off-free reference) and E15 picks on `board_of(race)`."""
    out: dict[str, list] = {"E14": [], "E15": []}
    for race in races:
        prices = priced(board_of(race))
        if e14_cut is None:
            heavy = e14_reference(prices)
            assert heavy is not None, f"{race.race_id}: the run fixture must not hang on a cut-off"
        else:
            favs = favourites(prices) if prices else []
            heavy = set(favs) if len(favs) == 1 and prices[favs[0]] <= e14_cut + EPS else set()
        out["E14"] += [(race, h) for h in sorted(heavy)]
        out["E15"] += [(race, h) for h in sorted(e15_reference(prices))]
    return out


TEN_AM = picks_on(HEAVY + LIGHT, lambda r: r.board)
EXPECTED = {h: mean_paid(p) for h, p in TEN_AM.items()}


def contaminated() -> dict[str, list[float]]:
    """What a wrong reading gives: a board read after its race's t, the holdout race, a missing
    board filled from the final price, or the selection made on the final price."""
    wrong: dict[str, list[float]] = {"E14": [], "E15": []}
    readings = [
        picks_on(HEAVY + LIGHT + [LATE], lambda r: r.board),
        picks_on(HEAVY + LIGHT + [HOLDOUT], lambda r: r.board),
        picks_on(HEAVY + LIGHT + [NO_BOARD], lambda r: r.final if r is NO_BOARD else r.board),
    ]
    readings += [picks_on(DEVELOPMENT, lambda r: r.final, e14_cut=c) for c in (1.1, 1.3, 1.5)]
    for reading in readings:
        for h in HYPOTHESES:
            if reading[h]:
                wrong[h].append(mean_paid(reading[h]))
    return wrong


WRONG = contaminated()


def close(a, b) -> bool:
    return a is not None and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def arrow_table(name: str, rows: list[dict], extra: Mapping[str, pa.DataType] = ()) -> pa.Table:
    """`rows` as the store's table `name`: every column of its schema (null where a row has no
    value), then `extra`."""
    fields = [(c, ARROW_TYPES[kind]) for c, kind in schemas.TABLES[name].columns.items()]
    fields += list(dict(extra).items())
    schema = pa.schema(fields)
    return pa.Table.from_pylist([{c: r.get(c) for c in schema.names} for r in rows], schema=schema)


def write_store(data: Path) -> None:
    """The synthetic store of RUN_RACES under `data`/processed/jra."""
    store = data / "processed" / "jra"
    store.mkdir(parents=True)
    meetings, races, runners, pre, dividends = {}, [], [], [], []
    for k, race in enumerate(RUN_RACES):
        meeting, race_no = race.race_id.rsplit(":", 1)
        venue = meeting.rsplit(":", 1)[1]
        hh, mm = map(int, race.post.split(":"))
        post = datetime.combine(race.day, time(hh, mm), tzinfo=JST).astimezone(timezone.utc)
        keys = {"jurisdiction": "jra", "race_id": race.race_id, "meeting_id": meeting}
        keys |= {"race_date": race.day, "venue": venue, "race_no": int(race_no)}
        meetings[meeting] = {"jurisdiction": "jra", "meeting_id": meeting, "race_date": race.day}
        meetings[meeting] |= {"venue": venue, "status": "held"}
        races.append(
            keys
            | {"race_name": f"race {race_no}", "race_class": "OPEN", "race_class_raw": "OPEN"}
            | {"distance_m": 1600, "surface": "turf", "going": "good", "going_raw": "good"}
            | {"post_time_local": race.post, "field_size": len(race.board), "status": "run"}
            | {"weight_type": "age", "finish_time_s": 95.0, "split_times_s": [12.0, 11.5]}
            | {"result_published_utc": post + timedelta(minutes=20)}
        )
        fav_rank = win_ranks(priced(race.final))
        order = {h: i for i, h in enumerate(race.finish, start=1)}
        fetched = None
        if race.odds_time is not None:
            fetched = released_at(race.day, "1020", 0).to_pydatetime()
        for h in range(1, len(race.board) + 1):
            horse_id = f"2020{k:03d}{h:03d}"
            runners.append(
                keys
                | {"horse_id": horse_id, "horse_no": h, "bracket": (h + 1) // 2}
                | {"win_odds": race.final[h - 1], "win_fav_rank": fav_rank[h]}
                | {"finish_pos": order[h], "dead_heat": False, "is_scratched": False}
            )
            board = race.board[h - 1]
            pre.append(
                {"jurisdiction": "jra", "race_id": race.race_id, "race_date": race.day}
                | {"horse_no": h, "horse_id": horse_id, "race_key": f"{venue}{race_no}"}
                | {"jrdb_horse_id": f"j{k:03d}{h:03d}", "matched_by": "id"}
                | {"kyi_base_odds": race.final[h - 1], "tyb_odds_time": race.odds_time}
                | {"tyb_win_odds": board, "tyb_fetched_utc": fetched}
            )
        row = {"jurisdiction": "jra", "race_id": race.race_id, "is_refund": False}
        winner = race.finish[0]
        win = float(round(race.final[winner - 1] * 10) * 10)
        dividends.append(row | {"pool": "WIN", "combination": str(winner), "dividend": win})
        for h, paid in zip(race.finish[:3], race.place, strict=True):
            dividends.append(row | {"pool": "PLACE", "combination": str(h), "dividend": paid})
    tyb = {
        "kyi_base_odds": pa.float64(),
        "tyb_odds_time": pa.string(),
        "tyb_win_odds": pa.float64(),
        "tyb_fetched_utc": pa.timestamp("us", tz="UTC"),
    }
    for name, rows, extra in (
        ("meetings", list(meetings.values()), {}),
        ("races", races, {}),
        ("runners", runners, {}),
        ("jrdb_pre_race", pre, tyb),
        ("dividends", dividends, {}),
    ):
        pq.write_table(arrow_table(name, rows, extra), store / f"{name}.parquet")


GUARDED = (("docs", "experiments", "registry", "japan"), ("docs", "leaderboard"))
# The study and the modules it reuses (#81/#82's floor functions, #83's co-placer selection,
# #103's JRDB board), each of which may hold its own `write_report` and `summary_dir` names.
REUSED = (study, avoidance, avoidance_price, coplacer, board_vs_final)


def repo_snapshot() -> dict[Path, bytes]:
    out = {}
    for parts in GUARDED:
        folder = env.repo_root().joinpath(*parts)
        if folder.is_dir():
            out |= {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    return out


def restore(before: dict[Path, bytes]) -> list[str]:
    """Put the guarded folders back as they were; the paths that had changed."""
    after = repo_snapshot()
    changed = sorted(str(p) for p in set(before) | set(after) if before.get(p) != after.get(p))
    for path, data in before.items():
        if after.get(path) != data:
            path.write_bytes(data)
    for path in set(after) - set(before):
        path.unlink()
    return changed


@dataclass
class Run:
    data: Path
    out: Path
    summary: Path
    result: dict | None = None
    error: BaseException | None = None
    frozen: list[str] = field(default_factory=list)  # families, in the order first frozen
    store_written: bool = False
    entries: list[dict] = field(default_factory=list)  # the registry's lines
    records: list = field(default_factory=list)
    writes: list[tuple[Path, tuple[str, ...]]] = field(default_factory=list)
    rows: list = field(default_factory=list)  # the private leaderboard's rows
    repo_changed: list[str] = field(default_factory=list)
    holdout_log_kept: bool = True


def run_harness(base: Path, out: Path, prefreeze: Mapping[str, dict] | None = None) -> Run:
    """`run_study(out)` on a fresh data directory whose store appears only once two families are
    frozen; every write_report call captured, the committed summary redirected under `base`, the
    holdout refused. The run's exception, if any, is kept in `error`."""
    data = base / "data"
    data.mkdir(parents=True)
    if out.is_relative_to(data):
        out.mkdir(parents=True)
    run = Run(data=data, out=out, summary=base / "summary")
    original, real_write = Registry.freeze_family, reports_mod.write_report

    def freeze(self, family_id, spec):
        spec_hash = original(self, family_id, spec)
        if family_id not in run.frozen:
            run.frozen.append(family_id)
            if len(run.frozen) == 2:
                write_store(data)
                run.store_written = True
        return spec_hash

    def capture(path, text, *, sources, **kwargs):
        run.writes.append((Path(path), tuple(sources)))
        return real_write(path, text, sources=sources, **kwargs)

    def refuse(*args, **kwargs):
        raise AssertionError("the holdout was opened")

    def summary(country):
        return run.summary

    before = repo_snapshot()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HORSETRACK_DATA_DIR", str(data))
        log = default_registry("japan").holdout_log
        log_before = log.read_bytes() if log.exists() else None
        for name, spec in (prefreeze or {}).items():
            original(default_registry("japan"), name, spec)
        mp.setattr(Registry, "freeze_family", freeze)
        for module in (reports_mod, leaderboard_mod, leaderboard_build, pool_depth, *REUSED):
            mp.setattr(module, "write_report", capture, raising=False)
        for module in (registry_mod, *REUSED):
            mp.setattr(module, "summary_dir", summary, raising=False)
        mp.setattr(holdout_mod.LockedHoldout, "open", refuse)
        try:
            run.result = run_study(out)
        except Exception as exc:  # kept for the test to judge
            run.error = exc
        finally:
            run.repo_changed = restore(before)
            run.holdout_log_kept = (log.read_bytes() if log.exists() else None) == log_before
        registry = default_registry("japan")
        path = data / "registry" / "japan.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        run.entries = [json.loads(line) for line in lines if line.strip()]
        run.records = registry.records()
        if run.error is None:
            empty = base / "no-depth-tables"
            empty.mkdir()
            run.rows = leaderboard_build.build_rows(
                registry=registry,
                candidate_dir=data / "reports" / leaderboard_build.CANDIDATE_DIR,
                depth_dir=empty,
            )
    return run


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Run:
    base = tmp_path_factory.mktemp("jrdb-board-run")
    done = run_harness(base, base / "data" / "reports" / "jrdb-board")
    if done.error is not None:
        if not done.store_written:
            pytest.fail(
                "the run read before both specs were frozen as two families (frozen: "
                f"{done.frozen}); then: {done.error!r}"
            )
        raise done.error
    return done


def families_by_hypothesis(records) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in records:
        out.setdefault(r.hypothesis_id, set()).add(r.family_id)
    return out


def test_both_specs_are_frozen_before_any_store_row_is_read(run):
    assert run.store_written and len(run.frozen) >= 2
    freezes = [(i, e) for i, e in enumerate(run.entries) if e.get("kind") == "freeze"]
    lines = [i for i, e in enumerate(run.entries) if e.get("kind") == "run"]
    assert lines, "the run appended its records"
    assert max(i for i, _ in freezes) < min(lines), "every spec is frozen before any record"

    frozen = {e["family_id"]: e["spec"] for _, e in freezes}
    by_hypothesis = families_by_hypothesis(run.records)
    assert set(HYPOTHESES) <= set(by_hypothesis), f"hypotheses: {sorted(by_hypothesis)}"
    assert not by_hypothesis["E14"] & by_hypothesis["E15"], "E14 and E15: a spec each"
    for family in {r.family_id for r in run.records}:
        assert family in frozen, f"{family} has records but no frozen spec"
        text = json.dumps(frozen[family])
        assert "jrdb" in text and "netkeiba" in text, f"{family}: the spec names its sources"
    for record in run.records:
        assert record.ticket == 84, record.variant
        assert {"netkeiba", "jrdb"} <= set(record.sources), (record.variant, record.sources)
    assert run.holdout_log_kept, "the holdout log is untouched"


def test_a_family_frozen_with_another_spec_stops_the_run_before_scoring(run, tmp_path):
    for k, family in enumerate(sorted({r.family_id for r in run.records})):
        base = tmp_path / f"refrozen-{k}"
        again = run_harness(
            base,
            base / "data" / "reports" / "jrdb-board",
            prefreeze={family: {"family_id": family, "another": "spec"}},
        )
        assert isinstance(again.error, FamilyAlreadyFrozen), f"{family}: {again.error!r}"
        assert [e for e in again.entries if e.get("kind") == "run"] == [], "nothing scored"
        assert not [p for p in again.out.rglob("*") if p.is_file()], "nothing written"


def leaderboard_pairs(run) -> list[tuple]:
    """(row, the record it comes from) for the private leaderboard's rows of the run's records:
    option id '<family>/<variant>' or '<family>/<variant>[<segment>]'."""
    pairs = []
    for row in run.rows:
        matches = [
            r
            for r in run.records
            if r.family_id == row.family_id
            and (
                row.option_id == f"{r.family_id}/{r.variant}"
                or row.option_id.startswith(f"{r.family_id}/{r.variant}[")
            )
        ]
        if matches:
            pairs.append((row, max(matches, key=lambda r: len(r.variant))))
    return pairs


def test_each_10am_variant_is_a_withheld_leaderboard_row(run):
    for h in HYPOTHESES:  # the fixture tells each wrong reading apart from the right one
        assert WRONG[h] and not any(close(EXPECTED[h], w) for w in WRONG[h]), h
    pairs = leaderboard_pairs(run)
    assert pairs, "the run's records give rows on the private leaderboard"

    for h in HYPOTHESES:
        ten_am = [
            (row, rec)
            for row, rec in pairs
            if rec.hypothesis_id == h
            and row.selection == "decision_time"
            and row.segment == "all"
            and row.measured
        ]
        assert ten_am, f"{h}: no measured row selected on the 10am board"
        for row, rec in ten_am:
            assert row.withheld and "jrdb" in row.sources, f"{row.option_id}: withheld (D21)"
            assert row.pool == "PLACE", row.option_id
            named = [str(k) for k in (*rec.components, *rec.params)]
            assert any("release" in k or "lag" in k for k in named), (
                f"{rec.variant}: the release-time assumption is not part of the variant: {named}"
            )
            for wrong in WRONG[h]:
                assert not close(row.return_per_100, wrong), (
                    f"{row.option_id}: {row.return_per_100} is what a board read after t, the "
                    "holdout race, a board filled from the final price or a final-price "
                    "selection gives"
                )
        values = [row.return_per_100 for row, _ in ten_am]
        assert any(close(v, EXPECTED[h]) for v in values), (
            f"{h}: want the 10am picks' mean Place dividend {EXPECTED[h]:.4f}, got {values}"
        )

    at_final = [
        row
        for row, rec in pairs
        if rec.hypothesis_id == "E14" and row.selection == "look_ahead" and row.measured
    ]
    assert at_final, "E14 is also selected at the final (look-ahead)"


def test_the_report_goes_through_write_report_with_source_jrdb(run, tmp_path):
    files = sorted(p.resolve() for p in run.out.rglob("*") if p.is_file())
    assert files, "the run wrote its report under out_dir"
    captured = {p.resolve(): sources for p, sources in run.writes}
    for path in files:
        assert path in captured, f"{path.name} was not written through write_report"
        assert "jrdb" in captured[path], f"{path.name}: sources {captured[path]}"
    reports = [p for p in files if p.suffix == ".md"]
    assert any({"netkeiba", "jrdb"} <= set(captured[p]) for p in reports), (
        f"the report's sources: {[captured[p] for p in reports]}"
    )

    inside = env.repo_root() / f".tmp-jrdb-board-{uuid.uuid4().hex[:8]}"
    try:
        attempt = run_harness(tmp_path / "inside", inside)
        assert isinstance(attempt.error, LicensedOutputInRepo), repr(attempt.error)
        created = [p for p in inside.rglob("*") if p.is_file()] if inside.exists() else []
        assert created == [], "nothing is written inside the repository"
        assert attempt.repo_changed == []
    finally:
        shutil.rmtree(inside, ignore_errors=True)


def test_the_committed_summary_shows_the_runs_as_withheld(run):
    assert run.repo_changed == [], "the run wrote into the repository's summary or leaderboard"
    texts = {p.name: p.read_text(encoding="utf-8") for p in run.summary.glob("*.md")}
    for family in {r.family_id for r in run.records}:
        name = f"{summary_stem(family)}.md"
        assert name in texts, f"{family}: no summary file in {sorted(texts)}"
        assert WITHHELD_LABEL in texts[name], f"{family}: its runs are not shown as withheld"
    text = "\n".join(texts.values())
    figures = {
        float(v)
        for r in run.records
        for m in r.metrics
        for v in (m.value, m.lo, m.hi)
        if v is not None and math.isfinite(v) and not float(v).is_integer()
    }
    figures |= {v for v in EXPECTED.values() if not float(v).is_integer()}
    for value in sorted(figures):
        assert f"{value:.6g}" not in text, f"a JRDB-derived figure ({value:.6g}) is in the summary"
