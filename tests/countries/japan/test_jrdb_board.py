"""The JRDB 10am-board proxies for the floor and co-placer rules (ticket #84, epic #72; 08 §5.4
step 2, §4 E14, E15).

Contract pinned here (`horsetrack.countries.japan.studies.jrdb_board`). Where the ticket left a
choice open, the test-author's choice is marked (*).

- The 10am board is SED's: `sed_win_odds_10am` (pool "WIN") and `sed_place_odds_10am` (pool
  "PLACE") in the store table `jrdb_post_race`. It is never TYB's board (`jrdb_pre_race`'s
  `tyb_win_odds` / `tyb_place_odds`, taken at a per-race `tyb_odds_time`: #103's board, not the
  10am one) and never a final price (SED's `sed_win_odds`, `sed_place_odds_low`,
  `sed_win_pop_rank`, the store's `runners.win_odds`, the jravan `final_odds`).
- `board_10am(con, race_ids, *, rules, decision_utc) -> pd.DataFrame`: that board from the DuckDB
  connection `con`, read through `read_asof` at its release time. `rules` (*):
  `release_lag_min`, minutes >= 0, finite, not a bool (required: ValueError when it is missing or
  not such a number), and `tz` (default Asia/Tokyo). A row is released at race_date 10:00 on the
  `tz` clock + release_lag_min: an assumption (availability.yaml has no rule for it and the store
  keeps no JRDB release log), so the study's config lists the lags as counted variants.
  `decision_utc` (*): a Series of timezone-aware instants indexed by race_id, each race's own t;
  a runner's board counts only if released at or before its own race's t (the boundary
  included), never by another race's later t; a requested race without a t (missing, or NaT) has
  no board. (*) The frame is long, one row per runner and pool at most: race_id, horse_no,
  horse_id, pool, odds and available_utc (the release, timezone-aware), for the requested races
  only. A runner whose 10am figure is null has no row in that pool, or a null odds: never a value
  from another price.
- (*) `race_view(board, race_id) -> studies.avoidance.RaceView`: the race's rows of a
  `board_10am` frame as #81's RaceView, the view #82's floor rule and #83's ranks read: board
  columns pool, combination (the horse number as a string) and odds, one row per (pool,
  combination), the WIN and the PLACE figures both; its selection label is not look-ahead. A race
  without rows has an empty board that still has those columns.
- (*) `e14_selection(view) -> list[int]`: E14 on the view, #82's L2 'never bet at the floor' on
  the 10am PLACE figure: the horse numbers whose PLACE price on the view is at the floor
  (`avoidance_price.at_floor`: 1.0 <= odds <= 1.1 within 1e-9; an unpriced figure, missing or
  under 1.0, never is).
- (*) `e15_selection(view) -> list[int]`: E15 step 2 on the view, #83's `select_at_t` rule: the
  horse numbers ranked 2 or 3 by WIN price (rank 1 + the runners priced strictly shorter) when
  the race has a unique favourite at or under 1.5 (`coplacer.STEP2_FAV_MAX`) and Place is sold
  (`jra.yaml`) for the number of runners priced on the view's WIN board; [] otherwise. Both
  selections are compared as sets.
- `run_study(out_dir)`: (*) the release lags are `config/jrdb_board.yaml`'s
  `board.release_lags_min` (a non-empty list of distinct minutes >= 0), each a counted variant.
  The run freezes both specs in the japan registry, an E14 family (records' hypothesis `E14` or
  #82's `L2`) and an E15 family (`E15`), before it reads anything: here the store appears only
  once two families are frozen. Its family ids are new: the TYB design's two families,
  `japan-jrdb-10am-e14-heavy-favourite-place-v1` and `japan-jrdb-10am-e15-coplacer-place-v1`,
  frozen and never run, stay as recorded and do not stop the run; a family of its own frozen
  with another spec raises FamilyAlreadyFrozen, with nothing appended and nothing written. It
  reads the development store under $HORSETRACK_DATA_DIR (holdout days never read, the holdout
  never opened); selects each race on its 10am board at t = its post_utc - the primary decision
  minutes (D2, config/decision.yaml); appends records of ticket 84 whose sources carry 'jrdb';
  writes the committed registry summary, which shows them withheld; and writes its private
  outputs through `write_report` under `out_dir`: a Markdown report and the private leaderboard
  as `leaderboard.to_json` JSON. Every row of both families there is withheld (D21); each
  hypothesis x lag has at least one 10am row (segment 'all', not look-ahead, its option id
  naming `lag=<minutes:g>`, variants_searched counting at least the lags). An E15 10am row's n
  is its selections (n_unit 'bets') or the races selected in ('races'). An `out_dir` inside the
  repository raises LicensedOutputInRepo and nothing is created there.

All data is synthetic: frames shaped like the store's JRDB SED and TYB tables and the JRA store,
no JRDB file or value. Every TYB and final price in the fixtures differs from the 10am figure it
sits beside. Expected values come from the tables written out here and from the clock and price
arithmetic below, never from the code under test. CI runs pandas 3 (Arrow-backed strings): every
key read from a frame is passed through str() or int().
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import env
from horsetrack.core.config import load_country_yaml, load_source
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.leaderboard import RowRefused, from_json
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
from horsetrack.countries.japan.studies import jrdb_board as jb
from horsetrack.countries.japan.studies.avoidance import RaceView

JST = ZoneInfo("Asia/Tokyo")
TEN_AM = {"WIN": "sed_win_odds_10am", "PLACE": "sed_place_odds_10am"}  # SED's 10時 figures
FINAL = {"WIN": "sed_win_odds", "PLACE": "sed_place_odds_low"}  # SED's 確定 figures
POP_RANK = "sed_win_pop_rank"
SED = (*TEN_AM.values(), *FINAL.values(), POP_RANK)
TYB = ("kyi_base_odds", "tyb_odds_time", "tyb_win_odds", "tyb_place_odds", "tyb_fetched_utc")
BOARD_COLUMNS = {"race_id", "horse_no", "horse_id", "pool", "odds", "available_utc"}
FLOOR, EPS = 1.1, 1e-9  # #82's floor (owner, 2026-11-24) and core.pricing's tolerance
FAV_MAX = 1.5  # #83: "behind a ≤ 1.5 favourite" (08 §4 E15)
PLACE_POOL = load_source("japan", "jra").pools["PLACE"]
PRIMARY_MIN = int(load_country_yaml("japan", "decision")["primary_min"])  # D2: T-2
TYB_FAMILIES = (  # the TYB design's families: frozen in the private registry, never run
    "japan-jrdb-10am-e14-heavy-favourite-place-v1",
    "japan-jrdb-10am-e15-coplacer-place-v1",
)
REAL_SUMMARY = env.repo_root() / "docs" / "experiments" / "registry" / "japan"
REAL_HOLDOUT_LOG = holdout.DEFAULT_COUNTRIES_DIR / "japan" / holdout.LOG_NAME
LAG_TOKEN = re.compile(r"(?<![0-9A-Za-z])lag=([0-9]+(?:\.[0-9]+)?)")


def configured_lags() -> list:
    board = load_country_yaml("japan", "jrdb_board")["board"]
    return list(board["release_lags_min"])


def lag_rules(lag: float) -> dict:
    """The config's board rules (whatever else it holds) with one release lag set."""
    board = load_country_yaml("japan", "jrdb_board")["board"]
    return {k: v for k, v in board.items() if k != "release_lags_min"} | {"release_lag_min": lag}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The data directory and the repository root are under tmp_path; the holdout is never
    opened; no test changes the real committed summary or the holdout log."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    opened = []

    def refuse(*args, **kwargs):
        opened.append(kwargs)
        raise AssertionError("the locked holdout was opened")

    monkeypatch.setattr(holdout.LockedHoldout, "open", refuse)

    def snapshot() -> dict[Path, bytes]:
        files = [*REAL_SUMMARY.rglob("*"), REAL_HOLDOUT_LOG]
        return {p: p.read_bytes() for p in files if p.is_file()}

    before = snapshot()
    yield repo
    assert opened == [], "the locked holdout was opened"
    assert snapshot() == before, "a test changed the committed summary or the holdout log"


# ---------------------------------------------------------------------------------------------
# Synthetic store tables
# ---------------------------------------------------------------------------------------------


def jst(day: date, hhmm: str) -> pd.Timestamp:
    """`hhmm` ("HHMM" or "HH:MM") on the Tokyo clock of `day`, as a UTC instant."""
    digits = hhmm.replace(":", "")
    clock = datetime.combine(day, time(int(digits[:2]), int(digits[2:])), tzinfo=JST)
    return pd.Timestamp(clock).tz_convert("UTC")


def released(day: date, lag: float) -> pd.Timestamp:
    """The 10am board's release: race_date 10:00 on the Tokyo clock + the lag."""
    return jst(day, "1000") + pd.Timedelta(minutes=lag)


@dataclass(frozen=True)
class Horse:
    no: int
    win10: float | None
    place10: float | None
    win_final: float
    place_final: float


def jrdb_schema(table: str, extra: Sequence[tuple[str, pa.DataType]]) -> pa.Schema:
    keys = schemas.TABLES[table].columns
    return pa.schema([(c, ARROW_TYPES[kind]) for c, kind in keys.items()] + list(extra))


def post_race_schema() -> pa.Schema:
    return jrdb_schema("jrdb_post_race", [(c, pa.float64()) for c in SED])


def pre_race_schema() -> pa.Schema:
    types = [pa.float64(), pa.string(), pa.float64(), pa.float64(), pa.timestamp("us", tz="UTC")]
    return jrdb_schema("jrdb_pre_race", list(zip(TYB, types, strict=True)))


def jrdb_keys(race_id: str, day: date, no: int) -> dict:
    venue, race_no = race_id.split(":")[2:]
    return {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": day,
        "horse_no": no,
        "horse_id": f"horse-{day:%Y%m%d}-{venue}-{race_no}-{no}",
        "race_key": f"{venue}{day:%y%m%d}{race_no}",
        "jrdb_horse_id": f"jrdb-{day:%Y%m%d}-{venue}-{race_no}-{no}",
        "matched_by": "id",
    }


def post_race_row(race_id: str, day: date, horse: Horse, pop_rank: int) -> dict:
    return jrdb_keys(race_id, day, horse.no) | {
        TEN_AM["WIN"]: horse.win10,
        TEN_AM["PLACE"]: horse.place10,
        FINAL["WIN"]: horse.win_final,
        FINAL["PLACE"]: horse.place_final,
        POP_RANK: float(pop_rank),
    }


def pre_race_row(race_id: str, day: date, no: int, win: float, place: float, clock: str) -> dict:
    """TYB's board for one runner: a per-race odds time and prices that are not the 10am ones."""
    return jrdb_keys(race_id, day, no) | {
        "kyi_base_odds": round(win * 1.7 + 0.3, 1),
        "tyb_odds_time": clock,
        "tyb_win_odds": win,
        "tyb_place_odds": place,
        "tyb_fetched_utc": None,
    }


def put(con, name: str, rows: list[dict], schema: pa.Schema) -> None:
    """A real DuckDB table `name` from rows (None is null), typed by an Arrow schema."""
    con.register("_rows", pa.Table.from_pylist(rows, schema=schema))
    con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _rows')
    con.unregister("_rows")


TybOf = Callable[[str, Horse], tuple[float, float, str]]


def final_as_tyb(race_id: str, horse: Horse) -> tuple[float, float, str]:
    return horse.win_final, horse.place_final, "1000"


def put_races(
    con, races: Mapping[str, tuple[date, Sequence[Horse]]], tyb: TybOf = final_as_tyb
) -> None:
    """`jrdb_post_race` for `races` and, beside it, every other price a wrong reader could take:
    TYB's board in `jrdb_pre_race` (`tyb` gives a runner's TYB Win and Place prices and odds time),
    the store's `runners` (final Win odds) and the jravan `final_odds` (WIN and PLACE)."""
    post, pre, runners, final = [], [], [], []
    for race_id, (day, horses) in races.items():
        by_final = sorted(horses, key=lambda h: (h.win_final, h.no))
        for horse in horses:
            rank = 1 + sum(1 for o in horses if o.win_final < horse.win_final)
            row = post_race_row(race_id, day, horse, rank)
            post.append(row)
            pre.append(pre_race_row(race_id, day, horse.no, *tyb(race_id, horse)))
            runners.append(
                {"race_id": race_id, "race_date": day, "horse_no": horse.no}
                | {"horse_id": row["horse_id"], "win_odds": horse.win_final}
                | {"finish_pos": by_final.index(horse) + 1}
            )
            for pool, odds in (("WIN", horse.win_final), ("PLACE", horse.place_final)):
                final.append(
                    {"race_id": race_id, "race_date": day, "pool": pool}
                    | {"combination": str(horse.no), "odds": odds}
                )
    put(con, "jrdb_post_race", post, post_race_schema())
    put(con, "jrdb_pre_race", pre, pre_race_schema())
    runner_schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("race_date", pa.date32()),
            ("horse_no", pa.int64()),
            ("horse_id", pa.string()),
            ("win_odds", pa.float64()),
            ("finish_pos", pa.int64()),
        ]
    )
    put(con, "runners", runners, runner_schema)
    final_schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("race_date", pa.date32()),
            ("pool", pa.string()),
            ("combination", pa.string()),
            ("odds", pa.float64()),
        ]
    )
    put(con, "final_odds", final, final_schema)


def decisions(times: Mapping[str, pd.Timestamp | None], zone: str = "UTC") -> pd.Series:
    """`decision_utc`: race_id -> its t, in `zone`; None is NaT."""
    stamps = pd.DatetimeIndex([pd.NaT if t is None else t for t in times.values()], tz="UTC")
    return pd.Series(stamps.tz_convert(zone), index=pd.Index(list(times), dtype=object))


def nan_free(value):
    return None if value is None or pd.isna(value) else value


def board_rows(board: pd.DataFrame) -> dict[tuple[str, int, str], tuple]:
    """(race_id, horse_no, pool) -> (odds or None, available_utc, horse_id); one row each."""
    assert BOARD_COLUMNS <= set(board.columns), (
        f"the 10am board's columns: missing {sorted(BOARD_COLUMNS - set(board.columns))}"
    )
    out = {}
    columns = ["race_id", "horse_no", "pool", "odds", "available_utc", "horse_id"]
    for rid, h, pool, odds, at, hid in board[columns].itertuples(index=False):
        key = (str(rid), int(h), str(pool))
        assert key not in out, f"{key}: one row per runner and pool at most"
        out[key] = (nan_free(odds), nan_free(at), str(hid))
    return out


# ---------------------------------------------------------------------------------------------
# DoD 1: the 10am board is read as of the JRDB release time
# ---------------------------------------------------------------------------------------------

# race_id, day, runners, t: ("release", minutes after the race's release), ("jst", "HHMM") a fixed
# clock, "missing" (not in decision_utc) or "nat"; and TYB's odds time for the race, spread over
# the day as TYB's is, so a TYB reader releases at other times than 10:00.
BOARD_RACES = [
    ("jra:2025-06-01:TOK:01", date(2025, 6, 1), 6, ("release", -1), "0930"),  # a minute late
    ("jra:2025-06-01:TOK:02", date(2025, 6, 1), 5, ("release", 0), "1130"),  # exactly at t
    ("jra:2025-06-01:TOK:03", date(2025, 6, 1), 4, ("jst", "1035"), "0900"),  # lag > 35 misses
    ("jra:2025-06-01:TOK:05", date(2025, 6, 1), 3, "missing", "1200"),
    ("jra:2025-06-01:TOK:06", date(2025, 6, 1), 3, "nat", "1230"),
    ("jra:2025-06-01:TOK:11", date(2025, 6, 1), 7, ("jst", "1538"), "1700"),  # the last t
    ("jra:2025-06-08:KYO:01", date(2025, 6, 8), 4, ("jst", "0957"), "0905"),  # before 10:00
    ("jra:2025-06-08:KYO:11", date(2025, 6, 8), 5, ("jst", "1545"), "1500"),
    ("jra:2025-06-08:KYO:12", date(2025, 6, 8), 3, ("jst", "1610"), "1000"),  # not requested
]
NOT_REQUESTED = "jra:2025-06-08:KYO:12"
UNKNOWN = "jra:2025-06-15:HAN:01"  # requested, in no table
NULL_WIN = ("jra:2025-06-01:TOK:11", 2)  # no 10am WIN figure (its final and TYB prices are there)
NULL_PLACE = ("jra:2025-06-01:TOK:11", 5)  # no 10am PLACE figure
TYB_CLOCK = {r[0]: r[4] for r in BOARD_RACES}


def board_races(seed: int) -> dict[str, tuple[date, list[Horse]]]:
    """BOARD_RACES' runners: every final price differs from its 10am figure."""
    rng = np.random.default_rng(seed)
    races = {}
    for race_id, day, n, _, _ in BOARD_RACES:
        horses = []
        for no in range(1, n + 1):
            win10 = round(float(rng.uniform(1.5, 60.0)), 1)
            place10 = round(1.0 + win10 / 4.0, 1)
            horses.append(
                Horse(
                    no,
                    None if (race_id, no) == NULL_WIN else win10,
                    None if (race_id, no) == NULL_PLACE else place10,
                    round(win10 * 0.8 + 0.3, 1),
                    round(place10 + 0.2, 1),
                )
            )
        races[race_id] = (day, horses)
    return races


def board_tyb(race_id: str, horse: Horse) -> tuple[float, float, str]:
    """TYB's prices for a BOARD_RACES runner: neither its 10am nor its final figures."""
    return (
        round(horse.win_final * 1.3 + 0.4, 1),
        round(horse.place_final + 0.5, 1),
        TYB_CLOCK[race_id],
    )


def t_of(day: date, spec, lag: float) -> pd.Timestamp | None:
    if spec == "nat":
        return None
    kind, value = spec
    return (
        released(day, lag) + pd.Timedelta(minutes=value) if kind == "release" else jst(day, value)
    )


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo"])
@pytest.mark.parametrize("lag", ["configured", 0, 7, 45])
def test_the_10am_board_is_read_as_of_the_jrdb_release_time(lag, zone):
    lags = configured_lags() if lag == "configured" else [lag]
    for minutes in lags:
        races = board_races(seed=84 + int(minutes))
        times = {
            rid: t_of(day, spec, minutes)
            for rid, day, _, spec, _ in BOARD_RACES
            if spec != "missing"
        }
        requested = [r[0] for r in BOARD_RACES if r[0] != NOT_REQUESTED] + [UNKNOWN]
        con = duckdb.connect(":memory:")
        try:
            put_races(con, races, tyb=board_tyb)
            got = board_rows(
                jb.board_10am(
                    con, requested, rules=lag_rules(minutes), decision_utc=decisions(times, zone)
                )
            )
        finally:
            con.close()

        release = {rid: released(day, minutes) for rid, day, _, _, _ in BOARD_RACES}
        t = {rid: times.get(rid) for rid in requested if rid != UNKNOWN}
        boarded = {rid for rid, at in t.items() if at is not None and release[rid] <= at}
        # The fixture holds what a cutoff at the day's last t (or at now) would get wrong.
        last = max(at for at in t.values() if at is not None)
        assert "jra:2025-06-01:TOK:01" not in boarded and release["jra:2025-06-01:TOK:01"] <= last
        assert "jra:2025-06-01:TOK:02" in boarded, "a board released exactly at t is read"
        assert ("jra:2025-06-01:TOK:03" in boarded) == (minutes <= 35)

        assert {k[0] for k in got} <= set(requested) - {UNKNOWN}, "only the requested races"
        assert {k[2] for k in got} <= {"WIN", "PLACE"}
        expected = {}
        for rid in boarded:
            day, horses = races[rid]
            for h in horses:
                for pool, odds in (("WIN", h.win10), ("PLACE", h.place10)):
                    if odds is not None:
                        expected[(rid, h.no, pool)] = (odds, h)
        assert len(expected) >= 2 * (5 + 6)
        for key, (odds, horse) in expected.items():
            assert key in got, f"lag {minutes}: {key} was released by its t, so it is read"
            value, at, horse_id = got[key]
            tyb_win, tyb_place, _ = board_tyb(key[0], horse)
            assert value == pytest.approx(odds), (
                f"lag {minutes}: {key} reads {value}, its 10am figure is {odds} (final "
                f"{horse.win_final}/{horse.place_final}, TYB {tyb_win}/{tyb_place})"
            )
            stamp = pd.Timestamp(at)
            assert stamp.tzinfo is not None, f"{key}: available_utc must be timezone-aware"
            assert stamp.tz_convert("UTC") == release[key[0]], f"{key}: available at {stamp}"
            assert horse_id == jrdb_keys(key[0], races[key[0]][0], key[1])["horse_id"], key
        for key in set(got) - set(expected):
            assert got[key][0] is None, (
                f"lag {minutes}: {key} has no 10am figure released by its t, yet reads "
                f"{got[key][0]}"
            )


@pytest.mark.parametrize(
    "rules",
    [
        {},
        {"release_lag_min": -5},
        {"release_lag_min": True},
        {"release_lag_min": float("nan")},
        {"release_lag_min": float("inf")},
        {"release_lag_min": "10"},
    ],
    ids=["missing", "negative", "bool", "nan", "inf", "text"],
)
def test_the_release_lag_is_required_minutes(rules):
    race = "jra:2025-06-08:KYO:11"
    races = board_races(seed=1)
    t = decisions({race: jst(date(2025, 6, 8), "1545")})
    con = duckdb.connect(":memory:")
    try:
        put_races(con, races, tyb=board_tyb)
        read = board_rows(
            jb.board_10am(
                con, [race], rules={"tz": "Asia/Tokyo", "release_lag_min": 0}, decision_utc=t
            )
        )
        with pytest.raises(ValueError):
            jb.board_10am(con, [race], rules={"tz": "Asia/Tokyo"} | rules, decision_utc=t)
    finally:
        con.close()
    # A valid lag reads the race's 10am board, so the refusal is the lag's alone.
    want = {(race, h.no, "WIN"): h.win10 for h in races[race][1]}
    assert {k: v[0] for k, v in read.items() if k[2] == "WIN"} == pytest.approx(want)


# ---------------------------------------------------------------------------------------------
# E14 and E15 step 2 on the 10am board, through #81's RaceView
# ---------------------------------------------------------------------------------------------

SEL_DAY = date(2025, 7, 6)


@dataclass(frozen=True)
class SelRace:
    race_id: str
    t: str  # JST clock of the race's decision time
    horses: tuple[Horse, ...]
    e14: tuple[int, ...]  # at the floor on the 10am PLACE figure
    e15: tuple[int, ...]  # ranks 2-3 on the 10am WIN board behind a unique favourite <= 1.5
    e14_final: tuple[int, ...]  # the same rules on the final prices (also TYB's, in this table)
    e15_final: tuple[int, ...]


def horses(*rows) -> tuple[Horse, ...]:
    return tuple(Horse(*row) for row in rows)


SEL_RACES = [
    SelRace(  # a favourite at exactly 1.5 qualifies; on the final prices another horse does
        "jra:2025-07-06:FUK:01",
        "1300",
        horses(
            (1, 6.5, 1.9, 1.2, 1.0),
            (2, 3.2, 1.4, 5.0, 1.6),
            (3, 1.5, 1.1, 2.2, 1.2),
            (4, 20.0, 4.5, 3.1, 1.5),
            (5, 4.0, 1.6, 9.0, 2.1),
            (6, 35.0, 7.0, 30.0, 6.0),
            (7, 9.0, 2.4, 12.0, 2.9),
            (8, 12.0, 2.8, 4.4, 1.7),
        ),
        e14=(3,),
        e15=(2, 5),
        e14_final=(1,),
        e15_final=(3, 4),
    ),
    SelRace(  # 1.6 at 10am is above the cut-off; the final favourite at 1.1 would qualify
        "jra:2025-07-06:FUK:02",
        "1330",
        horses(
            (1, 1.6, 1.2, 1.1, 1.0),
            (2, 2.8, 1.3, 3.5, 1.4),
            (3, 5.5, 1.8, 4.0, 1.5),
            (4, 7.0, 2.0, 9.0, 2.2),
            (5, 11.0, 3.0, 20.0, 4.0),
            (6, 15.0, 3.5, 6.0, 1.9),
        ),
        e14=(),
        e15=(),
        e14_final=(1,),
        e15_final=(2, 3),
    ),
    SelRace(  # tied favourites at 10am: no E15; both their PLACE figures are at the floor
        "jra:2025-07-06:FUK:03",
        "1400",
        horses(
            (1, 8.0, 2.1, 1.3, 1.1),
            (2, 1.3, 1.05, 4.0, 1.5),
            (3, 6.0, 1.9, 6.0, 1.8),
            (4, 1.3, 1.1, 2.5, 1.3),
            (5, 25.0, 5.0, 12.0, 3.0),
            (6, 14.0, 3.6, 18.0, 4.1),
            (7, 4.5, 1.7, 9.5, 2.6),
        ),
        e14=(2, 4),
        e15=(),
        e14_final=(1,),
        e15_final=(2, 4),
    ),
    SelRace(  # two horses tied second: both rank 2, the next is rank 4
        "jra:2025-07-06:FUK:04",
        "1430",
        horses(
            (1, 3.0, 1.3, 2.0, 1.2),
            (2, 8.0, 2.2, 7.0, 2.0),
            (3, 5.0, 1.6, 1.4, 1.0),
            (4, 14.0, 3.4, 16.0, 3.9),
            (5, 1.2, 1.0, 3.3, 1.4),
            (6, 3.0, 1.3, 5.5, 1.7),
        ),
        e14=(5,),
        e15=(1, 6),
        e14_final=(3,),
        e15_final=(1, 5),
    ),
    SelRace(  # six entries, four priced at 10am: Place is not sold on that board
        "jra:2025-07-06:FUK:05",
        "1500",
        horses(
            (1, 1.2, 1.1, 1.2, 1.0),
            (2, None, None, 6.0, 1.9),
            (3, 4.0, 1.5, 4.0, 1.5),
            (4, 6.5, 1.9, 6.5, 2.0),
            (5, None, None, 9.0, 2.5),
            (6, 9.0, 2.6, 9.0, 2.7),
        ),
        e14=(1,),
        e15=(),
        e14_final=(1,),
        e15_final=(2, 3),
    ),
    SelRace(  # six entries, five priced at 10am: Place is sold
        "jra:2025-07-06:FUK:06",
        "1530",
        horses(
            (1, 2.6, 1.3, 2.6, 1.3),
            (2, 1.4, 1.1, 1.9, 1.2),
            (3, None, None, 1.3, 1.0),
            (4, 7.5, 2.0, 7.5, 2.1),
            (5, 5.0, 1.7, 5.0, 1.8),
            (6, 12.0, 3.0, 12.0, 3.2),
        ),
        e14=(2,),
        e15=(1, 5),
        e14_final=(3,),
        e15_final=(1, 2),
    ),
    SelRace(  # the floor's edges: 1.0, 1.1, 1.1 within 1e-9 are at it; 1.11, null, 0.9 are not
        "jra:2025-07-06:FUK:07",
        "1600",
        horses(
            (1, 1.8, 1.0, 1.4, 1.2),
            (2, 2.5, 1.1, 2.0, 1.3),
            (3, 3.0, 1.1 + 5e-10, 3.6, 1.4),
            (4, 4.2, 1.11, 4.0, 1.0),
            (5, 6.0, 1.3, 7.0, 1.6),
            (6, 9.5, None, 8.0, 1.8),
            (7, 15.0, 2.0, 20.0, 3.0),
            (8, 30.0, 0.9, 25.0, 4.0),
        ),
        e14=(1, 2, 3),
        e15=(),
        e14_final=(4,),
        e15_final=(2, 3),
    ),
    SelRace(  # decided at 09:58, before any 10am release: no board, whatever its figures say
        "jra:2025-07-06:FUK:08",
        "0958",
        horses(
            (1, 1.2, 1.0, 1.2, 1.0),
            (2, 3.0, 1.3, 3.0, 1.3),
            (3, 4.5, 1.6, 4.5, 1.6),
            (4, 8.0, 2.2, 8.0, 2.2),
            (5, 12.0, 3.1, 12.0, 3.1),
        ),
        e14=(),
        e15=(),
        e14_final=(1,),
        e15_final=(2, 3),
    ),
]
SEL_LAG = 10


def sel_store(con) -> None:
    """SEL_RACES with TYB's board priced as the final one, at 10:00: a TYB reader at lag 10 has a
    board at the same release, so only the prices tell it apart."""
    put_races(con, {r.race_id: (SEL_DAY, list(r.horses)) for r in SEL_RACES})


def sel_board(con) -> pd.DataFrame:
    times = {r.race_id: jst(SEL_DAY, r.t) for r in SEL_RACES}
    return jb.board_10am(
        con, list(times), rules=lag_rules(SEL_LAG), decision_utc=decisions(times, "Asia/Tokyo")
    )


def selections(board: pd.DataFrame) -> dict[str, tuple[list[int], list[int]]]:
    out = {}
    for r in SEL_RACES:
        view = jb.race_view(board, r.race_id)
        out[r.race_id] = (
            sorted(int(h) for h in jb.e14_selection(view)),
            sorted(int(h) for h in jb.e15_selection(view)),
        )
    return out


def test_the_10am_board_is_the_race_view_the_reused_rules_read():
    con = duckdb.connect(":memory:")
    try:
        sel_store(con)
        board = sel_board(con)
    finally:
        con.close()
    for r in SEL_RACES:
        view = jb.race_view(board, r.race_id)
        assert isinstance(view, RaceView), type(view)
        assert view.race_id == r.race_id
        assert "look-ahead" not in view.selection, view.selection
        assert {"pool", "combination", "odds"} <= set(view.board.columns)
        got = {}
        for pool, combination, odds in view.board[["pool", "combination", "odds"]].itertuples(
            index=False
        ):
            key = (str(pool), str(combination))
            assert key not in got, f"{r.race_id} {key}: one price per (pool, combination)"
            got[key] = nan_free(odds)
        want = {}
        if jst(SEL_DAY, r.t) >= released(SEL_DAY, SEL_LAG):
            for h in r.horses:
                for pool, odds in (("WIN", h.win10), ("PLACE", h.place10)):
                    if odds is not None:
                        want[(pool, str(h.no))] = odds
        priced = {k: v for k, v in got.items() if v is not None}
        assert priced.keys() == want.keys(), f"{r.race_id}: the view prices {sorted(priced)}"
        for key, odds in want.items():
            assert priced[key] == pytest.approx(odds, abs=1e-12), f"{r.race_id} {key}"


def test_e14_selects_the_place_tickets_at_the_floor_on_the_10am_board():
    con = duckdb.connect(":memory:")
    try:
        sel_store(con)
        got = selections(sel_board(con))
    finally:
        con.close()
    assert sum(len(r.e14) for r in SEL_RACES) >= 6 and any(r.e14_final != r.e14 for r in SEL_RACES)
    for r in SEL_RACES:
        assert got[r.race_id][0] == sorted(r.e14), (
            f"{r.race_id}: at the floor at 10am {sorted(r.e14)}, got {got[r.race_id][0]} "
            f"(on the final and TYB prices: {sorted(r.e14_final)})"
        )


def test_e15_step2_selects_ranks_2_and_3_behind_a_heavy_favourite_at_10am():
    con = duckdb.connect(":memory:")
    try:
        sel_store(con)
        got = selections(sel_board(con))
    finally:
        con.close()
    assert sum(1 for r in SEL_RACES if r.e15) >= 3
    for r in SEL_RACES:
        assert got[r.race_id][1] == sorted(r.e15), (
            f"{r.race_id}: ranks 2-3 at 10am {sorted(r.e15)}, got {got[r.race_id][1]} "
            f"(on the final and TYB prices: {sorted(r.e15_final)})"
        )


def scrambled_win(no: int) -> float:
    return 1.0 + 0.05 * no  # horse 1 the favourite at 1.05, every race


SCRAMBLED_PLACE = 1.0  # every PLACE price at the floor


def scramble_other_prices(con) -> None:
    """Every price but the 10am board rewritten: SED's final columns, TYB's board, the store's
    final Win odds and the jravan final odds."""
    win = "1.0 + 0.05 * horse_no"
    con.execute(
        f"UPDATE jrdb_post_race SET {FINAL['WIN']} = {win}, "
        f"{FINAL['PLACE']} = {SCRAMBLED_PLACE}, {POP_RANK} = horse_no"
    )
    con.execute(
        f"UPDATE jrdb_pre_race SET tyb_win_odds = {win}, tyb_place_odds = {SCRAMBLED_PLACE}, "
        "kyi_base_odds = 1.0 + 0.05 * horse_no"
    )
    con.execute(f"UPDATE runners SET win_odds = {win}")
    con.execute(
        "UPDATE final_odds SET odds = CASE WHEN pool = 'WIN' THEN 1.0 + 0.05 * "
        f"CAST(combination AS INTEGER) ELSE {SCRAMBLED_PLACE} END"
    )


def drop_other_tables(con) -> None:
    for name in ("final_odds", "runners", "jrdb_pre_race"):
        con.execute(f'DROP TABLE "{name}"')


def ranks_2_3(prices: Mapping[int, float | None]) -> list[int]:
    """E15 step 2 from first principles: ranks 2-3 behind a unique favourite <= 1.5, Place sold
    for the runners priced."""
    priced = {h: o for h, o in prices.items() if o is not None and math.isfinite(o) and o >= 1.0}
    if PLACE_POOL.places_for(len(priced)) == 0:
        return []
    fav = min(priced.values())
    if sum(1 for o in priced.values() if o == fav) != 1 or fav > FAV_MAX + EPS:
        return []
    return sorted(
        h for h, o in priced.items() if 1 + sum(1 for q in priced.values() if q < o) in (2, 3)
    )


@pytest.mark.parametrize("change", ["drop-other-tables", "rewrite-other-prices", "both"])
def test_selection_never_reads_final_odds(change):
    con = duckdb.connect(":memory:")
    try:
        sel_store(con)
        board = sel_board(con)
        before, rows = selections(board), board_rows(board)
        if change in ("rewrite-other-prices", "both"):
            scramble_other_prices(con)
        if change in ("drop-other-tables", "both"):
            drop_other_tables(con)
        board = sel_board(con)
        after, rows_after = selections(board), board_rows(board)
    finally:
        con.close()

    # Not vacuous: the selection is the 10am one, and both the original final (and TYB) prices
    # and the rewritten ones would select otherwise in every race with a board.
    rewritten = {
        r.race_id: (
            sorted(h.no for h in r.horses),  # every PLACE price at the floor
            ranks_2_3({h.no: scrambled_win(h.no) for h in r.horses}),
        )
        for r in SEL_RACES
    }
    for r in SEL_RACES:
        ten_am = (sorted(r.e14), sorted(r.e15))
        assert before[r.race_id] == ten_am, f"{r.race_id}: {before[r.race_id]}, want {ten_am}"
        assert rewritten[r.race_id] != ten_am and (r.e14_final, r.e15_final) != (r.e14, r.e15)
    assert after == before, f"{change}: the selection moved with the final or TYB prices"
    assert rows_after == rows, f"{change}: the 10am board moved with the final or TYB prices"


# ---------------------------------------------------------------------------------------------
# The study: a synthetic development store under the data directory
# ---------------------------------------------------------------------------------------------

DEV_MEETINGS = (
    (date(2025, 5, 4), "TOK"),
    (date(2025, 5, 11), "KYO"),
    (date(2025, 5, 18), "TOK"),
    (date(2025, 5, 25), "KYO"),
)
# race_no, post (JST), the favourite's 10am WIN price (a pair: tied favourites), its final one.
# Every other runner is priced from OTHERS, so a favourite <= 1.5 is unique and ranks 2-3 are two.
# TYB's board is priced as the final one, at 10:00, so a TYB reader selects as the final does.
RACE_PLAN = (
    (1, "10:01", 1.3, 1.9),  # qualifies at 10am, but its T-2 is before 10:00: never released
    (2, "10:20", 1.4, 1.6),  # released by T-2 iff the lag is at most 18
    (3, "10:50", 1.5, 1.8),  # iff the lag is at most 48; 1.5 is the cut-off itself
    (4, "11:30", 1.7, 1.2),  # the final prices' only, as are races 5 to 8 and 12
    (5, "12:00", (1.2, 1.2), 1.4),
    (6, "12:30", 2.0, 1.5),
    (7, "13:00", 1.6, 1.3),
    (8, "13:30", 1.8, 1.1),
    (11, "15:40", 1.1, 1.9),  # qualifies at 10am at any lag
    (12, "16:10", 2.5, 1.4),
)
HOLDOUT_PLAN = ((9, "14:00", 1.3, 1.3), (10, "14:40", 1.2, 1.2), (11, "15:40", 1.4, 1.4))
OTHERS = (3.4, 5.1, 7.8, 11.2, 15.5, 22.0, 31.0, 48.0, 75.0)


def holdout_day() -> date:
    day = date(2026, 11, 28)  # A2's start
    while not is_holdout_day("japan", day):
        day += timedelta(days=1)
    return day


def place_figure(win: float) -> float:
    return 1.0 if win <= 1.3 + EPS else round(1.0 + win / 6.0, 1)


def race_prices(rng, favourite) -> list[float]:
    """Ten WIN prices in horse-number order: the favourite (or a tied pair) among OTHERS."""
    favs = list(favourite) if isinstance(favourite, tuple) else [favourite]
    prices = favs + list(OTHERS[: 10 - len(favs)])
    return [prices[i] for i in rng.permutation(10)]


def schema_of(name: str) -> pa.Schema:
    return pa.schema([(c, ARROW_TYPES[k]) for c, k in schemas.TABLES[name].columns.items()])


def full_rows(name: str, rows: list[dict]) -> list[dict]:
    columns = schemas.TABLES[name].columns
    return [{c: row.get(c) for c in columns} for row in rows]


def write_store(data: Path) -> dict:
    """The store under `data`/processed/jra: meetings, races, runners, dividends (WIN, PLACE,
    QUINELLA_PLACE) in their full store schema, `jrdb_post_race` (keys and SED's 10am and final
    prices) and `jrdb_pre_race` (keys and TYB's board), for DEV_MEETINGS and one holdout day.
    Returns each race's plan and prices. Deterministic: the same plan on every call."""
    store = data / "processed" / "jra"
    store.mkdir(parents=True)
    rng = np.random.default_rng(84)
    meetings, races, runners, dividends, post, pre = [], [], [], [], [], []
    plan = {}
    hold = holdout_day()
    for day, venue, race_plan in [*((d, v, RACE_PLAN) for d, v in DEV_MEETINGS)] + [
        (hold, "NAK", HOLDOUT_PLAN)
    ]:
        meeting = f"jra:{day.isoformat()}:{venue}"
        meetings.append(
            {"jurisdiction": "jra", "meeting_id": meeting, "race_date": day, "venue": venue}
            | {"season": str(day.year), "day_night": "day", "surface_mix": "mixed"}
            | {"status": "run"}
        )
        for no, post_time, fav10, fav_final in race_plan:
            race_id = f"{meeting}:{no:02d}"
            win10, win_final = race_prices(rng, fav10), race_prices(rng, fav_final)
            plan[race_id] = {
                "day": day,
                "post": post_time,
                "holdout": day == hold,
                "win10": dict(enumerate(win10, start=1)),
                "win_final": dict(enumerate(win_final, start=1)),
            }
            post_utc = jst(day, post_time).to_pydatetime()
            races.append(
                {"jurisdiction": "jra", "race_id": race_id, "meeting_id": meeting}
                | {"race_date": day, "venue": venue, "race_no": no, "season": str(day.year)}
                | {"race_index": no, "race_name": "synthetic", "race_class": "C"}
                | {"distance_m": 1600, "surface": "turf", "course_config": "A", "going": "good"}
                | {"prize": 1000, "post_time_local": post_time, "field_size": 10}
                | {"finish_time_s": 96.5, "split_times_s": [12.1, 11.4, 11.9], "status": "run"}
                | {"weight_type": "age", "race_class_raw": "synthetic", "going_raw": "良"}
                | {"source_race_key": race_id, "rail_setting": "A"}
                | {"result_published_utc": post_utc + timedelta(minutes=20)}
            )
            order = sorted(range(1, 11), key=lambda h: (win_final[h - 1], h))
            for h in range(1, 11):
                w10, wf = win10[h - 1], win_final[h - 1]
                rank = 1 + sum(1 for o in win_final if o < wf)
                row = post_race_row(race_id, day, Horse(h, w10, place_figure(w10), wf, 0.0), rank)
                row[FINAL["PLACE"]] = place_figure(wf)
                post.append(row)
                pre.append(pre_race_row(race_id, day, h, wf, place_figure(wf), "1000"))
                runners.append(
                    {"jurisdiction": "jra", "race_id": race_id, "meeting_id": meeting}
                    | {"race_date": day, "venue": venue, "race_no": no, "season": str(day.year)}
                    | {"horse_id": row["horse_id"], "horse_no": h, "horse_name": f"Synthetic {h}"}
                    | {
                        "finish_pos": order.index(h) + 1,
                        "dead_heat": False,
                        "bracket": (h + 1) // 2,
                    }
                    | {"win_odds": wf, "is_scratched": False, "win_fav_rank": rank}
                    | {"placing_raw": str(order.index(h) + 1), "age": 4, "sex": "牡"}
                )
            top3 = order[:3]
            paid = [("WIN", str(top3[0]), 100.0 * win_final[top3[0] - 1])]
            paid += [("PLACE", str(h), d) for h, d in zip(top3, (110.0, 160.0, 240.0), strict=True)]
            pairs = [
                sorted(p) for p in ((top3[0], top3[1]), (top3[0], top3[2]), (top3[1], top3[2]))
            ]
            paid += [
                ("QUINELLA_PLACE", f"{a},{b}", d)
                for (a, b), d in zip(pairs, (300.0, 450.0, 700.0), strict=True)
            ]
            for pool, combination, dividend in paid:
                dividends.append(
                    {"jurisdiction": "jra", "race_id": race_id, "pool": pool}
                    | {"combination": combination, "dividend": round(dividend, -1)}
                    | {"is_refund": False}
                )
    for name, rows in (
        ("meetings", meetings),
        ("races", races),
        ("runners", runners),
        ("dividends", dividends),
    ):
        table = pa.Table.from_pylist(full_rows(name, rows), schema=schema_of(name))
        pq.write_table(table, store / f"{name}.parquet")
    for name, rows, schema in (
        ("jrdb_post_race", post, post_race_schema()),
        ("jrdb_pre_race", pre, pre_race_schema()),
    ):
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), store / f"{name}.parquet")
    return plan


def e15_counts(
    plan: Mapping, lag: float, *, at_t: bool = True, holdout_too: bool = False, price="win10"
) -> tuple[int, int]:
    """(races selected in, selections) of E15 step 2 on the 10am board at T-2 (D2)."""
    races = bets = 0
    for p in plan.values():
        if p["holdout"] and not holdout_too:
            continue
        t = jst(p["day"], p["post"]) - pd.Timedelta(minutes=PRIMARY_MIN)
        if at_t and released(p["day"], lag) > t:
            continue
        picked = ranks_2_3(p[price])
        races, bets = races + bool(picked), bets + len(picked)
    return races, bets


def registry_lines(data: Path) -> list[dict]:
    path = data / "registry" / "japan.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def leaderboard_rows(out: Path) -> list:
    rows = []
    for path in sorted(out.rglob("*.json")):
        with contextlib.suppress(RowRefused, ValueError, TypeError):
            rows += from_json(path.read_text(encoding="utf-8"))
    return rows


def lag_in(text: str) -> float | None:
    found = LAG_TOKEN.search(text)
    return float(found.group(1)) if found else None


def files_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def is_figure(value: float) -> bool:
    """A metric value a leak would show and no label can: finite, with a fourth decimal."""
    return math.isfinite(value) and abs(value * 1000 - round(value * 1000)) > 1e-6


def run_after_both_freezes(monkeypatch, data: Path, out: Path) -> list[str]:
    """`run_study(out)` on a data directory whose store appears only once the run has frozen two
    families of its own (a TYB-design family frozen beforehand does not count); the families it
    froze, in order."""
    original = Registry.freeze_family
    frozen: list[str] = []
    asked: list[str] = []  # every family the run asked to freeze

    def freeze(self, family_id, spec):
        asked.append(family_id)
        spec_hash = original(self, family_id, spec)
        if family_id not in frozen and family_id not in TYB_FAMILIES:
            frozen.append(family_id)
            if len(frozen) == 2:
                write_store(data)
        return spec_hash

    monkeypatch.setattr(Registry, "freeze_family", freeze)
    try:
        jb.run_study(out)
    except Exception as exc:
        if len(frozen) < 2:
            pytest.fail(
                f"the run read or stopped before freezing two new families (it asked for "
                f"{asked}; the TYB design's {list(TYB_FAMILIES)} do not count): {exc!r}"
            )
        raise
    assert len(frozen) >= 2, (
        f"the run never froze two new families before reading: it asked for {asked}; the TYB "
        f"design's {list(TYB_FAMILIES)} do not count"
    )
    return frozen


def test_the_run_freezes_both_specs_and_ranks_every_10am_variant_withheld(
    tmp_path, monkeypatch, isolated
):
    data, repo = tmp_path / "data", isolated
    plan = write_store(tmp_path / "plan-only")  # the same plan the run's store will hold
    out = data / "reports" / "jrdb-board"
    lags = configured_lags()
    assert lags and len(set(lags)) == len(lags), f"distinct counted lags, got {lags}"
    for lag in lags:
        assert isinstance(lag, int | float) and not isinstance(lag, bool), lag
        assert math.isfinite(lag) and lag >= 0, lag
        # The fixture tells the right reading apart from a run that ignores the release, reads a
        # holdout day, or selects on the final prices (or TYB's, priced as the final here).
        right = e15_counts(plan, lag)
        assert right[0] >= 4 and right[1] == 2 * right[0], (lag, right)
        for wrong in (
            e15_counts(plan, lag, at_t=False),
            e15_counts(plan, lag, holdout_too=True),
            e15_counts(plan, lag, price="win_final"),
        ):
            assert wrong[0] != right[0] and wrong[1] != right[1], (lag, right, wrong)

    run_after_both_freezes(monkeypatch, data, out)

    # Both specs frozen before any record; every record of ticket 84 carries 'jrdb'.
    lines = registry_lines(data)
    frozen = {e["family_id"]: i for i, e in enumerate(lines) if e["kind"] == "freeze"}
    runs = [(i, e["record"]) for i, e in enumerate(lines) if e["kind"] == "run"]
    assert runs, "the run appended its records"
    families = {r["family_id"] for _, r in runs}
    assert families <= set(frozen), f"every record's family is frozen: {families - set(frozen)}"
    assert max(frozen[f] for f in families) < min(i for i, _ in runs), (
        "both specs are frozen before the first record"
    )
    assert not families & set(TYB_FAMILIES), "the TYB design's families stay as recorded"
    records = default_registry("japan").records()
    assert {r.ticket for r in records} == {84}
    assert all("jrdb" in r.sources for r in records), [r.sources for r in records]
    hypotheses = {f: {r.hypothesis_id for r in records if r.family_id == f} for f in families}
    e14 = {f for f, h in hypotheses.items() if h and h <= {"E14", "L2"}}
    e15 = {f for f, h in hypotheses.items() if h == {"E15"}}
    assert e14 and e15 and e14 | e15 == families, f"an E14 and an E15 family: {hypotheses}"

    # Each 10am variant is a withheld row of the private leaderboard, per lag.
    rows = [r for r in leaderboard_rows(out) if r.family_id in families]
    assert rows, f"no leaderboard JSON under {out}: {[p.name for p in files_under(out)]}"
    assert all(r.withheld for r in rows), "D21: every JRDB-derived row is withheld"
    for hypothesis, fams in (("E14", e14), ("E15", e15)):
        for lag in lags:
            at_10am = [
                r
                for r in rows
                if r.family_id in fams
                and lag_in(r.option_id) == float(lag)
                and r.selection != "look_ahead"
                and r.segment == "all"
            ]
            assert at_10am, f"{hypothesis}: no 10am row naming lag={lag:g}"
            assert all(r.variants_searched >= len(lags) for r in at_10am), "the lags are counted"
    # E15's rows count its selections on the 10am board at T-2, development days only.
    for lag in lags:
        races, bets = e15_counts(plan, lag)
        counted = [
            r
            for r in rows
            if r.family_id in e15
            and lag_in(r.option_id) == float(lag)
            and r.selection != "look_ahead"
            and r.segment == "all"
            and r.kind != "comparator"
            and r.n is not None
        ]
        assert counted, f"lag {lag:g}: no E15 10am row with its n"
        for r in counted:
            want = {"bets": bets, "races": races}.get(r.n_unit)
            assert want is not None and r.n == want, (
                f"{r.option_id}: n {r.n} {r.n_unit}; the 10am board at T-2 selects {bets} "
                f"bets in {races} races at lag {lag:g}"
            )

    # Every output is under out_dir; the report is there.
    assert any(p.suffix == ".md" for p in files_under(out)), "the private report"
    kept = (data / "processed", data / "registry", out)
    stray = [p for p in files_under(data) if not any(p.is_relative_to(k) for k in kept)]
    assert stray == [], f"outputs outside out_dir: {stray}"

    # The committed summary shows the families' runs withheld, none of their figures.
    summary = repo / "docs" / "experiments" / "registry" / "japan"
    in_repo = [p for p in files_under(repo) if not p.is_relative_to(summary)]
    assert in_repo == [], f"files written into the repository: {in_repo}"
    figures = {
        x
        for r in records
        for m in r.metrics
        for x in (m.value, m.lo, m.hi)
        if x is not None and is_figure(x)
    }
    for family in families:
        path = summary / f"{summary_stem(family)}.md"
        assert path.is_file(), f"no committed summary for {family}"
        text = path.read_text(encoding="utf-8")
        table = [line for line in text.splitlines() if line.startswith("| ")][2:]  # no header
        assert table and all(WITHHELD_LABEL in line for line in table), (
            f"{path.name}: every run of the family shows withheld"
        )
        leaked = [x for x in figures if f"{x:.6g}" in text]
        assert leaked == [], f"{path.name} shows JRDB-derived figures {leaked}"


def test_the_tyb_design_families_stay_as_recorded_and_do_not_stop_the_run(tmp_path, monkeypatch):
    data = tmp_path / "data"
    registry = default_registry("japan")
    held = {}
    for family in TYB_FAMILIES:  # as the private registry holds them: frozen, never run
        held[family] = registry.freeze_family(
            family, {"family_id": family, "board": "TYB tyb_win_odds at tyb_odds_time"}
        )
    out = data / "reports" / "jrdb-board"

    run_after_both_freezes(monkeypatch, data, out)  # no FamilyAlreadyFrozen

    registry = default_registry("japan")
    assert {f: registry.frozen_spec_hash(f) for f in TYB_FAMILIES} == held, "kept as recorded"
    records = registry.records()
    assert records, "the run scored under its own families"
    assert not {r.family_id for r in records} & set(TYB_FAMILIES), "no run under a TYB family"


def test_the_report_goes_through_write_report_with_source_jrdb(tmp_path, isolated):
    data, repo = tmp_path / "data", isolated
    write_store(data)
    inside = repo / "reports" / "jrdb-board"

    with pytest.raises(LicensedOutputInRepo):
        jb.run_study(inside)

    assert files_under(inside) == [], "nothing is created inside the repository"


def test_both_specs_are_frozen_before_any_row_is_read_or_scored(tmp_path, monkeypatch):
    # A store with no file at all: whatever the run does next, both specs are already frozen.
    empty = tmp_path / "empty-data"
    empty.mkdir()
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(empty))
    with contextlib.suppress(Exception):
        jb.run_study(empty / "reports")
    lines = registry_lines(empty)
    frozen = [e["family_id"] for e in lines if e["kind"] == "freeze"]
    assert len(set(frozen)) >= 2, f"both specs frozen before the store is read, got {frozen}"
    assert not set(frozen) & set(TYB_FAMILIES), f"new families, not the TYB design's: {frozen}"
    scored = [e for e in lines if e["kind"] == "run" and e["record"]["status"] != "failed"]
    assert scored == [], "nothing is scored without a store"

    # A family of its own frozen with another spec stops the run: nothing appended or written.
    data = tmp_path / "data"
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data))
    write_store(data)
    registry = default_registry("japan")
    for family in dict.fromkeys(frozen):
        registry.freeze_family(family, {"family_id": family, "another": "spec"})
    out = data / "reports" / "jrdb-board"
    with pytest.raises(FamilyAlreadyFrozen):
        jb.run_study(out)
    assert [e for e in registry_lines(data) if e["kind"] == "run"] == []
    assert files_under(out) == []
