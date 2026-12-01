"""Ticket #1050: the final Win price predicted at T-6 from the board, the T-11 move and the race
type, flat races only.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_t6` (new), and the command
`horsetrack japan nowcast-t6 freeze|run`. The names below are the tests' choice; extra keyword
arguments with defaults are free. Contract pinned here:

- `features(board_t11, board_t6, card) -> pd.DataFrame`, pure: one row per runner priced on the
  T-6 board's Win pool (`RaceBoard.win`), with at least
  - horse_no (int); ln_o_t6 = ln O_T6; band = the number of nowcast_v0.yaml's band cut points at
    or below O_T6 (`nowcast.band_of`);
  - m = ln q(T-6) - ln q(T-11), q = 1/O normalised within the race over the runners priced on that
    board's Win pool (a runner scratched between the boards stays in T-11's sum); NaN for a runner
    unpriced at T-11, and for every runner when `board_t11` is None;
  - m_rank: m's rank within the race among the runners with an m, 1 = the largest m; NaN without m;
  - class_group: the card's race_class grouped {DEBUT}, {MAIDEN}, {C1}, {C2}, {C3}, {OP, L},
    {G1, G2, G3}; surface: the card's (turf or dirt); field_band: the runners priced on the T-6
    Win board, banded <= 10, 11-14, 15-18. The labels' text is the module's: the tests pin the
    partitions they induce, not the words.
  `card` is a mapping with "race_class" and "surface".
- `nowcast_t6_live(board_t11, board_t6, card) -> pd.DataFrame`: the same feature columns from the
  day's logged boards (display-only); a jump card (surface "jump") gives no row.
- `day_rows(path, *, lag, bands) -> (rows, excluded)`: one JRA-VAN day file
  (`processed/jravan/odds_timeseries/<day>.parquet`, `logger.compact.SCHEMA`), the card from the
  store's `processed/jravan/races.parquet`. Per flat race, the boards T-11 and T-6 at their real
  ages (`board.snapshot.history_checkpoint` under `lag`, as `nowcast_folds.day_stats` reads them)
  and the final (each combination's latest row). `rows`: one row per flat runner priced on both
  the T-6 board and the final, with race_id, horse_no, y = ln O_final - ln O_T6 and the columns of
  `features` (the values `features` gives on those boards). `excluded["jump"]`: the jump races
  (card surface "jump") left out. No feature reads a row stamped after T-6, or the final.
- `VARIANTS`: every counted variant (v0's band cells, ridge, the four HistGradientBoosting grid
  points); `BASELINE`: the band-only variant's name.
- `out_of_fold(rows, *, variant, bands, prior_n) -> pd.DataFrame` on `day_rows`' rows of many
  days: the walk-forward folds of `load_country_scheme("japan")` over the rows' days from
  PRICE_ERA_START (earlier days train only: full-era); per fold, the variant fitted on the rows of
  the days on or before the fold's embargoed train_end, predicting the rows of its test window,
  with race_id, horse_no, fold, train_end, y_hat and ln_q_proj_t6v1 = ln q_proj, q_proj = 1/O_hat
  normalised within the race, ln O_hat = ln_o_t6 + y_hat. The baseline's y_hat is v0's drift:
  `nowcast_folds.fit_fold`'s WIN T-6 cell mu (band cells, prior_n, the era term) on the same flat
  races.
- `FAMILY_ID = "japan-nowcast-t6-v1"`. `horsetrack japan nowcast-t6 freeze` freezes the family's
  spec and reads no day file; `run` exits non-zero before it reads a day file or the store unless
  the family is frozen with that spec. Frozen, `run` reads the development day files (a holdout
  day's file is never opened, D14), fits every variant per fold (the folds of
  `nowcast_folds.FoldNowcasts` full-era: every development day file sets the calendar), scores
  each against v0's fold nowcast at T-6 and the random walk, and appends one record per variant x
  fold: `params["variant"]` the variant, "jravan" in its sources, a fold the variant could not be
  fitted a "failed" record; the scored ones' metric names say "v0" and "rw" (or "random") and
  cover RMSE ("rmse"), KL ("kl") and log loss ("loss" or "nll"). The number of jump races left out
  sits in a record's params under a key naming "jump". Per variant it writes
  `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6/<variant>.parquet` with race_id, horse_id (the
  store's `runners.parquet`), fold, train_end and ln_q_proj_t6v1.

Every row is synthetic and written here (D21); expected values come from the synthetic prices by
the rules above, and the baseline's from v0's own `nowcast_folds.fit_fold` on flat-only copies of
the same days, never from the module under test.
"""

from __future__ import annotations

import builtins
import importlib
import io
import json
import math
import os
import pathlib
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

from horsetrack.core import config, paths
from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.snapshot import BoardLag, RaceBoard, load_decision_grid
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.models.v0 import nowcast_folds
from horsetrack.countries.japan.models.v0.calibration import WinCalibration
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.odds_log import POOL_TOTAL

MODULE = "horsetrack.countries.japan.models.v0.nowcast_t6"
COUNTRY = "japan"
FAMILY_ID = "japan-nowcast-t6-v1"
UTC = timezone.utc
JST = timezone(timedelta(hours=9))
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
SCR = "SCR"
TURF, DIRT, JUMP = "turf", "dirt", "jump"
LAG = BoardLag(lag_s=75, post_close_min=2)
STAMPS = (12.0, 11.0, 10.0, 7.0, 6.0, 5.0, 3.0, 1.5)  # minutes before the post, oldest first
LATE = (5.0, 3.0, 1.5)  # stamped after T-6 (1.5 also inside post_close_min): on no feature board
EARLY = tuple(s for s in STAMPS if s not in LATE)
FINAL_MIN = -1.0  # the final capture, a minute after the post
VENUES = ("NAK", "TOK", "HAN", "KYO")
CLASSES = ("DEBUT", "MAIDEN", "C1", "C2", "C3", "OP", "L", "G1", "G2", "G3")
GROUP = {  # the ticket's grouping, for the partitions only (the labels are the module's)
    "DEBUT": "debut",
    "MAIDEN": "maiden",
    "C1": "c1",
    "C2": "c2",
    "C3": "c3",
    "OP": "open",
    "L": "open",
    "G1": "graded",
    "G2": "graded",
    "G3": "graded",
}
FEATURES = ("horse_no", "ln_o_t6", "band", "m", "m_rank", "class_group", "surface", "field_band")
NUMERIC = ("ln_o_t6", "m", "m_rank")
LABELS = ("class_group", "surface", "field_band")
EXPORT_COLUMNS = ("race_id", "horse_id", "fold", "train_end", "ln_q_proj_t6v1")
ERA_LEVEL = {date(2012, 5, 6): 0.30, date(2013, 10, 13): 0.18}  # the pre-2014 days' own drift
JUMP_LEVEL = 0.5  # the jump races' own drift: with them the WIN T-6 cells move
HELD = (date(2026, 11, 29), date(2026, 12, 1))  # holdout days: one valid file, one not parquet
OLD_ID = "c0ffee105001"


def _nowcast_config() -> tuple[tuple[float, ...], float]:
    cfg = config.load_country_yaml(COUNTRY, "nowcast_v0")
    return tuple(float(b) for b in cfg["bands"]), float(cfg["prior_n"])


BANDS, PRIOR_N = _nowcast_config()


# ---------------------------------------------------------------- the synthetic races


@dataclass(frozen=True)
class RaceSpec:
    venue: str
    race_no: int
    runners: int
    surface: str
    scratch: int | None = None  # priced at the 12 and 11 minute stamps, SCR from the 10 on
    late: int | None = None  # no row before the 10-minute stamp: unpriced at T-11


LAYOUT = (
    RaceSpec("NAK", 1, 7, TURF),
    RaceSpec("NAK", 2, 11, DIRT, scratch=11),  # 11 priced at T-11, 10 at T-6
    RaceSpec("NAK", 3, 8, JUMP),
    RaceSpec("TOK", 1, 16, TURF, late=3),  # 15 priced at T-11, 16 at T-6
    RaceSpec("TOK", 2, 13, DIRT, scratch=2),  # 13 priced at T-11, 12 at T-6
)
FLAT = tuple(r for r in LAYOUT if r.surface != JUMP)
TWO_JUMPS = (*LAYOUT, RaceSpec("TOK", 3, 10, JUMP))
ALL_JUMPS = (RaceSpec("NAK", 1, 8, JUMP), RaceSpec("TOK", 1, 9, JUMP))

# Development days: drift scale and layout. Two pre-2014 days (full-era training only), the
# reform era from PRICE_ERA_START, 2019-12-30 inside the 2020-Q1 fold's embargo; nine jump races
# over ten days.
RUN_DAYS = {
    date(2012, 5, 6): (1.5, LAYOUT),
    date(2013, 10, 13): (-1.0, LAYOUT),
    date(2014, 6, 7): (1.0, LAYOUT),
    date(2016, 4, 10): (-0.8, FLAT),
    date(2018, 9, 16): (1.4, TWO_JUMPS),
    date(2019, 12, 30): (-1.2, FLAT),
    date(2020, 1, 5): (0.6, LAYOUT),
    date(2020, 2, 16): (-0.5, TWO_JUMPS),
    date(2020, 5, 10): (2.0, FLAT),
    date(2020, 11, 8): (-1.6, LAYOUT),
}
HELD_DAY = (8.0, TWO_JUMPS)  # HELD[0]'s valid file: a sharp drift and two jump races
# Every day up to the 2020-Q1 fold's train_end holds jump races only: that fold has no flat row
FAIL_DAYS = {
    date(2014, 6, 7): (1.0, ALL_JUMPS),
    date(2016, 4, 10): (-0.8, ALL_JUMPS),
    date(2018, 9, 16): (1.4, ALL_JUMPS),
    date(2019, 12, 30): (-1.2, ALL_JUMPS),
    date(2020, 1, 5): (0.6, LAYOUT),
    date(2020, 2, 16): (-0.5, LAYOUT),
    date(2020, 5, 10): (2.0, LAYOUT),
    date(2020, 11, 8): (-1.6, LAYOUT),
}
# (test_start, test_end, train_end) of the japan scheme on those days' reform-era days
WINDOWS = (
    (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 29)),
    (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 31)),
    (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 30)),
)

Price = Callable[[RaceSpec, int, float], float]  # (race, runner, minutes before post) -> WIN


def race_id_of(day: date, race: RaceSpec) -> str:
    return f"jra:{day.isoformat()}:{race.venue}:{race.race_no:02d}"


def horse_id_of(day: date, race: RaceSpec, runner: int) -> str:
    return f"{day:%Y%m%d}{race.venue}{race.race_no:02d}{runner:02d}"


def race_day(race_id: str) -> date:
    return date.fromisoformat(str(race_id).split(":")[1])


def post_of(day: date, race: RaceSpec) -> datetime:
    start = datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC)
    return start + timedelta(minutes=35 * race.race_no + 7 * VENUES.index(race.venue))


def card_class(day: date, race: RaceSpec) -> str:
    return CLASSES[(day.toordinal() + 3 * race.race_no + VENUES.index(race.venue)) % len(CLASSES)]


def state(race: RaceSpec, runner: int, minutes: float) -> str | None:
    """The runner's row at a stamp: None (no row), SCR or "priced"."""
    if runner == race.late and minutes > 10.0:
        return None
    if runner == race.scratch and minutes <= 10.0:
        return SCR
    return "priced"


def runners_at(race: RaceSpec, minutes: float) -> list[int]:
    return [h for h in range(1, race.runners + 1) if state(race, h, minutes) == "priced"]


def win_price(day: date, scale: float, race: RaceSpec, runner: int, minutes: float) -> float:
    """The WIN price of a runner stamped `minutes` before the post (FINAL_MIN: the final)."""
    v = VENUES.index(race.venue)
    progress = (13.0 - minutes) / 14.0
    phase = ((runner * 7 + race.race_no * 3 + v * 5 + day.toordinal()) % 11 - 5) / 5.0
    wobble = 0.03 * ((runner * 13 + round(minutes * 10) * 7 + race.race_no * 5 + v) % 7 - 3)
    level = ERA_LEVEL.get(day, 0.0) + (JUMP_LEVEL if race.surface == JUMP else 0.0)
    base = 1.7 * 1.38 ** (runner - 1) * (1.0 + 0.04 * race.race_no + 0.02 * v)
    drift = 0.3 * scale * phase * progress + wobble + level * progress
    return round(max(1.05, base * math.exp(drift)), 4)


def place_odds(win: float) -> tuple[float, float]:
    lo = round(1.0 + (win - 1.0) / 3.2, 4)
    return lo, round(lo * 1.4 + 0.1, 4)


def row(race_id, race, pool, combination, post, minutes, *, odds=None, hi=None,
        investment=None, status=None) -> dict:  # fmt: skip
    return {
        "race_id": race_id,
        "venue": race.venue,
        "race_no": race.race_no,
        "pool": pool,
        "combination": combination,
        "snapshot_utc": post - timedelta(minutes=minutes),
        "fetched_utc": None,
        "post_utc": post,
        "minutes_to_post": float(minutes),
        "odds": None if odds is None else float(odds),
        "odds_hi": None if hi is None else float(hi),
        "investment": None if investment is None else float(investment),
        "status_raw": status,
        "is_final_capture": minutes == FINAL_MIN,
        "dividend": None,
        "is_refund": None,
    }


def race_rows(day: date, race: RaceSpec, price: Price, *, stamps=STAMPS) -> list[dict]:
    """The race's JRA-VAN rows: WIN and PLACE per runner per stamp (SCR rows for a scratch), the
    pool totals, and the final capture at FINAL_MIN."""
    race_id, post = race_id_of(day, race), post_of(day, race)
    rows = []
    for index, minutes in enumerate((*stamps, FINAL_MIN)):
        args = (race_id, race)
        for runner in range(1, race.runners + 1):
            kind = state(race, runner, minutes)
            if kind is None:
                continue
            if kind == SCR:
                for pool in (WIN, PLACE):
                    rows.append(row(*args, pool, str(runner), post, minutes, status=SCR))
                continue
            win = price(race, runner, minutes)
            lo, hi = place_odds(win)
            rows.append(row(*args, WIN, str(runner), post, minutes, odds=win))
            rows.append(row(*args, PLACE, str(runner), post, minutes, odds=lo, hi=hi))
        for pool in (WIN, PLACE):
            rows.append(row(*args, pool, POOL_TOTAL, post, minutes, investment=1e6 * (index + 1)))
    return rows


def day_file_rows(day, scale, layout, *, price: Price | None = None, stamps=STAMPS) -> list[dict]:
    def default(race: RaceSpec, runner: int, minutes: float) -> float:
        return win_price(day, scale, race, runner, minutes)

    return [r for race in layout for r in race_rows(day, race, price or default, stamps=stamps)]


def write_parquet(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
    return path


def write_table(path: Path, table: str, records: list[dict]) -> None:
    schema = arrow_schema(table)
    columns = [pa.array([r.get(f.name) for r in records], f.type) for f in schema]
    pq.write_table(pa.table(columns, schema=schema), path)


def write_tables(data: Path, days: Mapping[date, tuple]) -> None:
    """The store's races (the card), runners (horse_id, finish) and WIN dividends."""
    base = data / "processed" / "jravan"
    base.mkdir(parents=True, exist_ok=True)
    races, runners, paid = [], [], []
    for day, (scale, layout) in sorted(days.items()):
        for race in layout:
            rid = race_id_of(day, race)
            finals = {h: win_price(day, scale, race, h, FINAL_MIN) for h in runners_at(race, -1)}
            order = sorted(finals, key=lambda h: (finals[h], h))
            common = {
                "jurisdiction": "jra",
                "race_id": rid,
                "meeting_id": f"jra:{day.isoformat()}:{race.venue}",
                "race_date": day,
                "venue": race.venue,
                "race_no": race.race_no,
                "season": str(day.year),
            }
            races.append(
                {
                    **common,
                    "race_class": card_class(day, race),
                    "surface": race.surface,
                    "distance_m": 3000 if race.surface == JUMP else 1600,
                    "post_time_local": post_of(day, race).astimezone(JST).isoformat(),
                    "field_size": len(finals),
                    "status": "run",
                }
            )
            for h in range(1, race.runners + 1):
                runners.append(
                    {
                        **common,
                        "horse_id": horse_id_of(day, race, h),
                        "horse_no": h,
                        "finish_pos": order.index(h) + 1 if h in finals else None,
                        "is_scratched": h not in finals,
                        "bracket": (h + 1) // 2,
                    }
                )
            paid.append(
                {
                    "jurisdiction": "jra",
                    "race_id": rid,
                    "pool": WIN,
                    "combination": str(order[0]),
                    "dividend": float(round(finals[order[0]] * 100)),
                    "is_refund": False,
                }
            )
    write_table(base / "races.parquet", "races", races)
    write_table(base / "runners.parquet", "runners", runners)
    write_table(base / "dividends.parquet", "dividends", paid)


def day_path(data: Path, day: date) -> Path:
    return data / "processed" / "jravan" / "odds_timeseries" / f"{day.isoformat()}.parquet"


def write_store(data: Path, days: Mapping[date, tuple], *, corrupt=()) -> dict[date, Path]:
    """Each day's file under processed/jravan/odds_timeseries/ and the store's tables; a `corrupt`
    day's file is not parquet at all."""
    files = {d: write_parquet(day_path(data, d), day_file_rows(d, *days[d])) for d in sorted(days)}
    for d in corrupt:
        day_path(data, d).write_bytes(b"a locked holdout day: never opened\n")
    write_tables(data, days)
    return files


def flat_of(layout) -> tuple[RaceSpec, ...]:
    return tuple(r for r in layout if r.surface != JUMP)


# ---------------------------------------------------------------- expected values


def normalised(prices: Mapping[int, float]) -> dict[int, float]:
    total = sum(1.0 / o for o in prices.values())
    return {h: (1.0 / o) / total for h, o in prices.items()}


def moves(o11: Mapping[int, float] | None, o6: Mapping[int, float]) -> dict[int, float]:
    """m = ln q6 - ln q11, each q normalised over its own board's priced runners."""
    q11 = normalised(o11) if o11 else {}
    q6 = normalised(o6)
    return {h: math.log(q6[h]) - math.log(q11[h]) if h in q11 else math.nan for h in q6}


def ranks(m: Mapping[int, float]) -> dict[int, float]:
    """1 = the largest m; NaN without an m."""
    scored = sorted((h for h in m if not math.isnan(m[h])), key=lambda h: -m[h])
    return {h: float(scored.index(h) + 1) if h in scored else math.nan for h in m}


def field_key(n: int) -> int:
    return 0 if n <= 10 else 1 if n <= 14 else 2


def folds_of(days: Mapping[date, object]) -> list[Fold]:
    scored = sorted(d for d in days if d >= PRICE_ERA_START)
    return walk_forward(scored, scheme=load_country_scheme(COUNTRY))


def assert_windows(folds: Sequence[Fold]) -> None:
    """The hard-coded windows are the japan scheme's on the days (a fixture check)."""
    assert [(f.test_start, f.test_end, f.train_end) for f in folds] == list(WINDOWS)


def window_of(day: date, folds: Sequence[Fold]) -> Fold | None:
    return next((f for f in folds if f.test_start <= day <= f.test_end), None)


def as_date(value) -> date:
    return pd.Timestamp(value).date()


def numbers(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype="float64", na_value=np.nan)


def texts(series: pd.Series) -> list[str]:
    return [str(v) for v in series.tolist()]


def by_horse(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["horse_no"] = out["horse_no"].to_numpy(dtype="int64")
    return out.sort_values("horse_no", kind="stable").reset_index(drop=True)


def assert_same_features(got: pd.DataFrame, want: pd.DataFrame, where: str) -> None:
    missing = [c for c in FEATURES if c not in got.columns]
    assert not missing, (where, missing, list(got.columns))
    got, want = by_horse(got), by_horse(want)
    assert got["horse_no"].tolist() == want["horse_no"].tolist(), where
    assert [int(b) for b in got["band"]] == [int(b) for b in want["band"]], where
    for column in NUMERIC:
        np.testing.assert_allclose(
            numbers(got[column]),
            numbers(want[column]),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"{where}: {column}",
        )
    for column in LABELS:
        assert texts(got[column]) == texts(want[column]), (where, column)


def assert_partition(got: Sequence, want: Sequence, what: str) -> None:
    """`got` puts two items together exactly when `want` does."""
    assert len(got) == len(want), what
    for i in range(len(got)):
        for j in range(len(got)):
            assert (got[i] == got[j]) == (want[i] == want[j]), (what, i, j, list(got), list(want))


def keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame indexed by (race_id as text, horse_no as int), with each row's race day."""
    out = frame.copy()
    out["race_id"] = np.array([str(r) for r in out["race_id"]], dtype=object)
    out["horse_no"] = out["horse_no"].to_numpy(dtype="int64")
    out["day"] = [race_day(r) for r in out["race_id"]]
    return out.set_index(["race_id", "horse_no"]).sort_index()


def row_days(frame: pd.DataFrame) -> np.ndarray:
    return np.array([race_day(r) for r in frame["race_id"]], dtype=object)


def logsumexp(x: np.ndarray) -> float:
    top = float(np.max(x))
    return top + math.log(float(np.sum(np.exp(x - top))))


def board(race_id, win, *, minutes, scratched=(), post=None) -> RaceBoard:
    post = post or datetime(2021, 3, 7, 6, 0, tzinfo=UTC)
    at = post - timedelta(minutes=minutes)
    return RaceBoard(
        race_id=race_id,
        post_utc=post,
        at_utc=at,
        capture_utc=at,
        final=False,
        win={int(h): float(o) for h, o in win.items()},
        place={},
        wide={},
        totals={},
        scratched=frozenset(scratched),
    )


# ---------------------------------------------------------------- v0's side of the store


def logged_wide() -> NowcastV0:
    """The logged-days fit current.json names: Wide cells at every grid tau (as #794's tests)."""
    grid = load_decision_grid()
    sigma0 = {
        (pool, tau): 0.03 + 0.002 * tau + 0.01 * i
        for i, pool in enumerate((WIN, PLACE, WIDE))
        for tau in grid.minutes
    }
    cells = {}
    for tau in grid.minutes:
        for band in (1, 3):
            cells[(WIDE, tau, band)] = DriftCell(
                WIDE, tau, band, 10 + tau + band, 0.001 * tau - 0.01 * band, 0.02 + 0.001 * tau
            )
    return NowcastV0(BANDS, grid, PRIOR_N, ("2026-11-21", "2026-11-22"), sigma0, cells, OLD_ID)


def write_current_fits(data: Path) -> None:
    folder = data / "models" / "japan" / "v0"
    folder.mkdir(parents=True, exist_ok=True)
    win = WinCalibration(
        knots=(-4.0, -0.5),
        coef=(1.1,),
        fit_id="win-1050a",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=120,
    )
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "ord-1050a", 99)
    names = {
        "win": "win_calibration-win-1050a.json",
        "ordering": "ordering-ord-1050a.json",
        "nowcast": f"nowcast-{OLD_ID}.json",
    }
    for key, obj in (("win", win), ("ordering", ordering), ("nowcast", logged_wide())):
        (folder / names[key]).write_text(obj.to_json(), encoding="utf-8")
    (folder / "current.json").write_text(json.dumps(names), encoding="utf-8")


def write_lag() -> None:
    lag_file = paths.reports_dir() / snapshot.LAG_FILE
    lag_file.parent.mkdir(parents=True, exist_ok=True)
    lag_file.write_text(json.dumps({"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}))


def prepare(mp: pytest.MonkeyPatch, data: Path, summary: Path, days, *, held: bool) -> None:
    """A complete store: the day files (and the holdout days when `held`), the store's tables,
    the lag file, the deployed v0 fits and v0's full-era fold nowcasts (#794, fitted here)."""
    mp.setenv(paths.DATA_DIR_VAR, str(data))
    mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    mp.setattr(nowcast_folds, "summary_dir", lambda country: summary)
    store = {**days, **({HELD[0]: HELD_DAY} if held else {})}
    write_store(data, store, corrupt=(HELD[1],) if held else ())
    write_lag()
    write_current_fits(data)
    nowcast_folds.fit_folds(nowcast_folds.FULL_ERA)


def cli(*args: str) -> Result:
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-t6", *args])


PARQUET_READS = (
    (pq, "read_table"),
    (pq, "ParquetFile"),
    (pq, "ParquetDataset"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (ds, "dataset"),
    (pd, "read_parquet"),
)
OPENS = ((builtins, "open"), (io, "open"), (os, "open"), (pathlib.Path, "open"))


@contextmanager
def watching_reads() -> Iterator[list[str]]:
    """Every path handed to a parquet read or an open while the block runs."""
    opened: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        for owner, attr in (*PARQUET_READS, *OPENS):
            real = getattr(owner, attr)

            def spy(*args, _real=real, **kwargs):
                target = args[0] if args else kwargs.get("source", kwargs.get("file", ""))
                opened.append(str(target))
                return _real(*args, **kwargs)

            mp.setattr(owner, attr, spy)
        yield opened


def day_reads(opened: Sequence[str]) -> list[str]:
    """The day files and store tables among `opened`."""
    store = f"{os.sep}processed{os.sep}"
    return [p for p in opened if "odds_timeseries" in p or store in p]


def export_path(data: Path, variant: str) -> Path:
    return data / "features" / "japan" / "nowcast_t6" / f"{variant}.parquet"


def exports_under(data: Path) -> list[Path]:
    folder = data / "features" / "japan" / "nowcast_t6"
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


def scored_keys(days: Mapping[date, tuple], folds: Sequence[Fold]) -> set[tuple[str, str]]:
    """(race_id, horse_id) of every flat runner priced at T-6 on a day of a fold's test window."""
    keys = set()
    for day, (_, layout) in days.items():
        if window_of(day, folds) is None:
            continue
        for race in flat_of(layout):
            for h in runners_at(race, 6.0):
                keys.add((race_id_of(day, race), horse_id_of(day, race, h)))
    return keys


def jump_counts(value, key: str = "") -> list[int]:
    """Every whole number in `value` (params) stored under a key naming "jump"."""
    if isinstance(value, Mapping):
        return [n for k, v in value.items() for n in jump_counts(v, str(k))]
    if isinstance(value, list | tuple):
        return [n for v in value for n in jump_counts(v, key)]
    if "jump" in key.lower() and isinstance(value, int) and not isinstance(value, bool):
        return [value]
    return []


# ---------------------------------------------------------------- fixtures


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    summary = tmp_path / "summary"  # a registry summary is never regenerated into the repo here
    monkeypatch.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    return d


@pytest.fixture
def t6(data_dir) -> ModuleType:
    return importlib.import_module(MODULE)


@dataclass
class World:
    """RUN_DAYS' rows through `day_rows`, the flat-only copies of the day files for v0's fits,
    the folds, and each variant's out-of-fold rows (computed once)."""

    module: ModuleType
    rows: pd.DataFrame
    files: dict[date, Path]
    flat_files: dict[date, Path]
    folds: list[Fold]
    oof: Callable[[str], pd.DataFrame]


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("nowcast-t6-world")
    data = (root / "data").resolve()
    data.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda c: root / "summary")
        files = write_store(data, RUN_DAYS)
        flat_files = {}
        for d, (scale, layout) in RUN_DAYS.items():
            target = root / "flat" / f"{d.isoformat()}.parquet"
            flat_files[d] = write_parquet(target, day_file_rows(d, scale, flat_of(layout)))
        module = importlib.import_module(MODULE)
        frames = [module.day_rows(files[d], lag=LAG, bands=BANDS)[0] for d in sorted(files)]
        rows = pd.concat(frames, ignore_index=True)
        folds = folds_of(RUN_DAYS)
        assert_windows(folds)
        memo: dict[str, pd.DataFrame] = {}

        def oof(variant: str) -> pd.DataFrame:
            if variant not in memo:
                memo[variant] = module.out_of_fold(
                    rows.copy(), variant=variant, bands=BANDS, prior_n=PRIOR_N
                )
            return memo[variant]

        yield World(module, rows, files, flat_files, folds, oof)


@dataclass
class Ran:
    """One complete store run through the command: `run` before the freeze, `freeze`, `run`."""

    module: ModuleType
    data: Path
    refused: Result
    refused_reads: list[str]
    refused_records: list
    refused_files: list[Path]
    freeze: Result
    freeze_reads: list[str]
    spec: dict | None
    run: Result
    run_reads: list[str]
    records: list


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Iterator[Ran]:
    root = tmp_path_factory.mktemp("nowcast-t6-run")
    data = (root / "data").resolve()
    data.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        prepare(mp, data, root / "summary", RUN_DAYS, held=True)
        module = importlib.import_module(MODULE)
        mp.setattr(module, "summary_dir", lambda country: root / "summary", raising=False)
        with watching_reads() as refused_reads:
            refused = cli("run")
        refused_records = default_registry(COUNTRY).records(FAMILY_ID)
        refused_files = exports_under(data)
        with watching_reads() as freeze_reads:
            frozen = cli("freeze")
        spec = default_registry(COUNTRY).frozen_spec(FAMILY_ID)
        with watching_reads() as run_reads:
            result = cli("run")
        records = default_registry(COUNTRY).records(FAMILY_ID)
        yield Ran(
            module=module,
            data=data,
            refused=refused,
            refused_reads=refused_reads,
            refused_records=refused_records,
            refused_files=refused_files,
            freeze=frozen,
            freeze_reads=freeze_reads,
            spec=spec,
            run=result,
            run_reads=run_reads,
            records=records,
        )


# ---------------------------------------------------------------- the features


MOVE_CASES = {
    "four runners priced on both boards": (
        {1: 2.0, 2: 4.0, 3: 8.0, 4: 16.0},
        {1: 1.8, 2: 4.5, 3: 7.0, 4: 20.0},
        (),
    ),
    "a runner scratched between the boards stays in T-11's sum": (
        {1: 3.0, 2: 3.5, 3: 6.0, 4: 9.0, 5: 12.0},
        {1: 2.6, 2: 3.9, 3: 6.5, 4: 8.0},
        (5,),
    ),
    "a runner unpriced at T-11 has no move but is in T-6's sum": (
        {1: 2.2, 2: 5.0, 3: 7.5},
        {1: 2.4, 2: 4.6, 3: 8.0, 4: 30.0},
        (),
    ),
    "no T-11 board": (None, {1: 1.9, 2: 3.3, 3: 15.0, 4: 60.0, 5: 120.0}, ()),
    "fourteen runners across every band": (
        {h: 1.6 * 1.45 ** (h - 1) for h in range(1, 15)},
        {h: 1.6 * 1.45 ** (h - 1) * math.exp(0.3 * math.sin(1.7 * h)) for h in range(1, 15)},
        (),
    ),
}


@pytest.mark.parametrize("case", sorted(MOVE_CASES))
def test_the_move_is_the_t11_to_t6_change_in_normalised_q(t6, case):
    """A hand-built two-board race: one row per runner on the T-6 Win board; ln O_T6 and its band
    (nowcast_v0.yaml's cut points); m = ln q(T-6) - ln q(T-11), each q = 1/O normalised over its own
    board's priced runners (raw ln O moves differ: the boards' sums of 1/O differ); NaN without a
    T-11 price; m's rank within the race, 1 = the largest move."""
    o11, o6, scratched = MOVE_CASES[case]
    race_id = "jra:2021-03-07:NAK:05"
    b11 = None if o11 is None else board(race_id, o11, minutes=11)
    b6 = board(race_id, o6, minutes=6, scratched=scratched)
    want_m = moves(o11, o6)
    want_rank = ranks(want_m)
    horses = sorted(o6)

    got = by_horse(t6.features(b11, b6, {"race_class": "C2", "surface": TURF}))

    assert got["horse_no"].tolist() == horses
    np.testing.assert_allclose(numbers(got["ln_o_t6"]), [math.log(o6[h]) for h in horses])
    assert [int(b) for b in got["band"]] == [bisect_right(BANDS, o6[h]) for h in horses]
    np.testing.assert_allclose(
        numbers(got["m"]), [want_m[h] for h in horses], rtol=1e-9, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        numbers(got["m_rank"]), [want_rank[h] for h in horses], equal_nan=True
    )


TYPE_CASES = (  # race_class, surface, runners priced at T-11, scratched by T-6
    ("DEBUT", TURF, 9, ()),
    ("MAIDEN", DIRT, 10, ()),
    ("C1", TURF, 11, ()),
    ("C2", DIRT, 14, ()),
    ("C3", TURF, 15, ()),
    ("OP", DIRT, 18, ()),
    ("L", TURF, 7, ()),
    ("G1", DIRT, 12, ()),
    ("G2", TURF, 16, ()),
    ("G3", DIRT, 5, ()),
    ("MAIDEN", TURF, 11, (11,)),  # eleven drawn, one out by T-6: a field of 10
    ("C3", DIRT, 15, (3,)),  # a field of 14
    ("G2", DIRT, 17, ()),
    ("L", DIRT, 13, (1, 2)),  # a field of 11
)


def test_race_type_is_the_grouped_class_the_surface_and_the_field_at_t6(t6):
    """Every runner of a race carries its race's labels: class_group groups the card's race_class
    as {DEBUT}, {MAIDEN}, {C1}, {C2}, {C3}, {OP, L}, {G1, G2, G3}; surface is the card's; the field
    band counts the runners priced on the T-6 Win board (<= 10, 11-14, 15-18), not those drawn or
    priced at T-11."""
    labels = []
    for i, (race_class, surface, drawn, out) in enumerate(TYPE_CASES):
        race_id = f"jra:2021-03-07:TOK:{i + 1:02d}"
        o11 = {h: 2.0 + 1.5 * h for h in range(1, drawn + 1)}
        o6 = {h: o * (1.1 if h % 2 else 0.95) for h, o in o11.items() if h not in out}
        frame = t6.features(
            board(race_id, o11, minutes=11),
            board(race_id, o6, minutes=6, scratched=out),
            {"race_class": race_class, "surface": surface},
        )
        assert len(frame) == len(o6), race_id
        for column in LABELS:
            assert len(set(texts(frame[column]))) == 1, (race_id, column)
        labels.append({column: texts(frame[column])[0] for column in LABELS})

    assert_partition(
        [x["class_group"] for x in labels], [GROUP[c] for c, *_ in TYPE_CASES], "class_group"
    )
    assert_partition(
        [x["field_band"] for x in labels],
        [field_key(drawn - len(out)) for _, _, drawn, out in TYPE_CASES],
        "field_band",
    )
    assert [x["surface"] for x in labels] == [s for _, s, *_ in TYPE_CASES]


@pytest.mark.parametrize(
    "lag",
    [BoardLag(lag_s=75, post_close_min=2), BoardLag(lag_s=420, post_close_min=2)],
    ids=["lag-75s", "lag-7min"],
)
def test_features_never_read_after_t6(t6, data_dir, lag):
    """The day file three ways under the same name: as logged; without any row stamped after T-6
    and with another final; and with wild prices on every row stamped after T-6. The features are
    the same each time and are those of the boards stamped 11 and 6 minutes out (the real ages,
    with a 75 s or a 7 minute lag: read at post - k + lag without the lag rule, the 7 minute lag
    would put the post-close stamp and the final on the T-6 board); only y moves, with the final.
    The field band is the T-6 field's (10 at NAK 2, where T-11 had 11)."""
    day, scale = date(2019, 3, 3), 1.1
    path = write_store(data_dir, {day: (scale, LAYOUT)})[day]

    def price(race: RaceSpec, runner: int, minutes: float) -> float:
        return win_price(day, scale, race, runner, minutes)

    def other_final(race: RaceSpec, runner: int, minutes: float) -> float:
        factor = (1.35 if runner % 2 else 0.7) if minutes == FINAL_MIN else 1.0
        return round(price(race, runner, minutes) * factor, 4)

    def wild_late(race: RaceSpec, runner: int, minutes: float) -> float:
        factor = (4.0 if runner % 2 else 0.25) if minutes in LATE else 1.0
        return round(price(race, runner, minutes) * factor, 4)

    full, _ = t6.day_rows(path, lag=lag, bands=BANDS)
    write_parquet(path, day_file_rows(day, scale, LAYOUT, price=other_final, stamps=EARLY))
    cut, _ = t6.day_rows(path, lag=lag, bands=BANDS)
    write_parquet(path, day_file_rows(day, scale, LAYOUT, price=wild_late))
    wild, _ = t6.day_rows(path, lag=lag, bands=BANDS)

    field_labels = []
    for race in FLAT:
        race_id = race_id_of(day, race)
        a, b, c = (by_horse(f[f["race_id"].astype(str) == race_id]) for f in (full, cut, wild))
        assert_same_features(b, a, f"{race_id} without the rows after T-6")
        assert_same_features(c, a, f"{race_id} with wild rows after T-6")

        o11 = {h: price(race, h, 11.0) for h in runners_at(race, 11.0)}
        o6 = {h: price(race, h, 6.0) for h in runners_at(race, 6.0)}
        horses = sorted(o6)
        m = moves(o11, o6)
        assert a["horse_no"].tolist() == horses, race_id
        np.testing.assert_allclose(numbers(a["ln_o_t6"]), [math.log(o6[h]) for h in horses])
        assert [int(x) for x in a["band"]] == [bisect_right(BANDS, o6[h]) for h in horses]
        np.testing.assert_allclose(
            numbers(a["m"]), [m[h] for h in horses], rtol=1e-9, atol=1e-12, equal_nan=True
        )
        y = [math.log(price(race, h, FINAL_MIN)) - math.log(o6[h]) for h in horses]
        y_cut = [math.log(other_final(race, h, FINAL_MIN)) - math.log(o6[h]) for h in horses]
        np.testing.assert_allclose(numbers(a["y"]), y, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(numbers(c["y"]), y, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(numbers(b["y"]), y_cut, rtol=1e-12, atol=1e-12)
        field_labels.append(texts(a["field_band"])[0])

    assert_partition(
        field_labels, [field_key(len(runners_at(r, 6.0))) for r in FLAT], "the T-6 field"
    )


@pytest.mark.parametrize(
    "layout",
    [FLAT, LAYOUT, TWO_JUMPS, ALL_JUMPS],
    ids=["no-jump", "one-jump", "two-jumps", "jumps-only"],
)
def test_jump_races_are_excluded(t6, data_dir, layout):
    """A jump race (card surface "jump") gives no row and is counted in `excluded["jump"]`; every
    flat runner priced at T-6 gives one row, and a day of jump races alone gives none."""
    day, scale = date(2018, 9, 16), 1.4
    path = write_store(data_dir, {day: (scale, layout)})[day]
    flat = flat_of(layout)
    want = {(race_id_of(day, r), h) for r in flat for h in runners_at(r, 6.0)}

    rows, excluded = t6.day_rows(path, lag=LAG, bands=BANDS)

    got = (
        set(zip(texts(rows["race_id"]), (int(h) for h in rows["horse_no"]), strict=True))
        if len(rows)
        else set()
    )
    assert got == want
    assert len(rows) == len(want)
    assert int(excluded["jump"]) == len(layout) - len(flat)
    if len(rows):
        assert set(texts(rows["surface"])) == {r.surface for r in flat}


def test_live_features_match_history_features_on_the_same_boards(t6, data_dir):
    """The boards the history path reads (stamped 11 and 6 minutes out; the scratch and the late
    entry included), handed to `nowcast_t6_live` with the card, give the history rows' features
    race by race; a jump race gives no live row."""
    day, scale = date(2021, 3, 7), 0.9
    path = write_store(data_dir, {day: (scale, TWO_JUMPS)})[day]
    rows, _ = t6.day_rows(path, lag=LAG, bands=BANDS)

    for race in TWO_JUMPS:
        race_id, post = race_id_of(day, race), post_of(day, race)
        o11 = {h: win_price(day, scale, race, h, 11.0) for h in runners_at(race, 11.0)}
        o6 = {h: win_price(day, scale, race, h, 6.0) for h in runners_at(race, 6.0)}
        scratched = () if race.scratch is None else (race.scratch,)
        card = {"race_class": card_class(day, race), "surface": race.surface}

        live = t6.nowcast_t6_live(
            board(race_id, o11, minutes=11, post=post),
            board(race_id, o6, minutes=6, post=post, scratched=scratched),
            card,
        )

        if race.surface == JUMP:
            assert len(live) == 0, race_id
            continue
        history = rows[rows["race_id"].astype(str) == race_id]
        assert len(history) == len(o6), race_id
        assert_same_features(live, history, race_id)


# ---------------------------------------------------------------- the variants per fold


def test_the_band_only_variant_reproduces_v0s_cell_maths(world, data_dir):
    """The baseline is the v0 drift refit on flat races: each out-of-fold y_hat is the WIN T-6
    cell mu of `nowcast_folds.fit_fold` (band cells, prior_n shrinkage, the full-era era term) on
    flat-only copies of the same day files at the fold's train_end. The fixture's jump races would
    move those cells and its pre-2014 days carry an era term, so neither can be skipped."""
    t6 = world.module
    flat_stats = {
        d.isoformat(): nowcast_folds.day_stats(p, lag=LAG, bands=BANDS)
        for d, p in world.flat_files.items()
    }
    full_stats = {
        d.isoformat(): nowcast_folds.day_stats(p, lag=LAG, bands=BANDS)
        for d, p in world.files.items()
    }
    wide = logged_wide()
    o6 = {
        (race_id_of(d, race), h): win_price(d, scale, race, h, 6.0)
        for d, (scale, layout) in RUN_DAYS.items()
        for race in flat_of(layout)
        for h in runners_at(race, 6.0)
    }
    oof = keyed(world.oof(t6.BASELINE))
    jumps_move_a_cell = False
    for fold in world.folds:
        era = nowcast_folds.era_offsets(flat_stats, train_end=fold.train_end)
        assert abs(era[(WIN, 6)]) > 0.01, era  # fixture: the era term matters
        flat_fit = nowcast_folds.fit_fold(
            flat_stats, train_end=fold.train_end, wide=wide, bands=BANDS, prior_n=PRIOR_N
        )
        full_fit = nowcast_folds.fit_fold(
            full_stats, train_end=fold.train_end, wide=wide, bands=BANDS, prior_n=PRIOR_N
        )
        inside = oof[(oof["day"] >= fold.test_start) & (oof["day"] <= fold.test_end)]
        assert len(inside), fold.test_start
        for (race_id, horse), y_hat in zip(inside.index, numbers(inside["y_hat"]), strict=True):
            band = bisect_right(BANDS, o6[(race_id, horse)])
            want = flat_fit.cell(WIN, 6, band).mu
            assert y_hat == pytest.approx(want, rel=1e-9, abs=1e-12), (race_id, horse, band)
            if abs(full_fit.cell(WIN, 6, band).mu - want) > 1e-6:
                jumps_move_a_cell = True
    assert jumps_move_a_cell  # fixture: a fit with the jump races is another fit


def test_each_fold_fits_only_on_days_before_its_train_end(world):
    """For every variant: the out-of-fold rows are exactly the rows of the folds' test windows,
    each with its fold's train_end (before its day) and one fold label per fold; raising y on every
    day after a fold's train_end (its own test days and the embargo included) and changing m after
    its window leaves that fold's predictions unchanged, while raising y on its training days
    moves them."""
    t6 = world.module
    rows = world.rows
    assert {"race_id", "y", *FEATURES} <= set(rows.columns)
    days = row_days(rows)
    windows = [window_of(d, world.folds) for d in days]
    want_keys = {
        (str(r), int(h))
        for r, h, w in zip(rows["race_id"], rows["horse_no"], windows, strict=True)
        if w is not None
    }
    assert len(want_keys) > 100  # fixture: every window has rows

    for variant in t6.VARIANTS:
        oof = keyed(world.oof(variant))
        for column in ("fold", "train_end", "y_hat", "ln_q_proj_t6v1"):
            assert column in oof.columns, (variant, column)
        assert set(oof.index) == want_keys, variant
        label_of: dict[date, set[str]] = {}
        for day, end, label in zip(oof["day"], oof["train_end"], oof["fold"], strict=True):
            fold = window_of(day, world.folds)
            assert as_date(end) == fold.train_end < day, (variant, day)
            label_of.setdefault(fold.train_end, set()).add(str(label))
        assert all(len(v) == 1 for v in label_of.values()), (variant, label_of)
        assert len({next(iter(v)) for v in label_of.values()}) == len(label_of), variant

    def fold_rows(frame: pd.DataFrame, fold: Fold) -> pd.DataFrame:
        frame = keyed(frame)
        return frame[(frame["day"] >= fold.test_start) & (frame["day"] <= fold.test_end)]

    for fold in world.folds:
        changed = rows.copy()
        later = days > fold.train_end
        beyond = days > fold.test_end
        changed.loc[later, "y"] = numbers(rows.loc[later, "y"]) + 0.7
        changed.loc[beyond, "m"] = numbers(rows.loc[beyond, "m"]) * -3.0 + 0.25
        for variant in t6.VARIANTS:
            base = fold_rows(world.oof(variant), fold)
            got = fold_rows(
                t6.out_of_fold(changed, variant=variant, bands=BANDS, prior_n=PRIOR_N), fold
            )
            assert list(got.index) == list(base.index), (variant, fold.train_end)
            for column in ("y_hat", "ln_q_proj_t6v1"):
                np.testing.assert_allclose(
                    numbers(got[column]),
                    numbers(base[column]),
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"{variant}: fold to {fold.train_end} read a later day ({column})",
                )

    middle = world.folds[1]
    shifted = rows.copy()
    earlier = days <= middle.train_end
    shifted.loc[earlier, "y"] = numbers(rows.loc[earlier, "y"]) + 0.7
    for variant in t6.VARIANTS:
        base = fold_rows(world.oof(variant), middle)
        got = fold_rows(
            t6.out_of_fold(shifted, variant=variant, bands=BANDS, prior_n=PRIOR_N), middle
        )
        moved = np.abs(numbers(got["y_hat"]) - numbers(base["y_hat"]))
        assert moved.max() > 1e-6, f"{variant}: the training targets do not reach the fit"


def test_q_proj_is_normalised_within_the_race(world):
    """For every variant, ln_q_proj_t6v1 is ln of 1/O_hat normalised over the race's runners,
    ln O_hat = ln O_T6 + y_hat: each race's q_proj sums to 1 over all its rows. The baseline's
    projection is not the random walk's q_T6."""
    t6 = world.module
    rows = keyed(world.rows)
    per_race = rows.groupby(level="race_id").size()
    for variant in t6.VARIANTS:
        oof = keyed(world.oof(variant))
        ln_hat = numbers(rows.loc[oof.index, "ln_o_t6"]) + numbers(oof["y_hat"])
        ln_q = numbers(oof["ln_q_proj_t6v1"])
        races = np.array([k[0] for k in oof.index], dtype=object)
        for race_id in sorted(set(races)):
            at = races == race_id
            assert at.sum() == per_race[race_id], (variant, race_id)
            assert float(np.exp(ln_q[at]).sum()) == pytest.approx(1.0, abs=1e-9), variant
            want = -ln_hat[at] - logsumexp(-ln_hat[at])
            np.testing.assert_allclose(ln_q[at], want, rtol=1e-9, atol=1e-9, err_msg=variant)

    base = keyed(world.oof(t6.BASELINE))
    ln_o = numbers(rows.loc[base.index, "ln_o_t6"])
    races = np.array([k[0] for k in base.index], dtype=object)
    gap = 0.0
    for race_id in sorted(set(races)):
        at = races == race_id
        walk = -ln_o[at] - logsumexp(-ln_o[at])
        gap = max(gap, float(np.abs(numbers(base["ln_q_proj_t6v1"])[at] - walk).max()))
    assert gap > 1e-6


def test_the_learned_variants_read_the_move_and_the_race_type(world):
    """The projection takes the owner's inputs: changing the last fold's test rows' m, class
    group, surface or field band moves some learned variant's y_hat there, and never the
    band-only baseline's."""
    t6 = world.module
    rows = world.rows
    last = world.folds[-1]
    days = row_days(rows)
    inside = np.array([last.test_start <= d <= last.test_end for d in days])
    learned = [v for v in t6.VARIANTS if v != t6.BASELINE]
    assert learned

    def cycled(column: str) -> pd.DataFrame:
        values = sorted(set(rows[column].tolist()), key=str)
        assert len(values) >= 2, column
        step = {v: values[(i + 1) % len(values)] for i, v in enumerate(values)}
        changed = rows.copy()
        changed.loc[inside, column] = [step[v] for v in rows.loc[inside, column].tolist()]
        return changed

    moved_m = rows.copy()
    moved_m.loc[inside, "m"] = numbers(rows.loc[inside, "m"]) * -3.0 + 0.25
    changes = {"m": moved_m, **{c: cycled(c) for c in LABELS}}

    for name, changed in changes.items():
        base = keyed(world.oof(t6.BASELINE))["y_hat"]
        got = keyed(t6.out_of_fold(changed, variant=t6.BASELINE, bands=BANDS, prior_n=PRIOR_N))
        np.testing.assert_allclose(
            numbers(got.loc[base.index, "y_hat"]), numbers(base), atol=1e-12, err_msg=name
        )

        def responds(variant: str, changed=changed) -> bool:
            before = keyed(world.oof(variant))
            after = keyed(t6.out_of_fold(changed, variant=variant, bands=BANDS, prior_n=PRIOR_N))
            at = before.index[(before["day"] >= last.test_start) & (before["day"] <= last.test_end)]
            diff = numbers(after.loc[at, "y_hat"]) - numbers(before.loc[at, "y_hat"])
            return bool(np.abs(diff).max() > 1e-9)

        assert any(responds(v) for v in learned), f"no learned variant reads {name}"


# ---------------------------------------------------------------- the command


@pytest.mark.parametrize("case", ["not-frozen", "frozen-with-another-spec"])
def test_run_refuses_before_the_family_is_frozen(case, request, tmp_path, monkeypatch):
    """`run` exits non-zero before it opens a day file or the store, records nothing and exports
    nothing, while the family is not frozen or is frozen with another spec. Not frozen, `freeze`
    then freezes it without reading a day file, and the same store runs: the freeze was the only
    thing missing."""
    if case == "not-frozen":
        ran = request.getfixturevalue("ran")
        assert ran.module.FAMILY_ID == FAMILY_ID
        refused, reads = ran.refused, ran.refused_reads
        records, files = ran.refused_records, ran.refused_files
        assert ran.freeze.exit_code == 0, ran.freeze.output
        assert not day_reads(ran.freeze_reads), day_reads(ran.freeze_reads)
        assert ran.spec is not None
        assert ran.run.exit_code == 0, ran.run.output
    else:
        data = (tmp_path / "data").resolve()
        data.mkdir()
        prepare(monkeypatch, data, tmp_path / "summary", RUN_DAYS, held=False)
        module = importlib.import_module(MODULE)
        monkeypatch.setattr(module, "summary_dir", lambda c: tmp_path / "summary", raising=False)
        assert module.FAMILY_ID == FAMILY_ID
        default_registry(COUNTRY).freeze_family(FAMILY_ID, {"family_id": FAMILY_ID, "not": "it"})
        with watching_reads() as reads:
            refused = cli("run")
        records = default_registry(COUNTRY).records(FAMILY_ID)
        files = exports_under(data)

    assert refused.exit_code != 0, refused.output
    assert not day_reads(reads), day_reads(reads)
    assert records == []
    assert files == []


def test_every_variant_is_a_record_scored_against_v0_and_the_random_walk(ran):
    """The run on a complete store: every variant (at least the band cells, ridge and four
    gradient-boosting grid points) has scored records, licensed (jravan), whose metrics compare it
    with v0's fold nowcast and with the random walk on RMSE, KL and log loss; the jump races of
    the development days (nine, not the holdout's) are on the record."""
    t6 = ran.module
    assert ran.run.exit_code == 0, ran.run.output
    variants = list(t6.VARIANTS)
    assert len(variants) == len(set(variants)) >= 6
    assert t6.BASELINE in variants
    assert ran.records
    assert all("jravan" in r.sources for r in ran.records)
    for variant in variants:
        scored = [
            r for r in ran.records if r.params.get("variant") == variant and r.status == "scored"
        ]
        assert scored, variant
        names = {m.metric.lower() for r in scored for m in r.metrics}
        assert any("v0" in n for n in names), (variant, sorted(names))
        assert any("rw" in n or "random" in n for n in names), (variant, sorted(names))
        assert any("rmse" in n for n in names), (variant, sorted(names))
        assert any("kl" in n for n in names), (variant, sorted(names))
        assert any("loss" in n or "nll" in n for n in names), (variant, sorted(names))
    jumps = sum(r.surface == JUMP for _, layout in RUN_DAYS.values() for r in layout)
    assert jumps == 9  # fixture
    found = {n for r in ran.records for n in jump_counts(r.params)}
    assert jumps in found, found


def test_out_of_fold_exports_carry_their_fold_provenance(ran):
    """Per variant, `features/japan/nowcast_t6/<variant>.parquet` under the data directory holds
    every flat runner priced at T-6 on a scored fold's test days once, by (race_id, horse_id),
    with its fold's train_end, one fold label per fold, and ln_q_proj_t6v1 summing to 1 over the
    race in q."""
    t6 = ran.module
    assert ran.run.exit_code == 0, ran.run.output
    folds = folds_of(RUN_DAYS)
    assert_windows(folds)
    want = scored_keys(RUN_DAYS, folds)
    for variant in t6.VARIANTS:
        path = export_path(ran.data, variant)
        assert path.is_file(), path
        frame = pd.read_parquet(path)
        missing = set(EXPORT_COLUMNS) - set(frame.columns)
        assert not missing, (variant, missing)
        keys = list(zip(texts(frame["race_id"]), texts(frame["horse_id"]), strict=True))
        assert len(keys) == len(set(keys)), variant
        assert set(keys) == want, (variant, sorted(set(keys) ^ want)[:5])
        label_of: dict[date, set[str]] = {}
        q_sum: dict[str, float] = {}
        rows = zip(
            texts(frame["race_id"]),
            frame["train_end"].tolist(),
            texts(frame["fold"]),
            numbers(frame["ln_q_proj_t6v1"]),
            strict=True,
        )
        for race_id, end, label, ln_q in rows:
            fold = window_of(race_day(race_id), folds)
            assert as_date(end) == fold.train_end, (variant, race_id, end)
            label_of.setdefault(fold.train_end, set()).add(label)
            q_sum[race_id] = q_sum.get(race_id, 0.0) + math.exp(ln_q)
        assert all(len(v) == 1 for v in label_of.values()), (variant, label_of)
        assert len({next(iter(v)) for v in label_of.values()}) == len(folds), variant
        for race_id, total in q_sum.items():
            assert total == pytest.approx(1.0, abs=1e-9), (variant, race_id)


def test_holdout_days_are_dropped(ran):
    """D14: one holdout day's file is valid parquet (with jump races and a sharp drift), the other
    is not parquet at all. Through `run`, `freeze` and `run`, no open or parquet read names a
    holdout day, the run succeeds, and no export row, record or jump count carries one."""
    assert all(is_holdout_day(COUNTRY, d) for d in HELD)
    assert not any(is_holdout_day(COUNTRY, d) for d in RUN_DAYS)
    assert ran.run.exit_code == 0, ran.run.output
    reads = [*ran.refused_reads, *ran.freeze_reads, *ran.run_reads]
    held = [p for p in reads if any(d.isoformat() in p for d in HELD)]
    assert not held, held
    assert any("odds_timeseries" in p for p in ran.run_reads)  # the spies saw the day reads
    for variant in ran.module.VARIANTS:
        path = export_path(ran.data, variant)
        assert path.is_file(), path
        days = {race_day(r) for r in texts(pd.read_parquet(path, columns=["race_id"])["race_id"])}
        assert not days & set(HELD), variant
    for record in ran.records:
        text = json.dumps(record.params, default=str)
        assert not [d for d in HELD if d.isoformat() in text], record.variant


def test_a_fold_that_cannot_be_fitted_is_a_failed_record(data_dir, tmp_path, monkeypatch):
    """Every day up to the 2020-Q1 fold's train_end holds jump races only (the fold calendar is
    still every development day file's, as FoldNowcasts'): that fold has no flat row to fit, so
    each variant's 2020-Q1 fold is a failed record and exports no row, while its later folds are
    scored."""
    prepare(monkeypatch, data_dir, tmp_path / "summary", FAIL_DAYS, held=False)
    module = importlib.import_module(MODULE)
    monkeypatch.setattr(module, "summary_dir", lambda c: tmp_path / "summary", raising=False)
    folds = folds_of(FAIL_DAYS)
    assert_windows(folds)
    first = folds[0]
    assert cli("freeze").exit_code == 0

    result = cli("run")

    records = default_registry(COUNTRY).records(FAMILY_ID)
    for variant in module.VARIANTS:
        mine = [r for r in records if r.params.get("variant") == variant]
        assert any(r.status == "failed" for r in mine), (variant, result.output)
        assert any(r.status == "scored" for r in mine), (variant, result.output)
        path = export_path(data_dir, variant)
        if path.is_file():
            ids = texts(pd.read_parquet(path, columns=["race_id"])["race_id"])
            early = [r for r in ids if first.test_start <= race_day(r) <= first.test_end]
            assert not early, (variant, early[:3])
