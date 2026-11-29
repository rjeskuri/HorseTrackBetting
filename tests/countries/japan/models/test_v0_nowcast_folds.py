"""Ticket #794: the drift nowcast refitted per walk-forward fold at the boards' real ages.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_folds` (new), and the command
`horsetrack japan nowcast-fit --folds --variant {reform,full-era}`. Contract pinned here:

- `day_stats(path, *, lag, pools=("WIN", "PLACE"), ages=(11, 6), bands) -> DayStats` on one
  JRA-VAN day file (`processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet`,
  `logger.compact.SCHEMA`). Per race and pool, the board named T-age
  (`board.snapshot.history_checkpoint(rows, race_id, post_utc=<the rows' post_utc>, k=age,
  lag=lag)`) is compared with the final board (each combination's latest row, which the store
  marks `is_final_capture`): y = ln O_final - ln O_age on the low figure, band = the number of
  `bands` cut points at or below O_age. `DayStats.cells` maps (pool, age, band) and
  `DayStats.totals` maps (pool, age) (every band: what sigma0 needs) to (n, sum_y, sum_y2); each
  value unpacks to that 3-tuple (a tuple or NamedTuple) and a key with n = 0 may be absent. Ages
  are the boards' real ages (11 and 6 minutes from stamp to post), never the D2 labels 10 and 5.
  The result is cached under `$HORSETRACK_DATA_DIR/features/japan/nowcast_stats/`, keyed by the
  file's digest and the lag: an unchanged file and lag read no parquet the second time, a changed
  file or lag is recomputed, and a call with other bands gets its own bands' stats.
- `era_offsets(stats, *, train_end) -> Mapping[(pool, age), float]`: the era term (the owner's
  answer on #794, D10 as amended: "pre-2014 races add training only, with the era term"). Per
  (pool, age), the least-squares fit of the training moves y_i = m_band(i) + delta *
  1[day_i < PRICE_ERA_START] over the days on or before `train_end`; exact from per-(pool, age,
  band) sums split by the day's era: delta = (S_pre - sum_b n_b_pre S_b / n_b) / (N_pre - sum_b
  n_b_pre^2 / n_b), n_b and S_b over both eras. Without a pre-2014 day it is empty (or every
  value is 0). The unidentified case (pre-2014 moves only in bands with no later move) is not
  pinned.
- `fit_fold(stats, *, train_end, wide, bands, prior_n) -> NowcastV0`: `stats` maps an ISO day
  ("YYYY-MM-DD") to its DayStats; only days on or before `train_end` (a date) enter. Each
  pre-2014 move is shifted by -delta (`era_offsets`), then its WIN and PLACE cells and sigma0 are
  `NowcastV0.fit`'s maths on the moves: equal to `NowcastV0.fit` on those days' (odds_t,
  odds_final) pairs with each pre-2014 odds_final times exp(-delta[(pool, age)]) (with no
  pre-2014 day, exactly `NowcastV0.fit`). Its grid's minutes are the ages. Wide on the fold grid:
  its QUINELLA_PLACE cell at age a is `wide`'s (the logged-days fit) cell at `bucket_for(a,
  wide.grid)` relabelled `tau_min=a`, sigma0[(WIDE, a)] likewise, and no Wide cell at any other
  tau; `fit_id` is non-empty.
- `FoldNowcasts.fit(stats, *, variant, wide, bands, prior_n) -> FoldNowcasts`: the scored folds are
  `walk_forward` under `load_country_scheme("japan")` over the stats' days on or after
  `PRICE_ERA_START`, so either variant's first scored quarter is 2020-Q1 (the owner's answer on
  #794). One `fit_fold` per fold at its embargoed `train_end`, on the variant's days: "reform"
  from PRICE_ERA_START (no era term), "full-era" from the first day (pre-2014 days add training
  only, through the era term). `nowcast_for(race_date)` is the fit of the fold whose test window
  (test_start..test_end) holds the date, and raises KeyError outside every scored fold.
- `horsetrack japan nowcast-fit --folds --variant <name>`: the development day files (holdout days
  dropped by file name and never opened, D14), the lag from
  `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`, the Wide cells of the fit `current.json`
  names and nowcast_v0.yaml's bands and prior_n. Writes under
  `$HORSETRACK_DATA_DIR/models/japan/v0/folds/` (any layout below it) one NowcastV0 fit file per
  scored fold and a JSON manifest with `variant`, `max_board_age_s_applied` (False) and `folds`:
  entries with `fold`, `train_end` (ISO), `days` (the ISO days the fit read), `fit_id` and, for a
  full-era fold, `era_offsets`: a list of {"pool", "age", "delta"} (a reform fold has none). One
  registry record per fold, family `japan-v0-nowcast-folds-v2` (#795; v1, #794's WIN and PLACE spec,
  stays frozen and untouched): the variant name in its
  `variant`, "jravan" in its sources; a scored record's `params["fit_id"]` is its fold's fit and
  its metrics hold the D8 diagnostics against the random walk (log predictive density, PIT
  coverage); a fold whose training days give no pair is a "failed" record. `current.json` and
  every file beside it stay byte for byte unchanged.

Every row is synthetic and written here (D21). Expected sums and examples are derived from the
synthetic prices by the rule above, never read back from the module; the era offsets are
`numpy.linalg.lstsq` on band dummies and the pre-2014 indicator; the one-shot fits are
`NowcastV0.fit` (#116, unchanged) on those (era-shifted) examples. The pre-2014 days carry a
common drift of their own (`ERA_LEVEL`), so a pooled fit without the era term fails.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import io
import json
import math
import os
import pathlib
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core import config, env, paths
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.snapshot import (
    BoardLag,
    DecisionGrid,
    RaceBoard,
    bucket_for,
    load_decision_grid,
)
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.models.v0.calibration import WinCalibration
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START

MODULE = "horsetrack.countries.japan.models.v0.nowcast_folds"
COUNTRY = "japan"
FAMILY_ID = "japan-v0-nowcast-folds-v2"  # #795: the target names the pair pools
V1_FAMILY_ID = "japan-v0-nowcast-folds-v1"  # #794, WIN and PLACE: frozen on the record
UTC = timezone.utc
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
POOL_ROW = "__pool__"
AGES = (11, 6)  # the history boards' real ages (#792's T-11, T-6)
D2_LABELS = {11: 10, 6: 5}  # the D2 grid labels the history boards would be misread at
LAG = BoardLag(lag_s=75, post_close_min=2)

# Each runner's JRA-VAN path, in minutes to post (stamps), oldest first; the final capture is a
# minute after the post. 10 and 5 are the D2 labels' stamps; 1.5 is post-close under LAG.
STAMPS = (12.0, 11.0, 10.0, 7.0, 6.0, 5.0, 3.0, 1.5)
FINAL_MIN = -1.0
RACES = {1: 7, 2: 6}  # race_no: runners
WIN_BASE = (1.5, 3.2, 6.5, 13.0, 28.0, 70.0, 150.0)  # spans every band of nowcast_v0.yaml

# Development days for the folds: venue and drift scale. Two pre-2014 days (full-era training
# only), the reform era from PRICE_ERA_START, and 2019-12-30 inside the 2020-Q1 fold's embargo.
FOLD_DAYS = {
    date(2012, 5, 6): ("NAK", 3.5),
    date(2013, 10, 13): ("TOK", -3.0),
    date(2014, 6, 7): ("TOK", 1.0),
    date(2016, 4, 10): ("HAN", -0.8),
    date(2018, 9, 16): ("NAK", 1.4),
    date(2019, 12, 30): ("NAK", -1.2),
    date(2020, 1, 5): ("NAK", 0.6),
    date(2020, 2, 16): ("TOK", -0.5),
    date(2020, 5, 10): ("TOK", 2.0),
    date(2020, 11, 8): ("KYO", -1.6),
}
PRE_ERA = (date(2012, 5, 6), date(2013, 10, 13))
# The pre-2014 days' common drift (log move per unit of progress to the final): the era term
ERA_LEVEL = {date(2012, 5, 6): 0.30, date(2013, 10, 13): 0.18}
# (test_start, test_end, train_end) of the japan scheme on FOLD_DAYS' reform-era days
FOLD_WINDOWS = (
    (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 29)),
    (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 31)),
    (date(2020, 10, 1), date(2020, 12, 31), date(2020, 9, 30)),
)
VARIANT_START = {"reform": PRICE_ERA_START, "full-era": date.min}

# The command's store: a pre-2014 day, a quinella-only day on PRICE_ERA_START (no pair), three
# scored-era days, and two holdout days (one valid with a sharp drift, one not parquet at all).
# The full-era store adds a 2016 day, so its 2020-Q1 fold has a reform-era move and its era term
# is identified; on CMD_DAYS alone reform's 2020-Q1 fold has no pair at all (a failed fold).
CMD_DAYS = {
    date(2013, 10, 13): ("TOK", -2.0),
    date(2020, 1, 12): ("NAK", 0.8),
    date(2020, 5, 10): ("TOK", 1.5),
    date(2020, 11, 8): ("KYO", -1.0),
}
CMD_FULL_DAYS = {**CMD_DAYS, date(2016, 4, 10): ("HAN", -0.8)}
QUINELLA_DAY = date(2014, 6, 7)
CMD_TRAIN_ENDS = (date(2019, 12, 31), date(2020, 3, 31), date(2020, 9, 30))
HELD = (date(2026, 11, 29), date(2026, 12, 1))
OLD_ID = "c0ffee794a01"


# ---------------------------------------------------------------- synthetic prices


def win_odds(day: date, scale: float, race_no: int, runner: int, minutes: float) -> float:
    """The WIN low figure of a runner stamped `minutes` before the post (FINAL_MIN: the final)."""
    phase = ((runner * 7 + race_no * 3 + day.toordinal()) % 11 - 5) / 5.0
    progress = (13.0 - minutes) / 14.0
    wobble = 0.02 * ((runner * 13 + round(minutes * 10) * 7 + race_no) % 7 - 3)
    level = ERA_LEVEL.get(day, 0.0) * progress  # a pre-2014 day's common drift
    base = WIN_BASE[runner - 1] * (1.0 + 0.03 * race_no)
    return round(max(1.05, base * math.exp(0.3 * scale * phase * progress + wobble + level)), 4)


def place_odds(win: float) -> tuple[float, float]:
    """PLACE (low, high); the high figure differs, so reading it instead moves every sum."""
    lo = round(1.0 + (win - 1.0) / 3.2, 4)
    return lo, round(lo * 1.4 + 0.1, 4)


def post_of(day: date, race_no: int) -> datetime:
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(
        minutes=35 * race_no
    )


def row(race_id, venue, race_no, pool, combination, post, minutes, *, odds=None, hi=None,
        investment=None, final=False) -> dict:  # fmt: skip
    return {
        "race_id": race_id,
        "venue": venue,
        "race_no": race_no,
        "pool": pool,
        "combination": combination,
        "snapshot_utc": post - timedelta(minutes=minutes),
        "fetched_utc": None,
        "post_utc": post,
        "minutes_to_post": float(minutes),
        "odds": None if odds is None else float(odds),
        "odds_hi": None if hi is None else float(hi),
        "investment": None if investment is None else float(investment),
        "status_raw": None,
        "is_final_capture": bool(final),
        "dividend": None,
        "is_refund": None,
    }


def path_rows(race_id, venue, race_no, post, prices) -> list[dict]:
    """A race's rows: `prices` maps runner -> {minutes: (win, place_lo, place_hi)}; the capture
    at FINAL_MIN is the final one. Pool totals and a quinella row ride along, as in the store."""
    rows = []
    minutes = sorted({m for path in prices.values() for m in path}, reverse=True)
    for index, m in enumerate(minutes):
        final = m == FINAL_MIN
        args = (race_id, venue, race_no)
        for runner, path in sorted(prices.items()):
            win, lo, hi = path[m]
            rows.append(row(*args, WIN, str(runner), post, m, odds=win, final=final))
            rows.append(row(*args, PLACE, str(runner), post, m, odds=lo, hi=hi, final=final))
        for pool in (WIN, PLACE):
            rows.append(
                row(*args, pool, POOL_ROW, post, m, investment=1e6 * (index + 1), final=final)
            )
        rows.append(row(*args, "QUINELLA", "1,2", post, m, odds=9.9, final=final))
    return rows


def day_rows(day: date, venue: str, scale: float) -> list[dict]:
    rows = []
    for race_no, runners in RACES.items():
        prices = {}
        for runner in range(1, runners + 1):
            path = {}
            for m in (*STAMPS, FINAL_MIN):
                win = win_odds(day, scale, race_no, runner, m)
                path[m] = (win, *place_odds(win))
            prices[runner] = path
        race_id = f"jra:{day.isoformat()}:{venue}:{race_no:02d}"
        rows += path_rows(race_id, venue, race_no, post_of(day, race_no), prices)
    return rows


def quinella_rows(day: date) -> list[dict]:
    race_id, post = f"jra:{day.isoformat()}:TOK:01", post_of(day, 1)
    return [
        row(race_id, "TOK", 1, "QUINELLA", "1,2", post, m, odds=9.9, final=m == FINAL_MIN)
        for m in (*STAMPS, FINAL_MIN)
    ]


def write_parquet(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
    return path


def jravan_dir(data_dir: Path) -> Path:
    return data_dir / "processed" / "jravan" / "odds_timeseries"


def write_days(data_dir: Path, specs: dict) -> dict[str, Path]:
    return {
        d.isoformat(): write_parquet(
            jravan_dir(data_dir) / f"{d.isoformat()}.parquet", day_rows(d, *specs[d])
        )
        for d in sorted(specs)
    }


# ---------------------------------------------------------------- expected values


def bands_of_config() -> tuple[tuple[float, ...], float]:
    cfg = config.load_country_yaml(COUNTRY, "nowcast_v0")
    return tuple(float(b) for b in cfg["bands"]), float(cfg["prior_n"])


def pairs(day: date, scale: float, *, ages=AGES, pools=(WIN, PLACE), read_at=None):
    """(pool, age, odds_t, odds_final) of every runner: the T-age board is the row stamped
    `read_at[age]` minutes before the post (default: the age itself) and the final is the last."""
    read_at = read_at or {a: a for a in ages}
    for race_no, runners in RACES.items():
        for runner in range(1, runners + 1):
            final = win_odds(day, scale, race_no, runner, FINAL_MIN)
            for age in ages:
                at = win_odds(day, scale, race_no, runner, float(read_at[age]))
                for pool in pools:
                    if pool == WIN:
                        yield pool, age, at, final
                    else:
                        yield pool, age, place_odds(at)[0], place_odds(final)[0]


def sums(quads, bands) -> tuple[dict, dict]:
    """(cells, totals) of (n, sum y, sum y^2) from (pool, age, odds_t, odds_final)."""
    cells, totals = {}, {}
    for pool, age, odds_t, odds_f in quads:
        y = math.log(odds_f) - math.log(odds_t)
        for table, key in (
            (cells, (pool, int(age), bisect_right(list(bands), odds_t))),
            (totals, (pool, int(age))),
        ):
            n, s1, s2 = table.get(key, (0, 0.0, 0.0))
            table[key] = (n + 1, s1 + y, s2 + y * y)
    return cells, totals


def as_table(mapping) -> dict:
    """A DayStats mapping as {(pool, ints...): (n, sum_y, sum_y2)}, keys with n = 0 left out."""
    out = {}
    for key, value in mapping.items():
        n, s1, s2 = tuple(value)
        if int(n) == 0:
            continue
        out[(str(key[0]), *(int(k) for k in key[1:]))] = (int(n), float(s1), float(s2))
    return out


def assert_table(got_mapping, want: dict) -> None:
    got = as_table(got_mapping)
    assert set(got) == set(want), (sorted(set(got) ^ set(want)), sorted(got))
    for key, (n, s1, s2) in want.items():
        assert got[key][0] == n, key
        assert got[key][1] == pytest.approx(s1, rel=1e-12, abs=1e-12), key
        assert got[key][2] == pytest.approx(s2, rel=1e-12, abs=1e-12), key


def assert_stats(stats, cells: dict, totals: dict) -> None:
    assert_table(stats.cells, cells)
    assert_table(stats.totals, totals)


def examples_of(specs: dict, days) -> pd.DataFrame:
    """The (odds_t, odds_final) pairs of `days`, with the columns NowcastV0.fit reads."""
    records = [
        (d.isoformat(), pool, int(age), odds_t, odds_f)
        for d in sorted(days)
        for pool, age, odds_t, odds_f in pairs(d, specs[d][1])
    ]
    return pd.DataFrame.from_records(
        records, columns=["day", "pool", "tau_min", "odds_t", "odds_final"]
    )


def era_deltas(examples: pd.DataFrame, bands) -> dict[tuple[str, int], float]:
    """The era term from first principles: per (pool, age) with a pre-2014 move, the coefficient
    of the pre-2014 indicator in the least-squares fit of y on band dummies plus that indicator
    (`numpy.linalg.lstsq`). Every (pool, age) the tests use is identified (asserted here)."""
    y = np.log(examples["odds_final"].to_numpy(float)) - np.log(examples["odds_t"].to_numpy(float))
    band = np.array([bisect_right(list(bands), o) for o in examples["odds_t"].to_numpy(float)])
    pre = (examples["day"] < PRICE_ERA_START.isoformat()).to_numpy()
    pools, ages = examples["pool"].to_numpy(), examples["tau_min"].to_numpy(int)
    out = {}
    for pool, age in sorted({(str(p), int(a)) for p, a in zip(pools, ages, strict=True)}):
        mask = (pools == pool) & (ages == age)
        if not pre[mask].any():
            continue
        dummies = [band[mask] == b for b in sorted(set(band[mask].tolist()))]
        x = np.column_stack([*dummies, pre[mask]]).astype(float)
        assert np.linalg.matrix_rank(x) == x.shape[1], (pool, age)  # the fixture identifies it
        out[(pool, age)] = float(np.linalg.lstsq(x, y[mask], rcond=None)[0][-1])
    return out


def era_shifted(examples: pd.DataFrame, deltas: dict) -> pd.DataFrame:
    """Each pre-2014 example's odds_final times exp(-delta[(pool, age)]): its move less delta."""
    pre = (examples["day"] < PRICE_ERA_START.isoformat()).to_numpy()
    factor = [
        math.exp(-deltas[(str(p), int(a))]) if is_pre else 1.0
        for p, a, is_pre in zip(examples["pool"], examples["tau_min"], pre, strict=True)
    ]
    return examples.assign(odds_final=examples["odds_final"].to_numpy(float) * np.array(factor))


def one_shot(specs: dict, days, *, bands, prior_n, era: bool = True) -> NowcastV0:
    """`NowcastV0.fit` on the days' pairs, the pre-2014 ones shifted by the era term (`era=False`:
    pooled as they are, the fit the era term must beat)."""
    examples = examples_of(specs, days)
    if era:
        examples = era_shifted(examples, era_deltas(examples, bands))
    return NowcastV0.fit(examples, bands=bands, grid=DecisionGrid(AGES, 6), prior_n=prior_n)


def history_differs(a: NowcastV0, b: NowcastV0) -> bool:
    """Whether two fits' WIN and PLACE cells differ by more than the comparison tolerance."""
    ka = {k for k in a.cells if k[0] != WIDE}
    kb = {k for k in b.cells if k[0] != WIDE}
    return ka != kb or any(abs(a.cells[k].mu - b.cells[k].mu) > 1e-6 for k in ka)


def remapped_wide(wide: NowcastV0) -> tuple[dict, dict]:
    """Wide on the fold grid: at each age a, the logged cells and sigma0 at bucket_for(a, its
    grid), relabelled tau_min=a; nothing at any other tau."""
    cells, sigma0 = {}, {}
    for age in AGES:
        source = bucket_for(age, wide.grid)
        for (pool, tau, band), cell in wide.cells.items():
            if pool == WIDE and tau == source:
                cells[(WIDE, age, band)] = dataclasses.replace(cell, tau_min=age)
        sigma0[(WIDE, age)] = wide.sigma0[(WIDE, source)]
    return cells, sigma0


def assert_fit_equals(
    model: NowcastV0, want: NowcastV0, wide: NowcastV0, pools=("WIN", "PLACE")
) -> None:
    """The cells and sigma0 of `pools` (WIN and PLACE by default; #795's pair pools are checked
    where a test passes them) are `want`'s; Wide cells and sigma0 are `wide`'s at the bucket of
    each age, relabelled (`remapped_wide`)."""
    history = {k: c for k, c in model.cells.items() if k[0] in pools}
    want_cells = {k: c for k, c in want.cells.items() if k[0] in pools}
    assert set(history) == set(want_cells), sorted(set(history) ^ set(want_cells))
    for key, cell in want_cells.items():
        got = history[key]
        assert got.n == cell.n, key
        assert got.mu == pytest.approx(cell.mu, rel=1e-9, abs=1e-11), key
        assert got.sigma == pytest.approx(cell.sigma, rel=1e-7, abs=1e-7), key
    sigma0 = {k: s for k, s in model.sigma0.items() if k[0] in pools}
    assert set(sigma0) == {k for k in want.sigma0 if k[0] in pools}
    for key, s0 in want.sigma0.items():
        if key[0] in pools:
            assert sigma0[key] == pytest.approx(s0, rel=1e-7, abs=1e-9), key
    wide_cells, wide_sigma0 = remapped_wide(wide)
    assert {k: c for k, c in model.cells.items() if k[0] == WIDE} == wide_cells
    got_sigma0 = {k: s for k, s in model.sigma0.items() if k[0] == WIDE}
    assert set(got_sigma0) == set(wide_sigma0)
    for key, s0 in wide_sigma0.items():
        assert got_sigma0[key] == pytest.approx(s0, rel=1e-12), key
    assert set(model.days) - set(wide.days) == set(want.days)
    assert model.fit_id


def logged_wide(grid: DecisionGrid | None = None) -> NowcastV0:
    """The logged-days fit the pointer names (default on the shipped grid): Wide cells at every
    grid tau, and WIN cells and sigma0 at the D2 taus that no fold fit may keep."""
    grid = load_decision_grid() if grid is None else grid
    bands, prior_n = bands_of_config()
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
    cells[(WIN, 2, 1)] = DriftCell(WIN, 2, 1, 999, 0.5, 0.5)
    cells[(WIN, 60, 6)] = DriftCell(WIN, 60, 6, 999, -0.5, 0.5)
    return NowcastV0(bands, grid, prior_n, ("2026-11-21", "2026-11-22"), sigma0, cells, OLD_ID)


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
def folds(data_dir, monkeypatch, tmp_path):
    """The module under test, its registry summary folder (if it names one) under tmp."""
    module = importlib.import_module(MODULE)
    monkeypatch.setattr(module, "summary_dir", lambda c: tmp_path / "summary", raising=False)
    return module


def fold_stats(folds, data_dir: Path, *, bands) -> dict:
    files = write_days(data_dir, FOLD_DAYS)
    return {day: folds.day_stats(path, lag=LAG, bands=bands) for day, path in files.items()}


def training_days(variant: str, train_end: date) -> list[date]:
    return [d for d in FOLD_DAYS if VARIANT_START[variant] <= d <= train_end]


def assert_fold_windows_hold() -> None:
    """The hard-coded windows are the japan scheme's on the reform-era days (fixture check)."""
    reform = sorted(d for d in FOLD_DAYS if d >= PRICE_ERA_START)
    got = [
        (f.test_start, f.test_end, f.train_end)
        for f in walk_forward(reform, scheme=load_country_scheme(COUNTRY))
    ]
    assert got == list(FOLD_WINDOWS)
    assert all(d < PRICE_ERA_START for d in PRE_ERA)
    assert not any(is_holdout_day(COUNTRY, d) for d in (*FOLD_DAYS, *CMD_DAYS, QUINELLA_DAY))
    assert all(is_holdout_day(COUNTRY, d) for d in HELD)


# ---------------------------------------------------------------- day statistics


HAND = {  # runner: {minutes to post: (WIN, PLACE low, PLACE high)}
    1: {
        12.0: (5.5, 1.9, 2.6),
        11.0: (5.0, 1.8, 2.4),
        10.0: (4.5, 1.7, 2.3),
        6.0: (4.0, 1.6, 2.2),
        5.0: (3.5, 1.5, 2.1),
        1.5: (3.2, 1.45, 2.0),
        FINAL_MIN: (3.0, 1.4, 1.9),
    },
    2: {
        12.0: (8.5, 2.5, 3.8),
        11.0: (9.0, 2.6, 3.9),
        10.0: (9.5, 2.8, 4.1),
        6.0: (10.0, 3.0, 4.4),
        5.0: (11.0, 3.1, 4.6),
        1.5: (11.5, 3.2, 4.8),
        FINAL_MIN: (12.0, 3.3, 5.0),
    },
}


def test_day_stats_are_the_sums_of_the_log_moves_per_cell(folds, data_dir):
    """O_6 4.0 -> 3.0 and O_6 10.0 -> 12.0 on WIN; T-11 and PLACE (low figure) by hand. Bands
    (nowcast_v0.yaml): 4.0 is band 1, 10.0 band 3, 5.0 and 9.0 band 2, 1.6 and 1.8 band 0."""
    bands, _ = bands_of_config()
    day = date(2019, 3, 3)
    post = post_of(day, 1)
    rows = path_rows(f"jra:{day.isoformat()}:NAK:01", "NAK", 1, post, HAND)
    path = write_parquet(jravan_dir(data_dir) / f"{day.isoformat()}.parquet", rows)
    ln = math.log

    def one(y):
        return (1, y, y * y)

    def two(a, b):
        return (2, a + b, a * a + b * b)

    cells = {
        (WIN, 6, 1): one(ln(3.0 / 4.0)),
        (WIN, 6, 3): one(ln(12.0 / 10.0)),
        (WIN, 11, 2): two(ln(3.0 / 5.0), ln(12.0 / 9.0)),
        (PLACE, 6, 0): one(ln(1.4 / 1.6)),
        (PLACE, 6, 1): one(ln(3.3 / 3.0)),
        (PLACE, 11, 0): one(ln(1.4 / 1.8)),
        (PLACE, 11, 1): one(ln(3.3 / 2.6)),
    }
    totals = {
        (WIN, 6): two(ln(3.0 / 4.0), ln(12.0 / 10.0)),
        (WIN, 11): two(ln(3.0 / 5.0), ln(12.0 / 9.0)),
        (PLACE, 6): two(ln(1.4 / 1.6), ln(3.3 / 3.0)),
        (PLACE, 11): two(ln(1.4 / 1.8), ln(3.3 / 2.6)),
    }

    assert_stats(folds.day_stats(path, lag=LAG, bands=bands), cells, totals)


@pytest.mark.parametrize(
    ("day", "scale", "pools", "ages", "bands"),
    [
        (date(2016, 4, 10), -0.8, (WIN, PLACE), AGES, None),
        (date(2018, 9, 16), 1.4, (WIN, PLACE), AGES, None),
        (date(2020, 5, 10), 2.5, (WIN,), AGES, None),
        (date(2020, 11, 8), -1.6, (PLACE,), (6,), None),
        (date(2021, 2, 7), 0.9, (WIN, PLACE), (11,), (3.0, 15.0)),
    ],
)
def test_day_stats_match_first_principles_sums_on_varied_days(
    folds, data_dir, day, scale, pools, ages, bands
):
    """Every runner of every race enters its (pool, age, band) cell once per age, on the boards
    stamped 11 and 6 minutes out against the final, for the pools, ages and bands asked."""
    bands = bands or bands_of_config()[0]
    path = write_parquet(
        jravan_dir(data_dir) / f"{day.isoformat()}.parquet", day_rows(day, "TOK", scale)
    )
    cells, totals = sums(pairs(day, scale, ages=ages, pools=pools), bands)
    assert sum(n for n, _, _ in totals.values()) == sum(RACES.values()) * len(ages) * len(pools)

    stats = folds.day_stats(path, lag=LAG, pools=pools, ages=ages, bands=bands)

    assert_stats(stats, cells, totals)


def test_day_stats_with_other_bands_are_those_bands_cells(folds, data_dir):
    """The same file and lag with two band sets: each call gets its own bands' cells (a cache hit
    for the first bands would serve the wrong cells to the second)."""
    day, scale = date(2018, 9, 16), 1.4
    path = write_parquet(
        jravan_dir(data_dir) / f"{day.isoformat()}.parquet", day_rows(day, "NAK", scale)
    )
    for bands in (bands_of_config()[0], (3.0, 15.0), (1.5, 2.5, 8.0, 40.0)):
        cells, totals = sums(pairs(day, scale), bands)
        assert_stats(folds.day_stats(path, lag=LAG, bands=bands), cells, totals)


def test_cells_are_keyed_by_the_boards_real_age_not_the_d2_label(folds, data_dir):
    """The owner's real ages: cells sit at 11 and 6 (minutes from stamp to post) and hold the
    boards stamped then, not the D2 labels' 10 and 5 or a board read at its availability time;
    a fold fit's grid and cells are at 11 and 6 too."""
    bands, prior_n = bands_of_config()
    specs = {date(2016, 4, 10): ("HAN", -0.8), date(2018, 9, 16): ("NAK", 1.4)}
    files = write_days(data_dir, specs)
    wide = logged_wide()
    stats = {}
    for d, (_, scale) in specs.items():
        cells, totals = sums(pairs(d, scale), bands)
        misread = sums(pairs(d, scale, read_at=D2_LABELS), bands)
        assert misread != (cells, totals)  # the fixture tells the two readings apart
        got = folds.day_stats(files[d.isoformat()], lag=LAG, bands=bands)
        assert {int(k[1]) for k in as_table(got.cells)} == set(AGES)
        assert {int(k[1]) for k in as_table(got.totals)} == set(AGES)
        assert_stats(got, cells, totals)
        stats[d.isoformat()] = got

    model = folds.fit_fold(
        stats, train_end=date(2018, 9, 16), wide=wide, bands=bands, prior_n=prior_n
    )

    assert sorted(model.grid.minutes) == sorted(AGES)
    assert {k[1] for k in model.cells if k[0] != WIDE} == set(AGES)
    assert {k[1] for k in model.sigma0 if k[0] != WIDE} == set(AGES)
    assert_fit_equals(model, one_shot(specs, specs, bands=bands, prior_n=prior_n), wide)


@pytest.mark.parametrize(
    "lag",
    [
        BoardLag(lag_s=75, post_close_min=2),
        BoardLag(lag_s=300, post_close_min=2),
        BoardLag(lag_s=420, post_close_min=2),
        BoardLag(lag_s=600, post_close_min=2),
    ],
)
def test_post_close_boards_never_enter_a_cell(folds, data_dir, lag):
    """Decision 3a: a row stamped inside post_close_min of the post is on no board. Read at
    post - k + lag without the rule, a 5 to 10 minute lag would put the post-close stamp (1.5
    min) or the final itself on the T-6 board; the cells hold the 11 and 6 minute stamps for
    every lag. With post_close_min 15 every row of the day is post-close: no cell at all."""
    bands, _ = bands_of_config()
    day, scale = date(2018, 9, 16), 1.4
    path = write_parquet(
        jravan_dir(data_dir) / f"{day.isoformat()}.parquet", day_rows(day, "NAK", scale)
    )
    for wrong in ({11: 11, 6: 1.5}, {11: 11, 6: FINAL_MIN}):
        assert sums(pairs(day, scale, read_at=wrong), bands) != sums(pairs(day, scale), bands)

    assert_stats(folds.day_stats(path, lag=lag, bands=bands), *sums(pairs(day, scale), bands))

    closed = BoardLag(lag_s=lag.lag_s, post_close_min=15)
    empty = folds.day_stats(path, lag=closed, bands=bands)
    assert as_table(empty.cells) == {}
    assert as_table(empty.totals) == {}


def test_day_stats_are_cached_per_file_digest_and_lag(folds, data_dir, monkeypatch):
    """The first call writes a cache under features/japan/nowcast_stats/; the same file and lag
    then read no parquet; another lag, or new content under the same name, is recomputed."""
    bands, _ = bands_of_config()
    day = date(2020, 2, 16)
    path = write_parquet(
        jravan_dir(data_dir) / f"{day.isoformat()}.parquet", day_rows(day, "TOK", -0.5)
    )
    first = folds.day_stats(path, lag=LAG, bands=bands)
    assert_stats(first, *sums(pairs(day, -0.5), bands))
    cache = data_dir / "features" / "japan" / "nowcast_stats"
    assert cache.is_dir() and any(p.is_file() for p in cache.rglob("*"))

    with monkeypatch.context() as m:
        for owner, attr in PARQUET_READS:

            def refuse(*args, **kwargs):
                raise AssertionError(f"a cached day was read again: {args[:1]!r}")

            m.setattr(owner, attr, refuse)
        again = folds.day_stats(path, lag=LAG, bands=bands)
    assert_stats(again, *sums(pairs(day, -0.5), bands))

    closed = folds.day_stats(path, lag=BoardLag(lag_s=75, post_close_min=15), bands=bands)
    assert as_table(closed.cells) == {}  # not the cached stats of the other lag

    write_parquet(path, day_rows(day, "TOK", 2.2))  # same name, new prices
    assert_stats(folds.day_stats(path, lag=LAG, bands=bands), *sums(pairs(day, 2.2), bands))


# ---------------------------------------------------------------- Quinella and bracket (#795)
# The JRA-VAN history carries QUINELLA (O2) and BRACKET_QUINELLA (O1) boards. Asked for them,
# `day_stats` puts each pair priced on both the T-age board (`history_checkpoint`'s `quinella` and
# `bracket`) and the final (each combination's latest row) in its (pool, age, band) cell, on the
# low (only) figure, exactly as it does a runner; asked for WIN and PLACE alone (the default), it
# reads what it read before.

QUINELLA, BRACKET = "QUINELLA", "BRACKET_QUINELLA"
PAIR_DAY = date(2019, 3, 10)
PAIR_STAMPS = (12.0, 11.0, 10.0, 6.0, 5.0, 1.5, FINAL_MIN)
PAIR_WIN = {1: 3.0, 2: 7.0, 4: 25.0}  # runner 3 is scratched: SCR at every stamp
# pool -> combination -> (base, slope, stamps it is missing at): price = base * exp(slope * m)
PAIR_PATHS = {
    QUINELLA: {
        "1,2": (8.0, 0.02, ()),
        "1,4": (30.0, -0.015, (11.0,)),  # not refreshed at 11: the T-11 board shows the 12 row
        "2,4": (4.2, 0.03, ()),
        "1,3": (15.0, 0.01, ()),  # names the scratched runner: on no board, so in no cell
    },
    BRACKET: {
        "1,1": (45.0, -0.02, ()),
        "1,2": (3.1, 0.025, (6.0,)),  # the T-6 board shows the 10 row
        "2,3": (12.0, 0.01, ()),  # brackets 2 and 3, not horse 3: it stays
    },
}


def pair_price(pool: str, combination: str, minutes: float) -> float | None:
    base, slope, missing = PAIR_PATHS[pool][combination]
    return None if minutes in missing else round(base * math.exp(slope * minutes), 4)


def pair_win(runner: int, minutes: float) -> float:
    return round(PAIR_WIN[runner] * math.exp(0.015 * minutes * (-1) ** runner), 4)


def pair_day_rows() -> list[dict]:
    race_id, post = f"jra:{PAIR_DAY.isoformat()}:NAK:01", post_of(PAIR_DAY, 1)
    args = (race_id, "NAK", 1)
    rows = []
    for m in PAIR_STAMPS:
        final = m == FINAL_MIN
        for runner in (1, 2, 3, 4):
            if runner == 3:
                for pool in (WIN, PLACE):
                    scratched = row(*args, pool, "3", post, m, final=final)
                    scratched["status_raw"] = "SCR"
                    rows.append(scratched)
                continue
            win = pair_win(runner, m)
            lo, hi = place_odds(win)
            rows.append(row(*args, WIN, str(runner), post, m, odds=win, final=final))
            rows.append(row(*args, PLACE, str(runner), post, m, odds=lo, hi=hi, final=final))
        for pool, table in PAIR_PATHS.items():
            for combination in table:
                odds = pair_price(pool, combination, m)
                if odds is not None:
                    rows.append(row(*args, pool, combination, post, m, odds=odds, final=final))
            rows.append(row(*args, pool, POOL_ROW, post, m, investment=2e6, final=final))
    return rows


def pair_quads(pools):
    """(pool, age, odds_t, odds_final) by the rule: the T-age board is each combination's latest
    row stamped at or before `age` minutes out, the final its row at FINAL_MIN; a pair naming the
    scratched runner 3 is on no board, a bracket pair always is."""
    for pool in pools:
        if pool in (WIN, PLACE):
            for runner in sorted(PAIR_WIN):
                final = pair_win(runner, FINAL_MIN)
                for age in AGES:
                    at = pair_win(runner, float(age))
                    if pool == WIN:
                        yield pool, age, at, final
                    else:
                        yield pool, age, place_odds(at)[0], place_odds(final)[0]
            continue
        for combination in PAIR_PATHS[pool]:
            if pool == QUINELLA and 3 in {int(h) for h in combination.split(",")}:
                continue
            final = pair_price(pool, combination, FINAL_MIN)
            for age in AGES:
                stamps = [m for m in PAIR_STAMPS if m >= age]
                shown = [pair_price(pool, combination, m) for m in sorted(stamps)]
                at = next(o for o in shown if o is not None)
                yield pool, age, at, final


def test_day_stats_cover_quinella_and_bracket(folds, data_dir):
    assert not is_holdout_day(COUNTRY, PAIR_DAY)
    path = write_parquet(jravan_dir(data_dir) / f"{PAIR_DAY.isoformat()}.parquet", pair_day_rows())
    every = (WIN, PLACE, QUINELLA, BRACKET)
    for bands in (bands_of_config()[0], (5.0, 25.0), (2.5, 8.5, 28.0)):
        cells, totals = sums(pair_quads(every), bands)
        assert totals[(QUINELLA, 11)][0] == totals[(QUINELLA, 6)][0] == 3
        assert totals[(BRACKET, 11)][0] == totals[(BRACKET, 6)][0] == 3
        stats = folds.day_stats(path, lag=LAG, pools=every, bands=bands)
        assert_stats(stats, cells, totals)
        # Quinella without the bracket, and WIN and PLACE (the default) as before
        no_bracket = (WIN, PLACE, QUINELLA)
        stats = folds.day_stats(path, lag=LAG, pools=no_bracket, bands=bands)
        assert_stats(stats, *sums(pair_quads(no_bracket), bands))
        default = folds.day_stats(path, lag=LAG, bands=bands)
        assert_stats(default, *sums(pair_quads((WIN, PLACE)), bands))
    # the history's own pairs: the 11-stamp row the 1,4 Quinella lacks, the 6-stamp row of the 1,2
    # bracket, and the 1.5 post-close stamp never stand in
    got = as_table(folds.day_stats(path, lag=LAG, pools=every, bands=(1000.0,)).cells)
    y = math.log(pair_price(QUINELLA, "1,4", FINAL_MIN)) - math.log(
        pair_price(QUINELLA, "1,4", 12.0)
    )
    others = [
        math.log(pair_price(QUINELLA, c, FINAL_MIN)) - math.log(pair_price(QUINELLA, c, 11.0))
        for c in ("1,2", "2,4")
    ]
    assert got[(QUINELLA, 11, 0)][1] == pytest.approx(y + sum(others), rel=1e-12)


# ---------------------------------------------------------------- fold fits


@pytest.mark.parametrize("prior_n", [0.0, 7.5, 50.0])
@pytest.mark.parametrize(
    "days",
    [
        (date(2014, 6, 7),),
        (date(2012, 5, 6), date(2016, 4, 10), date(2020, 5, 10)),
        tuple(FOLD_DAYS),
    ],
)
def test_fold_fits_equal_one_shot_fits_on_the_same_days(folds, data_dir, days, prior_n):
    """The sufficient statistics are exact: fit_fold on the days' stats is NowcastV0.fit on the
    same days' pairs (cells, sigma0), the pre-2014 ones shifted by the least-squares era term
    when the days hold any, Wide from the logged fit at each age's bucket."""
    bands, _ = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    chosen = {d.isoformat(): stats[d.isoformat()] for d in days}
    wide = logged_wide()

    model = folds.fit_fold(chosen, train_end=max(days), wide=wide, bands=bands, prior_n=prior_n)

    assert model.bands == bands
    assert model.prior_n == prior_n
    assert_fit_equals(model, one_shot(FOLD_DAYS, days, bands=bands, prior_n=prior_n), wide)


def test_a_fold_fit_uses_only_days_on_or_before_its_train_end(folds, data_dir):
    """No leakage: at each train_end (on a day, the day before it, between days) the fit equals
    the one-shot fit on the days on or before it, whatever the later days hold."""
    bands, prior_n = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    wide = logged_wide()
    ends = (
        date(2014, 6, 7),
        date(2016, 4, 9),
        date(2016, 4, 10),
        date(2019, 12, 29),
        date(2020, 3, 31),
        date(2020, 9, 30),
    )
    by_days: dict[tuple, set] = {}
    for train_end in ends:
        days = [d for d in FOLD_DAYS if d <= train_end]
        model = folds.fit_fold(stats, train_end=train_end, wide=wide, bands=bands, prior_n=prior_n)
        assert_fit_equals(model, one_shot(FOLD_DAYS, days, bands=bands, prior_n=prior_n), wide)
        assert not {d.isoformat() for d in FOLD_DAYS if d > train_end} & set(model.days)
        by_days.setdefault(tuple(days), set()).add(model.fit_id)
    # 2014-06-07 and 2016-04-09 hold the same days, so the same fit; a new day is a new fit
    assert all(len(ids) == 1 for ids in by_days.values()), by_days
    assert len({next(iter(ids)) for ids in by_days.values()}) == len(by_days) == len(ends) - 1


@pytest.mark.parametrize("variant", ["reform", "full-era"])
def test_nowcast_for_returns_the_fit_of_the_fold_holding_the_date(folds, data_dir, variant):
    """Each date of a scored window (race day or not, its first and last day) gets that fold's
    fit: the one-shot fit on the variant's days on or before the fold's embargoed train_end.
    Both variants score from 2020-Q1; full-era trains on the pre-2014 days too, era-shifted."""
    assert_fold_windows_hold()
    bands, prior_n = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    wide = logged_wide()

    nowcasts = folds.FoldNowcasts.fit(
        stats, variant=variant, wide=wide, bands=bands, prior_n=prior_n
    )

    fit_ids = []
    for test_start, test_end, train_end in FOLD_WINDOWS:
        days = training_days(variant, train_end)
        assert bool(set(PRE_ERA) & set(days)) == (variant == "full-era")
        want = one_shot(FOLD_DAYS, days, bands=bands, prior_n=prior_n)
        inside = [test_start, test_end, *(d for d in FOLD_DAYS if test_start <= d <= test_end)]
        got = [nowcasts.nowcast_for(d) for d in inside]
        assert_fit_equals(got[0], want, wide)
        assert {m.fit_id for m in got} == {got[0].fit_id}
        fit_ids.append(got[0].fit_id)
    assert len(set(fit_ids)) == len(FOLD_WINDOWS)


def test_full_era_fits_carry_the_era_term_of_the_pre_2014_days(folds, data_dir):
    """The variants share their scored windows; a fold's full-era fit reads the reform fit's days
    plus the pre-2014 ones, shifted by the era term: it is neither the pooled fit on every day
    nor the reform fit, and the reform fit has no era term."""
    bands, prior_n = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    wide = logged_wide()
    reform, full = (
        folds.FoldNowcasts.fit(stats, variant=v, wide=wide, bands=bands, prior_n=prior_n)
        for v in ("reform", "full-era")
    )
    for test_start, _, train_end in FOLD_WINDOWS:
        days = training_days("full-era", train_end)
        shifted = one_shot(FOLD_DAYS, days, bands=bands, prior_n=prior_n)
        pooled = one_shot(FOLD_DAYS, days, bands=bands, prior_n=prior_n, era=False)
        plain = one_shot(
            FOLD_DAYS, training_days("reform", train_end), bands=bands, prior_n=prior_n
        )
        assert history_differs(shifted, pooled) and history_differs(shifted, plain)  # fixture

        r, f = reform.nowcast_for(test_start), full.nowcast_for(test_start)
        assert r.fit_id != f.fit_id
        assert set(f.days) - set(r.days) == {d.isoformat() for d in PRE_ERA}
        assert_fit_equals(f, shifted, wide)
        assert_fit_equals(r, plain, wide)


def test_era_offsets_are_the_least_squares_era_term_of_the_training_days(folds, data_dir):
    """delta per (pool, age) is the pre-2014 indicator's coefficient in the least-squares fit on
    band dummies over the days on or before train_end; days with no pre-2014 day have none."""
    bands, _ = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    for train_end in (date(2014, 6, 7), date(2019, 12, 29), date(2020, 9, 30)):
        days = [d for d in FOLD_DAYS if d <= train_end]
        want = era_deltas(examples_of(FOLD_DAYS, days), bands)
        assert set(want) == {(p, a) for p in (WIN, PLACE) for a in AGES}
        assert all(abs(v) > 0.01 for v in want.values()), want  # the fixture has an era term

        got = folds.era_offsets(stats, train_end=train_end)

        got = {(str(p), int(a)): float(v) for (p, a), v in got.items()}
        assert set(got) == set(want)
        for key, delta in want.items():
            assert got[key] == pytest.approx(delta, rel=1e-9, abs=1e-12), key
    reform_only = {d: s for d, s in stats.items() if d >= PRICE_ERA_START.isoformat()}
    offsets = folds.era_offsets(reform_only, train_end=date(2020, 9, 30))
    assert all(float(v) == 0.0 for v in offsets.values()), offsets


def wide_board() -> RaceBoard:
    """A three-runner board with Wide pairs in bands 1 and 3 of nowcast_v0.yaml."""
    at = datetime(2020, 1, 5, 1, 29, tzinfo=UTC)
    return RaceBoard(
        race_id="jra:2020-01-05:NAK:01",
        post_utc=at + timedelta(minutes=6),
        at_utc=at,
        capture_utc=at,
        final=False,
        win={1: 2.0, 2: 5.0, 3: 9.0},
        place={},
        wide={(1, 2): (3.0, 4.0), (1, 3): (12.0, 15.0), (2, 3): (4.5, 6.0)},
        totals={},
        scratched=frozenset(),
    )


def test_a_fold_fit_draws_wide_at_its_ages_from_the_logged_cell_at_the_bucket(folds, data_dir):
    """Wide on the fold grid: draws at tau 11 and 6 work and use the logged fit's cell at
    bucket_for(age, its grid). On a logged grid with an 8-minute horizon 11 reads the 16-minute
    cells and 6 the 8-minute ones; on the shipped grid both read 16."""
    bands, prior_n = bands_of_config()
    specs = {date(2016, 4, 10): ("HAN", -0.8)}
    files = write_days(data_dir, specs)
    stats = {d: folds.day_stats(p, lag=LAG, bands=bands) for d, p in files.items()}
    board = wide_board()
    shocks = {
        1: np.array([0.0, 1.0, -0.5]),
        2: np.array([0.5, -1.0, 0.25]),
        3: np.array([-0.3, 0.2, 1.5]),
    }
    custom = DecisionGrid((60, 30, 16, 8, 2, 1), 2)
    assert [bucket_for(a, custom) for a in AGES] == [16, 8]
    for grid in (load_decision_grid(), custom):
        wide = logged_wide(grid)

        model = folds.fit_fold(
            stats, train_end=date(2016, 4, 10), wide=wide, bands=bands, prior_n=prior_n
        )

        assert_fit_equals(model, one_shot(specs, specs, bands=bands, prior_n=prior_n), wide)
        for age in AGES:
            source = bucket_for(age, grid)
            drawn = model.draws(board, pool=WIDE, tau_min=age, shocks=shocks)
            assert drawn.combinations == ("1,2", "1,3", "2,3")
            for j, (a, b) in enumerate(sorted(board.wide)):
                lo = board.wide[(a, b)][0]
                cell = wide.cells[(WIDE, source, bisect_right(list(bands), lo))]
                assert model.cell(WIDE, age, cell.band) == dataclasses.replace(cell, tau_min=age)
                eps = (shocks[a] + shocks[b]) / math.sqrt(2.0)
                want = np.maximum(lo * np.exp(cell.mu + cell.sigma * eps), 1.0)
                assert drawn.odds[:, j] == pytest.approx(want, rel=1e-12), (grid, age, (a, b))


@pytest.mark.parametrize("variant", ["reform", "full-era"])
def test_a_date_outside_the_scored_folds_raises_key_error(folds, data_dir, variant):
    """No silent fallback: training-only days, the embargo, the quarters a full-range walk would
    score (2018-Q3, 2019-Q4), a quarter with no race day (2020-Q3), after the last window and a
    holdout day all raise KeyError."""
    bands, prior_n = bands_of_config()
    stats = fold_stats(folds, data_dir, bands=bands)
    nowcasts = folds.FoldNowcasts.fit(
        stats, variant=variant, wide=logged_wide(), bands=bands, prior_n=prior_n
    )
    outside = (
        date(2012, 5, 6),
        date(2014, 6, 7),
        date(2018, 9, 16),
        date(2019, 12, 30),
        date(2019, 12, 31),
        date(2020, 7, 1),
        date(2020, 8, 15),
        date(2020, 9, 30),
        date(2021, 1, 1),
        HELD[0],
    )
    for d in outside:
        with pytest.raises(KeyError):
            nowcasts.nowcast_for(d)
    nowcasts.nowcast_for(date(2020, 1, 1))  # the first scored quarter is there


# ---------------------------------------------------------------- the command


PARQUET_READS = (
    (pq, "read_table"),
    (pq, "ParquetFile"),
    (pq, "ParquetDataset"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (ds, "dataset"),
    (pd, "read_parquet"),
)


def models_dir(data_dir: Path) -> Path:
    return data_dir / "models" / "japan" / "v0"


def write_current_fits(data_dir: Path) -> dict:
    """The deployed v0 fits and their pointer; returns the pointer's names."""
    folder = models_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    win = WinCalibration(
        knots=(-4.0, -0.5),
        coef=(1.1,),
        fit_id="win-794a",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=120,
    )
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "ord-794a", 99)
    names = {
        "win": "win_calibration-win-794a.json",
        "ordering": "ordering-ord-794a.json",
        "nowcast": f"nowcast-{OLD_ID}.json",
    }
    for key, obj in (("win", win), ("ordering", ordering), ("nowcast", logged_wide())):
        (folder / names[key]).write_text(obj.to_json(), encoding="utf-8")
    (folder / "current.json").write_text(json.dumps(names), encoding="utf-8")
    return names


def write_command_store(data_dir: Path, specs: dict) -> None:
    write_days(data_dir, specs)
    folder = jravan_dir(data_dir)
    write_parquet(folder / f"{QUINELLA_DAY.isoformat()}.parquet", quinella_rows(QUINELLA_DAY))
    write_parquet(folder / f"{HELD[0].isoformat()}.parquet", day_rows(HELD[0], "HAN", 8.0))
    (folder / f"{HELD[1].isoformat()}.parquet").write_bytes(b"a locked holdout day\n")
    lag_file = paths.reports_dir() / snapshot.LAG_FILE
    lag_file.parent.mkdir(parents=True, exist_ok=True)
    lag_file.write_text(json.dumps({"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}))


def snapshot_models(data_dir: Path) -> dict[str, bytes]:
    """Every file directly in models/japan/v0 (the folds folder aside), by name."""
    return {p.name: p.read_bytes() for p in models_dir(data_dir).iterdir() if p.is_file()}


def folds_outputs(data_dir: Path, variant: str) -> tuple[dict, dict[str, NowcastV0]]:
    """The variant's manifest and the fold fits by fit_id, anywhere under models/japan/v0/folds."""
    root = models_dir(data_dir) / "folds"
    assert root.is_dir(), "no models/japan/v0/folds/ after the run"
    manifests, fits = [], {}
    for path in sorted(root.rglob("*.json")):
        assert not path.resolve().is_relative_to(env.repo_root().resolve())
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model") == "nowcast_v0":
            model = NowcastV0.from_json(path.read_text(encoding="utf-8"))
            fits[model.fit_id] = model
        elif isinstance(data, dict) and "folds" in data and data.get("variant") == variant:
            manifests.append(data)
    assert len(manifests) == 1, f"expected one {variant} manifest, found {len(manifests)}"
    return manifests[0], fits


def run_folds(variant: str):
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-fit", "--folds", "--variant", variant])


def cmd_pair_days(specs: dict, train_end: date, variant: str) -> list[date]:
    return [d for d in specs if VARIANT_START[variant] <= d <= train_end]


def assert_manifest_days(entry: dict, variant: str, specs: dict) -> None:
    """The fit read only days on or before its train_end, and every such day with a pair."""
    train_end = date.fromisoformat(entry["train_end"])
    eligible = {
        d.isoformat() for d in (*specs, QUINELLA_DAY) if VARIANT_START[variant] <= d <= train_end
    }
    with_pairs = {d.isoformat() for d in cmd_pair_days(specs, train_end, variant)}
    assert with_pairs <= set(entry["days"]) <= eligible, entry


def manifest_offsets(entry: dict) -> dict[tuple[str, int], float]:
    return {
        (str(o["pool"]), int(o["age"])): float(o["delta"]) for o in entry.get("era_offsets") or []
    }


def test_the_folds_command_writes_fits_manifest_and_records_and_leaves_current_json(
    folds, data_dir
):
    """A full-era run on a synthetic store: one fit per fold under models/japan/v0/folds/, each
    the era-shifted one-shot fit on its days with the logged Wide cells at each age's bucket; a
    manifest saying max_board_age_s is not applied and recording each fold's era offsets; one
    scored record per fold with the D8 diagnostics against the random walk; the pointer and every
    file beside it untouched."""
    assert_fold_windows_hold()
    write_command_store(data_dir, CMD_FULL_DAYS)
    write_current_fits(data_dir)
    before = snapshot_models(data_dir)
    bands, prior_n = bands_of_config()
    wide = logged_wide()

    result = run_folds("full-era")

    assert result.exit_code == 0, result.output
    assert snapshot_models(data_dir) == before
    manifest, fits = folds_outputs(data_dir, "full-era")
    assert manifest["max_board_age_s_applied"] is False
    entries = manifest["folds"]
    assert [date.fromisoformat(e["train_end"]) for e in entries] == list(CMD_TRAIN_ENDS)
    assert len({json.dumps(e["fold"], sort_keys=True) for e in entries}) == len(entries)
    for entry in entries:
        assert_manifest_days(entry, "full-era", CMD_FULL_DAYS)
        model = fits[entry["fit_id"]]
        days = cmd_pair_days(CMD_FULL_DAYS, date.fromisoformat(entry["train_end"]), "full-era")
        want = one_shot(CMD_FULL_DAYS, days, bands=bands, prior_n=prior_n)
        assert_fit_equals(model, want, wide)
        deltas = era_deltas(examples_of(CMD_FULL_DAYS, days), bands)
        offsets = manifest_offsets(entry)
        # WIN and PLACE here; the store's constant Quinella row may add a pair pool's (#795)
        win_place = {k for k in offsets if k[0] in (WIN, PLACE)}
        assert win_place == set(deltas) == {(p, a) for p in (WIN, PLACE) for a in AGES}
        for key, delta in deltas.items():
            assert offsets[key] == pytest.approx(delta, rel=1e-9, abs=1e-12), (entry["fold"], key)

    records = default_registry(COUNTRY).records(FAMILY_ID)
    assert len(records) == len(entries)
    assert [r.status for r in records] == ["scored"] * len(entries)
    assert {r.params["fit_id"] for r in records} == {e["fit_id"] for e in entries}
    for record in records:
        assert "full-era" in record.variant
        assert "jravan" in record.sources
        names = {m.metric.lower() for m in record.metrics}
        assert any("lpd" in n or "log_pred" in n for n in names), names
        assert any("coverage" in n for n in names), names
        assert any("rw" in n or "random" in n for n in names), names


def test_a_failed_fold_gets_a_failed_record_too(folds, data_dir):
    """Reform on CMD_DAYS: 2020-Q1 trains on the quinella-only PRICE_ERA_START day alone, so it
    has no pair and no fit; it still gets its (failed) record, and the other two folds their
    fits (plain NowcastV0.fit, no era term) and scored records."""
    write_command_store(data_dir, CMD_DAYS)
    write_current_fits(data_dir)
    before = snapshot_models(data_dir)
    bands, prior_n = bands_of_config()

    run_folds("reform")

    assert snapshot_models(data_dir) == before
    manifest, fits = folds_outputs(data_dir, "reform")
    assert manifest["max_board_age_s_applied"] is False
    fitted = [e for e in manifest["folds"] if e.get("fit_id")]
    assert sorted(e["train_end"] for e in fitted) == [d.isoformat() for d in CMD_TRAIN_ENDS[1:]]
    for entry in fitted:
        assert_manifest_days(entry, "reform", CMD_DAYS)
        assert entry["fit_id"] in fits
        assert date(2013, 10, 13).isoformat() not in fits[entry["fit_id"]].days
        days = cmd_pair_days(CMD_DAYS, date.fromisoformat(entry["train_end"]), "reform")
        want = one_shot(CMD_DAYS, days, bands=bands, prior_n=prior_n, era=False)
        assert_fit_equals(fits[entry["fit_id"]], want, logged_wide())
        assert all(v == 0.0 for v in manifest_offsets(entry).values()), entry
    records = default_registry(COUNTRY).records(FAMILY_ID)
    assert len(records) == len(CMD_TRAIN_ENDS)
    assert sorted(r.status for r in records) == ["failed", "scored", "scored"]
    assert {r.params.get("fit_id") for r in records if r.status == "scored"} == {
        e["fit_id"] for e in fitted
    }
    assert all("reform" in r.variant for r in records)


def test_holdout_day_files_are_never_opened(folds, data_dir, monkeypatch):
    """D14: one holdout day's file is valid parquet with a sharp drift, the other is not parquet;
    every open and parquet read is watched and none names a holdout day, the run still writes
    its folds, and no fold reaches the holdout's quarter."""
    write_command_store(data_dir, CMD_FULL_DAYS)
    write_current_fits(data_dir)
    opened: list[str] = []

    def watch(owner, attr):
        real = getattr(owner, attr)

        def spy(*args, _real=real, **kwargs):
            if args:
                opened.append(str(args[0]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(owner, attr, spy)

    for owner, attr in PARQUET_READS:
        watch(owner, attr)
    for owner, attr in ((builtins, "open"), (io, "open"), (os, "open"), (pathlib.Path, "open")):
        watch(owner, attr)

    result = run_folds("full-era")

    held = [p for p in opened if any(d.isoformat() in p for d in HELD)]
    assert not held, held
    assert any("odds_timeseries" in p for p in opened)  # the spies saw the day reads
    assert result.exit_code == 0, result.output
    manifest, _ = folds_outputs(data_dir, "full-era")
    ends = [date.fromisoformat(e["train_end"]) for e in manifest["folds"]]
    assert ends == list(CMD_TRAIN_ENDS)
    for entry in manifest["folds"]:
        assert not {d.isoformat() for d in HELD} & set(entry["days"])


# ---------------------------------------------------------------- pair pools in the fold fits
# #795: `fit_fold` fits QUINELLA and BRACKET_QUINELLA cells from the days' pair sums by the same
# maths as WIN and PLACE (NowcastV0.fit on the moves, each pre-2014 move less its (pool, age)'s era
# term). The pair pools are optional: a fold whose days carry none of them, or a pair pool at only
# one age, fits without them (no MissingHorizons for a pair pool), and WIN and PLACE stay the fit
# without pair sums. `nowcast-fit --folds` reads both pair pools from the day files.

PAIR_POOLS = (QUINELLA, BRACKET)
HISTORY_POOLS = (WIN, PLACE, QUINELLA, BRACKET)
PAIR_BASES = {
    QUINELLA: (1.8, 3.4, 7.5, 14.0, 33.0, 75.0),
    BRACKET: (1.6, 4.4, 8.6, 19.5, 48.0, 120.0),
}


def pair_moves(day: date, scale: float, *, pools=PAIR_POOLS, ages=AGES):
    """(pool, age, odds_t, odds_final) of a day's synthetic pair moves: two pairs per base price,
    a drift by the day's scale and the pool, and a pre-2014 day's era level."""
    for pool in pools:
        sign = 1.0 if pool == QUINELLA else -1.0
        for i, base in enumerate(PAIR_BASES[pool]):
            for j in range(2):
                for age in ages:
                    odds_t = round(base * (1.0 + 0.03 * j + 0.004 * age), 4)
                    phase = ((i * 5 + j * 3 + age + day.toordinal()) % 7 - 3) / 3.0
                    y = 0.05 * scale * phase + sign * 0.002 * age + 0.8 * ERA_LEVEL.get(day, 0.0)
                    yield pool, int(age), odds_t, round(odds_t * math.exp(y), 4)


def stats_of(folds, quads, bands) -> object:
    """A DayStats built from (pool, age, odds_t, odds_final) by the stated sums."""
    cells, totals = sums(quads, bands)
    return folds.DayStats(
        {k: folds.Sums(*v) for k, v in cells.items()},
        {k: folds.Sums(*v) for k, v in totals.items()},
        tuple(float(b) for b in bands),
    )


def fit_on(moves: dict, *, bands, prior_n) -> NowcastV0:
    """NowcastV0.fit on every day's moves ({date: quads}), the pre-2014 ones less the era term."""
    records = [(d.isoformat(), *quad) for d in sorted(moves) for quad in moves[d]]
    examples = pd.DataFrame.from_records(
        records, columns=["day", "pool", "tau_min", "odds_t", "odds_final"]
    )
    examples = era_shifted(examples, era_deltas(examples, bands))
    return NowcastV0.fit(examples, bands=bands, grid=DecisionGrid(AGES, 6), prior_n=prior_n)


def assert_win_place_unchanged(model: NowcastV0, plain: NowcastV0) -> None:
    for table in ("cells", "sigma0"):
        got = {k: v for k, v in getattr(model, table).items() if k[0] in (WIN, PLACE)}
        want = {k: v for k, v in getattr(plain, table).items() if k[0] in (WIN, PLACE)}
        assert set(got) == set(want), table
        for key, value in want.items():
            if table == "cells":
                assert got[key].n == value.n, key
                assert got[key].mu == pytest.approx(value.mu, rel=1e-12, abs=1e-14), key
                assert got[key].sigma == pytest.approx(value.sigma, rel=1e-12), key
            else:
                assert got[key] == pytest.approx(value, rel=1e-12), key


@pytest.mark.parametrize(
    "days",
    [
        (date(2016, 4, 10), date(2018, 9, 16)),
        (date(2013, 10, 13), date(2016, 4, 10), date(2020, 5, 10)),  # a pre-2014 day: era term
    ],
)
def test_fit_fold_fits_pair_cells_from_pair_stats(folds, days):
    bands, prior_n = bands_of_config()
    wide = logged_wide()
    moves = {d: [*pairs(d, FOLD_DAYS[d][1]), *pair_moves(d, FOLD_DAYS[d][1])] for d in days}
    stats = {d.isoformat(): stats_of(folds, quads, bands) for d, quads in moves.items()}
    model = folds.fit_fold(stats, train_end=max(days), wide=wide, bands=bands, prior_n=prior_n)

    want = fit_on(moves, bands=bands, prior_n=prior_n)
    assert {k[0] for k in want.cells} == set(HISTORY_POOLS)
    assert_fit_equals(model, want, wide, pools=HISTORY_POOLS)
    for pool in PAIR_POOLS:
        assert {k[1] for k in model.cells if k[0] == pool} == set(AGES), pool
        assert len({k[2] for k in model.cells if k[0] == pool}) >= 4, pool

    plain_stats = {d.isoformat(): stats_of(folds, pairs(d, FOLD_DAYS[d][1]), bands) for d in days}
    plain = folds.fit_fold(
        plain_stats, train_end=max(days), wide=wide, bands=bands, prior_n=prior_n
    )
    assert_win_place_unchanged(model, plain)
    # a later train_end reads no further day: the same fit up to its id's days
    early_end = sorted(days)[-2]
    early = folds.fit_fold(stats, train_end=early_end, wide=wide, bands=bands, prior_n=prior_n)
    early_want = fit_on({d: q for d, q in moves.items() if d <= early_end}, bands=bands,
                        prior_n=prior_n)  # fmt: skip
    assert_fit_equals(early, early_want, wide, pools=HISTORY_POOLS)


def test_pair_pools_are_optional_in_a_fold_fit(folds):
    """No pair sums: the fit has no pair cell or sigma0. Quinella on one day only, bracket at
    T-11 only: no MissingHorizons; bracket cells and sigma0 at 11 alone; WIN and PLACE the fit
    without pair sums. Pair sums without WIN or PLACE still refuse (ValueError)."""
    bands, prior_n = bands_of_config()
    wide = logged_wide()
    days = (date(2016, 4, 10), date(2018, 9, 16))
    end = max(days)
    plain_moves = {d: list(pairs(d, FOLD_DAYS[d][1])) for d in days}
    plain = folds.fit_fold(
        {d.isoformat(): stats_of(folds, q, bands) for d, q in plain_moves.items()},
        train_end=end,
        wide=wide,
        bands=bands,
        prior_n=prior_n,
    )
    assert not any(k[0] in PAIR_POOLS for k in plain.cells)
    assert not any(k[0] in PAIR_POOLS for k in plain.sigma0)

    partial = {
        days[0]: [*plain_moves[days[0]], *pair_moves(days[0], 1.0, pools=(QUINELLA,))],
        days[1]: [*plain_moves[days[1]], *pair_moves(days[1], -0.8, pools=(BRACKET,), ages=(11,))],
    }
    stats = {d.isoformat(): stats_of(folds, q, bands) for d, q in partial.items()}
    model = folds.fit_fold(stats, train_end=end, wide=wide, bands=bands, prior_n=prior_n)
    assert {k[1] for k in model.cells if k[0] == BRACKET} == {11}
    assert {k for k in model.sigma0 if k[0] == BRACKET} == {(BRACKET, 11)}
    assert {k[1] for k in model.cells if k[0] == QUINELLA} == set(AGES)
    assert_fit_equals(model, fit_on(partial, bands=bands, prior_n=prior_n), wide, HISTORY_POOLS)
    assert_win_place_unchanged(model, plain)

    only_pairs = {d.isoformat(): stats_of(folds, pair_moves(d, 1.0), bands) for d in days}
    with pytest.raises(ValueError):
        folds.fit_fold(only_pairs, train_end=end, wide=wide, bands=bands, prior_n=prior_n)


CMD_PAIRS = {
    QUINELLA: {"1,3": 3.4, "2,4": 14.0, "3,5": 45.0},
    BRACKET: {"1,1": 1.8, "1,2": 6.5, "2,3": 22.0},
}


def cmd_pair_price(day: date, scale: float, race_no: int, pool: str, combination: str, minutes):
    """A pair's price stamped `minutes` before the post (FINAL_MIN: the final)."""
    base = CMD_PAIRS[pool][combination] * (1.0 + 0.02 * race_no)
    index = list(CMD_PAIRS[pool]).index(combination) + (3 if pool == BRACKET else 0)
    phase = ((index * 5 + race_no * 3 + day.toordinal()) % 7 - 3) / 3.0
    progress = (13.0 - minutes) / 14.0
    level = ERA_LEVEL.get(day, 0.0) * progress
    return round(base * math.exp(0.25 * scale * phase * progress + level), 4)


def cmd_pair_rows(day: date, venue: str, scale: float) -> list[dict]:
    rows = []
    for race_no in RACES:
        race_id, post = f"jra:{day.isoformat()}:{venue}:{race_no:02d}", post_of(day, race_no)
        for m in (*STAMPS, FINAL_MIN):
            for pool, table in CMD_PAIRS.items():
                for combination in table:
                    odds = cmd_pair_price(day, scale, race_no, pool, combination, m)
                    rows.append(
                        row(race_id, venue, race_no, pool, combination, post, m, odds=odds,
                            final=m == FINAL_MIN)
                    )  # fmt: skip
    return rows


def cmd_moves(day: date, scale: float) -> list[tuple]:
    """Every move of a command-store day: WIN and PLACE (`pairs`), the store's constant 1,2
    Quinella (9.9 at every stamp, so y = 0), and CMD_PAIRS read at the 11 and 6 stamps."""
    out = list(pairs(day, scale))
    for _race_no in RACES:
        out += [(QUINELLA, age, 9.9, 9.9) for age in AGES]
    for race_no in RACES:
        for pool, table in CMD_PAIRS.items():
            for combination in table:
                final = cmd_pair_price(day, scale, race_no, pool, combination, FINAL_MIN)
                for age in AGES:
                    at = cmd_pair_price(day, scale, race_no, pool, combination, float(age))
                    out.append((pool, age, at, final))
    return out


def test_fit_folds_reads_the_pair_pools(folds, data_dir):
    """A full-era `nowcast-fit --folds` on day files with Quinella and bracket boards: every fold
    fit holds QUINELLA and BRACKET_QUINELLA cells at both ages, equal to the era-shifted one-shot
    fit on its days' pair moves, and its WIN and PLACE cells are those of the fit on WIN and
    PLACE alone."""
    specs = {**CMD_FULL_DAYS, QUINELLA_DAY: ("TOK", 1.0)}  # a full day on PRICE_ERA_START
    folder = jravan_dir(data_dir)
    for d, (venue, scale) in sorted(specs.items()):
        rows = day_rows(d, venue, scale) + cmd_pair_rows(d, venue, scale)
        write_parquet(folder / f"{d.isoformat()}.parquet", rows)
    lag_file = paths.reports_dir() / snapshot.LAG_FILE
    lag_file.parent.mkdir(parents=True, exist_ok=True)
    lag_file.write_text(json.dumps({"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}))
    write_current_fits(data_dir)
    bands, prior_n = bands_of_config()
    wide = logged_wide()

    result = run_folds("full-era")

    assert result.exit_code == 0, result.output
    manifest, fits = folds_outputs(data_dir, "full-era")
    entries = manifest["folds"]
    assert [date.fromisoformat(e["train_end"]) for e in entries] == list(CMD_TRAIN_ENDS)
    for entry in entries:
        model = fits[entry["fit_id"]]
        days = cmd_pair_days(specs, date.fromisoformat(entry["train_end"]), "full-era")
        moves = {d: cmd_moves(d, specs[d][1]) for d in days}
        for pool in PAIR_POOLS:
            assert {k[1] for k in model.cells if k[0] == pool} == set(AGES), (entry["fold"], pool)
        assert_fit_equals(model, fit_on(moves, bands=bands, prior_n=prior_n), wide, HISTORY_POOLS)
        win_place = one_shot(specs, days, bands=bands, prior_n=prior_n)
        assert_fit_equals(model, win_place, wide)
        offsets = manifest_offsets(entry)
        assert {(p, a) for p in PAIR_POOLS for a in AGES} <= set(offsets), entry["fold"]


# #794's WIN and PLACE spec as frozen on the owner's registry (its target, in substance): any spec
# other than v2's under v1's id would make `freeze_family` refuse.
V1_SPEC = {
    "family_id": V1_FAMILY_ID,
    "ticket": 794,
    "hypothesis_id": "E19",
    "purpose": "walk-forward nowcasts at the history boards' real ages for #798 and #799",
    "target": "y = ln O_final - ln O_age on the low figure, WIN and PLACE",
    "cells": "(pool, age, band); NowcastV0.fit's shrinkage from sums",
    "max_board_age_s_applied": False,
}


def test_a_frozen_v1_family_does_not_stop_the_v2_folds_run(folds, data_dir):
    """The owner's registry holds v1 frozen with #794's WIN and PLACE spec. A full-era run freezes
    and records the v2 family (the spec `family_spec` gives, naming v2) and leaves v1's frozen
    spec and records as they were."""
    write_command_store(data_dir, CMD_FULL_DAYS)
    write_current_fits(data_dir)
    registry = default_registry(COUNTRY)
    v1_hash = registry.freeze_family(V1_FAMILY_ID, V1_SPEC)
    v1_records = registry.records(V1_FAMILY_ID)
    bands, prior_n = bands_of_config()
    assert folds.family_spec(bands=bands, prior_n=prior_n) != V1_SPEC

    result = run_folds("full-era")

    assert result.exit_code == 0, result.output
    registry = default_registry(COUNTRY)
    assert registry.frozen_spec_hash(V1_FAMILY_ID) == v1_hash
    assert registry.frozen_spec(V1_FAMILY_ID) == V1_SPEC
    assert registry.records(V1_FAMILY_ID) == v1_records
    v2_spec = registry.frozen_spec(FAMILY_ID)
    assert v2_spec is not None and v2_spec["family_id"] == FAMILY_ID
    assert v2_spec == folds.family_spec(bands=bands, prior_n=prior_n)
    manifest, _ = folds_outputs(data_dir, "full-era")
    records = registry.records(FAMILY_ID)
    assert len(records) == len(manifest["folds"]) == len(CMD_TRAIN_ENDS)
    assert [r.status for r in records] == ["scored"] * len(records)
    assert {r.params["fit_id"] for r in records} == {e["fit_id"] for e in manifest["folds"]}
