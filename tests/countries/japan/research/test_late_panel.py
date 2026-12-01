"""Ticket #1092: the sub-T-6 late panel from our own JRA odds logs, its late forecast of the final
Win price (`nowcast_late`), the exports, the live inputs and the weekly build. Synthetic logs only,
in tmp data dirs; every expected figure is derived here from the fixtures' own prices and times.

Contract pinned here for `horsetrack.countries.japan.research.late_panel`:

Constants
- `K_GRID == (6, 5, 4, 3, 2.5, 2, 1.5)`: the decision minutes k before the post.
- `FEATURE_COLUMNS`: the tuple of the panel's model-input columns, carried by `race_panel`'s rows,
  by `late_inputs_live` and by the exports. It holds at least `win_odds`, `page_age_min`,
  `move_t11`, `move_t6`, `updated_t11` and `updated_t6`, and columns read from the Place, Quinella
  and bracket boards (their disagreement with Win: names and formulas are the implementation's).
- `FAMILY_ID` (a `japan-...` id), `family_spec() -> dict` (plain JSON) and `FamilyNotFrozen`: the
  late forecast is a scored study, frozen with `freeze_family` before any read (governance).

The panel
- `race_panel(race, *, card=None) -> DataFrame`, pure. `race` is a `late_window.RaceLog` (one
  race's rows as logged, docs/specs/odds-log.md, and its post time); `card` a mapping with the
  card's `race_class` and `surface`, or None without a card. One row per k of K_GRID x runner
  priced on the Win board at post - k, that board being `late_window.board_at(rows, post_utc=, k=,
  pool="WIN")`: the latest capture whose rows of the pool were fetched (`fetched_utc`, else
  `snapshot_utc`) at or before post - k. Never `frame/blocks/logs.py`'s assembled board, which takes
  rows fetched up to the post. Columns: race_id, race_date, horse_no (int), k (float), y, the labels
  class_group, surface and field_band, and every FEATURE_COLUMNS column.
  - `win_odds`: the runner's price on that board. `page_age_min`: (post - k) minus the board's page
    clock (`source_update_utc`) in minutes, late_window's `Board.page_age_min`.
  - `move_t11`, `move_t6`: ln q_k - ln q_ref, q = (1/O) normalised over the runners priced on its
    own board's Win pool, ref the Win board at post - 11 or post - 6 by the same rule (#1050's m).
    `updated_t11`, `updated_t6` (bool): the board at k carries a later page clock than the
    reference board. A board at k with no update since the reference (the same capture, or a new
    capture showing the same page clock) has `updated_* False` and the move NaN: never a zero move.
    A move of 0.0 is an updated board whose shares did not change.
  - The Place, Quinella and bracket columns read only each pool's board available at post - k,
    pool by pool: a capture's Quinella page fetched after post - k is not on the board at k even
    when its Win page was fetched before.
  - `y = ln O_final - ln O_k`, O_final the runner's price on `late_window.final_board(rows,
    pool="WIN")`; NaN without one (the row stays: it is predicted, never trained or scored).
  - Labels: without a card, class_group and surface are "unknown"; with one, the class_group of
    `race_class` in config/race_types.yaml and the card's surface as written.

The late forecast
- `nowcast_late(panel, *, prior=None)` returns an object with `.predictions` and `.scores`. `panel`
  is `race_panel` rows (concatenated over races and days), its target the `y` column. `prior` is a
  DataFrame (race_id, horse_no, y_hat_t6), #1050's T-6 forecast of ln O_final - ln O_T6 per runner;
  None is 0 for every runner (the random walk at T-6). Per k: the T-6 forecast carried forward as
  the prior offset plus a small ridge on the late-move and cross-pool columns, fitted leave one day
  out: a day's predictions come from a fit on the other days' rows only, so they never depend on
  that day's own y.
  - `.predictions`: one row per panel row, with race_id, race_date, horse_no, k, y and y_hat (the
    forecast of y); y_hat is finite on every row whose day has other days with a y to train on, a
    row without a y included.
  - `.scores`: one row per k with k, n_days and n_races (the days and races with a scored row, a
    row with a finite y), rmse_late (of y_hat), rmse_rw (the random walk at k, y_hat = 0) and
    rmse_carry (the T-6 forecast carried forward, ln O_T6 + y_hat_t6 - ln O_k, O_T6 the runner's
    price on the T-6 Win board), each the root mean square error over the scored runner rows.

Model inputs
- `late_inputs_live(day_logs, race, k) -> DataFrame`, display-only. `day_logs` is the folder of
  the day's logs (`board.snapshot.jra_day_dir(day)` or a pulled VM folder: `<VENUE>.jsonl.gz` and
  its `<VENUE>.races.json` post-time sidecar, read through `post_times_for(day, venue,
  day_dir=day_logs)`), `race` the race id `jra:<YYYY-MM-DD>:<VENUE>:<NN>`, `k` one of K_GRID. One
  row per runner priced on the Win board at post - k, with race_id, horse_no, k and every
  FEATURE_COLUMNS column, equal to `race_panel`'s rows at k on the same logs whether the log ends
  after the race or shortly after post - k (rows fetched after post - k are never read).
- `read_exports() -> DataFrame`: the exported rows, read from
  `$HORSETRACK_DATA_DIR/features/japan/late_panel/`: race_id, race_date, horse_no, k, y, y_hat and
  every FEATURE_COLUMNS column, one row per panel row of every day built.

The build
- `build(*, registry, days=None, report_path=None)` refuses (`FamilyNotFrozen`) before it opens a
  file unless FAMILY_ID is frozen in `registry` with `family_spec()`. `days`: None is every logged
  day folder under `$HORSETRACK_DATA_DIR/odds_snapshots/jra/`; a list of dates is those days;
  "new" is the logged days with no rows in the exports yet (only their files are opened; the
  earlier days' rows come from the exports). Every holdout day (`core.eval.holdout.is_holdout_day`)
  is dropped by its name before any of its files is listed or opened, and `LockedHoldout.open` is
  never called. Post times come from `post_times_for` (sidecar, else the stored card). It builds the
  panel (a day without results in the store is kept: its y comes from our logs' final board),
  refits `nowcast_late` leave one day out over every exported day (the prior: #1050's forecast
  where one exists for the runner, else 0; none exists in these tmp data dirs), writes the exports,
  appends one registry record (ticket 1092, FAMILY_ID) and appends the panel's counts and the
  forecast's scores to a private running report through `core.eval.reports.write_report` (default
  under `paths.reports_dir()`; a path inside the repository is refused with `LicensedOutputInRepo`
  or `DataDirInsideRepo`, nothing written there). It writes nothing inside the repository. Returns
  `.days` (the development days read by this build, sorted) and `.report_path`.
- The CLI `horsetrack japan late-panel freeze|build`, `build --days new|<YYYY-MM-DD,...>`.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import builtins
import dataclasses
import gzip
import io
import json
import math
import pathlib
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core import paths
from horsetrack.core.eval import holdout, reports
from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.research import late_window as lw
from horsetrack.countries.japan.research import late_panel as lp

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
FINAL = "最終オッズ"
RANGED = {"PLACE", "QUINELLA_PLACE"}
ALL_POOLS = ("WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA")
CROSS_POOLS = ALL_POOLS[1:]
GRID = (6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)
REQUIRED = ("win_odds", "page_age_min", "move_t11", "move_t6", "updated_t11", "updated_t6")
LABELS = ("class_group", "surface", "field_band")
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_VAR = "HORSETRACK_DATA_DIR"

DEV_A = date(2026, 11, 21)  # logged development days
DEV_C = date(2026, 11, 22)
DEV_B = date(2026, 11, 28)
HELD = date(2026, 11, 29)  # a holdout day (D14)
LODO_DAYS = (date(2026, 11, 15), DEV_A, DEV_C, date(2026, 11, 23), DEV_B)
NO_FINAL_DAY = date(2026, 11, 30)  # a development day whose logs hold no final board


# --------------------------------------------------------------------------- synthetic logs


@dataclass(frozen=True)
class Capture:
    """One logged capture: its Win page fetched `fetch_min` minutes before the post (negative:
    after), its snapshot `snap_lag_s` earlier, the page clock `clock_min` minutes before the post
    (default 40 s before the fetch; none on a final page), the other pools' pages fetched at
    `pool_fetch` (default with the Win page)."""

    fetch_min: float
    win: dict  # horse -> price, None where unpriced
    pools: tuple = ALL_POOLS
    clock_min: float | None = None
    snap_lag_s: float = 3.0
    pool_fetch: dict = field(default_factory=dict)
    final: bool = False

    def fetch_of(self, pool: str) -> float:
        return self.pool_fetch.get(pool, self.fetch_min)

    def clock(self) -> float | None:
        if self.final:
            return None
        return self.fetch_min + 40 / 60 if self.clock_min is None else self.clock_min


def prices(win: dict, pools: tuple) -> dict[str, dict[str, float | None]]:
    """Each pool's prices on a capture, derived from its Win prices (a pair: both priced)."""
    horses = sorted(win)
    out: dict[str, dict[str, float | None]] = {}
    if "WIN" in pools:
        out["WIN"] = {str(h): win[h] for h in horses}
    if "PLACE" in pools:
        out["PLACE"] = {
            str(h): None if win[h] is None else round(1.0 + (win[h] - 1.0) / 3.5, 1) for h in horses
        }
    for pool, scale in (("QUINELLA", 0.45), ("BRACKET_QUINELLA", 0.4)):
        if pool in pools:
            out[pool] = {
                f"{a},{b}": None
                if win[a] is None or win[b] is None
                else round(1.0 + scale * win[a] * win[b], 1)
                for a, b in combinations(horses, 2)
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
    def venue(self) -> str:
        return self.race_id.split(":")[2]

    @property
    def no(self) -> int:
        return int(self.race_id.split(":")[3])

    def capture_rows(self, c: Capture) -> list[dict]:
        fetch_at = self.post - timedelta(minutes=c.fetch_min)
        snap = fetch_at - timedelta(seconds=c.snap_lag_s)
        clock = None if c.final else self.post - timedelta(minutes=c.clock())
        local = (clock or fetch_at).astimezone(JST)
        state = FINAL if c.final else f"{local.hour}時{local.minute}分現在オッズ"
        rows = []
        for pool, board in prices(c.win, c.pools).items():
            fetched = self.post - timedelta(minutes=c.fetch_of(pool))
            for combination, odds in board.items():
                row = {
                    "snapshot_utc": snap.isoformat(),
                    "race_id": self.race_id,
                    "source_update_utc": None if clock is None else clock.isoformat(),
                    "pool": pool,
                    "fetched_utc": fetched.isoformat(),
                    "page_state": state,
                    "status_raw": None,
                    "combination": combination,
                    "odds": odds,
                }
                if pool in RANGED and odds is not None:
                    row["odds_hi"] = round(odds * 1.6, 1)
                rows.append(row)
        return rows

    def rows(self) -> list[dict]:
        return [row for c in self.captures for row in self.capture_rows(c)]

    def log(self, rows: list[dict] | None = None) -> lw.RaceLog:
        frame = pd.DataFrame(self.rows() if rows is None else rows)
        return lw.RaceLog(race_id=self.race_id, race_date=self.day, post_utc=self.post, rows=frame)

    def snap_of(self, c: Capture) -> str:
        fetch_at = self.post - timedelta(minutes=c.fetch_min)
        return (fetch_at - timedelta(seconds=c.snap_lag_s)).isoformat()


def board_capture(race: Race, pool: str, k: float) -> Capture | None:
    """The capture whose `pool` page is the latest fetched at or before post - k (independent of
    the code under test: the availability rule applied to the fixture's own schedule)."""
    eligible = [
        c
        for c in race.captures
        if not c.final and pool in c.pools and c.fetch_of(pool) >= k - 1e-9
        and any(o is not None for o in c.win.values())
    ]  # fmt: skip
    return min(eligible, key=lambda c: c.fetch_of(pool)) if eligible else None


def final_capture(race: Race) -> Capture | None:
    return next((c for c in race.captures if c.final), None)


def ln_q(win: dict) -> dict[int, float]:
    priced = {h: o for h, o in win.items() if o is not None}
    total = sum(1.0 / o for o in priced.values())
    return {h: math.log((1.0 / o) / total) for h, o in priced.items()}


def at(day: date, hh: int, mm: int) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC)


# --- the rich race: 8 runners, every pool, an irregular schedule, late and straddling captures

BASE = (2.4, 4.1, 5.8, 7.5, 11.0, 16.0, 28.0, 55.0)
REGULAR = (12.5, 11.0, 10.4, 8.9, 7.3, 6.0, 5.55, 4.8, 4.02, 3.6, 3.0, 2.25, 1.9, 1.6, 1.0, 0.4)
STRADDLE, STRADDLE_POOLS_AT = 4.02, 3.97  # its Place/Quinella/bracket pages come after T-4
SCRATCH_FROM = 3.0  # runner 8 is unpriced on every page fetched at or after T-3


def rich_race(race_id: str, post: datetime, shift: float = 0.0) -> Race:
    def win_at(i: int, fetch_min: float, late: bool = False) -> dict:
        out = {}
        for h, base in enumerate(BASE, start=1):
            if h == 8 and fetch_min <= SCRATCH_FROM:
                out[h] = None
                continue
            if late:  # the board reversed: no regular capture shows it
                price = BASE[8 - h] * 1.15 + 0.3 * i
            else:
                price = base * math.exp(0.09 * math.sin(1.3 * i + 0.9 * h + shift))
            out[h] = round(max(price, 1.1), 1)
        return out

    captures = []
    for i, m in enumerate(REGULAR):
        pool_fetch = {p: STRADDLE_POOLS_AT for p in CROSS_POOLS} if m == STRADDLE else {}
        captures.append(Capture(m, win_at(i, m), pool_fetch=pool_fetch))
    for j, k in enumerate(GRID):
        # taken before T-k (snapshot 2 s before) with a page clock before T-k (20 s), but fetched
        # 4 s after T-k: logs.py's rule would put it on the T-k board; a bettor at T-k had not it
        captures.append(
            Capture(k - 4 / 60, win_at(j, k - 4 / 60, late=True), pools=("WIN", "QUINELLA"),
                    clock_min=k + 20 / 60, snap_lag_s=6.0)
        )  # fmt: skip
    last = captures[len(REGULAR) - 1].win
    final_win = {h: None if o is None else round(o * (1.04 if h % 2 else 0.95), 1)
                 for h, o in last.items()}  # fmt: skip
    captures.append(Capture(-1.0, final_win, final=True))
    race = Race(race_id, post, tuple(captures))
    snaps = [race.snap_of(c) for c in race.captures]
    assert len(set(snaps)) == len(snaps), "every capture has its own snapshot"
    boards = [tuple(sorted(c.win.items())) for c in race.captures]
    assert len(set(boards)) == len(boards), "every capture has its own Win board"
    return race


# --- the simple race: captures fetched exactly at T-11, T-6 and every k, and a final board

SIMPLE_MINUTES = (11.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)


def simple_race(
    race_id: str, post: datetime, rng: np.random.Generator, *, final: bool = True, skip=()
) -> Race:
    ln = np.log(np.array(BASE)) + rng.normal(0.0, 0.15, len(BASE))
    ln6 = ln
    captures = []
    for m in SIMPLE_MINUTES:
        ln = ln + rng.normal(0.0, 0.05, len(BASE))
        if m == 6.0:
            ln6 = ln.copy()
        if m in skip:
            continue
        win = {h: round(max(float(np.exp(v)), 1.1), 1) for h, v in enumerate(ln, start=1)}
        captures.append(Capture(m, win))
    drift = 0.6 * (ln - ln6) + rng.normal(0.0, 0.04, len(BASE))
    if final:
        win = {h: round(max(float(np.exp(v)), 1.1), 1) for h, v in enumerate(ln + drift, 1)}
        captures.append(Capture(-1.0, win, final=True))
    return Race(race_id, post, tuple(captures))


def logged_races(day: date, venue: str, n: int, seed: int) -> list[Race]:
    rng = np.random.default_rng(seed)
    return [
        simple_race(f"jra:{day.isoformat()}:{venue}:{no:02d}", at(day, 1 + no, 25), rng)
        for no in range(1, n + 1)
    ]


def lodo_races() -> list[Race]:
    """Five scored development days and one without a final board, two races each; one race
    without captures at T-5 and T-4 (no update since T-6 there), one without T-3 and T-2.5."""
    rng = np.random.default_rng(1092)
    races = []
    for i, day in enumerate((*LODO_DAYS, NO_FINAL_DAY)):
        for no in (1, 2):
            skip = {(1, 2): (5.0, 4.0), (3, 1): (3.0, 2.5)}.get((i, no), ())
            races.append(
                simple_race(f"jra:{day.isoformat()}:TOK:{no:02d}", at(day, 2 + no, 10), rng,
                            final=day != NO_FINAL_DAY, skip=skip)
            )  # fmt: skip
    return races


def prior_of(races: list[Race], seed: int = 1050) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [
        (race.race_id, h, round(float(rng.normal(0.0, 0.05)), 4))
        for race in races
        for h in range(1, len(BASE) + 1)
    ]
    return pd.DataFrame(rows, columns=["race_id", "horse_no", "y_hat_t6"])


def panel_of(races: list[Race]) -> pd.DataFrame:
    return pd.concat([lp.race_panel(race.log()) for race in races], ignore_index=True)


def with_final(race: Race, win: dict | None) -> Race:
    """The race with its final board's Win prices replaced (None: no final board at all)."""
    kept = [c for c in race.captures if not c.final]
    if win is not None:
        kept.append(Capture(-1.0, win, final=True))
    return dataclasses.replace(race, captures=tuple(kept))


def reversed_final(race: Race) -> dict:
    final = final_capture(race).win
    horses = sorted(final)
    return {h: final[horses[-1 - i]] for i, h in enumerate(horses)}


# --------------------------------------------------------------------------- reading results


def missing(value) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def same(a, b, *, rel: float = 0.0, tol: float = 1e-12) -> bool:
    if missing(a) or missing(b):
        return missing(a) and missing(b)
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    try:
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=tol)
    except (TypeError, ValueError):
        return a == b


def k_key(k) -> float:
    return round(float(k), 3)


def at_k(panel: pd.DataFrame, k: float) -> dict[int, pd.Series]:
    mine = panel[np.isclose(panel["k"].astype(float), k)]
    out = {int(r["horse_no"]): r for _, r in mine.iterrows()}
    assert len(out) == len(mine), f"one row per runner at k={k}"
    return out


def keyed(frame: pd.DataFrame) -> dict[tuple, pd.Series]:
    out = {(str(r["race_id"]), int(r["horse_no"]), k_key(r["k"])): r for _, r in frame.iterrows()}
    assert len(out) == len(frame), "one row per race x runner x k"
    return out


def differing(a: dict, b: dict, columns, **kw) -> list:
    out = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out.append((key, "row"))
            continue
        out += [(key, c, a[key][c], b[key][c]) for c in columns
                if not same(a[key][c], b[key][c], **kw)]  # fmt: skip
    return out


def as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def bumped(row: dict) -> dict:
    """The row's prices moved unevenly by combination, so shares and ratios change too."""
    numbers = [int(part) for part in str(row["combination"]).split(",")]
    factor = 1.0 + 0.6 * (sum(numbers) % 4)
    new = dict(row)
    if row.get("odds") is not None:
        new["odds"] = round(row["odds"] * factor, 1)
    if row.get("odds_hi") is not None:
        new["odds_hi"] = round(row["odds_hi"] * factor, 1)
    return new


def fetched(row: dict) -> datetime:
    return datetime.fromisoformat(row["fetched_utc"])


# --------------------------------------------------------------------------- the board at k


def expected_rows(race: Race, k: float) -> dict[int, dict]:
    """The panel's rows at k derived from the fixture's schedule and prices."""
    board = board_capture(race, "WIN", k)
    t6, t11 = board_capture(race, "WIN", 6.0), board_capture(race, "WIN", 11.0)
    final = final_capture(race).win
    q_k, q_6, q_11 = ln_q(board.win), ln_q(t6.win), ln_q(t11.win)
    out = {}
    for h, odds in board.win.items():
        if odds is None:
            continue
        row = {"win_odds": odds, "page_age_min": board.clock() - k}
        row["y"] = math.nan if final.get(h) is None else math.log(final[h]) - math.log(odds)
        for name, ref, q_ref in (("t6", t6, q_6), ("t11", t11, q_11)):
            updated = board.clock() < ref.clock() - 1e-9  # a later page clock
            row[f"updated_{name}"] = updated
            row[f"move_{name}"] = q_k[h] - q_ref[h] if updated and h in q_ref else math.nan
        out[h] = row
    return out


def test_a_capture_fetched_after_post_minus_k_is_not_used():
    assert tuple(float(k) for k in lp.K_GRID) == GRID
    assert set(REQUIRED) <= set(lp.FEATURE_COLUMNS)
    post = at(DEV_B, 3, 5)
    race = rich_race("jra:2026-11-28:TOK:05", post)
    panel = lp.race_panel(race.log())
    for column in ("race_id", "race_date", "horse_no", "k", "y", *LABELS, *lp.FEATURE_COLUMNS):
        assert column in panel.columns, column
    assert {k_key(k) for k in panel["k"]} == set(GRID)
    assert set(panel["race_id"]) == {race.race_id}
    assert {as_date(d) for d in panel["race_date"]} == {DEV_B}

    # the board at k: the latest capture fetched by post - k, never one taken or clocked before
    # post - k but fetched after it; one fetched after T-3 is the board at T-2.5 (fetched by then)
    assert board_capture(race, "WIN", 2.5).fetch_min == pytest.approx(3.0 - 4 / 60)
    for k in GRID:
        rows, expected = at_k(panel, k), expected_rows(race, k)
        assert set(rows) == set(expected), k  # runner 8 is unpriced from T-3
        for h, want in expected.items():
            for column, value in want.items():
                got = rows[h][column]
                assert same(got, value, tol=1e-9), (k, h, column, got, value)

    # race-type labels: none guessed without a card
    assert set(panel["class_group"]) == {"unknown"} and set(panel["surface"]) == {"unknown"}
    carded = lp.race_panel(race.log(), card={"race_class": "C1", "surface": "turf"})
    assert set(carded["class_group"]) == {"c1"} and set(carded["surface"]) == {"turf"}

    # every price fetched after post - k, in every pool, leaves the rows at k as they are
    rows = race.rows()
    for k in GRID:
        t = post - timedelta(minutes=k)
        changed = [bumped(r) if fetched(r) > t else r for r in rows]
        assert changed != rows
        got = at_k(lp.race_panel(race.log(changed)), k)
        assert differing(got, at_k(panel, k), lp.FEATURE_COLUMNS) == [], k

    # the Place, Quinella and bracket boards at k are read, pool by pool: at T-4 the straddling
    # capture's Win page is on the board but its other pages (fetched after T-4) are not
    for k in (4.0, 2.5):
        for pool in CROSS_POOLS:
            capture = board_capture(race, pool, k)
            if k == 4.0:
                assert capture.fetch_min == pytest.approx(4.8)  # not the straddling capture
            snap = race.snap_of(capture)
            changed = [
                bumped(r) if r["pool"] == pool and r["snapshot_utc"] == snap else r for r in rows
            ]
            got = at_k(lp.race_panel(race.log(changed)), k)
            assert differing(got, at_k(panel, k), lp.FEATURE_COLUMNS) != [], (k, pool)


# --------------------------------------------------------------------------- no update vs zero


def plain(fetch_min: float, win: list[float], clock_min: float) -> Capture:
    return Capture(fetch_min, dict(enumerate(win, start=1)), pools=("WIN",), clock_min=clock_min)


P_11, P_62 = [3.0, 3.5, 5.0, 10.0, 20.0], [2.8, 3.6, 5.2, 9.5, 22.0]
P_FIN = [2.7, 3.7, 5.0, 9.9, 21.0]
S_11, S_62 = [2.0, 4.5, 6.0, 9.0, 15.0], [2.2, 4.0, 6.5, 8.0, 16.0]
S_45, S_20 = [2.6, 3.8, 6.5, 7.5, 14.0], [2.4, 3.9, 7.0, 7.0, 13.0]
S_FIN = [2.5, 3.7, 7.2, 6.8, 13.5]


def test_no_update_is_distinct_from_a_zero_move():
    def race(no: int, *captures: Capture, fin: list[float]) -> Race:
        post = at(DEV_B, 4, 0) + timedelta(minutes=30 * no)
        final = Capture(-1.0, dict(enumerate(fin, start=1)), pools=("WIN",), final=True)
        return Race(f"jra:2026-11-28:TOK:{no:02d}", post, (*captures, final))

    head = (plain(11.0, P_11, 11.4), plain(6.2, P_62, 6.5))
    races = {
        "P": race(1, *head, fin=P_FIN),  # nothing logged after T-6.2: the same capture at every k
        "Q": race(2, *head, plain(4.5, P_62, 6.5), fin=P_FIN),  # a new capture, page not updated
        "R": race(3, *head, plain(4.5, P_62, 4.9), fin=P_FIN),  # updated, every price the same
        "S": race(4, plain(11.0, S_11, 11.4), plain(6.2, S_62, 6.5), plain(4.5, S_45, 4.9),
                  plain(2.0, S_20, 2.4), fin=S_FIN),  # updated twice, prices moving
    }  # fmt: skip
    panels = {name: lp.race_panel(r.log()) for name, r in races.items()}

    def lnq(prices: list[float]) -> dict[int, float]:
        return ln_q(dict(enumerate(prices, start=1)))

    p_move_t11 = {h: lnq(P_62)[h] - lnq(P_11)[h] for h in range(1, 6)}
    for k in GRID:
        p, q, r, s = (at_k(panels[name], k) for name in "PQRS")
        for h in range(1, 6):
            for rows, clock in ((p, 6.5), (q, 6.5)):  # no update since T-6: not a zero move
                assert bool(rows[h]["updated_t6"]) is False, (k, h)
                assert missing(rows[h]["move_t6"]), (k, h, rows[h]["move_t6"])
                assert bool(rows[h]["updated_t11"]) is True, (k, h)
                assert rows[h]["move_t11"] == pytest.approx(p_move_t11[h], abs=1e-12), (k, h)
                assert rows[h]["page_age_min"] == pytest.approx(clock - k, abs=1e-9), (k, h)
            if k >= 5.0:  # R's T-4.5 capture is not yet fetched: its board is the T-6 board
                assert bool(r[h]["updated_t6"]) is False and missing(r[h]["move_t6"]), (k, h)
            else:  # an updated page whose prices did not move: a zero move, and updated
                assert bool(r[h]["updated_t6"]) is True, (k, h)
                assert r[h]["move_t6"] == pytest.approx(0.0, abs=1e-12), (k, h)
                assert r[h]["page_age_min"] == pytest.approx(4.9 - k, abs=1e-9), (k, h)
            assert r[h]["move_t11"] == pytest.approx(p_move_t11[h], abs=1e-12), (k, h)

            board = S_62 if k >= 5.0 else S_45 if k >= 2.5 else S_20
            want_t11 = lnq(board)[h] - lnq(S_11)[h]
            assert s[h]["move_t11"] == pytest.approx(want_t11, abs=1e-12), (k, h)
            if k >= 5.0:
                assert bool(s[h]["updated_t6"]) is False and missing(s[h]["move_t6"]), (k, h)
            else:
                want_t6 = lnq(board)[h] - lnq(S_62)[h]
                assert bool(s[h]["updated_t6"]) is True, (k, h)
                assert s[h]["move_t6"] == pytest.approx(want_t6, abs=1e-12), (k, h)
    # runner 3's S price is 6.5 at T-6.2 and T-4.5, yet its share moved: the move is on shares
    assert at_k(panels["S"], 4.0)[3]["move_t6"] != pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- the live inputs


def write_log(folder: Path, races: list[Race], *, until: datetime | None = None) -> None:
    """The races' captures as one venue's log (one gzip member per capture, in snapshot order),
    keeping only the captures whose every row was fetched by `until`, and the post-time sidecar."""
    venue = races[0].venue
    captures = sorted(
        (race.capture_rows(c) for race in races for c in race.captures),
        key=lambda rows: datetime.fromisoformat(rows[0]["snapshot_utc"]),
    )
    log = folder / f"{venue}.jsonl.gz"
    for rows in captures:
        if until is None or max(fetched(r) for r in rows) <= until:
            odds_log.append_capture(log, rows)
    posts = {race.no: race.post for race in races}
    odds_log.write_post_times(folder / f"{venue}.races.json", posts, at(races[0].day, 0, 0))


def write_card(data: Path, races: list[Race]) -> None:
    """HKTrack's stored card for the meeting (post_time_local in Tokyo time), no sidecar."""
    race = races[0]
    card = data / "processed" / "jra" / "upcoming" / f"jra_{race.day.isoformat()}_{race.venue}"
    card.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "race_no": [r.no for r in races],
            "post_time_local": [r.post.astimezone(JST).isoformat() for r in races],
        }),
        card / "races.parquet",
    )  # fmt: skip


def lag_file(data: Path) -> None:
    """The private JRA-VAN lag file the live paths read (#791), as a real data dir has it."""
    target = data / "reports" / "jravan-board-lag.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"lag_s": 165, "post_close_min": 5}), encoding="utf-8")


def history_panel(folder: Path, race: Race) -> pd.DataFrame:
    rows = [r for r in odds_log.read_rows(folder / f"{race.venue}.jsonl.gz")
            if r.get("race_id") == race.race_id]  # fmt: skip
    log = lw.RaceLog(race_id=race.race_id, race_date=race.day, post_utc=race.post,
                     rows=pd.DataFrame(rows))  # fmt: skip
    return lp.race_panel(log)


def test_live_features_match_history_on_the_same_logs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    lag_file(data)
    monkeypatch.setenv(DATA_VAR, str(data))
    races = [
        rich_race("jra:2026-11-28:TOK:01", at(DEV_B, 3, 5)),
        rich_race("jra:2026-11-28:TOK:02", at(DEV_B, 3, 40), shift=0.7),
    ]
    day_logs = data / "odds_snapshots" / "jra" / DEV_B.isoformat()
    write_log(day_logs, races)
    for race in races:
        history = history_panel(day_logs, race)
        for k in GRID:
            want = at_k(history, k)
            assert want, (race.race_id, k)
            # the day's whole log, read after the race
            live = lp.late_inputs_live(day_logs, race.race_id, k)
            assert set(live["race_id"]) == {race.race_id}
            assert {k_key(v) for v in live["k"]} == {k_key(k)}
            got = at_k(live, k)
            assert differing(got, want, lp.FEATURE_COLUMNS) == [], (race.race_id, k)
            # the log as it stood 30 s after post - k: the late captures of k are already in it
            t = race.post - timedelta(minutes=k)
            partial = tmp_path / "live" / f"{race.no}-{k}"
            write_log(partial, races, until=t + timedelta(seconds=30))
            got = at_k(lp.late_inputs_live(partial, race.race_id, k), k)
            assert differing(got, want, lp.FEATURE_COLUMNS) == [], (race.race_id, k, "partial")


# --------------------------------------------------------------------------- the late forecast


def predictions_by_key(result) -> dict[tuple, pd.Series]:
    preds = result.predictions
    for column in ("race_id", "race_date", "horse_no", "k", "y", "y_hat"):
        assert column in preds.columns, column
    return keyed(preds)


def day_of(key: tuple) -> date:
    return date.fromisoformat(key[0].split(":")[1])


def test_late_forecast_is_cross_fitted_leaving_one_day_out():
    races = lodo_races()
    prior = prior_of(races)
    panel = panel_of(races)
    base = predictions_by_key(lp.nowcast_late(panel, prior=prior))
    assert set(base) == set(keyed(panel))  # every panel row is predicted
    for key, row in base.items():  # every day has other days to train on, the no-final day too
        assert np.isfinite(float(row["y_hat"])), key
    assert any(missing(row["y"]) for key, row in base.items() if day_of(key) == NO_FINAL_DAY)

    held_out = LODO_DAYS[1]
    swapped = [with_final(r, reversed_final(r)) if r.day == held_out else r for r in races]
    dropped = [with_final(r, None) if r.day == held_out else r for r in races]
    for variant in (swapped, dropped):
        got = predictions_by_key(lp.nowcast_late(panel_of(variant), prior=prior))
        assert set(got) == set(base)
        own = [key for key in base if day_of(key) == held_out]
        assert own
        # the day's own targets changed (or are gone) ...
        assert any(not same(got[key]["y"], base[key]["y"], tol=1e-9) for key in own)
        # ... and its predictions did not move: they were fitted on the other days only
        for key in own:
            assert same(got[key]["y_hat"], base[key]["y_hat"], tol=1e-9), key
        # the other days' fits did read this day's targets
        others = [key for key in base if day_of(key) != held_out]
        shift = max(abs(float(got[key]["y_hat"]) - float(base[key]["y_hat"])) for key in others)
        assert shift > 1e-6


def rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def test_the_late_forecast_is_scored_against_the_random_walk_and_the_carried_t6_forecast():
    races = lodo_races()
    prior = prior_of(races)
    prior_at = {(r.race_id, int(r.horse_no)): float(r.y_hat_t6) for r in prior.itertuples()}
    result = lp.nowcast_late(panel_of(races), prior=prior)
    preds = predictions_by_key(result)
    scores = {k_key(r["k"]): r for _, r in result.scores.iterrows()}
    assert set(scores) == set(GRID)
    for k in GRID:
        late, walk, carry, days, ids = [], [], [], set(), set()
        for race in races:
            final, board = final_capture(race), board_capture(race, "WIN", k)
            t6 = board_capture(race, "WIN", 6.0)
            for h, odds in board.win.items():
                key = (race.race_id, h, k_key(k))
                if final is None:  # predicted, never scored
                    assert missing(preds[key]["y"]), key
                    continue
                y = math.log(final.win[h]) - math.log(odds)
                assert float(preds[key]["y"]) == pytest.approx(y, abs=1e-9), key
                late.append(y - float(preds[key]["y_hat"]))
                walk.append(y)
                carried = math.log(t6.win[h]) + prior_at[(race.race_id, h)] - math.log(odds)
                carry.append(y - carried)
                days.add(race.day)
                ids.add(race.race_id)
        row = scores[k_key(k)]
        assert (int(row["n_days"]), int(row["n_races"])) == (len(days), len(ids)) == (5, 10), k
        assert float(row["rmse_late"]) == pytest.approx(rms(late), rel=1e-9), k
        assert float(row["rmse_rw"]) == pytest.approx(rms(walk), rel=1e-9), k
        assert float(row["rmse_carry"]) == pytest.approx(rms(carry), rel=1e-9), k

    # the T-6 forecast is the prior offset: one runner's prior moves its late forecast at every k
    target = (races[0].race_id, 3)
    nudged = prior.copy()
    mask = (nudged["race_id"] == target[0]) & (nudged["horse_no"] == target[1])
    nudged.loc[mask, "y_hat_t6"] += 0.25
    moved = predictions_by_key(lp.nowcast_late(panel_of(races), prior=nudged))
    for k in GRID:
        key = (*target, k_key(k))
        assert not same(moved[key]["y_hat"], preds[key]["y_hat"], tol=1e-6), key


# --------------------------------------------------------------------------- the build


class Forbidden(BaseException):
    """A guarded read was made. A BaseException, so no `except Exception` hides it."""


def temp_registry(root: Path) -> Registry:
    return Registry(root / "registry" / "japan.jsonl", holdout_log=root / "holdout_log.jsonl")


def frozen_registry(root: Path) -> Registry:
    registry = temp_registry(root)
    registry.freeze_family(lp.FAMILY_ID, lp.family_spec())
    return registry


def guard(mp: pytest.MonkeyPatch) -> dict[str, list]:
    """Never open the holdout; keep any registry summary out of the repository."""
    calls: dict[str, list] = {"holdout_open": []}

    def no_open(*args, **kwargs):
        calls["holdout_open"].append(args)
        raise Forbidden("LockedHoldout.open was called")

    mp.setattr(holdout.LockedHoldout, "open", no_open)
    real_summary = registry_module.write_summary

    def kept_out(registry, directory):
        if not reports.is_inside(Path(directory), REPO_ROOT):
            real_summary(registry, directory)

    mp.setattr(registry_module, "write_summary", kept_out)
    mp.setattr(lp, "write_summary", kept_out, raising=False)
    mp.setattr(lp, "write_committed_summary", lambda *a, **k: None, raising=False)
    return calls


def forbid(mp: pytest.MonkeyPatch, needle: str) -> list[str]:
    """Raise on any open, listing or log read of a path containing `needle`."""
    touched: list[str] = []

    def check(name: str, values) -> None:
        for value in values:
            if isinstance(value, (str, Path)) and needle in str(value):
                touched.append(f"{name}({value})")
                raise Forbidden(f"{name} touched {value}")

    def wrap(module, name):
        real = getattr(module, name)

        def spy(*args, **kwargs):
            check(name, [*args, *kwargs.values()])
            return real(*args, **kwargs)

        mp.setattr(module, name, spy)

    for module, name in (
        (builtins, "open"),
        (io, "open"),
        (gzip, "open"),
        (odds_log, "iter_members"),
        (odds_log, "read_rows"),
        (odds_log, "read_post_times"),
        (pq, "read_table"),
        (pd, "read_parquet"),
    ):
        wrap(module, name)
    for name in ("open", "read_text", "read_bytes", "glob", "rglob", "iterdir"):
        wrap(pathlib.Path, name)
    for name in ("iter_members", "read_rows", "read_post_times", "read_table", "read_parquet"):
        if hasattr(lp, name):
            wrap(lp, name)
    return touched


def write_days(data: Path, plan: dict[date, tuple[str, int, bool]]) -> dict[date, list[Race]]:
    """Per day (venue, races, sidecar): the day's log; without a sidecar, HKTrack's stored card."""
    out = {}
    for day, (venue, n, sidecar) in plan.items():
        races = logged_races(day, venue, n, seed=day.toordinal())
        folder = data / "odds_snapshots" / "jra" / day.isoformat()
        write_log(folder, races)
        if not sidecar:
            (folder / f"{venue}.races.json").unlink()
            write_card(data, races)
        out[day] = races
    lag_file(data)
    return out


def exported_dates(exported: pd.DataFrame) -> set[date]:
    return {as_date(d) for d in exported["race_date"]}


def check_exports(exported: pd.DataFrame, races: list[Race]) -> None:
    """The exports hold the panel of `races` (as `race_panel` gives it on the same rows) and the
    leave-one-day-out forecast of that panel (no #1050 forecast exists: prior 0)."""
    for column in ("race_id", "race_date", "horse_no", "k", "y", "y_hat", *lp.FEATURE_COLUMNS):
        assert column in exported.columns, column
    panel = panel_of(races)
    got, want = keyed(exported), keyed(panel)
    assert set(got) == set(want)
    columns = ("y", *lp.FEATURE_COLUMNS)
    assert differing(got, want, columns, rel=1e-6, tol=1e-9) == []
    forecast = predictions_by_key(lp.nowcast_late(panel))
    assert differing(got, forecast, ("y_hat",), rel=1e-6, tol=1e-9) == []


def test_holdout_days_are_dropped_before_any_file_opens(tmp_path, monkeypatch):
    assert not holdout.is_holdout_day("japan", DEV_A)  # the days are asked, not assumed
    assert not holdout.is_holdout_day("japan", DEV_B)
    assert holdout.is_holdout_day("japan", HELD)
    data = tmp_path / "data"
    write_days(data, {DEV_A: ("KYO", 1, False), DEV_B: ("TOK", 2, True), HELD: ("TOK", 2, True)})
    assert (data / "odds_snapshots" / "jra" / HELD.isoformat() / "TOK.jsonl.gz").is_file()
    monkeypatch.setenv(DATA_VAR, str(data))
    calls = guard(monkeypatch)
    registry = frozen_registry(tmp_path / "reg")
    report = tmp_path / "out" / "late-panel-japan.md"
    touched = forbid(monkeypatch, HELD.isoformat())

    result = lp.build(registry=registry, report_path=report)
    assert touched == [] and calls["holdout_open"] == []
    assert tuple(result.days) == (DEV_A, DEV_B)

    # a holdout day named by the caller is dropped by its name too
    again = lp.build(registry=registry, report_path=report, days=[DEV_B, HELD])
    assert touched == [] and calls["holdout_open"] == []
    assert tuple(again.days) == (DEV_B,)
    exported = lp.read_exports()
    assert touched == []
    assert exported_dates(exported) == {DEV_A, DEV_B}
    assert not any(HELD.isoformat() in str(rid) for rid in exported["race_id"])

    monkeypatch.undo()
    assert HELD.isoformat() not in Path(result.report_path).read_text(encoding="utf-8")
    records = registry.records(lp.FAMILY_ID)
    assert len(records) == 2
    for record in records:
        assert record.holdout_open is None
        assert HELD.isoformat() not in json.dumps(record.params, default=str)


def test_the_build_refuses_before_the_family_is_frozen(tmp_path, monkeypatch):
    assert isinstance(lp.FAMILY_ID, str) and lp.FAMILY_ID.startswith("japan-")
    spec = lp.family_spec()
    assert json.loads(json.dumps(spec)) == spec
    data = tmp_path / "data"
    write_days(data, {DEV_B: ("TOK", 2, True)})
    monkeypatch.setenv(DATA_VAR, str(data))
    guard(monkeypatch)
    report = tmp_path / "out" / "late-panel-japan.md"
    unfrozen = temp_registry(tmp_path / "none")
    other = temp_registry(tmp_path / "other")
    other.freeze_family(lp.FAMILY_ID, {"k_grid": [6, 3]})  # another spec
    with pytest.MonkeyPatch.context() as mp:
        touched = forbid(mp, str(data))
        for registry in (unfrozen, other):
            with pytest.raises(lp.FamilyNotFrozen):
                lp.build(registry=registry, report_path=report)
            assert registry.records(lp.FAMILY_ID) == []
        assert touched == []
    assert not report.exists()
    assert not (data / "features" / "japan" / "late_panel").exists()


def test_the_build_exports_the_panel_and_its_forecast_outside_the_tree(tmp_path, monkeypatch):
    data = tmp_path / "data"
    plan = {DEV_A: ("KYO", 1, False), DEV_C: ("KYO", 1, True), DEV_B: ("TOK", 2, True)}
    races = write_days(data, plan)
    monkeypatch.setenv(DATA_VAR, str(data))
    guard(monkeypatch)

    # the running report is private: a path inside the repository is refused, nothing written
    inside = REPO_ROOT / "docs" / "experiments" / f"late-panel-{uuid.uuid4().hex[:12]}.md"
    try:
        with pytest.raises((reports.LicensedOutputInRepo, paths.DataDirInsideRepo)):
            lp.build(registry=frozen_registry(tmp_path / "refused"), report_path=inside)
        assert not inside.exists()
    finally:
        inside.unlink(missing_ok=True)

    registry = frozen_registry(tmp_path / "reg")
    result = lp.build(registry=registry)  # no store, no results: every day kept for its y
    assert tuple(result.days) == (DEV_A, DEV_C, DEV_B)
    report = Path(result.report_path)
    assert report.is_file()
    assert reports.is_inside(report, data / "reports")

    out_dir = data / "features" / "japan" / "late_panel"
    assert any(p.is_file() for p in out_dir.rglob("*"))
    exported = lp.read_exports()
    assert exported_dates(exported) == set(plan)
    check_exports(exported, [race for day in plan for race in races[day]])
    assert not exported["y"].isna().any()  # every logged race has its final board here

    records = registry.records(lp.FAMILY_ID)
    assert len(records) == 1
    assert records[0].ticket == 1092 and records[0].family_id == lp.FAMILY_ID


def test_days_new_reads_only_the_days_not_yet_exported_and_appends_the_report(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    races = write_days(data, {DEV_A: ("KYO", 2, True)})
    monkeypatch.setenv(DATA_VAR, str(data))
    guard(monkeypatch)
    registry = frozen_registry(tmp_path / "reg")
    report = tmp_path / "out" / "late-panel-japan.md"

    first = lp.build(registry=registry, days="new", report_path=report)
    assert tuple(first.days) == (DEV_A,)
    text = report.read_text(encoding="utf-8")
    before = keyed(lp.read_exports())

    races |= write_days(data, {DEV_C: ("KYO", 1, True), DEV_B: ("TOK", 2, True)})
    with pytest.MonkeyPatch.context() as mp:
        touched = forbid(mp, str(data / "odds_snapshots" / "jra" / DEV_A.isoformat()))
        second = lp.build(registry=registry, days="new", report_path=report)
        assert touched == []
    assert tuple(second.days) == (DEV_C, DEV_B)

    exported = lp.read_exports()
    assert exported_dates(exported) == {DEV_A, DEV_C, DEV_B}
    after = keyed(exported)
    old = {key: row for key, row in after.items() if day_of(key) == DEV_A}
    assert set(old) == set(before)
    assert differing(old, before, ("y", *lp.FEATURE_COLUMNS), rel=1e-6, tol=1e-9) == []
    # the forecast is refitted over every day, the earlier one included
    check_exports(exported, [race for day in (DEV_A, DEV_C, DEV_B) for race in races[day]])

    grown = report.read_text(encoding="utf-8")
    assert grown.startswith(text) and len(grown) > len(text)  # appended, never rewritten
    assert len(registry.records(lp.FAMILY_ID)) == 2


def test_the_cli_has_late_panel_freeze_and_build_with_days():
    from horsetrack.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["japan", "late-panel", "--help"])
    assert result.exit_code == 0, result.output
    # Typer colours the help under CI (GITHUB_ACTIONS, FORCE_COLOR): read it without the escapes.
    plain_text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)
    names = set(re.findall(r"(?m)^\W*([a-z][a-z0-9-]*)\s", plain_text))
    assert {"freeze", "build"} <= names, plain_text
    result = runner.invoke(app, ["japan", "late-panel", "build", "--help"])
    assert result.exit_code == 0, result.output
    assert "--days" in re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)
