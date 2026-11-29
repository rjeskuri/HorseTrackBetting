"""Ticket #796: the live nowcast, its cells under T-6 fitted from our own logged days.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_folds` (#794), its new
`live_fit`, and the command `horsetrack japan nowcast-fit --live`. Contract pinned here:

- `live_fit(history_stats, logged_days, *, logged_ages=(3, 2), bands, prior_n) -> NowcastV0`.
  `history_stats` maps an ISO day to its `DayStats` (#794's `day_stats` of a JRA-VAN day file);
  `logged_days` is a sequence of (date, venue) meetings, each read from
  `odds_snapshots/jra/<date>/<VENUE>.jsonl.gz` with the post times of
  `board.snapshot.post_times_for` (the `<VENUE>.races.json` sidecar, else HKTrack's stored card:
  2026-11-21 and 2026-11-22 have only the card). The fit's grid minutes are {11, 6} and the
  logged ages. Its cells and sigma0 are `NowcastV0.fit`'s maths (mu = n ybar / (n + prior_n),
  sigma^2 = (sum (y - ybar)^2 + prior_n sigma0^2) / (n + prior_n), sigma0 the population SD per
  (pool, age)), each (pool, age) from one source only:
  - WIN and PLACE at ages 11 and 6: the history days' sums, every day of `history_stats`;
  - WIN, PLACE, QUINELLA, QUINELLA_PLACE and BRACKET_QUINELLA at each logged age, and
    QUINELLA_PLACE at 11 and 6 too: the logged meetings alone, y = ln O_final - ln O_age on the
    low figure, band = the number of `bands` cut points at or below O_age.
  A pool the logs never price (BRACKET_QUINELLA before #800) has no cell and does not refuse the
  fit. QUINELLA and BRACKET_QUINELLA at 11 and 6 are not pinned.
- A logged board's age is post minus its page clock (`source_update_utc`): the age-k board of a
  race is, among the rows captured before the post whose page clock is at or before post - k min,
  each combination's latest by availability (`fetched_utc`, else `snapshot_utc`: HKTrack's logs of
  2026-11-21 and 2026-11-22 have no fetch time). So a capture fetched at T-1.5 whose page reads
  T-3 is an age-3 example. The final price is the combination's final capture (no page clock,
  最終オッズ), split captures (WIN+PLACE, QUINELLA 1 s on, Wide 2 s on) included.
- A holdout meeting given to `live_fit` raises `models.v0.nowcast.HoldoutDayError` before its log
  or sidecar is opened (D14).
- A projection by the odds ladder (`board.shadow_feed._projector`) from an age between grid ages is
  linear in the age between the two neighbouring cells: from age 4, mu(4) = mu(3) + (mu(6) -
  mu(3)) / 3, with the 6 cell from the history and the 3 cell from the logs.
- `horsetrack japan nowcast-fit --live`: history from the development JRA-VAN day files under the
  lag file (as `--folds` reads them), logged days from every development day folder under
  `odds_snapshots/jra/` (holdout days dropped by folder name, never opened), nowcast_v0.yaml's bands
  and prior_n. Writes the fit and a JSON manifest under `$HORSETRACK_DATA_DIR/models/japan/v0/`
  (`write_report`, D21) and points `current.json`'s "nowcast" at the fit, every other entry kept
  and the previous "nowcast" value kept as `current.json`'s "previous_nowcast". The manifest holds
  `fit_id` and `cell_sources`: {"<POOL>:<age>": "<source>: <n> days"} for every (pool, age) of
  the fit, source "jravan" or "logged", n the days that gave that (pool, age) a pair (so 'WIN:2'
  over three logged days reads 'logged: 3 days'). One registry record per fit (family
  `japan-v0-nowcast-live-v1`, its spec frozen, `params["fit_id"]`, "jravan" among its sources): a
  refit on a new logged day is a new record and moves the pointer, the replaced fit becoming
  `previous_nowcast`; an unchanged rerun appends nothing and keeps the rollback target.

Every log, card and day file is synthetic and written under tmp_path (D21). Expected cells are
derived here from the synthetic prices by the rules above, never read back from the module.
"""

from __future__ import annotations

import builtins
import gzip
import importlib
import io
import json
import math
import os
import pathlib
import re
import sys
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core import config, env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board import shadow_feed, snapshot
from horsetrack.countries.japan.board.snapshot import load_decision_grid
from horsetrack.countries.japan.logger.compact import SCHEMA
from horsetrack.countries.japan.models.v0.calibration import WinCalibration
from horsetrack.countries.japan.models.v0.loader import load_shadow_models
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, HoldoutDayError, NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit

MODULE = "horsetrack.countries.japan.models.v0.nowcast_folds"
COUNTRY = "japan"
FAMILY_ID = "japan-v0-nowcast-live-v1"
UTC = timezone.utc
JST = timezone(timedelta(hours=9))
WIN, PLACE, QUINELLA, WIDE, BQ = "WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "BRACKET_QUINELLA"
LOGGED_POOLS = (WIN, PLACE, QUINELLA, WIDE, BQ)
HISTORY_POOLS = (WIN, PLACE)
HISTORY_AGES = (11, 6)
LOGGED_AGES = (3, 2)
UNPINNED = {(p, a) for p in (QUINELLA, BQ) for a in HISTORY_AGES}
FINAL = "最終オッズ"
POOL_ROW = "__pool__"
LAG = snapshot.BoardLag(lag_s=75, post_close_min=2)
OLD_ID = "c0ffee796a01"

RACES = {1: 6, 2: 5}  # race_no: runners (one runner per bracket)
WIN_BASE = (1.6, 3.4, 6.8, 14.0, 30.0, 75.0)  # spans the bands of nowcast_v0.yaml

# Logged captures: page clocks on whole minutes before the post (JRA prints 'HH時MM分現在'), each
# page fetched 25 s after its clock; the final capture 2 minutes after the post. Read by fetch time
# instead, the board at post - k would be the capture of the clock before k.
CLOCKS = (12, 11, 6, 4, 3, 2, 1)
FETCH_LAG_S = 25
DEFAULT_SCHEDULE = tuple((c, c - FETCH_LAG_S / 60.0) for c in CLOCKS)  # (clock, fetch) minutes
FINAL_AFTER = 2.0

# Logged development meetings: log format ('hktrack': no fetched_utc or page_state; 'logger'),
# where the post times come from, the day's drift, whether Bracket quinella is priced (#800's fix
# reaches only later logs), and whether a round is split into one capture per page (HKTrack).
LOGGED = {
    (date(2026, 11, 21), "KYO"): {"fmt": "hktrack", "posts": "card", "drift": 0.25, "bq": False},
    (date(2026, 11, 22), "TOK"): {
        "fmt": "hktrack",
        "posts": "card",
        "drift": -0.15,
        "bq": False,
        "split": True,
    },
    (date(2026, 11, 28), "KYO"): {"fmt": "logger", "posts": "sidecar", "drift": 0.35, "bq": False},
    (date(2026, 11, 28), "TOK"): {"fmt": "logger", "posts": "sidecar", "drift": -0.4, "bq": False},
    (date(2026, 11, 30), "KYO"): {"fmt": "logger", "posts": "sidecar", "drift": -0.3, "bq": True},
}
FIRST_LOGGED = tuple(m for m in LOGGED if m[0] < date(2026, 11, 30))  # all but the later day
LATER_DAY = (date(2026, 11, 30), "KYO")
# Holdout meetings under the real rule: one a valid log with a sharp drift, one not a log at all
HELD_LOGGED = {
    (date(2026, 11, 29), "KYO"): {"fmt": "logger", "posts": "sidecar", "drift": 3.0, "bq": True},
}
HELD_GARBAGE = (date(2026, 12, 1), "TOK")

# JRA-VAN history days (reform era, development): day -> drift scale; stamps in minutes to post
HISTORY = {date(2019, 3, 3): 0.9, date(2021, 6, 13): -1.1, date(2024, 10, 20): 1.6}
HIST_STAMPS = (12.0, 11.0, 7.0, 6.0, 5.0, 3.0)
HIST_FINAL = -1.0
HELD_HISTORY = date(2026, 11, 29)


# ---------------------------------------------------------------- synthetic prices


def post_of(day: date, race_no: int) -> datetime:
    return datetime(day.year, day.month, day.day, 1, 0, tzinfo=UTC) + timedelta(
        minutes=35 * race_no
    )


def combos(pool: str, runners: int) -> list[tuple[int, ...]]:
    if pool in (WIN, PLACE):
        return [(h,) for h in range(1, runners + 1)]
    return [(a, b) for a in range(1, runners + 1) for b in range(a + 1, runners + 1)]


POOL_SALT = {WIN: 0, PLACE: 1, QUINELLA: 2, WIDE: 3, BQ: 4}


def base_price(pool: str, race_no: int, combo: tuple[int, ...]) -> float:
    w = [WIN_BASE[r - 1] * (1.0 + 0.03 * race_no) for r in combo]
    if pool == WIN:
        return w[0]
    if pool == PLACE:
        return 1.0 + (w[0] - 1.0) / 3.2
    if pool == QUINELLA:
        return w[0] * w[1] / 1.6
    if pool == WIDE:
        return 1.0 + w[0] * w[1] / 5.0
    return 1.0 + w[0] * w[1] / 1.9  # BRACKET_QUINELLA (one runner per bracket)


def logged_odds(meeting, race_no: int, pool: str, combo, clock: float, drift: float) -> float:
    """The low figure of a combination on the page whose clock reads `clock` minutes before the
    post (-FINAL_AFTER: the final)."""
    day, venue = meeting
    seed = (
        sum((i + 3) * r * 7 for i, r in enumerate(combo))
        + race_no * 3
        + day.toordinal()
        + POOL_SALT[pool] * 5
        + ord(venue[0])
    )
    phase = (seed % 9 - 4) / 4.0
    progress = (13.0 - clock) / 15.0
    wobble = 0.015 * ((seed + round(clock * 10) * 3) % 7 - 3)
    price = base_price(pool, race_no, combo) * math.exp(drift * (0.6 + phase) * progress + wobble)
    return round(max(1.05, price), 4)


def high_of(pool: str, lo: float) -> float | None:
    if pool == PLACE:
        return round(lo * 1.3 + 0.1, 4)
    if pool == WIDE:
        return round(lo * 1.25 + 0.1, 4)
    return None


def pools_of(spec: dict) -> tuple[str, ...]:
    return LOGGED_POOLS if spec.get("bq") else (WIN, PLACE, QUINELLA, WIDE)


def time_text(at: datetime) -> str:
    local = at.astimezone(JST)
    return f"{local.hour}時{local.minute:02d}分現在"


def capture_rows(meeting, spec, race_no: int, clock: float | None, snap: datetime) -> list[dict]:
    """One capture of a race: every priced pool's rows; clock None is the final capture."""
    day, venue = meeting
    race_id = f"jra:{day.isoformat()}:{venue}:{race_no:02d}"
    post = post_of(day, race_no)
    final = clock is None
    page_clock = None if final else post - timedelta(minutes=clock)
    rows = []
    for pool in pools_of(spec):
        for combo in combos(pool, RACES[race_no]):
            lo = logged_odds(
                meeting, race_no, pool, combo, -FINAL_AFTER if final else clock, spec["drift"]
            )
            row = {
                "snapshot_utc": snap.isoformat(),
                "race_id": race_id,
                "pool": pool,
                "combination": ",".join(str(r) for r in combo),
                "odds": lo,
                "status_raw": FINAL if final else time_text(page_clock),
                "source_update_utc": None if final else page_clock.isoformat(),
            }
            hi = high_of(pool, lo)
            if hi is not None:
                row["odds_hi"] = hi
            rows.append(row)
    if final:  # totals print only once sales close (#802); BQ's are all the old logs had (#800)
        for pool in (WIN, PLACE, QUINELLA, WIDE, BQ):
            rows.append(
                {
                    "snapshot_utc": snap.isoformat(),
                    "race_id": race_id,
                    "pool": pool,
                    "combination": POOL_ROW,
                    "odds": None,
                    "status_raw": None,
                    "source_update_utc": None,
                    "investment": 1_000_000.0 + POOL_SALT[pool],
                }
            )
    if spec["fmt"] == "logger":
        for row in rows:
            row["fetched_utc"] = snap.isoformat()
            row["page_state"] = FINAL if final else "発売中"
    return rows


SPLIT_GROUPS = ((WIN, PLACE), (QUINELLA,), (WIDE,), (BQ,))


def write_meeting(meeting, spec, schedule=DEFAULT_SCHEDULE) -> Path:
    """The meeting's log and its post times (sidecar or HKTrack card); returns the log path."""
    day, venue = meeting
    log = paths.odds_snapshot_path("jra", day.isoformat(), venue)
    captures = []
    for race_no in RACES:
        post = post_of(day, race_no)
        for clock, fetch in schedule:
            captures.append((post - timedelta(minutes=fetch), race_no, clock))
        captures.append((post + timedelta(minutes=FINAL_AFTER), race_no, None))
    for snap, race_no, clock in sorted(captures, key=lambda c: (c[0], c[1])):
        rows = capture_rows(meeting, spec, race_no, clock, snap)
        if not spec.get("split"):
            odds_log.append_capture(log, rows)
            continue
        for offset, group in enumerate(SPLIT_GROUPS):
            at = (snap + timedelta(seconds=offset)).isoformat()
            part = [{**r, "snapshot_utc": at} for r in rows if r["pool"] in group]
            odds_log.append_capture(log, part)
    posts = {no: post_of(day, no) for no in RACES}
    if spec["posts"] == "sidecar":
        updated = post_of(day, 1) - timedelta(hours=1)
        odds_log.write_post_times(log.with_name(f"{venue}.races.json"), posts, updated)
    else:
        card = (
            paths.processed_dir("jra") / "upcoming" / f"jra_{day.isoformat()}_{venue}"
        ) / "races.parquet"
        card.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "race_no": pa.array(list(posts), pa.int64()),
                "post_time_local": [posts[no].astimezone(JST).isoformat() for no in posts],
            }
        )
        pq.write_table(table, card)
    return log


def write_logged(meetings, *, held: bool = False) -> None:
    for meeting in meetings:
        write_meeting(meeting, LOGGED[meeting])
    if held:
        for meeting, spec in HELD_LOGGED.items():
            write_meeting(meeting, spec)
        garbage = paths.odds_snapshot_path("jra", HELD_GARBAGE[0].isoformat(), HELD_GARBAGE[1])
        garbage.parent.mkdir(parents=True, exist_ok=True)
        garbage.write_bytes(b"a locked holdout day, not a log\n")


# ---------------------------------------------------------------- expected logged examples


def board_clock(schedule, age: int) -> float:
    """The page clock of the age-k board: among captures whose clock is at or before post - k
    (clock >= k minutes) the one fetched last (fewest minutes before the post)."""
    return min((fetch, clock) for clock, fetch in schedule if clock >= age)[1]


def fetch_clock(schedule, age: int) -> float:
    """What a fetch-time reading would take at post - k: the last capture fetched by then."""
    return min((fetch, clock) for clock, fetch in schedule if fetch >= age)[1]


def logged_ages_of(pool: str, logged_ages) -> tuple[int, ...]:
    return (*HISTORY_AGES, *logged_ages) if pool == WIDE else tuple(logged_ages)


def logged_quads(meetings, *, logged_ages=LOGGED_AGES, schedule=DEFAULT_SCHEDULE, read=None):
    """(pool, age, odds_t, odds_final, day) of every combination of the meetings' logs."""
    read = read or board_clock
    out = []
    for meeting in meetings:
        spec = {**LOGGED, **HELD_LOGGED}[meeting]
        for race_no, runners in RACES.items():
            for pool in pools_of(spec):
                for combo in combos(pool, runners):
                    final = logged_odds(meeting, race_no, pool, combo, -FINAL_AFTER, spec["drift"])
                    for age in logged_ages_of(pool, logged_ages):
                        clock = read(schedule, age)
                        at = logged_odds(meeting, race_no, pool, combo, clock, spec["drift"])
                        out.append((pool, age, at, final, meeting[0].isoformat()))
    return out


# ---------------------------------------------------------------- history (JRA-VAN) side


def hist_odds(day: date, scale: float, race_no: int, runner: int, minutes: float) -> float:
    phase = ((runner * 7 + race_no * 3 + day.toordinal()) % 11 - 5) / 5.0
    progress = (13.0 - minutes) / 14.0
    wobble = 0.02 * ((runner * 13 + round(minutes * 10) * 3 + race_no) % 7 - 3)
    base = WIN_BASE[runner - 1] * (1.0 + 0.03 * race_no)
    return round(max(1.05, base * math.exp(0.3 * scale * phase * progress + wobble)), 4)


def hist_place(win: float) -> tuple[float, float]:
    lo = round(1.0 + (win - 1.0) / 3.2, 4)
    return lo, round(lo * 1.4 + 0.1, 4)


def history_quads(days=HISTORY):
    """(pool, age, odds_t, odds_final, day): the boards stamped 11 and 6 minutes out (#794's real
    ages) against the final."""
    out = []
    for day, scale in days.items():
        for race_no, runners in RACES.items():
            for runner in range(1, runners + 1):
                final = hist_odds(day, scale, race_no, runner, HIST_FINAL)
                for age in HISTORY_AGES:
                    at = hist_odds(day, scale, race_no, runner, float(age))
                    out.append((WIN, age, at, final, day.isoformat()))
                    out.append(
                        (PLACE, age, hist_place(at)[0], hist_place(final)[0], day.isoformat())
                    )
    return out


def history_stats(folds, bands, days=HISTORY) -> dict:
    """Each day's DayStats, summed here from the synthetic pairs."""
    out = {}
    for day in days:
        cells, totals = {}, {}
        for pool, age, odds_t, odds_f, _ in history_quads({day: days[day]}):
            y = math.log(odds_f) - math.log(odds_t)
            for table, key in (
                (cells, (pool, age, bisect_right(list(bands), odds_t))),
                (totals, (pool, age)),
            ):
                n, s1, s2 = table.get(key, (0, 0.0, 0.0))
                table[key] = (n + 1, s1 + y, s2 + y * y)
        out[day.isoformat()] = folds.DayStats(
            {k: folds.Sums(*v) for k, v in cells.items()},
            {k: folds.Sums(*v) for k, v in totals.items()},
            tuple(float(b) for b in bands),
        )
    return out


def hist_row(race_id, venue, race_no, pool, combination, post, minutes, *, odds=None, hi=None,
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


def write_history(days=HISTORY, *, held: bool = False) -> None:
    folder = paths.processed_dir("jravan") / "odds_timeseries"
    folder.mkdir(parents=True, exist_ok=True)
    for day, scale in days.items():
        rows = []
        for race_no, runners in RACES.items():
            race_id, post = f"jra:{day.isoformat()}:NAK:{race_no:02d}", post_of(day, race_no)
            for m in (*HIST_STAMPS, HIST_FINAL):
                final = m == HIST_FINAL
                for runner in range(1, runners + 1):
                    win = hist_odds(day, scale, race_no, runner, m)
                    lo, hi = hist_place(win)
                    args = (race_id, "NAK", race_no)
                    rows.append(hist_row(*args, WIN, str(runner), post, m, odds=win, final=final))
                    rows.append(
                        hist_row(*args, PLACE, str(runner), post, m, odds=lo, hi=hi, final=final)
                    )
                for pool in (WIN, PLACE):
                    rows.append(
                        hist_row(*args, pool, POOL_ROW, post, m, investment=1e6, final=final)
                    )
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / f"{day}.parquet")
    if held:
        (folder / f"{HELD_HISTORY.isoformat()}.parquet").write_bytes(b"a locked holdout day\n")
    lag_file = paths.reports_dir() / snapshot.LAG_FILE
    lag_file.parent.mkdir(parents=True, exist_ok=True)
    lag_file.write_text(json.dumps({"lag_s": LAG.lag_s, "post_close_min": LAG.post_close_min}))


# ---------------------------------------------------------------- reference fit


def ref_fit(quads, bands, prior_n):
    """{(pool, age, band): (n, mu, sigma)}, {(pool, age): sigma0} and {(pool, age): days}."""
    by_cell, by_pair, days = {}, {}, {}
    for pool, age, odds_t, odds_f, day in quads:
        y = math.log(odds_f) - math.log(odds_t)
        by_cell.setdefault((pool, int(age), bisect_right(list(bands), odds_t)), []).append(y)
        by_pair.setdefault((pool, int(age)), []).append(y)
        days.setdefault((pool, int(age)), set()).add(day)
    sigma0 = {}
    for key, ys in by_pair.items():
        mean = sum(ys) / len(ys)
        sigma0[key] = math.sqrt(sum((y - mean) ** 2 for y in ys) / len(ys))
    cells = {}
    for key, ys in by_cell.items():
        n, mean = len(ys), sum(ys) / len(ys)
        s0 = sigma0[key[:2]]
        mu = n * mean / (n + prior_n)
        sigma = math.sqrt((sum((y - mean) ** 2 for y in ys) + prior_n * s0**2) / (n + prior_n))
        cells[key] = (n, mu, sigma)
    return cells, sigma0, days


def expected_live(meetings, bands, prior_n, *, logged_ages=LOGGED_AGES, history=HISTORY,
                  schedule=DEFAULT_SCHEDULE):  # fmt: skip
    """The live fit's cells, sigma0 and days per (pool, age): history cells from the JRA-VAN days,
    logged cells from the logs alone."""
    h_cells, h_sigma0, h_days = ref_fit(history_quads(history), bands, prior_n)
    l_cells, l_sigma0, l_days = ref_fit(
        logged_quads(meetings, logged_ages=logged_ages, schedule=schedule), bands, prior_n
    )
    assert not set(h_sigma0) & set(l_sigma0)  # each (pool, age) has one source
    return {**h_cells, **l_cells}, {**h_sigma0, **l_sigma0}, {**h_days, **l_days}


def assert_live_fit(model: NowcastV0, want, *, logged_ages=LOGGED_AGES) -> None:
    """Every pinned (pool, age) holds exactly the expected cells and sigma0; nothing sits off the
    grid of {11, 6} and the logged ages; QUINELLA and BRACKET_QUINELLA at 11 and 6 are free."""
    cells, sigma0, _ = want
    ages = {*HISTORY_AGES, *logged_ages}
    assert set(model.grid.minutes) == ages
    assert {int(k[1]) for k in model.cells} <= ages
    pinned = set(sigma0) | {(p, a) for p in LOGGED_POOLS for a in ages} - UNPINNED
    got = {k: c for k, c in model.cells.items() if (k[0], int(k[1])) in pinned}
    keys = {(str(k[0]), int(k[1]), int(k[2])) for k in got}
    assert keys == set(cells), (sorted(keys - set(cells)), sorted(set(cells) - keys))
    for key, cell in got.items():
        n, mu, sigma = cells[(str(key[0]), int(key[1]), int(key[2]))]
        assert cell.n == n, key
        assert cell.mu == pytest.approx(mu, rel=1e-9, abs=1e-12), key
        assert cell.sigma == pytest.approx(sigma, rel=1e-9, abs=1e-12), key
    got_sigma0 = {(str(k[0]), int(k[1])): s for k, s in model.sigma0.items()}
    for key, s0 in sigma0.items():
        assert got_sigma0.get(key) == pytest.approx(s0, rel=1e-9, abs=1e-12), key
    assert not {k for k in got_sigma0 if k in pinned} - set(sigma0)


def bands_of_config() -> tuple[tuple[float, ...], float]:
    cfg = config.load_country_yaml(COUNTRY, "nowcast_v0")
    return tuple(float(b) for b in cfg["bands"]), float(cfg["prior_n"])


def assert_dates_hold() -> None:
    """The fixture's dates are what the real holdout rule says they are."""
    assert not any(is_holdout_day(COUNTRY, d) for d, _ in LOGGED)
    assert not any(is_holdout_day(COUNTRY, d) for d in HISTORY)
    assert all(is_holdout_day(COUNTRY, d) for d, _ in (*HELD_LOGGED, HELD_GARBAGE))
    assert is_holdout_day(COUNTRY, HELD_HISTORY)


# ---------------------------------------------------------------- fixtures


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


@pytest.fixture
def folds(data_dir, monkeypatch, tmp_path):
    """The module under test; every loaded module's registry summary folder points under tmp, so
    no run regenerates the repository's summary."""
    module = importlib.import_module(MODULE)
    importlib.import_module("horsetrack.cli")
    real = registry_module.summary_dir
    for name, loaded in list(sys.modules.items()):
        if name.startswith("horsetrack") and getattr(loaded, "summary_dir", None) is real:
            monkeypatch.setattr(loaded, "summary_dir", lambda country: tmp_path / "summary")
    return module


def live_fit(folds, *args, **kwargs) -> NowcastV0:
    return folds.live_fit(*args, **kwargs)


# ---------------------------------------------------------------- the fit


@pytest.mark.parametrize(
    ("meetings", "logged_ages", "prior_n"),
    [
        (tuple(LOGGED), (3, 2), 50.0),
        (((date(2026, 11, 21), "KYO"), (date(2026, 11, 28), "TOK")), (3, 2), 0.0),
        (((date(2026, 11, 22), "TOK"), (date(2026, 11, 28), "KYO"), LATER_DAY), (4, 2), 7.5),
    ],
)
def test_history_ages_come_from_history_and_logged_ages_from_logs(
    folds, data_dir, meetings, logged_ages, prior_n
):
    """WIN and PLACE at 11 and 6 are the JRA-VAN days' cells alone, though the logs hold boards
    at those clocks too; every logged pool at the logged ages, and Wide at every age, are the
    logs' cells alone, shrunk to their own (pool, age) prior. Card-only HKTrack days, a split
    capture day and a two-venue day all count; Bracket quinella has cells only when a day prices
    it."""
    bands, _ = bands_of_config()
    write_logged(LOGGED)
    stats = history_stats(folds, bands)
    want = expected_live(meetings, bands, prior_n, logged_ages=logged_ages)
    assert ((BQ, logged_ages[0]) in want[1]) == (LATER_DAY in meetings)  # fixture check
    logs_at_history_ages = ref_fit(
        logged_quads(meetings, logged_ages=HISTORY_AGES), bands, prior_n
    )[0]
    assert (WIN, 6) in {k[:2] for k in logs_at_history_ages}  # the logs could fill WIN at 6

    model = live_fit(
        folds, stats, list(meetings), logged_ages=logged_ages, bands=bands, prior_n=prior_n
    )

    assert_live_fit(model, want, logged_ages=logged_ages)
    assert model.prior_n == prior_n
    assert {d.isoformat() for d, _ in meetings} <= set(model.days)
    assert model.fit_id


# fetched T-1.5 with the page at T-3; the T-2 page is fetched after it, at T-1.2
LATE_SCHEDULE = ((12, 11.6), (11, 10.6), (6, 5.6), (4, 3.9), (3, 1.5), (2, 1.2), (1, 0.6))


@pytest.mark.parametrize("fmt", ["logger", "hktrack"])
def test_logged_age_is_measured_by_the_page_clock(folds, data_dir, fmt):
    """A capture fetched at T-1.5 whose page clock reads T-3 is an age-3 example (the board then
    read by fetch time would be the T-4 page, and post minus the fetch would make it age 1.5);
    the T-2 page fetched at T-1.2 is the age-2 board. Rows without a fetch time (HKTrack) are
    available at their snapshot time."""
    bands, _ = bands_of_config()
    meeting = (date(2026, 11, 28), "KYO")
    spec = {**LOGGED[meeting], "fmt": fmt}
    write_meeting(meeting, spec, LATE_SCHEDULE)
    assert board_clock(LATE_SCHEDULE, 3) == 3 and board_clock(LATE_SCHEDULE, 2) == 2
    assert fetch_clock(LATE_SCHEDULE, 3) == 4 and fetch_clock(LATE_SCHEDULE, 2) == 4
    want = expected_live([meeting], bands, 0.0, schedule=LATE_SCHEDULE)
    by_fetch = ref_fit(
        logged_quads([meeting], schedule=LATE_SCHEDULE, read=fetch_clock), bands, 0.0
    )[0]
    assert {k: v for k, v in want[0].items() if k[1] == 3} != {
        k: v for k, v in by_fetch.items() if k[1] == 3
    }

    model = live_fit(folds, history_stats(folds, bands), [meeting], bands=bands, prior_n=0.0)

    assert_live_fit(model, want)
    # prior_n 0: each WIN age-3 cell's mu is the mean move of the T-3 page's runners in its band
    moves: dict[int, list[float]] = {}
    for race_no, runners in RACES.items():
        for runner in range(1, runners + 1):
            at = logged_odds(meeting, race_no, WIN, (runner,), 3, spec["drift"])
            final = logged_odds(meeting, race_no, WIN, (runner,), -FINAL_AFTER, spec["drift"])
            band = bisect_right(list(bands), at)
            moves.setdefault(band, []).append(math.log(final) - math.log(at))
    for band, ys in moves.items():
        cell = model.cell(WIN, 3, band)
        assert cell.n == len(ys), band
        assert cell.mu == pytest.approx(sum(ys) / len(ys), rel=1e-9, abs=1e-12), band


def test_a_projection_from_age_4_interpolates_between_the_6_and_3_cells(folds, data_dir):
    """The odds ladder's projection (`shadow_feed._projector`) on the live fit: from age 4 the
    drift is mu(3) + (mu(6) - mu(3)) / 3, mu(6) the history cell and mu(3) the logged one for WIN
    and PLACE, both logged for Wide; likewise between 11 and 6 and between 3 and 2, to the final
    (k = 0) and to T-2."""
    bands, _ = bands_of_config()
    write_logged(LOGGED)
    meetings = list(LOGGED)
    cells, _, _ = expected_live(meetings, bands, 7.5)

    model = live_fit(folds, history_stats(folds, bands), meetings, bands=bands, prior_n=7.5)

    def mu(pool, tau, band):
        if tau == 0:
            return 0.0
        found = cells.get((pool, tau, band))
        return 0.0 if found is None else found[1]

    def linear(pool, tau, band):
        if tau >= 11:
            return mu(pool, 11, band)
        grid = (0, 2, 3, 6, 11)
        hi = next(g for g in grid if g >= tau)
        lo = max(g for g in grid if g < tau) if hi != tau else hi
        if hi == lo:
            return mu(pool, hi, band)
        m0, m1 = mu(pool, lo, band), mu(pool, hi, band)
        return m0 + (tau - lo) / (hi - lo) * (m1 - m0)

    def inside(band: int) -> float:
        return [1.0, *bands][band] * 1.05  # an odds figure in the band

    project = shadow_feed._projector(SimpleNamespace(nowcast=model))
    checked = 0
    for pool in (WIN, PLACE, WIDE):
        # a band whose 6 and 3 cells differ enough that 2-decimal projections tell readings apart
        band = max(
            {k[2] for k in cells if k[0] == pool and k[1] == 6}
            & {k[2] for k in cells if k[0] == pool and k[1] == 3},
            key=lambda b, p=pool: abs(mu(p, 6, b) - mu(p, 3, b)) * inside(b),
        )
        odds_now = inside(band)
        assert bisect_right(list(bands), odds_now) == band
        assert abs(mu(pool, 6, band) - mu(pool, 3, band)) * odds_now > 0.05, pool  # fixture
        for tau, k in ((4.0, 0), (5.0, 0), (3.5, 2), (8.0, 0), (2.5, 0), (4.0, 2)):
            shift = linear(pool, tau, band) - linear(pool, k, band)
            want = round(max(1.0, math.exp(math.log(odds_now) + shift)), 2)
            assert project(pool, odds_now, tau, k) == pytest.approx(want, abs=1e-9), (pool, tau, k)
            checked += 1
        # the bucket's cell alone (6 for age 4) is not what the ladder shows
        bucket = round(max(1.0, math.exp(math.log(odds_now) + mu(pool, 6, band))), 2)
        assert project(pool, odds_now, 4.0, 0) != pytest.approx(bucket, abs=1e-9), pool
    assert checked == 18


def test_holdout_logged_days_are_never_read(folds, data_dir, monkeypatch):
    """D14 under the real rule (2026-11-29 a valid log with a sharp drift, 2026-12-01 not a log,
    a holdout JRA-VAN file) and with 2026-11-28 declared holdout as well: the command never opens
    any of their files and fits on the other days alone; `live_fit` handed a holdout meeting
    raises HoldoutDayError before opening it."""
    assert_dates_hold()
    write_history(held=True)
    write_logged(LOGGED, held=True)
    write_pointer(data_dir)
    real = holdout_module._is_holdout_day
    patched = {"2026-11-28"}
    monkeypatch.setattr(
        holdout_module, "_is_holdout_day", lambda seed, day: day in patched or real(seed, day)
    )
    assert is_holdout_day(COUNTRY, date(2026, 11, 28))
    held_days = {"2026-11-28", "2026-11-29", "2026-12-01"}
    opened = watch_opens(monkeypatch)

    result = run_live()

    assert result.exit_code == 0, result.output
    assert any("odds_snapshots" in p for p in opened)  # the spies saw the logged reads
    assert any("odds_timeseries" in p or "nowcast_stats" in p for p in opened)
    leaked = [p for p in opened if any(d in p for d in held_days)]
    assert not leaked, leaked
    bands, prior_n = bands_of_config()
    model = pointed_fit(data_dir)
    open_days = [m for m in LOGGED if m[0].isoformat() not in held_days]
    assert_live_fit(model, expected_live(open_days, bands, prior_n))
    assert not held_days & set(model.days)

    stats = history_stats(folds, bands)
    for meeting in ((date(2026, 11, 28), "KYO"), (date(2026, 11, 29), "KYO")):
        opened.clear()
        with pytest.raises(HoldoutDayError):
            live_fit(
                folds,
                stats,
                [(date(2026, 11, 21), "KYO"), meeting],
                bands=bands,
                prior_n=prior_n,
            )
        leaked = [p for p in opened if meeting[0].isoformat() in p]
        assert not leaked, leaked


# ---------------------------------------------------------------- the command


def models_dir(data_dir: Path) -> Path:
    return data_dir / "models" / "japan" / "v0"


def old_nowcast() -> NowcastV0:
    """The deployed logged-days fit on the D2 grid, before the live fit replaces it."""
    grid = load_decision_grid()
    bands, prior_n = bands_of_config()
    sigma0 = {
        (pool, tau): 0.03 + 0.002 * tau for pool in (WIN, PLACE, WIDE) for tau in grid.minutes
    }
    cells = {(WIDE, tau, 1): DriftCell(WIDE, tau, 1, 12, 0.001 * tau, 0.02) for tau in grid.minutes}
    return NowcastV0(bands, grid, prior_n, ("2026-11-21", "2026-11-22"), sigma0, cells, OLD_ID)


def write_pointer(data_dir: Path) -> dict:
    folder = models_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    win = WinCalibration(
        knots=(-4.0, -0.5),
        coef=(1.1,),
        fit_id="win-796a",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=120,
    )
    ordering = OrderingFit("discounted_harville", (0.85, 0.7), "ord-796a", 99)
    names = {
        "win": "win_calibration-win-796a.json",
        "ordering": "ordering-ord-796a.json",
        "nowcast": f"nowcast-{OLD_ID}.json",
    }
    for key, obj in (("win", win), ("ordering", ordering), ("nowcast", old_nowcast())):
        (folder / names[key]).write_text(obj.to_json(), encoding="utf-8")
    (folder / "current.json").write_text(json.dumps(names), encoding="utf-8")
    return names


def run_live():
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-fit", "--live"])


def pointer_names(data_dir: Path) -> dict:
    return json.loads((models_dir(data_dir) / "current.json").read_text(encoding="utf-8"))


def resolve(data_dir: Path, name: str) -> Path:
    return Path(name) if Path(name).is_absolute() else models_dir(data_dir) / name


def pointed_fit(data_dir: Path, entry: str = "nowcast") -> NowcastV0:
    path = resolve(data_dir, pointer_names(data_dir)[entry])
    assert path.resolve().is_relative_to(data_dir)
    assert not path.resolve().is_relative_to(env.repo_root().resolve())
    return NowcastV0.from_json(path.read_text(encoding="utf-8"))


def live_manifest(data_dir: Path, fit_id: str) -> dict:
    found = []
    for path in sorted(models_dir(data_dir).rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cell_sources" in data and data.get("fit_id") == fit_id:
            assert not path.resolve().is_relative_to(env.repo_root().resolve())
            found.append(data)
    assert len(found) == 1, f"expected one manifest with cell_sources for {fit_id}: {len(found)}"
    return found[0]


SOURCE_TEXT = re.compile(r"^(?P<source>[a-z]+): (?P<n>\d+) days?$")


def test_the_manifest_names_each_cells_source_and_days(folds, data_dir):
    """`cell_sources` names every (pool, age) of the fit: 'jravan: 3 days' for WIN and PLACE at
    11 and 6, 'logged: 4 days' for each logged pool at 3 and 2 and Wide at every age (two venues
    on 2026-11-28 are one day), 'logged: 1 day' for Bracket quinella, priced on 2026-11-30 alone.
    The fit the pointer names is those cells."""
    assert_dates_hold()
    write_history(held=True)
    write_logged(LOGGED, held=True)
    write_pointer(data_dir)
    bands, prior_n = bands_of_config()

    result = run_live()

    assert result.exit_code == 0, result.output
    model = pointed_fit(data_dir)
    want = expected_live(list(LOGGED), bands, prior_n)
    assert_live_fit(model, want)
    sources = live_manifest(data_dir, model.fit_id)["cell_sources"]
    assert isinstance(sources, dict)
    parsed = {}
    for key, text in sources.items():
        match = SOURCE_TEXT.match(str(text))
        assert match, (key, text)
        pool, _, age = str(key).rpartition(":")
        parsed[(pool, int(age))] = (match["source"], int(match["n"]))
    assert {(str(k[0]), int(k[1])) for k in model.cells} <= set(parsed)
    expected = {}
    for pool in HISTORY_POOLS:
        for age in HISTORY_AGES:
            expected[(pool, age)] = ("jravan", len(HISTORY))
    for pool in (WIN, PLACE, QUINELLA, BQ):
        for age in LOGGED_AGES:
            expected[(pool, age)] = ("logged", 1 if pool == BQ else 4)
    for age in (*HISTORY_AGES, *LOGGED_AGES):
        expected[(WIDE, age)] = ("logged", 4)
    assert {k: len(v) for k, v in want[2].items()} == {k: v[1] for k, v in expected.items()}
    for key, value in expected.items():
        assert parsed.get(key) == value, (key, parsed.get(key))
    assert set(parsed) - set(expected) <= UNPINNED


def test_the_pointer_keeps_the_previous_fit(folds, data_dir):
    """The first live run points current.json's nowcast at its fit and keeps the deployed fit as
    previous_nowcast (its file untouched, the other entries kept, the shadow loader on the new
    fit); a refit once 2026-11-30 is logged is a new fit and a new record, the first live fit its
    rollback target; an unchanged rerun keeps both and appends no record."""
    write_history()
    write_logged(FIRST_LOGGED)
    names = write_pointer(data_dir)
    old_bytes = (models_dir(data_dir) / names["nowcast"]).read_bytes()
    bands, prior_n = bands_of_config()

    first = run_live()

    assert first.exit_code == 0, first.output
    after = pointer_names(data_dir)
    assert after["previous_nowcast"] == names["nowcast"]
    assert after["nowcast"] != names["nowcast"]
    assert {k: after[k] for k in ("win", "ordering")} == {k: names[k] for k in ("win", "ordering")}
    assert (models_dir(data_dir) / names["nowcast"]).read_bytes() == old_bytes
    first_fit = pointed_fit(data_dir)
    assert_live_fit(first_fit, expected_live(FIRST_LOGGED, bands, prior_n))
    assert not any(k[0] == BQ for k in first_fit.cells)  # no day prices it yet: no refusal
    rollback = pointed_fit(data_dir, "previous_nowcast")
    assert rollback.fit_id == OLD_ID
    loaded = load_shadow_models(models_dir(data_dir) / "current.json")
    assert loaded is not None and loaded.ids["nowcast"] == first_fit.fit_id
    registry = default_registry(COUNTRY)
    assert registry.frozen_spec(FAMILY_ID) is not None
    records = registry.records(FAMILY_ID)
    assert [r.params.get("fit_id") for r in records] == [first_fit.fit_id]
    assert all("jravan" in r.sources for r in records)

    write_meeting(LATER_DAY, LOGGED[LATER_DAY])
    second = run_live()

    assert second.exit_code == 0, second.output
    refit = pointer_names(data_dir)
    second_fit = pointed_fit(data_dir)
    assert second_fit.fit_id != first_fit.fit_id
    assert_live_fit(second_fit, expected_live(list(LOGGED), bands, prior_n))
    assert resolve(data_dir, refit["previous_nowcast"]) == resolve(data_dir, after["nowcast"])
    assert pointed_fit(data_dir, "previous_nowcast").fit_id == first_fit.fit_id
    assert {k: refit[k] for k in ("win", "ordering")} == {k: names[k] for k in ("win", "ordering")}
    ids = [r.params.get("fit_id") for r in default_registry(COUNTRY).records(FAMILY_ID)]
    assert sorted(ids) == sorted([first_fit.fit_id, second_fit.fit_id])

    third = run_live()

    assert third.exit_code == 0, third.output
    assert pointer_names(data_dir) == refit
    assert pointed_fit(data_dir, "previous_nowcast").fit_id == first_fit.fit_id
    ids = [r.params.get("fit_id") for r in default_registry(COUNTRY).records(FAMILY_ID)]
    assert sorted(ids) == sorted([first_fit.fit_id, second_fit.fit_id])


# ---------------------------------------------------------------- read watching


PARQUET_READS = ((pq, "read_table"), (pq, "ParquetFile"), (pq, "ParquetDataset"))


def watch_opens(monkeypatch) -> list[str]:
    """Every path handed to an open or a parquet read from now on."""
    opened: list[str] = []

    def watch(owner, attr):
        real = getattr(owner, attr)

        def spy(*args, _real=real, **kwargs):
            if args:
                opened.append(str(args[0]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(owner, attr, spy)

    for owner, attr in (
        *PARQUET_READS,
        (builtins, "open"),
        (io, "open"),
        (os, "open"),
        (pathlib.Path, "open"),
        (gzip, "open"),
    ):
        watch(owner, attr)
    return opened
