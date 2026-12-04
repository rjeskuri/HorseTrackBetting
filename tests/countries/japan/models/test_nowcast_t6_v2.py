"""Ticket #1091: the final Win price at T-6 predicted better than #1050 (epic #1022): #1050's
pairs with new input packs (the price path, the cross-pool boards, pool volume, our model's view,
recency, race type, and all of them together), flat races only.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_t6_v2` (new), and the command
`horsetrack japan nowcast-t6-v2 freeze|run`, registered as #1050's `nowcast-t6` is. The names below
are the tests' choice; extra keyword arguments with defaults are free. Contract pinned here:

- `FAMILY_ID = "japan-nowcast-t6-v2"`. The pack variants are the module constants `PATH`,
  `CROSS_POOL`, `VOLUME`, `MODEL_VIEW`, `RECENCY` and `RACE_TYPE` (their text is the module's),
  `PACKS` those six, and `ALL` the combined variant; `VARIANTS` holds every counted variant, at
  least `PACKS` and `ALL`. A pack variant is #1050's best variant (hgb-d5-lr0.1, on its inputs ln
  O_T6, m, m's rank, class group, surface, field band and era_pre) plus that pack's inputs only;
  `ALL` reads every pack.
- `PACK_COLUMNS[pack]`: the row columns a pack adds. PATH, CROSS_POOL, VOLUME, MODEL_VIEW and
  RACE_TYPE have at least one each; the packs' columns are pairwise disjoint and none is one of
  #1050's feature columns. RECENCY's era term and year trend may be derived from the race day.
- `day_rows(path, *, lag, bands) -> (rows, excluded)` on one JRA-VAN day file: #1050's
  `nowcast_t6.day_rows` rows of that file (the same runners, the same y and #1050's feature
  columns, the same `excluded` counts, `excluded["jump"]` the jump races left out), and beside them
  every column of `PACK_COLUMNS`:
  - "available by T-6" is the T-6 history board's rule (`board.snapshot.history_checkpoint` under
    `lag`): a row without a fetch time is available at its stamp + lag_s, never when it is stamped
    inside post_close_min; a row with a fetch time at that time; the T-6 board is read at
    post - 6 min + lag_s. No pack column reads a row that is not available by then;
  - PATH: from every Win capture of the race available by T-6 from T-20 on, at its real age (the
    move over each interval, the acceleration, the time since the last change). Every such capture
    counts: one more capture before T-6, or another price at T-14, changes the pack;
  - CROSS_POOL: the Place, Quinella and bracket boards available by T-6 against the Win board
    (`research.cross_pool_mining.cross_pool_features`' disagreement) and each pool's age (the same
    prices read from an older capture change the pack);
  - VOLUME: from the pool totals (the POOL_TOTAL rows' `investment`) of the captures available by
    T-6: the pool growth T-20 -> T-6 and the runner's share of new money; every VOLUME column is
    missing (NaN) where the day file carries no total, never fabricated;
  - MODEL_VIEW: for k in 11 and 6, the out-of-fold `stack_c4_v2` export's p at T-k against the T-k
    history board, ln(p / q_k) or p / q_k, one column per k, q_k = 1/O normalised over the runners
    priced on the T-k board. The export is `ensemble.stack`'s member format at
    `$HORSETRACK_DATA_DIR/features/japan/members/stack_c4_v2-t<k>.parquet` (race_id, horse_id,
    member, logp, p, member_fold, member_train_end; written flat only, #1065), each row given the
    horse_no of the store's runner (`runners.parquet`) of its race and horse_id. A runner the
    export lacks is NaN (never a fit); an export row in-sample for its race (member_train_end on
    or after the race day) or without a member_train_end makes `day_rows` raise
    `models.stacking.InvalidProvenance`. A changed export is read again;
  - RACE_TYPE: from the card (race class, distance band, venue, the race's position on the card,
    the post hour).
- `out_of_fold(rows, *, variant, bands, half_lives=None, calendar=None) -> pd.DataFrame` on
  `day_rows`' rows of many days, as #1050's: the walk-forward folds of the japan scheme over the
  rows' days from PRICE_ERA_START (earlier days train only); per fold the variant fitted on the
  rows with a y of the days on or before the fold's train_end, predicting its test window, with
  race_id, horse_no, fold, train_end, y_hat and `EXPORT` (the module's ln q_proj column): ln O_hat =
  ln O_T6 + y_hat, q_proj = 1/O_hat normalised within the race. `RECENCY` weights the training rows
  towards recent seasons by a half-life from `half_lives` (default `HALF_LIVES`, at least two
  numbers) and carries `half_life`, its fold's chosen value: for a fold with an earlier fold, the
  value whose out-of-fold predictions (that half-life alone) have the least squared error of y
  pooled over the earlier folds' test rows on days on or before this fold's train_end, and the
  fold's predictions are those of that half-life; a fold without an earlier fold takes a grid
  value from its own training days. Variants without the recency weights ignore `half_lives`.
- `freeze()`, `check_frozen(registry)`, `FamilyNotFrozen`, `run(registry=None) -> RunResult`.
  `run` raises FamilyNotFrozen (the command exits non-zero) before it reads a day file, a store
  table or the stack export unless the family is frozen with its spec; `freeze` reads none of
  them. Frozen, `run` reads the development day files (a holdout day's file is never opened, D14),
  fits every variant per fold, and scores each against "v1" (#1050's hgb-d5-lr0.1 refitted on the
  same rows and folds: `nowcast_t6.out_of_fold`'s predictions) and "v0" (#794's full-era fold
  nowcast, as #1050 scores it). One record per variant x fold: `params["variant"]` the variant,
  "jravan" in its sources, each FoldMetric's `fold` the fold's label (`nowcast_folds.fold_label`);
  its metrics hold the RMSE of y of each comparator (a name with "rmse" and "v1" or "v0", without
  "gain") and the per-race gains, the comparator's value less the variant's, of KL and of the log
  loss against the winner (names with "kl", or "loss" or "nll", and "gain" and "v1" or "v0"). The
  jump races left out sit in a record's params under a key naming "jump".
  `RunResult.by_year[variant][year]` maps each KL and log-loss gain metric name to its value pooled
  over the year's scored folds: the per-race mean over their races, i.e. the n-weighted mean of
  the folds' values. Per variant `run` writes
  `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_v2/<variant>.parquet` (race_id, horse_id from the
  store's runners, horse_no, fold, train_end, y_hat, EXPORT) and a `manifest.json` beside them
  naming the family, the frozen spec hash and each export's sha256; its report
  (`RunResult.report_path`) goes through `write_report` under `$HORSETRACK_DATA_DIR/reports/` and
  names the family.

Every row is synthetic and written here (D21). The synthetic prices carry an early trend from T-20
to T-11 that holds to T-6 and continues to the final, so the path (and the stack's view, built on
it) predicts y where #1050's T-11 -> T-6 move cannot. Expected values come from those prices by the
rules above, from #1050's `nowcast_t6` (existing code, not under test) for #1050's rows and the "v1"
comparator, and from `nowcast_folds.load_folds` for "v0"; never from the module under test.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import test_nowcast_t6 as v1
from typer.testing import CliRunner, Result

from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.models.v0 import nowcast_folds, nowcast_t6
from horsetrack.countries.japan.odds_log import POOL_TOTAL
from horsetrack.countries.japan.research import ensemble

MODULE = "horsetrack.countries.japan.models.v0.nowcast_t6_v2"
COUNTRY = "japan"
FAMILY_ID = "japan-nowcast-t6-v2"
V1_BEST = "hgb-d5-lr0.1"  # #1050's best variant: the "v1" comparator
WIN, PLACE, SCR = v1.WIN, v1.PLACE, v1.SCR
QN, BQ = "QUINELLA", "BRACKET_QUINELLA"
TURF, DIRT, JUMP = v1.TURF, v1.DIRT, v1.JUMP
RaceSpec = v1.RaceSpec
LAYOUT, FLAT, TWO_JUMPS = v1.LAYOUT, v1.FLAT, v1.TWO_JUMPS
LAG = v1.LAG  # 75 s, post_close_min 2: the T-6 board is read at post - 4.75 min
BANDS, PRIOR_N = v1.BANDS, v1.PRIOR_N
FINAL_MIN = v1.FINAL_MIN
VENUES = v1.VENUES
HELD, HELD_DAY = v1.HELD, v1.HELD_DAY
BASE_FEATURES = v1.FEATURES  # #1050's feature columns
STAMPS = (20.0, 17.0, 14.0, 12.0, 11.0, 10.0, 7.0, 6.0, 5.0, 3.0, 1.5)  # minutes before the post
LATE = (5.0, 3.0, 1.5)  # stamped after T-6 (1.5 also inside post_close_min)
PAIR_STAMPS = (20.0, 14.0, 11.0, 7.0, 6.0, 5.0, 3.0)  # the Quinella and bracket captures
BASE_POOL = {WIN: 4.0e7, PLACE: 2.5e7, QN: 6.0e7, BQ: 1.2e7}  # yen at T-20 before the race's step
TAKE = 0.775
CARRY = 1.5  # the share of a runner's early trend the final adds after T-6
STACK = "stack_c4_v2"
STACK_FAMILY = ensemble.flat_family(ensemble.ensemble_spec(**ensemble.V2)).family_id
CHECKPOINTS = (11, 6)

# Development days: drift scale and layout. Two pre-2014 days (full-era training only), the reform
# era from PRICE_ERA_START, 2019-12-30 inside the 2020-Q1 fold's embargo, three scored folds over
# two years; nine jump races.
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
    date(2021, 1, 10): (-1.6, LAYOUT),
}
# (test_start, test_end, train_end) of the japan scheme on those days' reform-era days
WINDOWS = (
    (date(2020, 1, 1), date(2020, 3, 31), date(2019, 12, 29)),
    (date(2020, 4, 1), date(2020, 6, 30), date(2020, 3, 31)),
    (date(2021, 1, 1), date(2021, 3, 31), date(2020, 12, 31)),
)

Tweak = Callable[[str, RaceSpec, Any, float, Any], Any]  # (pool, race, key, minutes, value)


# ---------------------------------------------------------------- the synthetic prices


def phase(day: date, race: RaceSpec, runner: int) -> float:
    v = VENUES.index(race.venue)
    return ((runner * 7 + race.race_no * 3 + v * 5 + day.toordinal()) % 11 - 5) / 5.0


def trend(day: date, scale: float, race: RaceSpec, runner: int) -> float:
    return 0.35 * scale * phase(day, race, runner)


def reach(minutes: float) -> float:
    """How much of its early trend a runner's price carries `minutes` before the post: it builds
    from T-20 to T-11, holds from T-11 to T-6, and the final carries CARRY more."""
    if minutes == FINAL_MIN:
        return 1.0 + CARRY
    if minutes >= 20.0:
        return 0.0
    if minutes >= 11.0:
        return (20.0 - minutes) / 9.0
    if minutes >= 6.0:
        return 1.0
    return 1.0 + CARRY * (6.0 - minutes) / 7.0


def win_price(day: date, scale: float, race: RaceSpec, runner: int, minutes: float) -> float:
    """The WIN price of a runner stamped `minutes` before the post (FINAL_MIN: the final)."""
    v = VENUES.index(race.venue)
    wobble = 0.03 * ((runner * 13 + round(minutes * 10) * 7 + race.race_no * 5 + v) % 7 - 3)
    level = v1.ERA_LEVEL.get(day, 0.0) + (v1.JUMP_LEVEL if race.surface == JUMP else 0.0)
    base = 1.7 * 1.38 ** (runner - 1) * (1.0 + 0.04 * race.race_no + 0.02 * v)
    drift = (trend(day, scale, race, runner) + level / (1.0 + CARRY)) * reach(minutes) + wobble
    return round(max(1.05, base * math.exp(drift)), 4)


def bracket_of(horse: int, drawn: int) -> int:
    """JRA's bracket of a horse number in a field of `drawn` (the later brackets take two)."""
    if drawn <= 8:
        return horse
    base, extra = divmod(drawn, 8)
    edge = 0
    for bracket, size in enumerate([base] * (8 - extra) + [base + 1] * extra, start=1):
        edge += size
        if horse <= edge:
            return bracket
    raise ValueError(f"horse {horse} outside a field of {drawn}")


def harville_pairs(board: Mapping[int, float]) -> dict[tuple[int, int], float]:
    w = v1.normalised(board)
    return {
        (a, b): w[a] * w[b] / (1.0 - w[a]) + w[b] * w[a] / (1.0 - w[b])
        for a, b in combinations(sorted(board), 2)
    }


def pair_odds(chance: float, key: tuple[int, int], minutes: float) -> float:
    a, b = key
    tilt = math.exp(0.06 * ((a * 3 + b * 5 + round(minutes)) % 5 - 2))
    return round(max(1.0, TAKE / chance * tilt), 1)


def volume(race: RaceSpec, pool: str, minutes: float) -> float:
    return BASE_POOL[pool] * (1.0 + 0.05 * race.race_no) * (1.0 + 0.07 * (20.0 - minutes))


@dataclass(frozen=True)
class Draw:
    """How one day file is drawn: `tweak` may change any written value (None leaves the row out),
    `fetched` gives a capture a fetch time."""

    day: date
    scale: float
    layout: tuple[RaceSpec, ...]
    tweak: Tweak | None = None
    stamps: tuple[float, ...] = STAMPS
    pair_stamps: tuple[float, ...] = PAIR_STAMPS
    fetched: Callable[[RaceSpec, float], datetime | None] | None = None

    def value(self, pool: str, race: RaceSpec, key: Any, minutes: float, default: Any) -> Any:
        return default if self.tweak is None else self.tweak(pool, race, key, minutes, default)


def race_rows(draw: Draw, race: RaceSpec) -> list[dict]:
    """The race's rows: WIN and PLACE per runner per stamp (SCR rows for a scratch), Quinella and
    bracket pairs at the pair stamps, each pool's total, and the final capture at FINAL_MIN."""
    race_id, post = v1.race_id_of(draw.day, race), v1.post_of(draw.day, race)
    out: list[dict] = []
    for minutes in (*draw.stamps, FINAL_MIN):
        args = (race_id, race)
        capture: list[dict] = []
        board: dict[int, float] = {}
        for runner in range(1, race.runners + 1):
            kind = v1.state(race, runner, minutes)
            if kind is None:
                continue
            if kind == SCR:
                for pool in (WIN, PLACE):
                    capture.append(v1.row(*args, pool, str(runner), post, minutes, status=SCR))
                continue
            default = win_price(draw.day, draw.scale, race, runner, minutes)
            win = draw.value(WIN, race, runner, minutes, default)
            if win is None:
                continue
            board[runner] = win
            capture.append(v1.row(*args, WIN, str(runner), post, minutes, odds=win))
            place = draw.value(PLACE, race, runner, minutes, v1.place_odds(win))
            if place is not None:
                lo, hi = place
                capture.append(v1.row(*args, PLACE, str(runner), post, minutes, odds=lo, hi=hi))
        pools = [WIN, PLACE]
        if minutes in draw.pair_stamps and len(board) >= 2:
            pools += [QN, BQ]
            chances = harville_pairs(board)
            brackets: dict[tuple[int, int], float] = {}
            for pair, chance in chances.items():
                odds = draw.value(QN, race, pair, minutes, pair_odds(chance, pair, minutes))
                if odds is not None:
                    text = f"{pair[0]},{pair[1]}"
                    capture.append(v1.row(*args, QN, text, post, minutes, odds=odds))
                x, y = sorted(bracket_of(h, race.runners) for h in pair)
                brackets[(x, y)] = brackets.get((x, y), 0.0) + chance
            for key, chance in sorted(brackets.items()):
                odds = draw.value(BQ, race, key, minutes, pair_odds(chance, key, minutes))
                if odds is not None:
                    text = f"{key[0]},{key[1]}"
                    capture.append(v1.row(*args, BQ, text, post, minutes, odds=odds))
        for pool in pools:
            yen = draw.value(POOL_TOTAL, race, pool, minutes, volume(race, pool, minutes))
            if yen is not None:
                capture.append(v1.row(*args, pool, POOL_TOTAL, post, minutes, investment=yen))
        fetch = None if draw.fetched is None else draw.fetched(race, minutes)
        if fetch is not None:
            for r in capture:
                r["fetched_utc"] = fetch
        out += capture
    return out


def write_day(path: Path, draw: Draw) -> Path:
    return v1.write_parquet(path, [r for race in draw.layout for r in race_rows(draw, race)])


def distance_of(race: RaceSpec) -> int:
    return (
        3000
        if race.surface == JUMP
        else 1200 + 200 * ((race.race_no + VENUES.index(race.venue)) % 5)
    )


def write_tables(data: Path, days: Mapping[date, tuple]) -> None:
    """The store's races (the card), runners (horse_id, finish) and WIN dividends."""
    base = data / "processed" / "jravan"
    base.mkdir(parents=True, exist_ok=True)
    races, runners, paid = [], [], []
    for day, (scale, layout) in sorted(days.items()):
        for race in layout:
            rid = v1.race_id_of(day, race)
            finals = {
                h: win_price(day, scale, race, h, FINAL_MIN) for h in v1.runners_at(race, FINAL_MIN)
            }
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
                    "race_class": v1.card_class(day, race),
                    "surface": race.surface,
                    "distance_m": distance_of(race),
                    "post_time_local": v1.post_of(day, race).astimezone(v1.JST).isoformat(),
                    "field_size": len(finals),
                    "status": "run",
                }
            )
            for h in range(1, race.runners + 1):
                runners.append(
                    {
                        **common,
                        "horse_id": v1.horse_id_of(day, race, h),
                        "horse_no": h,
                        "finish_pos": order.index(h) + 1 if h in finals else None,
                        "is_scratched": h not in finals,
                        "bracket": bracket_of(h, race.runners),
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
    v1.write_table(base / "races.parquet", "races", races)
    v1.write_table(base / "runners.parquet", "runners", runners)
    v1.write_table(base / "dividends.parquet", "dividends", paid)


# ---------------------------------------------------------------- the stack's export


def board_at(day: date, scale: float, race: RaceSpec, minutes: float) -> dict[int, float]:
    """The Win prices of the runners priced at a stamp (the T-k history board of a Draw without a
    tweak)."""
    return {h: win_price(day, scale, race, h, minutes) for h in v1.runners_at(race, minutes)}


Prob = Callable[[date, float, RaceSpec, int, int, Mapping[int, float]], float]


def signal_prob(day, scale, race, runner, k, q) -> float:
    """The stack's view in the run's world: the board's share tilted towards the early trend."""
    return q[runner] * math.exp(0.5 * trend(day, scale, race, runner))


def stack_p(
    day: date, scale: float, race: RaceSpec, k: int, prob: Prob
) -> tuple[dict[int, float], dict[int, float]]:
    """The export's p and the T-k board's q of the runners priced on the T-k board."""
    q = v1.normalised(board_at(day, scale, race, float(k)))
    raw = {h: prob(day, scale, race, h, k, q) for h in sorted(q)}
    total = sum(raw.values())
    return {h: value / total for h, value in raw.items()}, q


def members_path(data: Path, k: int) -> Path:
    return data / "features" / "japan" / "members" / f"{STACK}-t{k}.parquet"


def write_stack(
    data: Path,
    days: Mapping[date, tuple],
    *,
    prob: Prob = signal_prob,
    train_end: Callable[[date, str], date | None] | None = None,
    skip: Sequence[str] = (),
) -> None:
    """`ensemble.stack`'s flat-only export of stack_c4_v2 at T-11 and T-6: one row per flat
    runner priced on the T-k board, its member_train_end by default the walk-forward fold's
    train_end in a scored window and 30 days before the race otherwise (out of fold either way)."""
    folds = v1.folds_of(days)

    def default_end(day: date, race_id: str) -> date:
        fold = v1.window_of(day, folds)
        return fold.train_end if fold is not None else day - timedelta(days=30)

    end_of = train_end or default_end
    for k in CHECKPOINTS:
        records = []
        for day, (scale, layout) in sorted(days.items()):
            for race in v1.flat_of(layout):
                race_id = v1.race_id_of(day, race)
                if race_id in skip:
                    continue
                p, _ = stack_p(day, scale, race, k, prob)
                end = end_of(day, race_id)
                for h, value in p.items():
                    records.append(
                        {
                            "race_id": race_id,
                            "horse_id": v1.horse_id_of(day, race, h),
                            "member": f"{STACK}-t{k}",
                            "logp": math.log(value),
                            "p": value,
                            "member_fold": nowcast_folds.fold_label(day),
                            "member_train_end": pd.NaT if end is None else pd.Timestamp(end),
                        }
                    )
        frame = pd.DataFrame(records)
        frame["member_train_end"] = pd.to_datetime(frame["member_train_end"])
        ensemble.write_export(frame, members_path(data, k), family_id=STACK_FAMILY, flat_only=True)


# ---------------------------------------------------------------- the store


def write_store(
    data: Path, days: Mapping[date, tuple], *, corrupt=(), stack: bool = True
) -> dict[date, Path]:
    """Each day's file under processed/jravan/odds_timeseries/, the store's tables, and the
    stack's export of the development days; a `corrupt` day's file is not parquet at all."""
    files = {d: write_day(v1.day_path(data, d), Draw(d, *days[d])) for d in sorted(days)}
    for d in corrupt:
        v1.day_path(data, d).write_bytes(b"a locked holdout day: never opened\n")
    write_tables(data, days)
    if stack:
        write_stack(data, {d: v for d, v in days.items() if not is_holdout_day(COUNTRY, d)})
    return files


def prepare(mp: pytest.MonkeyPatch, data: Path, summary: Path, days, *, held: bool, v0=True):
    """A complete store: the day files (and the holdout days when `held`), the store's tables,
    the stack's export, the lag file, the deployed v0 fits and (with `v0`) v0's full-era fold
    nowcasts (#794, fitted here)."""
    mp.setenv(paths.DATA_DIR_VAR, str(data))
    mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    mp.setattr(nowcast_folds, "summary_dir", lambda country: summary)
    store = {**days, **({HELD[0]: HELD_DAY} if held else {})}
    write_store(data, store, corrupt=(HELD[1],) if held else ())
    v1.write_lag()
    v1.write_current_fits(data)
    if v0:
        nowcast_folds.fit_folds(nowcast_folds.FULL_ERA)


def cli(*args: str) -> Result:
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-t6-v2", *args])


def data_reads(opened: Sequence[str]) -> list[str]:
    """The day files, store tables and member exports among `opened`."""
    members = f"{os.sep}members{os.sep}"
    return [p for p in v1.day_reads(opened)] + [p for p in opened if members in p]


def exports_dir(data: Path) -> Path:
    return data / "features" / "japan" / "nowcast_t6_v2"


def export_path(data: Path, variant: str) -> Path:
    return exports_dir(data) / f"{variant}.parquet"


def exports_under(data: Path) -> list[Path]:
    folder = exports_dir(data)
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


# ---------------------------------------------------------------- comparing rows


numbers, texts, keyed = v1.numbers, v1.texts, v1.keyed


def sorted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["race_id"] = np.array([str(r) for r in out["race_id"]], dtype=object)
    out["horse_no"] = out["horse_no"].to_numpy(dtype="int64")
    return out.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)


def keys_of(frame: pd.DataFrame) -> list[tuple[str, int]]:
    return list(zip(texts(frame["race_id"]), (int(h) for h in frame["horse_no"]), strict=True))


def column_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    series = frame[column]
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype="float64", na_value=np.nan)
    return np.array([None if pd.isna(v) else str(v) for v in series.tolist()], dtype=object)


def same_values(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype == object or b.dtype == object:
        return list(a) == list(b)
    return bool(np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True))


def changed_columns(a: pd.DataFrame, b: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    """The columns whose values differ between two row sets of the same runners."""
    a, b = sorted_rows(a), sorted_rows(b)
    assert keys_of(a) == keys_of(b)
    return [c for c in columns if not same_values(column_values(a, c), column_values(b, c))]


def assert_same(got: pd.DataFrame, want: pd.DataFrame, columns: Sequence[str], where: str):
    assert set(keys_of(got)) == set(keys_of(want)), where
    differ = changed_columns(got, want, columns)
    assert not differ, (where, differ)


def column_packs(module: ModuleType) -> list[str]:
    """The packs whose inputs are row columns."""
    return [module.PATH, module.CROSS_POOL, module.VOLUME, module.MODEL_VIEW, module.RACE_TYPE]


def pack_columns(module: ModuleType, pack: str) -> list[str]:
    return list(module.PACK_COLUMNS[pack])


def feature_columns(module: ModuleType) -> list[str]:
    """#1050's feature columns and every pack's."""
    return [*BASE_FEATURES, *(c for p in column_packs(module) for c in pack_columns(module, p))]


def shuffle_columns(module: ModuleType) -> list[str]:
    """Every feature column but the horse number."""
    return [c for c in feature_columns(module) if c != "horse_no"]


def rows_of(module: ModuleType, path: Path, draw: Draw) -> pd.DataFrame:
    write_day(path, draw)
    return sorted_rows(module.day_rows(path, lag=LAG, bands=BANDS)[0])


def shuffled(frame: pd.DataFrame, mask: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """`frame` with each column's values permuted among the rows of `mask` (dtypes kept)."""
    out = frame.copy()
    where = np.flatnonzero(np.asarray(mask, dtype=bool))
    order = np.random.default_rng(1091).permutation(len(where))
    for column in columns:
        values = frame[column].copy()
        values.iloc[where] = frame[column].iloc[where].iloc[order].to_numpy()
        out[column] = values
    return out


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
def v2(data_dir) -> ModuleType:
    return importlib.import_module(MODULE)


@dataclass
class World:
    """RUN_DAYS' rows through `day_rows`, the folds, the half-life grid's two ends, and each
    variant's out-of-fold rows on that grid (computed once)."""

    module: ModuleType
    rows: pd.DataFrame
    folds: list
    grid: tuple[float, float]
    oof: Callable[[str], pd.DataFrame]

    def fit(self, rows: pd.DataFrame, variant: str, half_lives=None) -> pd.DataFrame:
        return self.module.out_of_fold(
            rows.copy(), variant=variant, bands=BANDS, half_lives=half_lives or self.grid
        )


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("nowcast-t6-v2-world")
    data = (root / "data").resolve()
    data.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda c: root / "summary")
        module = importlib.import_module(MODULE)
        files = write_store(data, RUN_DAYS)
        frames = [module.day_rows(files[d], lag=LAG, bands=BANDS)[0] for d in sorted(files)]
        rows = pd.concat(frames, ignore_index=True)
        folds = v1.folds_of(RUN_DAYS)
        assert [(f.test_start, f.test_end, f.train_end) for f in folds] == list(WINDOWS)
        grid = (float(module.HALF_LIVES[0]), float(module.HALF_LIVES[-1]))
        memo: dict[str, pd.DataFrame] = {}
        world = World(module, rows, folds, grid, lambda variant: memo[variant])

        def oof(variant: str) -> pd.DataFrame:
            if variant not in memo:
                memo[variant] = world.fit(rows, variant)
            return memo[variant]

        world.oof = oof
        yield world


@dataclass
class Ran:
    """One complete store run: `run` through the command before the freeze, `run --help`,
    `freeze` through the command, then `run()`."""

    module: ModuleType
    data: Path
    refused: Result
    refused_reads: list[str]
    refused_records: list
    refused_files: list[Path]
    help: Result
    freeze: Result
    freeze_reads: list[str]
    spec_hash: str | None
    result: Any
    run_reads: list[str]
    records: list


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Iterator[Ran]:
    root = tmp_path_factory.mktemp("nowcast-t6-v2-run")
    data = (root / "data").resolve()
    data.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        module = importlib.import_module(MODULE)
        prepare(mp, data, root / "summary", RUN_DAYS, held=True)
        mp.setattr(module, "summary_dir", lambda country: root / "summary", raising=False)
        with v1.watching_reads() as refused_reads:
            refused = cli("run")
        refused_records = default_registry(COUNTRY).records(FAMILY_ID)
        refused_files = exports_under(data)
        helped = cli("run", "--help")
        with v1.watching_reads() as freeze_reads:
            frozen = cli("freeze")
        spec_hash = default_registry(COUNTRY).frozen_spec_hash(FAMILY_ID)
        with v1.watching_reads() as run_reads:
            result = module.run()
        records = default_registry(COUNTRY).records(FAMILY_ID)
        yield Ran(
            module=module,
            data=data,
            refused=refused,
            refused_reads=refused_reads,
            refused_records=refused_records,
            refused_files=refused_files,
            help=helped,
            freeze=frozen,
            freeze_reads=freeze_reads,
            spec_hash=spec_hash,
            result=result,
            run_reads=run_reads,
            records=records,
        )


# ---------------------------------------------------------------- the rows


@pytest.mark.parametrize("layout", [LAYOUT, TWO_JUMPS], ids=["one-jump", "two-jumps"])
def test_rows_are_1050s_pairs_with_every_pack_added(v2, data_dir, layout):
    """The day file's rows are #1050's: every flat runner priced on the T-6 Win board once (the
    jump races left out and counted as #1050 counts them), y = ln O_final - ln O_T6 and #1050's
    feature columns as `nowcast_t6.day_rows` gives them; every column of the five board and card
    packs is beside them."""
    day, scale = date(2018, 9, 16), 1.4
    path = write_store(data_dir, {day: (scale, layout)})[day]
    races = {v1.race_id_of(day, r): r for r in layout}

    rows, excluded = v2.day_rows(path, lag=LAG, bands=BANDS)
    base, base_excluded = nowcast_t6.day_rows(path, lag=LAG, bands=BANDS)

    got, want_rows = sorted_rows(rows), sorted_rows(base)
    want = {(v1.race_id_of(day, r), h) for r in v1.flat_of(layout) for h in v1.runners_at(r, 6.0)}
    assert set(keys_of(got)) == want == set(keys_of(want_rows))
    assert len(got) == len(want)
    assert int(excluded["jump"]) == sum(r.surface == JUMP for r in layout) > 0
    for key in nowcast_t6.EXCLUDED_KEYS:
        assert int(excluded[key]) == int(base_excluded[key]), key
    y = [
        math.log(win_price(day, scale, races[r], h, FINAL_MIN))
        - math.log(win_price(day, scale, races[r], h, 6.0))
        for r, h in keys_of(got)
    ]
    np.testing.assert_allclose(numbers(got["y"]), y, rtol=1e-12, atol=1e-12)
    assert_same(got, want_rows, BASE_FEATURES, "#1050's features")
    for pack in column_packs(v2):
        names = pack_columns(v2, pack)
        assert names, pack
        assert not [c for c in names if c not in rows.columns], (pack, names, list(rows.columns))


def test_path_features_use_only_captures_available_by_t6(v2, data_dir):
    """No pack reads a row not available by the T-6 board (stamp + 75 s, read at post - 4.75 min),
    and the path reads every capture that is:
    - every row stamped after T-6 made wild (Win, Place, pairs and totals; the final Win price
      kept) changes no feature column and no y;
    - the T-7 capture made wild and fetched at post - 3 min (stamped before T-6, arriving after
      it) gives exactly the features of the file without a T-7 capture;
    - with the board holding still from T-7 to T-6, the T-7 capture on time changes the path
      (the last change is a minute older), and another price at T-14 changes the path while
      #1050's T-11 and T-6 features stay as they were."""
    day, scale = date(2019, 3, 3), 1.1
    path = write_store(data_dir, {day: (scale, LAYOUT)})[day]

    def held(pool, race, key, minutes, value):  # the Win board holds still from T-7 to T-6
        if pool == WIN and minutes == 7.0:
            return win_price(day, scale, race, key, 6.0)
        return value

    def wilder(pool, key, value):
        odd = (sum(key) if isinstance(key, tuple) else key if isinstance(key, int) else 1) % 2
        factor = 4.0 if odd else 0.25
        if pool == POOL_TOTAL:
            return value * 10.0
        if pool == PLACE:
            return round(value[0] * factor, 4), round(value[1] * factor, 4)
        return round(value * factor, 4)

    def late_wild(pool, race, key, minutes, value):
        value = held(pool, race, key, minutes, value)
        if minutes not in (*LATE, FINAL_MIN) or (pool == WIN and minutes == FINAL_MIN):
            return value
        return wilder(pool, key, value)

    def seven_wild(pool, race, key, minutes, value):
        value = held(pool, race, key, minutes, value)
        return wilder(pool, key, value) if minutes == 7.0 else value

    def seven_late(race, minutes):
        return v1.post_of(day, race) - timedelta(minutes=3) if minutes == 7.0 else None

    def fourteen(pool, race, key, minutes, value):
        value = held(pool, race, key, minutes, value)
        if pool == WIN and minutes == 14.0:
            return round(value * (1.5 if key % 2 else 0.7), 4)
        return value

    no_seven = tuple(s for s in STAMPS if s != 7.0)
    no_seven_pairs = tuple(s for s in PAIR_STAMPS if s != 7.0)
    draws = {
        "base": Draw(day, scale, LAYOUT, tweak=held),
        "late wild": Draw(day, scale, LAYOUT, tweak=late_wild),
        "no T-7": Draw(day, scale, LAYOUT, held, no_seven, no_seven_pairs),
        "T-7 arrives late": Draw(day, scale, LAYOUT, tweak=seven_wild, fetched=seven_late),
        "T-14 moved": Draw(day, scale, LAYOUT, tweak=fourteen),
    }
    got = {name: rows_of(v2, path, draw) for name, draw in draws.items()}
    features = feature_columns(v2)
    path_columns = pack_columns(v2, v2.PATH)
    base = got["base"]
    assert len(base) and set(features) <= set(base.columns)

    assert_same(got["late wild"], base, [*features, "y"], "rows stamped after T-6")
    assert_same(
        got["T-7 arrives late"], got["no T-7"], [*features, "y"], "a capture arriving after T-6"
    )
    assert changed_columns(base, got["no T-7"], path_columns), "the T-7 capture is not on the path"
    assert changed_columns(base, got["T-14 moved"], path_columns), "T-14 is not on the path"
    assert_same(got["T-14 moved"], base, BASE_FEATURES, "#1050's T-11 and T-6 features")


def test_cross_pool_and_volume_packs_read_their_boards_up_to_t6(v2, data_dir):
    """The cross-pool pack reads the T-6 Quinella, Place and bracket boards (another price on
    each changes it) and each pool's age (the Quinella board read from its T-11 capture, at the
    same prices, changes it); the volume pack reads the pool totals (other totals at T-20 change
    it), and with no total in the day file every volume column is missing while the path is
    there."""
    day, scale = date(2019, 3, 3), 1.1
    layout = (RaceSpec("NAK", 1, 7, TURF), RaceSpec("TOK", 2, 12, DIRT))  # no scratch, no late
    path = write_store(data_dir, {day: (scale, layout)})[day]

    def still(pool, race, key, minutes, value):  # the Quinella board holds still after T-11
        if pool == QN and minutes < 11.0:
            chances = harville_pairs(board_at(day, scale, race, 11.0))
            return pair_odds(chances[key], key, 11.0)
        return value

    def then(change):
        def tweak(pool, race, key, minutes, value):
            return change(pool, race, key, minutes, still(pool, race, key, minutes, value))

        return tweak

    def aged(pool, race, key, minutes, value):
        return None if pool == QN and minutes in (7.0, 6.0) else value

    def quinella_moved(pool, race, key, minutes, value):
        moved = pool == QN and minutes == 6.0 and 1 in key
        return round(value * 1.6, 1) if moved else value

    def place_moved(pool, race, key, minutes, value):
        moved = pool == PLACE and minutes == 6.0 and key == 2
        return (round(value[0] * 1.8, 4), round(value[1] * 1.8, 4)) if moved else value

    def bracket_moved(pool, race, key, minutes, value):
        moved = pool == BQ and minutes == 6.0 and 1 in key
        return round(value * 1.6, 1) if moved else value

    def early_volume(pool, race, key, minutes, value):
        return value * 0.5 if pool == POOL_TOTAL and minutes == 20.0 else value

    def no_volume(pool, race, key, minutes, value):
        return None if pool == POOL_TOTAL else value

    base = rows_of(v2, path, Draw(day, scale, layout, tweak=still))
    cross = pack_columns(v2, v2.CROSS_POOL)
    volume_columns = pack_columns(v2, v2.VOLUME)
    for name, change in (
        ("the Quinella board's age", aged),
        ("the T-6 Quinella prices", quinella_moved),
        ("the T-6 Place prices", place_moved),
        ("the T-6 bracket prices", bracket_moved),
    ):
        other = rows_of(v2, path, Draw(day, scale, layout, tweak=then(change)))
        assert changed_columns(base, other, cross), f"the cross-pool pack does not read {name}"

    other = rows_of(v2, path, Draw(day, scale, layout, tweak=then(early_volume)))
    assert changed_columns(base, other, volume_columns), "the volume pack does not read T-20"

    bare = rows_of(v2, path, Draw(day, scale, layout, tweak=then(no_volume)))
    assert len(bare) == len(base)
    for column in volume_columns:
        assert np.isnan(numbers(bare[column])).all(), (column, "a total was fabricated")
    assert any(np.isfinite(numbers(bare[c])).any() for c in pack_columns(v2, v2.PATH))


def test_stack_ratio_is_the_out_of_fold_export(v2, data_dir):
    """The model view is the out-of-fold stack_c4_v2 export: per checkpoint k (11, 6) one column
    is ln(p / q_k) (or p / q_k) of the export's p for that race and horse (numbered through the
    store's runners) and the T-k board's share; NaN for a runner unpriced at T-11 and for every
    runner of a race the export lacks (never a fit). A changed export changes the view. An export
    row in-sample for its race (member_train_end the race day) or without a member_train_end is
    refused (stacking.InvalidProvenance)."""
    day, scale = date(2020, 5, 10), 0.9
    days = {day: (scale, FLAT)}
    path = write_store(data_dir, days, stack=False)[day]
    races = {v1.race_id_of(day, r): r for r in FLAT}
    uncovered = v1.race_id_of(day, FLAT[-1])
    trained = date(2020, 3, 31)

    def first(day, scale, race, runner, k, q) -> float:
        return 1.0 + 0.29 * ((runner * 7 + k + race.race_no) % 9)

    def second(day, scale, race, runner, k, q) -> float:
        return 1.0 / (1.0 + 0.4 * ((runner * 5 + 2 * k) % 6))

    def ratios(prob: Prob, k: int, keys: Sequence[tuple[str, int]]) -> np.ndarray:
        out = []
        for race_id, h in keys:
            p, q = stack_p(day, scale, races[race_id], k, prob)
            out.append(math.log(p[h]) - math.log(q[h]) if h in q else math.nan)
        return np.array(out, dtype=float)

    def matches(got: np.ndarray, want: np.ndarray) -> bool:
        if not np.array_equal(np.isnan(got), np.isnan(want)):
            return False
        ok = ~np.isnan(want)
        return bool(
            np.allclose(got[ok], want[ok], rtol=1e-9, atol=1e-12)
            or np.allclose(got[ok], np.exp(want[ok]), rtol=1e-9, atol=1e-12)
        )

    for prob in (first, second):
        write_stack(data_dir, days, prob=prob, train_end=lambda d, r: trained, skip=(uncovered,))
        rows = sorted_rows(v2.day_rows(path, lag=LAG, bands=BANDS)[0])
        columns = pack_columns(v2, v2.MODEL_VIEW)
        assert columns and set(columns) <= set(rows.columns), columns
        inside = (rows["race_id"] != uncovered).to_numpy()
        keys = [k for k, i in zip(keys_of(rows), inside, strict=True) if i]
        hits = {}
        for k in CHECKPOINTS:
            want = ratios(prob, k, keys)
            assert np.isfinite(want).sum() > 20
            assert np.isnan(want).any() == (k == 11)  # fixture: a late entry unpriced at T-11
            hits[k] = [c for c in columns if matches(numbers(rows.loc[inside, c]), want)]
            assert hits[k], (prob.__name__, k, "no model-view column is the export's ratio")
        assert any(a != b for a in hits[11] for b in hits[6]), hits
        outside = rows.loc[~inside]
        assert len(outside)
        for column in columns:
            assert np.isnan(numbers(outside[column])).all(), (column, "filled without the export")

    in_sample = v1.race_id_of(day, FLAT[0])
    for case, end in (
        ("in-sample", lambda d, r: d if r == in_sample else trained),
        ("no provenance", lambda d, r: None if r == in_sample else trained),
    ):
        write_stack(data_dir, days, prob=first, train_end=end, skip=(uncovered,))
        with pytest.raises(stacking.InvalidProvenance):
            v2.day_rows(path, lag=LAG, bands=BANDS)
            pytest.fail(f"{case}: the export row was used")


# ---------------------------------------------------------------- the variants per fold


def test_each_variant_fits_only_on_days_before_its_train_end(world):
    """For every variant: the out-of-fold rows are exactly the rows of the folds' test windows,
    each with its fold's train_end (before its day), one fold label per fold, and the projection
    ln q_proj = -(ln O_T6 + y_hat) normalised within the race; raising y on every day after the
    middle fold's train_end and shuffling the features after its window leaves its predictions
    unchanged, while raising y on its training days moves them."""
    m = world.module
    rows = world.rows
    variants = list(m.VARIANTS)
    assert len(variants) == len(set(variants))
    assert set(variants) >= {*m.PACKS, m.ALL}
    days = v1.row_days(rows)
    windows = [v1.window_of(d, world.folds) for d in days]
    want = {
        (str(r), int(h))
        for r, h, w in zip(rows["race_id"], rows["horse_no"], windows, strict=True)
        if w is not None
    }
    assert len(want) > 100  # fixture: every window has rows
    by_key = keyed(rows)

    def fold_rows(frame: pd.DataFrame, fold) -> pd.DataFrame:
        frame = keyed(frame)
        return frame[(frame["day"] >= fold.test_start) & (frame["day"] <= fold.test_end)]

    for variant in variants:
        oof = keyed(world.oof(variant))
        for column in ("fold", "train_end", "y_hat", m.EXPORT):
            assert column in oof.columns, (variant, column)
        assert set(oof.index) == want, variant
        label_of: dict[date, set[str]] = {}
        for day, end, label in zip(oof["day"], oof["train_end"], oof["fold"], strict=True):
            fold = v1.window_of(day, world.folds)
            assert v1.as_date(end) == fold.train_end < day, (variant, day)
            label_of.setdefault(fold.train_end, set()).add(str(label))
        assert all(len(v) == 1 for v in label_of.values()), (variant, label_of)
        assert len({next(iter(v)) for v in label_of.values()}) == len(world.folds), variant
        ln_hat = numbers(by_key.loc[oof.index, "ln_o_t6"]) + numbers(oof["y_hat"])
        ln_q = numbers(oof[m.EXPORT])
        races = np.array([k[0] for k in oof.index], dtype=object)
        for race_id in sorted(set(races)):
            at = races == race_id
            expected = -ln_hat[at] - v1.logsumexp(-ln_hat[at])
            np.testing.assert_allclose(ln_q[at], expected, rtol=1e-9, atol=1e-9, err_msg=variant)

    middle = world.folds[1]
    changed = rows.copy()
    later = days > middle.train_end
    changed.loc[later, "y"] = numbers(rows.loc[later, "y"]) + 0.7
    changed = shuffled(changed, days > middle.test_end, shuffle_columns(m))
    shifted = rows.copy()
    earlier = days <= middle.train_end
    shifted.loc[earlier, "y"] = numbers(rows.loc[earlier, "y"]) + 0.7
    for variant in variants:
        base = fold_rows(world.oof(variant), middle)
        got = fold_rows(world.fit(changed, variant), middle)
        assert list(got.index) == list(base.index), variant
        for column in ("y_hat", m.EXPORT):
            np.testing.assert_allclose(
                numbers(got[column]),
                numbers(base[column]),
                rtol=1e-9,
                atol=1e-10,
                err_msg=f"{variant}: the fold to {middle.train_end} read a later day ({column})",
            )
        moved = fold_rows(world.fit(shifted, variant), middle)
        gap = np.abs(numbers(moved["y_hat"]) - numbers(base["y_hat"]))
        assert gap.max() > 1e-6, f"{variant}: the training targets do not reach the fit"


def test_each_pack_variant_reads_only_its_own_pack(world):
    """A pack variant is #1050's inputs plus its own pack: shuffling every other pack's columns
    over all rows leaves its predictions exactly as they were (the recency variant: every column
    pack shuffled). The fixture's signal is in the path and the stack's view: shuffling them moves
    their own variants' predictions, and shuffling every pack moves the combined variant's."""
    m = world.module
    rows = world.rows
    packs = list(m.PACKS)
    assert len(packs) == len(set(packs)) == 6
    assert {m.PATH, m.CROSS_POOL, m.VOLUME, m.MODEL_VIEW, m.RECENCY, m.RACE_TYPE} == set(packs)
    present = {p: [c for c in m.PACK_COLUMNS.get(p, ()) if c in rows.columns] for p in packs}
    for pack in column_packs(m):
        assert present[pack], pack
    every = [c for p in packs for c in present[p]]
    assert len(every) == len(set(every)), "the packs share a column"
    assert not set(every) & set(BASE_FEATURES), "a pack column is one of #1050's"
    everywhere = np.ones(len(rows), dtype=bool)

    def y_hat(frame: pd.DataFrame) -> pd.Series:
        return keyed(frame)["y_hat"]

    for pack in packs:
        others = [c for p in packs if p != pack for c in present[p]]
        base = y_hat(world.oof(pack))
        got = y_hat(world.fit(shuffled(rows, everywhere, others), pack))
        assert list(got.index) == list(base.index), pack
        np.testing.assert_allclose(
            numbers(got), numbers(base), rtol=0, atol=1e-12, err_msg=f"{pack} reads another pack"
        )

    for variant, columns in (
        (m.PATH, present[m.PATH]),
        (m.MODEL_VIEW, present[m.MODEL_VIEW]),
        (m.ALL, every),
    ):
        base = y_hat(world.oof(variant))
        got = y_hat(world.fit(shuffled(rows, everywhere, columns), variant))
        gap = np.abs(numbers(got.loc[base.index]) - numbers(base))
        assert gap.max() > 1e-9, f"{variant} does not read its pack"


def test_recency_weights_are_chosen_on_earlier_folds(world):
    """The recency variant weights its training rows by a half-life chosen walk-forward: each
    fold's `half_life` is one value of the grid; where the fold has an earlier fold it is the value
    whose own out-of-fold predictions have the least squared error of y over the earlier folds'
    test rows (on days up to this fold's train_end), and the fold predicts as that half-life alone
    does. The half-life reaches the fit (the grid's two ends predict differently), and raising y
    on every day after a fold's train_end (and shuffling the features after its window) changes
    neither that fold's half-life nor its predictions."""
    m = world.module
    rows = world.rows
    grid = world.grid
    assert len({float(h) for h in m.HALF_LIVES}) >= 2
    assert grid[0] != grid[1]
    days = v1.row_days(rows)
    y = keyed(rows)["y"]

    def in_fold(frame: pd.DataFrame, fold) -> pd.DataFrame:
        return frame[(frame["day"] >= fold.test_start) & (frame["day"] <= fold.test_end)]

    chosen = keyed(world.oof(m.RECENCY))
    assert "half_life" in chosen.columns
    alone = {h: keyed(world.fit(rows, m.RECENCY, half_lives=(h,))) for h in grid}
    spread = np.abs(numbers(alone[grid[0]]["y_hat"]) - numbers(alone[grid[1]]["y_hat"]))
    assert spread.max() > 1e-6, "the half-life does not reach the fit"

    picked: dict[date, float] = {}
    for i, fold in enumerate(world.folds):
        mine = in_fold(chosen, fold)
        values = {float(v) for v in numbers(mine["half_life"])}
        assert len(values) == 1 and values <= set(grid), (fold.test_start, values)
        picked[fold.test_start] = h = values.pop()
        if i == 0:
            continue
        sse = {}
        for value in grid:
            frame = alone[value]
            earlier = np.zeros(len(frame), dtype=bool)
            for prior in world.folds[:i]:
                earlier |= (
                    (frame["day"] >= prior.test_start) & (frame["day"] <= prior.test_end)
                ).to_numpy()
            earlier &= (frame["day"] <= fold.train_end).to_numpy()
            target = numbers(y.loc[frame.index[earlier]])
            have = np.isfinite(target)
            assert have.sum() > 20  # fixture: the earlier folds score
            sse[value] = float(((target - numbers(frame["y_hat"])[earlier]) ** 2)[have].sum())
        best = min(sse.values())
        allowed = {v for v, s in sse.items() if s <= best * (1 + 1e-9) + 1e-15}
        assert h in allowed, (fold.test_start, h, sse)
        np.testing.assert_allclose(
            numbers(mine["y_hat"]),
            numbers(in_fold(alone[h], fold).loc[mine.index, "y_hat"]),
            rtol=1e-9,
            atol=1e-10,
            err_msg=f"{fold.test_start}: the fold does not predict with its chosen half-life",
        )

    for fold in world.folds:
        changed = rows.copy()
        later = days > fold.train_end
        changed.loc[later, "y"] = numbers(rows.loc[later, "y"]) + 0.7
        changed = shuffled(changed, days > fold.test_end, shuffle_columns(m))
        got = in_fold(keyed(world.fit(changed, m.RECENCY)), fold)
        base = in_fold(chosen, fold)
        assert list(got.index) == list(base.index), fold.test_start
        assert {float(v) for v in numbers(got["half_life"])} == {picked[fold.test_start]}, (
            fold.test_start,
            "a later day chose the half-life",
        )
        np.testing.assert_allclose(
            numbers(got["y_hat"]),
            numbers(base["y_hat"]),
            rtol=1e-9,
            atol=1e-10,
            err_msg=f"{fold.test_start}: the recency fit read a later day",
        )


# ---------------------------------------------------------------- the command


@pytest.mark.parametrize("case", ["not-frozen", "frozen-with-another-spec"])
def test_run_refuses_before_the_family_is_frozen(case, request, tmp_path, monkeypatch):
    """`run` exits non-zero before it opens a day file, a store table or the stack's export,
    records nothing and exports nothing, while the family is not frozen or is frozen with another
    spec (and `run()` raises FamilyNotFrozen). Not frozen, `freeze` then freezes it without
    reading any of them, and the same store runs: the freeze was the only thing missing."""
    if case == "not-frozen":
        ran = request.getfixturevalue("ran")
        assert ran.module.FAMILY_ID == FAMILY_ID
        refused, reads = ran.refused, ran.refused_reads
        records, files = ran.refused_records, ran.refused_files
        assert ran.help.exit_code == 0, ran.help.output  # the command exists
        assert ran.freeze.exit_code == 0, ran.freeze.output
        assert not data_reads(ran.freeze_reads), data_reads(ran.freeze_reads)
        assert ran.spec_hash
        assert ran.records
    else:
        data = (tmp_path / "data").resolve()
        data.mkdir()
        monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
        module = importlib.import_module(MODULE)
        prepare(monkeypatch, data, tmp_path / "summary", RUN_DAYS, held=False, v0=False)
        monkeypatch.setattr(module, "summary_dir", lambda c: tmp_path / "summary", raising=False)
        assert module.FAMILY_ID == FAMILY_ID
        default_registry(COUNTRY).freeze_family(FAMILY_ID, {"family_id": FAMILY_ID, "not": "it"})
        with v1.watching_reads() as reads:
            refused = cli("run")
            with pytest.raises(module.FamilyNotFrozen):
                module.run()
        records = default_registry(COUNTRY).records(FAMILY_ID)
        files = exports_under(data)

    assert refused.exit_code != 0, refused.output
    assert not data_reads(reads), data_reads(reads)
    assert records == []
    assert files == []


def test_every_variant_is_scored_against_1050_and_v0_by_fold_and_by_year(ran, monkeypatch):
    """Every pack and the combined variant has one scored record per fold, licensed (jravan),
    whose metrics carry the RMSE of y of #1050's hgb-d5-lr0.1 refitted on the same folds ("v1")
    and of v0's full-era fold nowcast ("v0"), and the variant's per-race KL and log-loss gains over
    each; `by_year` pools each KL and log-loss gain over a year's folds (2020: two folds, 2021:
    one). The nine jump races of the development days are on the record."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(ran.data))
    m = ran.module
    folds = v1.folds_of(RUN_DAYS)
    labels = {nowcast_folds.fold_label(f.test_start): f for f in folds}
    assert all("jravan" in r.sources for r in ran.records)

    files = {d: v1.day_path(ran.data, d) for d in RUN_DAYS}
    rows = pd.concat(
        [nowcast_t6.day_rows(files[d], lag=LAG, bands=BANDS)[0] for d in sorted(files)],
        ignore_index=True,
    )
    v1_hat = keyed(nowcast_t6.out_of_fold(rows, variant=V1_BEST, bands=BANDS, prior_n=PRIOR_N))
    base = keyed(rows)
    v0_fits = {f.test_start: f for f in nowcast_folds.load_folds(nowcast_folds.FULL_ERA).folds}
    want_rmse: dict[str, dict[str, float]] = {}
    for label, fold in labels.items():
        at = base[(base["day"] >= fold.test_start) & (base["day"] <= fold.test_end)]
        y = numbers(at["y"])
        have = np.isfinite(y)
        model = v0_fits[fold.test_start].model
        mu = np.array([model.cell(WIN, 6, int(b)).mu for b in at["band"]], dtype=float)
        hat = numbers(v1_hat.loc[at.index, "y_hat"])
        want_rmse[label] = {
            "v1": math.sqrt(float(np.mean((y - hat)[have] ** 2))),
            "v0": math.sqrt(float(np.mean((y - mu)[have] ** 2))),
        }

    def gains(metric: str) -> bool:
        name = metric.lower()
        return "gain" in name and ("kl" in name or "loss" in name or "nll" in name)

    variants = [*m.PACKS, m.ALL]
    by_year = ran.result.by_year
    for variant in variants:
        scored = [
            r for r in ran.records if r.params.get("variant") == variant and r.status == "scored"
        ]
        assert len(scored) == len(folds), (variant, [r.params.get("variant") for r in scored])
        metrics = [x for r in scored for x in r.metrics]
        assert {x.fold for x in metrics} == set(labels), variant
        names = {x.metric.lower() for x in metrics}
        for need in (("kl", "v1"), ("kl", "v0")):
            assert any(all(w in n for w in need) and "gain" in n for n in names), (variant, need)
        for comparator in ("v1", "v0"):
            assert any(
                ("loss" in n or "nll" in n) and "gain" in n and comparator in n for n in names
            ), (variant, comparator, sorted(names))
        for label in labels:
            for comparator in ("v1", "v0"):
                found = [
                    x.value
                    for x in metrics
                    if x.fold == label
                    and "rmse" in x.metric.lower()
                    and comparator in x.metric.lower()
                    and "gain" not in x.metric.lower()
                ]
                assert found, (variant, label, comparator, sorted(names))
                for value in found:
                    assert value == pytest.approx(want_rmse[label][comparator], rel=1e-6), (
                        variant,
                        label,
                        comparator,
                    )

        years = {int(k): v for k, v in by_year[variant].items()}
        assert set(years) == {f.test_start.year for f in folds}, (variant, sorted(years))
        for name in sorted({x.metric for x in metrics if gains(x.metric)}):
            for year, table in years.items():
                inside = [
                    x
                    for x in metrics
                    if x.metric == name and labels[x.fold].test_start.year == year
                ]
                if not inside:
                    continue
                want = sum(x.value * x.n for x in inside) / sum(x.n for x in inside)
                got = table[name]
                got = getattr(got, "value", got)
                if isinstance(got, Mapping):
                    got = got.get("value", got.get("mean"))
                assert float(got) == pytest.approx(want, rel=1e-9, abs=1e-12), (
                    variant,
                    year,
                    name,
                )

    jumps = sum(r.surface == JUMP for _, layout in RUN_DAYS.values() for r in layout)
    assert jumps == 9  # fixture
    found = {n for r in ran.records for n in v1.jump_counts(r.params)}
    assert jumps in found, found


def test_exports_and_report_carry_their_provenance(ran, monkeypatch):
    """Per variant, `features/japan/nowcast_t6_v2/<variant>.parquet` under the data directory holds
    every flat runner priced at T-6 on a scored fold's test days once, by (race_id, horse_id), with
    its fold's train_end, one fold label per fold and q_proj summing to 1 over the race; the
    manifest beside them names the family, the frozen spec and each export's sha256. The report is
    written under the data directory's reports, outside the repository, and names the family."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(ran.data))
    m = ran.module
    folds = v1.folds_of(RUN_DAYS)
    want = v1.scored_keys(RUN_DAYS, folds)
    manifest = exports_dir(ran.data) / "manifest.json"
    assert manifest.is_file(), manifest
    text = manifest.read_text(encoding="utf-8")
    json.loads(text)
    assert FAMILY_ID in text and ran.spec_hash and ran.spec_hash in text
    for variant in [*m.PACKS, m.ALL]:
        path = export_path(ran.data, variant)
        assert path.is_file(), path
        frame = pd.read_parquet(path)
        missing = {"race_id", "horse_id", "horse_no", "fold", "train_end", m.EXPORT} - set(
            frame.columns
        )
        assert not missing, (variant, missing)
        keys = list(zip(texts(frame["race_id"]), texts(frame["horse_id"]), strict=True))
        assert len(keys) == len(set(keys)), variant
        assert set(keys) == want, (variant, sorted(set(keys) ^ want)[:5])
        label_of: dict[date, set[str]] = {}
        q_sum: dict[str, float] = {}
        for race_id, end, label, ln_q in zip(
            texts(frame["race_id"]),
            frame["train_end"].tolist(),
            texts(frame["fold"]),
            numbers(frame[m.EXPORT]),
            strict=True,
        ):
            fold = v1.window_of(v1.race_day(race_id), folds)
            assert v1.as_date(end) == fold.train_end, (variant, race_id, end)
            label_of.setdefault(fold.train_end, set()).add(label)
            q_sum[race_id] = q_sum.get(race_id, 0.0) + math.exp(ln_q)
        assert all(len(v) == 1 for v in label_of.values()), (variant, label_of)
        assert len({next(iter(v)) for v in label_of.values()}) == len(folds), variant
        for race_id, total in q_sum.items():
            assert total == pytest.approx(1.0, abs=1e-9), (variant, race_id)
        assert nowcast_folds.file_digest(path) in text, (variant, "the export's sha256")

    report = Path(ran.result.report_path).resolve()
    assert report.is_file(), report
    assert report.is_relative_to((ran.data / "reports").resolve()), report
    assert not report.is_relative_to(env.repo_root().resolve()), report
    assert FAMILY_ID in report.read_text(encoding="utf-8")


def test_holdout_days_are_dropped(ran):
    """D14: one holdout day's file is valid parquet (with jump races and a sharp drift), the other
    is not parquet at all. Through the refused run, `freeze` and `run`, no open or parquet read
    names a holdout day, the run succeeds, and no export row, record or jump count carries one."""
    assert all(is_holdout_day(COUNTRY, d) for d in HELD)
    assert not any(is_holdout_day(COUNTRY, d) for d in RUN_DAYS)
    assert ran.records
    reads = [*ran.refused_reads, *ran.freeze_reads, *ran.run_reads]
    held = [p for p in reads if any(d.isoformat() in p for d in HELD)]
    assert not held, held
    assert any("odds_timeseries" in p for p in ran.run_reads)  # the spies saw the day reads
    for variant in [*ran.module.PACKS, ran.module.ALL]:
        path = export_path(ran.data, variant)
        assert path.is_file(), path
        races = texts(pd.read_parquet(path, columns=["race_id"])["race_id"])
        assert not {v1.race_day(r) for r in races} & set(HELD), variant
    for record in ran.records:
        text = json.dumps(record.params, default=str)
        assert not [d for d in HELD if d.isoformat() in text], record.variant


# ---------------------------------------------------------------- #1147: the live reader's rule

# `nowcast_t6_live(rows, race_id, card, *, post_utc, now, bands=None, rule=2)`. Rule 2 (the
# default) reads the T-6 and T-11 boards through the one availability rule
# (`board.availability.board_available`, as `snapshot.live_checkpoint_by_stamp` names them): at
# decision `now`, cutoff floor(post - k), a logged page stamped by its page clock floored to the
# minute and out at its first fetch; before the wall clock post - 6 there is no T-6 board and no
# row. Rule 1 is the older reader, kept: the rows fetched by `now` with a page clock at or before
# post - k, read at that clock with no lag. Expected values come from the pages below by those
# rules, never from the module.

LIVE_RACE = "jra:2025-06-01:TOK:05"  # synthetic
LIVE_POST = datetime(2025, 6, 1, 6, 0, tzinfo=timezone.utc)
LIVE_RUNNERS = (1, 2, 3, 4, 5, 6)
LIVE_PAGES = (25, 20, 15, 12, 11, 10, 8, 7, 6, 5, 4, 3, 2)  # minutes before the post; 9 missing
LIVE_CLOCK_S, LIVE_FETCH_S = 23, 70  # each page's clock and first fetch after its stamp minute
LIVE_CARD = {"race_class": "未勝利", "surface": TURF, "distance_m": 1600, "venue": "TOK",
             "race_no": 5, "post_time_local": "2025-06-01T15:00:00+09:00"}  # fmt: skip


def live_at(minutes: float, seconds: float = 0.0) -> datetime:
    return LIVE_POST - timedelta(minutes=minutes) + timedelta(seconds=seconds)


def live_win(h: int, m: int) -> float:
    return round(1.8 + 1.7 * h + 0.04 * m * (7 - h), 2)


def live_total(pool: str, m: int) -> float:
    return (4.0e7 if pool == WIN else 2.5e7) * (1.0 + 0.03 * (30 - m))


def live_rows() -> list[dict]:
    """The logger's rows: one Win and one Place page per stamp, each with its pool total."""
    out = []
    for m in LIVE_PAGES:
        fetched = live_at(m, LIVE_FETCH_S).isoformat()
        base = {"race_id": LIVE_RACE, "snapshot_utc": fetched, "fetched_utc": fetched,
                "source_update_utc": live_at(m, LIVE_CLOCK_S).isoformat(),
                "post_utc": LIVE_POST.isoformat(), "status_raw": None}  # fmt: skip
        for h in LIVE_RUNNERS:
            lo = round(1.1 + 0.3 * h + 0.01 * m, 2)
            out.append({**base, "pool": WIN, "combination": str(h), "odds": live_win(h, m),
                        "odds_hi": None, "investment": None})  # fmt: skip
            out.append({**base, "pool": PLACE, "combination": str(h), "odds": lo,
                        "odds_hi": round(lo + 0.5, 2), "investment": None})  # fmt: skip
        for pool in (WIN, PLACE):
            out.append({**base, "pool": pool, "combination": POOL_TOTAL, "odds": None,
                        "odds_hi": None, "investment": live_total(pool, m)})  # fmt: skip
    return out


def live_pick(k: int, now: datetime, rule: int) -> int | None:
    """The page (minutes before the post) a rule reads as the T-k board at `now`."""
    fetched = [m for m in LIVE_PAGES if live_at(m, LIVE_FETCH_S) <= now]
    if rule == 2:  # stamp (the clock's minute) by post - k, out by now; decided from post - k on
        if now < live_at(k):
            return None
        ok = [m for m in fetched if m >= k]
    else:  # the clock itself by post - k
        ok = [m for m in fetched if live_at(m, LIVE_CLOCK_S) <= live_at(k)]
    return min(ok) if ok else None


def live_ln_q(m: int) -> dict[int, float]:
    inv = {h: 1.0 / live_win(h, m) for h in LIVE_RUNNERS}
    total = sum(inv.values())
    return {h: math.log(v / total) for h, v in inv.items()}


# (now, rule) -> the T-6 and T-11 pages read, by hand: the post - 6 page (clock post - 5:37) is
# after post - 6 to rule 1 but stamped post - 6 to rule 2, out at post - 4:50
LIVE_CASES = {
    (live_at(6, LIVE_FETCH_S), 2): (6, 11),
    (live_at(6, LIVE_FETCH_S), 1): (7, 12),
    (live_at(6, LIVE_FETCH_S - 1), 2): (7, 11),  # a second before post - 6's first fetch
    (live_at(6, LIVE_FETCH_S - 1), 1): (7, 12),
    (live_at(2), 2): (6, 11),
    (live_at(2), 1): (7, 12),
    (live_at(6, -30), 2): (None, 11),  # before the wall clock post - 6: no T-6 board, no row
    (live_at(6, -30), 1): (8, 12),  # post - 7 fetched only at post - 5:50
}


@pytest.mark.parametrize(("now", "rule"), list(LIVE_CASES), ids=lambda v: str(v))
def test_the_live_reader_reads_the_boards_the_rule_names(v2, now, rule):
    """Rule 2 (the default): the T-6 and T-11 boards are board_available's at `now` (the page
    stamped post - k from its first fetch on); rule 1, the older reader kept, reads the page
    clocks with no lag. #1050's features (ln O_T6, the move m) and the T-6 board's Win pool
    (vol_win_ln_t6, and its growth from T-11) come from the boards the rule names; before the wall
    clock post - 6 rule 2 gives no row."""
    m6, m11 = LIVE_CASES[(now, rule)]
    assert (m6, m11) == (live_pick(6, now, rule), live_pick(11, now, rule))  # the table, by rule
    kw = {} if rule == 2 else {"rule": 1}
    got = v2.nowcast_t6_live(
        live_rows(), LIVE_RACE, LIVE_CARD, post_utc=LIVE_POST, now=now, bands=BANDS, **kw
    )
    if m6 is None:
        assert len(got) == 0, got
        return
    got = got.sort_values("horse_no").reset_index(drop=True)
    assert [int(h) for h in got["horse_no"]] == list(LIVE_RUNNERS)
    q6, q11 = live_ln_q(m6), live_ln_q(m11)
    for i, h in enumerate(LIVE_RUNNERS):
        where = (now, rule, h)
        assert float(got["ln_o_t6"].iloc[i]) == pytest.approx(math.log(live_win(h, m6))), where
        assert float(got["m"].iloc[i]) == pytest.approx(q6[h] - q11[h], abs=1e-9), where
        p6, p11 = live_total(WIN, m6), live_total(WIN, m11)
        assert float(got["vol_win_ln_t6"].iloc[i]) == pytest.approx(math.log(p6)), where
        assert float(got["vol_win_growth_late"].iloc[i]) == pytest.approx(
            math.log(p6 / p11), abs=1e-9
        ), where
