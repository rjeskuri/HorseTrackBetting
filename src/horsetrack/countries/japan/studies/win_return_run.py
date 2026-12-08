"""The real run of the first Win return study on the feature store (#1294, epic #1185).

`studies.win_return` holds the machinery; this module feeds it the store and records the run.

- `study_spec()`: `win_return.build_spec` with this run's frozen choices: the decisions BET (the
  betting-time decision, #1290) and T-3 (the challenger); the families of waves 1 and 2
  (`missing_values_run.FAMILIES`, `missing_values_wave2.FAMILIES`: the pre-registered handful of
  each concept's features), the market family extended by `LATE_ADDED`, #1291's late tier;
  `LATE` (every late-tier column of the market family); per decision each concept's declared
  fill (`Concept.fill_at(decision)`); `RIDGE_GRID`, `LATE_GRID`, `INNER_SPLITS`; D9's embargo
  (`config/folds.yaml`); the scored quarters, every complete development quarter from 2021Q1
  before the holdout's start (`config/holdout.yaml`); D7's bootstrap (`config/scoring.yaml`) with
  `BOOTSTRAP_SEED`; `ODDS_EDGES` and `NULL_SEEDS` for the matched bettor; the Win payout rate of
  `config/jra.yaml`; plus the data rules, the sources, the quarters earlier studies already read
  and what this run leaves out (wave 3, #1293's forecast, the earlier-quarter diagnostic).
- `displayed_odds(share, race_id, payout_rate=)`: the Win price each runner's board displayed,
  rebuilt from the store's shares. A share is q = (1/O) / sum(1/O) over the board
  (`features/market.py`), and JRA rounds every displayed price O down to the 0.1 grid (breakage),
  so payout_rate / q = O x payout_rate x sum(1/O) overstates O (family v1's rule). Per race the
  favourite's price is searched up the grid from 0.1 for the first common scale that puts every
  priced runner within GRID_TOLERANCE (relative) of the grid, no price above 9999.9: the base
  board. Every whole multiple of it fits too, so when the board's prices in tenths share a common
  factor g the first fit is the board / g, not the board. The displayed prices are the multiple,
  the favourite at least 1.0 and no price above 9999.9, whose payout_rate x sum(1/O) over the
  race's priced runners is nearest 1 on a log scale (breakage puts a full board's at or a little
  above 1); the shares' normalisation does not enter, and a board with no common factor comes
  back whole at any realistic payout_rate. A race no scale fits falls back, flagged: payout_rate / q
  rounded down to the grid, an upper bound on the displayed price.
- `load_frames(spec, counts)`: per decision, per year from 2003 to the last quarter's, the store
  files of every family's concept at the decision (column-scoped, holdout days dropped in the scan),
  the frame's runs (`venue`, `finish_pos`, `is_scratched`, through `holdout.development_filter`)
  and its `y_price` labels (`y_final_win_odds`, `y_win_dividend`, read only for the development
  races kept), as `win_return`'s study frames (`ln_share_at_d` gives the board at d,
  `displayed_odds` its prices); `counts` gets the fallback races per quarter.
- `run_study(...)`: refuses an `out_dir` inside the repository, freezes the spec before `load(spec)`
  is called, scores (`win_return.score_study`: one record per variant, the fold models under
  `win_return.model_dir`) and writes the private report through `write_report` under `out_dir`. A
  failure after the freeze appends one failed record per variant (the identity a scored run gives
  it) and re-raises. The holdout is never opened.
- `win_return_command`: `horsetrack japan win-return`, the run and the registry summary.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, development_filter
from horsetrack.core.eval.leaderboard import rows_from_registry, shrink
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Reason
from horsetrack.countries.japan.features.registry import default_registry as feature_registry
from horsetrack.countries.japan.features.store import MINUTES, development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.studies import missing_values_run as wave1
from horsetrack.countries.japan.studies import missing_values_wave2 as wave2
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.speed_run import markdown_table
from horsetrack.countries.japan.studies.training_span_run import write_committed_summary

COUNTRY = "japan"
SOURCES = ("jravan", "jrdb", "teamnave")  # the store's market, jrdb and form inputs (D21)
DECISIONS = ("BET", "T-3")
FIRST_YEAR = 2003
FIRST_QUARTER = "2021Q1"  # the late tier is defined from 2020-09-26 (#1291)
# #1291's late tier added to wave 1's market family (which already holds win_velocity_10m)
LATE_ADDED = [
    "win_phase_t5_d",
    "win_velocity_5m",
    "win_rank_change_t5_d",
    "place_phase_t5_d",
    "xp_place_lo_gap_change_t5",
    "xp_quinella_gap_change_t5",
]
FAMILIES = {
    "market": [*wave1.FAMILIES["market"], *LATE_ADDED],
    **{k: list(v) for k, v in wave1.FAMILIES.items() if k != "market"},
    **{k: list(v) for k, v in wave2.FAMILIES.items()},
}
RIDGE_GRID = (1.0, 100.0, 10000.0)
LATE_GRID = (100.0, 10000.0, 1000000.0)  # the late tier at least as shrunk as the rest
INNER_SPLITS = 2
BOOTSTRAP_SEED = 1294
ODDS_EDGES = (2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 100.0)
NULL_SEEDS = (1, 2, 3, 4, 5)
BET_PRE_LATE = "win_ln_share_t2"
TENTHS = 10.0  # JRA displays Win prices on the 0.1 grid, rounded down (breakage)
MIN_TENTHS = 10  # the lowest Win price a board displays, 1.0
MAX_TENTHS = 99_999  # the search's cap: no displayed price above 9999.9
# Relative distance from the grid a rebuilt price may have: each price is read through float32
# (half an ulp, 6e-8, each), and a ratio of two of them doubles that; a looser tolerance with an
# uncapped search finds false scales for boards that are off the grid.
GRID_TOLERANCE = 2e-7
SEARCH_BLOCK = 128  # candidate favourite prices tried at once
BY_QUARTER = "fallback_races_by_quarter"  # the load tally's fallback races per quarter
RUN_COLUMNS = ("venue", "finish_pos", "is_scratched")
PRICE_COLUMNS = ("y_final_win_odds", "y_win_dividend")
ALREADY_READ = {
    "2022Q1": "#1215, #1240 (T-10), #1272 (T-3): winner log loss of fills vs the market",
    "2023Q3": "#1215, #1240 (T-10), #1272 (T-3): winner log loss of fills vs the market",
    "2025Q2": "#1215, #1240 (T-10), #1272 (T-3): winner log loss of fills vs the market",
    "2026Q2": "#1215, #1240 (T-10), #1272 (T-3): winner log loss of fills vs the market",
}
DATA_RULES = {
    "store": "feature store <concept>/<decision>/<YYYY>.parquet, development days only, "
    "2003 to the last scored quarter's year",
    "board_at_d": "the market concept's Win ln share of the board out by the instant d: at T-3 "
    "win_ln_share_t3; at BET win_ln_share_t5 + win_phase_t5_d, and before 2020-09-26 (the phase "
    "source_not_yet_existing, JRA-VAN's last pre-close board carried) win_ln_share_t2",
    "odds_d": "the Win price the board at d displayed, rebuilt per race from the shares at d: "
    "the base board is the first common scale, searching the favourite's price up the 0.1 grid "
    "from 0.1, that puts every priced runner within a relative 2e-7 of the 0.1 grid with no "
    "price above 9999.9; every whole multiple of it fits too (a common factor of the board's "
    "prices in tenths), and the board is the multiple, the favourite at least 1.0 and no price "
    "above 9999.9, whose payout_rate x sum(1/odds) over the race's priced runners is nearest 1 "
    "on a log scale (ties to the lower multiple); a race no scale fits falls back to "
    "payout_rate / share rounded down to the 0.1 grid "
    "(an upper bound on the displayed price), its races counted per quarter; q_d is 1/odds_d "
    "renormalised over the race's priced runners",
    "rows": "every card runner of the store; priced at d when the share at d is present; a "
    "runner priced at d and scratched later is in the choice set and refunded",
    "won": "frame long/runs finish_pos == 1 (dead heats co-win)",
    "starter": "not long/runs is_scratched",
    "final_odds": "frame y_price y_final_win_odds (the ceiling's price only)",
    "win_dividend": "frame y_price y_win_dividend (per ¥100, the money a winning bet is paid)",
    "meeting": "race_date x venue",
    "market_build": "the market concept as rebuilt under #1288 (a logged checkpoint takes each "
    "stamp's latest capture by its time) and #1325 (an unlogged stamp takes Team-Nave's "
    "highest-seq poll first); v2 read the build before them",
    "wave_3": "going, course_draw and field_relative are built but their study (#1278) is open: "
    "this frozen spec uses waves 1 and 2 only; wave 3 joins as a later run of the frozen "
    "protocol, like #1293's forecast",
}
NOT_IN_THIS_RUN = {
    "forecast_price": "#1293's final-odds forecast: a later run of this frozen protocol",
    "wave_3": "#1278's concepts: a later run of this frozen protocol",
    "diagnostic_quarters": "the quarters before 2021Q1 (late tier undefined): a separate "
    "diagnostic, not part of this family",
}


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def bootstrap_settings() -> dict:
    """D7's bootstrap from config/scoring.yaml, with this study's fixed seed."""
    return wave1.bootstrap_settings() | {"seed": BOOTSTRAP_SEED}


def _holdout_start() -> date:
    start = load_country_yaml(COUNTRY, "holdout")["holdout"]["start"]
    return start if isinstance(start, date) else date.fromisoformat(str(start))


def scored_quarters(first: str = FIRST_QUARTER) -> list[str]:
    """Every complete development quarter from `first` that ends before the holdout's start."""
    before = _holdout_start()
    out, year, q = [], int(first[:4]), int(first[-1])
    while True:
        end = date(year + (q == 4), 1 if q == 4 else 3 * q + 1, 1) - timedelta(days=1)
        if end >= before:
            return out
        out.append(f"{year}Q{q}")
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)


def late_tier() -> list[str]:
    """The market family's columns in #1291's late tier (their era note names it)."""
    features = feature_registry()
    return [
        c
        for c in FAMILIES["market"]
        if "#1291" in features.feature(c).era_note
        and Reason.SOURCE_NOT_YET_EXISTING in features.feature(c).reasons
    ]


def payout_rate() -> float:
    return 1.0 - float(load_country_yaml(COUNTRY, "jra")["pools"]["WIN"]["takeout"])


def study_spec() -> dict:
    features = feature_registry()
    fills = {d: {c: features.concept(c).fill_at(d).value for c in FAMILIES} for d in DECISIONS}
    spec = wr.build_spec(
        families=FAMILIES,
        fills=fills,
        late=late_tier(),
        decisions=DECISIONS,
        quarters=scored_quarters(),
        ridge_grid=RIDGE_GRID,
        late_grid=LATE_GRID,
        inner_splits=INNER_SPLITS,
        embargo_days=load_country_scheme(COUNTRY).embargo_days,
        bootstrap=bootstrap_settings(),
        odds_edges=ODDS_EDGES,
        null_seeds=NULL_SEEDS,
        payout_rate=payout_rate(),
    )
    return spec | {
        "sources": list(SOURCES),
        "data": dict(DATA_RULES),
        "already_read": dict(ALREADY_READ),
        "not_in_this_run": dict(NOT_IN_THIS_RUN),
    }


# ---------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------


def _years(spec: Mapping) -> list[int]:
    return list(range(FIRST_YEAR, max(int(q[:4]) for q in spec["quarters"]) + 1))


def _read(path: Path, columns: list[str], keep=None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    table = pq.read_table(path, columns=list(dict.fromkeys(columns)), filters=keep)
    return table.to_pandas(ignore_metadata=True)


def _share_columns(decision: str) -> list[str]:
    if decision == "BET":
        return ["win_ln_share_t5", "win_phase_t5_d", "win_phase_t5_d__reason", BET_PRE_LATE]
    return [f"win_ln_share_t{MINUTES[decision]}"]


def ln_share_at_d(frame: pd.DataFrame, decision: str) -> np.ndarray:
    """The Win ln share of the board out by the instant d (the spec's data rule)."""
    if decision != "BET":
        return frame[f"win_ln_share_t{MINUTES[decision]}"].to_numpy(dtype=float)
    late = frame["win_ln_share_t5"].to_numpy(dtype=float) + frame["win_phase_t5_d"].to_numpy(
        dtype=float
    )
    early = (frame["win_phase_t5_d__reason"] == Reason.SOURCE_NOT_YET_EXISTING.value).to_numpy()
    return np.where(early, frame[BET_PRE_LATE].to_numpy(dtype=float), late)


def _grid_prices(share: np.ndarray, payout_rate: float) -> np.ndarray | None:
    """One race's displayed prices from its priced runners' shares: the base unit, the first
    favourite's price in tenths from 1 whose scale puts every runner within GRID_TOLERANCE of the
    grid, no price above MAX_TENTHS, then `_nearest_multiple` of it; None when no scale fits (or
    a single share fixes none)."""
    if len(share) < 2:
        return None
    ratio = share.max() / share  # each runner's price over the favourite's
    top = int(MAX_TENTHS * (1.0 + GRID_TOLERANCE) / ratio.max())
    for start in range(1, top + 1, SEARCH_BLOCK):
        favourite = np.arange(start, min(start + SEARCH_BLOCK, top + 1), dtype=float)
        tenths = favourite[:, None] * ratio[None, :]
        fits = (np.abs(tenths - np.rint(tenths)) <= GRID_TOLERANCE * tenths).all(axis=1)
        if fits.any():
            return _nearest_multiple(np.rint(tenths[fits.argmax()]), payout_rate)
    return None


def _nearest_multiple(unit: np.ndarray, payout_rate: float) -> np.ndarray | None:
    """The prices k x unit / TENTHS of a race's base board `unit` (in tenths; every multiple fits
    the grid, so k is the common factor of the board's tenths) whose payout_rate x sum(1/O) is
    nearest 1 on a log scale, ties to the lower k, among the k with the favourite at least
    MIN_TENTHS and no price above MAX_TENTHS; None when no k is."""
    low, high = -(-MIN_TENTHS // int(unit.min())), MAX_TENTHS // int(unit.max())
    if low > high:
        return None
    near = payout_rate * TENTHS * float(np.sum(1.0 / unit))  # payout_rate x sum(1/O) is near / k
    k = max(1, int(near))
    if near * near > k * (k + 1):  # nearer k + 1 than k on a log scale
        k += 1
    return min(max(k, low), high) * unit / TENTHS


def displayed_odds(
    share: np.ndarray, race_id: np.ndarray, *, payout_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per row the Win price its race's board displayed, rebuilt from the shares q (module
    docstring), and whether the race fell back to payout_rate / q rounded down to the 0.1 grid.
    A NaN share is unpriced (NaN odds, not a fallback); a race's rows need not be contiguous."""
    share = np.asarray(share, dtype=float)
    odds = np.full(len(share), np.nan)
    fallback = np.zeros(len(share), dtype=bool)
    rows = np.flatnonzero(np.isfinite(share) & (share > 0))
    if not len(rows):
        return odds, fallback
    codes, _ = pd.factorize(np.asarray(race_id, dtype=object)[rows])
    order = np.argsort(codes, kind="stable")
    for race in np.split(rows[order], np.flatnonzero(np.diff(codes[order])) + 1):
        prices = _grid_prices(share[race], payout_rate)
        if prices is None:
            odds[race] = np.floor(payout_rate / share[race] * TENTHS) / TENTHS
            fallback[race] = True
        else:
            odds[race] = prices
    return odds, fallback


def _quarter(race_date: pd.Series) -> pd.Series:
    days = pd.to_datetime(race_date)
    return days.dt.year.astype(str) + "Q" + days.dt.quarter.astype(str)


def store_builds(spec: Mapping) -> dict[str, str]:
    """Each concept's build identity at each decision and the frame tables': hashes over the
    manifests and build records of the years read."""
    years = [str(y) for y in _years(spec)]
    builds = {}
    for decision in spec["decisions"]:
        for concept in spec["families"]:
            manifest = store_dir() / concept / decision / "manifest.json"
            if not manifest.is_file():
                continue
            entries = json.loads(manifest.read_text("utf-8")).get("years", {})
            digest = hashlib.sha256(
                json.dumps({y: entries.get(y, {}).get("sha256") for y in years}).encode()
            ).hexdigest()[:16]
            name = f"store_{concept}_{decision}"
            builds[name] = f"{concept}/{decision}/{years[0]}-{years[-1]}@{digest}"
    for block in ("runs", "y_price"):
        digest = hashlib.sha256()
        for y in years:
            record = frame_dir() / "_build" / f"{block}-{y}.json"
            digest.update(record.read_bytes() if record.is_file() else b"no record")
        builds[f"frame_{block}"] = f"{block}/{years[0]}-{years[-1]}@{digest.hexdigest()[:16]}"
    return dict(sorted(builds.items()))


def _load_year(spec: Mapping, decision: str, year: int, tally: dict) -> pd.DataFrame:
    keep = development_days(date(year, 1, 1), date(year, 12, 31))
    base = store_dir()
    families = spec["families"]
    extra = ["win_late_share", "win_ln_share_t20", "win_ln_share_open"] if decision == "BET" else []
    frame = _read(
        base / "market" / decision / f"{year}.parquet",
        [*KEYS, "race_date", *_share_columns(decision), *extra, *families.get("market", [])],
        keep,
    )
    for concept, columns in families.items():
        if concept == "market":
            continue
        other = _read(base / concept / decision / f"{year}.parquet", [*KEYS, *columns], keep)
        frame = frame.merge(other, on=list(KEYS), how="left", validate="one_to_one")
    runs = _read(
        frame_dir() / "long" / "runs" / f"{year}.parquet",
        [*KEYS, *RUN_COLUMNS],
        development_filter(COUNTRY, date(year, 1, 1), date(year, 12, 31)),
    )
    frame = frame.merge(runs, on=list(KEYS), how="left", validate="one_to_one")
    races = ds.field("race_id").isin(pd.unique(frame["race_id"]).tolist())
    prices = _read(
        frame_dir() / "runners" / "y_price" / f"{year}.parquet", [*KEYS, *PRICE_COLUMNS], races
    )
    frame = frame.merge(prices, on=list(KEYS), how="left", validate="one_to_one")
    ln_d = ln_share_at_d(frame, decision)
    if decision == "BET":  # the pre-2020-09-26 rule against the late share, where it identifies
        early = (frame["win_phase_t5_d__reason"] == Reason.SOURCE_NOT_YET_EXISTING.value).to_numpy()
        share = frame["win_late_share"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            implied = (
                share * frame["win_ln_share_open"].to_numpy(dtype=float)
                - frame["win_ln_share_t20"].to_numpy(dtype=float)
            ) / (share - 1.0)
        check = early & np.isfinite(implied) & np.isfinite(ln_d)
        tally["bet_t2_rule_checked"] = tally.get("bet_t2_rule_checked", 0) + int(check.sum())
        tally["bet_t2_rule_mismatch"] = tally.get("bet_t2_rule_mismatch", 0) + int(
            (np.abs(implied - ln_d)[check] > 1e-4).sum()
        )
    odds_d, fallback = displayed_odds(
        np.exp(ln_d), frame["race_id"].to_numpy(), payout_rate=spec["payout_rate"]
    )
    fell_back = frame.loc[fallback, ["race_id"]].assign(quarter=_quarter(frame["race_date"]))
    tally["fallback_races"] = tally.get("fallback_races", 0) + int(fell_back["race_id"].nunique())
    tally["fallback_rows"] = tally.get("fallback_rows", 0) + int(fallback.sum())
    by_quarter = tally.setdefault(BY_QUARTER, {})
    for quarter, races in fell_back.groupby("quarter")["race_id"].nunique().items():
        by_quarter[quarter] = by_quarter.get(quarter, 0) + int(races)
    out = pd.DataFrame(
        {
            "race_id": frame["race_id"].astype(str).to_numpy(),
            "horse_id": frame["horse_id"].astype(str).to_numpy(),
            "race_date": pd.to_datetime(frame["race_date"]).to_numpy(),
            "meeting_id": (
                pd.to_datetime(frame["race_date"]).dt.strftime("%Y-%m-%d")
                + ":"
                + frame["venue"].astype(str)
            ).to_numpy(),
            "odds_d": odds_d,
            "final_odds": pd.to_numeric(frame["y_final_win_odds"]).to_numpy(dtype=float),
            "won": (pd.to_numeric(frame["finish_pos"], errors="coerce") == 1).to_numpy(),
            "win_dividend": pd.to_numeric(frame["y_win_dividend"]).to_numpy(dtype=float),
            "starter": ~frame["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool),
        }
    )
    columns = [c for cols in families.values() for c in cols]
    features = frame[columns].astype(float).reset_index(drop=True)
    tally["rows"] = tally.get("rows", 0) + len(out)
    tally["rows_without_runs"] = tally.get("rows_without_runs", 0) + int(
        frame["venue"].isna().sum()
    )
    tally["rows_unpriced_at_d"] = tally.get("rows_unpriced_at_d", 0) + int(
        (~np.isfinite(out["odds_d"].to_numpy())).sum()
    )
    winners = out["won"].to_numpy(dtype=bool)
    tally["winners_without_dividend"] = tally.get("winners_without_dividend", 0) + int(
        (winners & ~np.isfinite(out["win_dividend"].to_numpy())).sum()
    )
    return pd.concat([out, features], axis=1)


def load_frames(spec: Mapping, counts: dict | None = None) -> dict[str, pd.DataFrame]:
    """The study frame per decision from the store (module docstring); `counts` (if given) gets
    the tallies per decision."""
    frames = {}
    for decision in spec["decisions"]:
        tally: dict = {}
        parts = [_load_year(spec, decision, year, tally) for year in _years(spec)]
        frame = pd.concat(parts, ignore_index=True)
        frame = frame.sort_values(["race_date", "race_id", "horse_id"], kind="stable")
        frames[decision] = frame.reset_index(drop=True)
        tally |= {
            "races": int(frame["race_id"].nunique()),
            "first_day": str(frame["race_date"].min().date()),
            "last_day": str(frame["race_date"].max().date()),
        }
        if counts is not None:
            counts[decision] = tally
    return frames


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def _shrunk(registry: Registry) -> pd.DataFrame:
    """This family's leaderboard rows, shrunk over its playable (decision-time) rows; the
    ceiling's rows (look-ahead) keep their raw return."""
    rows = [r for r in rows_from_registry(registry) if r.family_id == wr.FAMILY_ID]
    playable = shrink([r for r in rows if r.selection == "decision_time"])
    table = [
        {
            "option_id": r.option_id,
            "selection": r.selection,
            "return_per_100": r.return_per_100,
            "ci_lo": r.ci_lo,
            "ci_hi": r.ci_hi,
            "shrunk_per_100": r.shrunk_per_100,
            "shrunk_lo_per_100": r.shrunk_lo_per_100,
            "n_bets": r.n,
            "n_meetings": r.n_meetings,
            "status": r.status,
            "variants_searched": r.variants_searched,
        }
        for r in [*playable, *(r for r in rows if r.selection != "decision_time")]
    ]
    return pd.DataFrame(table)


def _matched_summary(nulls: pd.DataFrame) -> pd.DataFrame:
    matched = nulls[(nulls["null"] == wr.MATCHED) & (nulls["period"] == wr.ALL)]
    if matched.empty:
        return matched
    keys = ["model", "decision", "price"]
    grouped = matched.groupby(keys, sort=False)
    out = grouped.agg(
        n_bets=("n_bets", "first"),
        seeds=("seed", "count"),
        mean_return_per_100=("return_per_100", "mean"),
        min_return_per_100=("return_per_100", "min"),
        max_return_per_100=("return_per_100", "max"),
        mean_lo=("lo", "mean"),
        mean_hi=("hi", "mean"),
    )
    return out.reset_index()


def _would_be(dropped: pd.DataFrame) -> pd.DataFrame:
    b = dropped[dropped["reason"] == wave1.WINNER_UNPRICED]
    if b.empty:
        return b
    return (
        b.groupby(["decision", "quarter"])
        .agg(races=("race_id", "count"), would_be_stake=("would_be_stake", "sum"))
        .reset_index()
    )


def render_report(
    result: wr.StudyResult,
    spec: Mapping,
    counts: Mapping,
    about: Mapping[str, str],
    shrunk: pd.DataFrame,
) -> str:
    returns = result.returns
    keys = ["model", "decision", "price"]
    overall = returns[returns["period"] == wr.ALL]
    by_quarter = returns[returns["period"] != wr.ALL]
    betting = spec["betting_row"]
    head = overall[
        (overall["model"] == betting["model"])
        & (overall["decision"] == betting["decision"])
        & (overall["price"] == betting["price"])
    ]
    ll = result.log_loss
    lines = [
        f"# First Win return study (Japan, #{wr.TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave). Return per ¥100 = 100 x "
        "receipts / stakes, flat ¥100 when p x O >= 1, settled at the actual Win dividend "
        "(refunds and dead heats); lo and hi are one-sided bounds at the bootstrap level, whole "
        "meetings resampled (D7). Nothing is adopted (D16, D17, D19).",
        "",
        *(f"- {key}: {value}" for key, value in about.items()),
        "",
        f"Variants searched (models x decisions x prices x rules, failures included): "
        f"{spec['variants']}. The betting row (pre-declared): `{betting['model']}` at "
        f"`{betting['price']}` at {betting['decision']}.",
        "",
        "## The betting row, all scored quarters",
        "",
        markdown_table(head),
        "",
        "## Every variant, all scored quarters (raw)",
        "",
        markdown_table(overall.sort_values(keys)),
        "",
        "## Leaderboard rows of this family (raw and shrunk)",
        "",
        "Shrunk by `core.eval.leaderboard.shrink` over this family's decision-time rows (the "
        "ceiling's look-ahead rows keep their raw return; the country leaderboard shrinks over "
        "its whole WIN pool).",
        "",
        markdown_table(shrunk),
        "",
        "## The market-only bettor matched on volume and odds band, all scored quarters",
        "",
        f"Over the {len(spec['null_seeds'])} null seeds; plain cash returns 100 per ¥100.",
        "",
        markdown_table(_matched_summary(result.nulls)),
        "",
        "## Paired per-race winner log loss against both market nulls (gain: positive is better)",
        "",
        markdown_table(ll[ll["period"] == wr.ALL]),
        "",
        "### By quarter",
        "",
        markdown_table(ll[ll["period"] != wr.ALL]),
        "",
        "## Returns by quarter",
        "",
        markdown_table(by_quarter.sort_values([*keys, "period"])),
        "",
        "## Data",
        "",
        markdown_table(
            [
                {"decision": d, **{k: x for k, x in v.items() if k != BY_QUARTER}}
                for d, v in counts.items()
            ]
        ),
        "",
        "### Races priced by the fallback, per decision and quarter",
        "",
        "No common scale put these races' shares on the 0.1 grid, so every priced runner's odds_d "
        "is payout_rate / q rounded down to the grid: an upper bound on the price the board "
        "displayed (breakage rounds each displayed price down), so the rule may back a runner "
        "whose displayed price gave p x O < 1.",
        "",
        markdown_table(
            [
                {"decision": d, "quarter": quarter, "races": races}
                for d, v in counts.items()
                for quarter, races in sorted(v.get(BY_QUARTER, {}).items())
            ]
        ),
        "",
        *wave1.render_dropped(result.dropped.drop(columns=["would_be_stake"])),
        "### The stake the betting row would have placed on the (b) races (never settled)",
        "",
        markdown_table(_would_be(result.dropped)),
        "",
        "## Quarters earlier studies already read",
        "",
        markdown_table(
            [{"quarter": q, "read_by": v} for q, v in spec.get("already_read", {}).items()]
        ),
        "",
        "## Fits (per model x decision x quarter)",
        "",
        markdown_table(result.fits.drop(columns=["coef"], errors="ignore")),
        "",
        "## Fold models exported",
        "",
        markdown_table(result.artifacts),
        "",
        "## Failures",
        "",
        markdown_table([{"key": k, "error": v} for k, v in result.failures.items()]),
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    spec_hash: str
    report_path: Path
    failed: int


def _failed_records(error: str, git_sha: str, builds: Mapping[str, str], spec: Mapping) -> list:
    return [
        wr.variant_record(
            spec,
            key,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            status="failed",
            notes={"error": error},
        )
        for key in wr.variant_keys(spec)
    ]


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    spec: dict | None = None,
    load: Callable[[dict], dict[str, pd.DataFrame]] | None = None,
    log: Callable[[str], None] | None = None,
) -> RunOutcome:
    """Freeze, read, score, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    spec = study_spec() if spec is None else spec
    git_sha = _git_sha()
    spec_hash = registry.freeze_family(wr.FAMILY_ID, spec)  # before any store file is opened
    say = log or (lambda message: None)
    builds: dict[str, str] = {}
    counts: dict = {}
    try:
        if load is None:
            builds = store_builds(spec)
            frames = load_frames(spec, counts)
        else:
            frames = load(spec)
            counts = {
                d: {"rows": len(f), "races": int(f["race_id"].nunique())} for d, f in frames.items()
            }
        say(f"frames: {json.dumps(counts, sort_keys=True)}")
        result = wr.score_study(
            frames,
            spec=spec,
            registry=registry,
            git_sha=git_sha,
            sources=SOURCES,
            data_builds=builds,
            log=log,
        )
    except Exception as exc:
        registry.append_many(_failed_records(f"{type(exc).__name__}: {exc}", git_sha, builds, spec))
        raise
    about = {
        "family": f"`{wr.FAMILY_ID}`, spec sha256 `{spec_hash}`",
        "hypothesis": wr.HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frames",
        "spec": "`" + json.dumps(spec, sort_keys=True) + "`",
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    folder = out_dir / "win-return"
    report = write_report(
        folder / f"{wr.FAMILY_ID}-{spec_hash[:16]}.md",
        render_report(result, spec, counts, about, _shrunk(registry)),
        sources=SOURCES,
    )
    for name in ("returns", "log_loss", "nulls", "dropped", "bets"):
        table = getattr(result, name)
        target = folder / f"{wr.FAMILY_ID}-{spec_hash[:16]}-{name}.parquet"
        table.assign(
            **{c: table[c].astype(str) for c in table.columns if table[c].dtype == object}
        ).to_parquet(target, index=False)
    return RunOutcome(spec_hash=spec_hash, report_path=report, failed=len(result.failures))


def win_return_command(
    out: Annotated[
        Path | None, typer.Option("--out", help="Report directory, outside the repository.")
    ] = None,
) -> None:
    """Run the frozen first Win return study (#1294) on the feature store's development days;
    the private report goes under the reports dir, the fold models under the data dir, and the
    registry summary is rewritten. Prints no figure."""
    registry = default_registry(COUNTRY)
    outcome = run_study(
        out_dir=out,
        registry=registry,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    write_committed_summary(registry, wr.FAMILY_ID)
    typer.echo(
        json.dumps(
            {
                "family_id": wr.FAMILY_ID,
                "spec_hash": outcome.spec_hash,
                "report_path": str(outcome.report_path),
                "failures": outcome.failed,
            },
            indent=2,
        )
    )
