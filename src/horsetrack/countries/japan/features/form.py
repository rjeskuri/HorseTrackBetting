"""The concept `form` (#1214; docs/feature-spec.md 2.2): horse ability and recent form, the changes
since the last run, and JRA-VAN's mining DM/TM figures.

A past run is a row of the frame's long block `runs` (JRA-VAN: JRA, NAR and overseas runs) that is
not scratched. It counts for a row once known: its `avail_utc` (the horse_runs rule, 00:00 JST of
the day after its race_date) at or before the decision time, post_utc minus 3 or 10 minutes (00:00
JST of the race day without a post time), so no run of the row's own day ever counts and form is the
same at T-3 and T-10. Holdout days' runs are dropped in the scan. "Last k" counts the horse's known
runs newest first, any jurisdiction unless a feature says JRA. Every value is a float64; a missing
one is NaN with one of its declared reasons (spec 1.2):

- an unset horse_id (JV-Data's all zeros: no run of it in the block) has every history feature
  NaN, `history_absent`; a true debut (no known run anywhere) `structurally_undefined`, as is a
  k-th last run the horse does not have;
- a JRA-only feature (market-relative form, last-3F rank, the blinkers and apprentice changes) is
  `history_absent` for a horse without a known JRA run; an item a run lacks (a NAR run's price, a
  time, a finish) is `not_published`;
- the speed figure (`speed_figure.figures`, its frozen spec) is computed once per process over
  every runs file and kept while the files and the holdout days stay the same; walk-forward, a
  run's figure does not depend on later days, so every year's build reads the same figures. A run
  without one carries the figure's own reason.

The current race comes from the frame's `card` (class, distance, surface, jockey, trainer, carried
weight) and the spine (venue), the blinkers and apprentice codes from `runner_extra` (the last JRA
run's from its own row); each counts only where its avail stamp (00:00 JST of race_date) is at or
before the decision time. DM and TM come from `mining_dm` / `mining_tm`, present only where the
row was created by the decision time (`not_yet_available` after it, `not_published` without a
row). Rulings of #1214: the jockey and trainer changes are plain flags (the change to a better or
worse one by A/E waits for wave 2's connections concept); body weight belongs to the fitness
concept; the race's projected pace is the share of front runners among the runners with a style.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import horsetrack.core.eval.holdout as holdout
from horsetrack.countries.japan.features import speed_figure
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    COUNTRY,
    decision_utc,
    development_days,
    year_files,
)
from horsetrack.countries.japan.frame.blocks.runs import BLOCKS as RUNS_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import RUNS_FIRST_YEAR, SCHEMA, UNSET_HORSE_ID
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, frame_dir

NAME = "form"
HALF_LIFE_DAYS = 180.0  # every decayed average: weight 0.5 ** (days before the race / this)
LAYOFF_DAYS = 90  # a gap of at least this many days between two runs (or to the race) is a layoff
CLASS_LEVELS = {
    "DEBUT": 0, "MAIDEN": 0, "C1": 1, "C2": 2, "C3": 3, "L": 4, "OP": 4, "G3": 5, "G2": 6, "G1": 7,
}  # fmt: skip
LAST_RUNS = 5  # last1_* .. last5_*
BEST_OF = 3  # figure_best3: the best figure of the last 3 runs with one
TREND_RUNS = STYLE_RUNS = 5  # the trend and the running style: the last 5 runs with the item
STYLE_CUTS = (0.15, 0.4, 0.7)  # style_class: 0 front runner, 1 prominent, 2 midfield, 3 rear
SMILE_BOUNDS = (1300, 1899, 2100, 2700)  # distance bands S, M, I, L, E (upper bounds, metres)
HANDEDNESS = {
    # JRA
    "SAP": "R", "HAK": "R", "FKS": "R", "NII": "L", "TOK": "L", "NAK": "R", "CKY": "L", "KYO": "R",
    "HSN": "R", "KOK": "R",
    # NAR (JV-Data venue codes): Monbetsu, Morioka, Mizusawa, Urawa, Funabashi, Oi, Kawasaki,
    # Kanazawa, Kasamatsu, Nagoya, Sonoda, Himeji, Kochi, Saga
    "30": "R", "35": "L", "36": "R", "42": "L", "43": "L", "44": "R", "45": "L", "46": "R",
    "47": "R", "48": "R", "50": "R", "51": "R", "54": "R", "55": "R",
}  # fmt: skip
STRAIGHT = {("NII", "turf", 1000)}  # Niigata's straight 1000 m: neither left nor right
ITEMS = ("finish_pct", "margin_lengths", "margin_s", "field_size", "ln_odds", "figure", "is_jra")
ROW_COLUMNS = (*KEYS, "race_date", "post_utc", "venue")
TOKYO = "Asia/Tokyo"
U, A = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT
NP, NY = Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_RUNS_IN = ("frame:spine", "frame:runs")
_CHANGE_IN = ("frame:spine", "frame:runs", "frame:card")
_EXTRA_IN = ("frame:spine", "frame:runs", "frame:runner_extra")
_KNOWN = (
    "runs: a past run counts once its avail_utc (horse_runs: 00:00 JST of the day after its "
    "race_date) is at or before the decision time, post_utc minus 3 or 10 minutes (00:00 JST of "
    "the race day without a post time); holdout days' runs are dropped in the scan"
)
_FIGURED = (
    f"{_KNOWN}; a run's speed figure uses races of earlier days and its own race's winner, all "
    "published by its avail_utc (speed_figure.SPEC, family japan-speed-figure-v1)"
)
_CARD = (
    f"{_KNOWN}; the current race's card (races and runners rule: 00:00 JST of race_date) counts "
    "only where card_avail_utc is at or before the decision time, else not_yet_available"
)
_EXTRA = (
    f"{_KNOWN}; runner_extra rows (runner_extras rule: 00:00 JST of race_date) count only where "
    "runner_extra_avail_utc is at or before the decision time, else not_yet_available"
)
_ERA = (
    "the runs block is dense from 1986 (a handful of earlier form runs); NAR and overseas runs "
    "carry no win price and no last 3F, overseas fields are partial (their winner often absent)"
)
_ERA_FIGURE = f"{_ERA}; pars burn in from 1986, so figures before about 1988 rest on thin cells"
_ERA_EXTRA = f"{_ERA}; runner_extra starts in 2003, so a last JRA run before 2003 has no codes"
_HIST = frozenset({U, A})
_HIST_NP = frozenset({U, A, NP})
_HIST_CARD = frozenset({U, A, NP, NY})
_LAST_ITEM = {
    "finish_pct": (
        "(finish_pos - 1) / (field_size - 1) of the k-th last run: 0 for a win, 1 for last; "
        "not_published without a finishing position (pulled up), structurally_undefined for a "
        "field of one",
        "none: 0 to 1",
        _HIST_NP,
    ),
    "margin_lengths": (
        "the k-th last run's beaten margin in lengths (lbw_lengths; 0 for the winner)",
        "none",
        _HIST_NP,
    ),
    "margin_s": (
        "the k-th last run's finish_time_s minus its race's winning time (the finish_pos 1 "
        "runner's time); not_published when either is missing (an overseas winner outside the "
        "block)",
        "none",
        _HIST_NP,
    ),
    "field_size": ("the k-th last run's field size (starters)", "none", _HIST_NP),
    "ln_odds": (
        "ln of the k-th last run's final JRA win odds; not_published for a NAR or overseas run "
        "(the block carries no price for them) or a JRA run without odds",
        "ln of the final win odds",
        _HIST_NP,
    ),
    "figure": (
        "the k-th last run's in-house speed figure (speed_figure.figures: s/km faster than its "
        "adjusted par); structurally_undefined for a jump run, not_published without a plausible "
        "time, history_absent where the cell had no par yet",
        "none: seconds per 1000 m",
        _HIST_NP,
    ),
    "is_jra": (
        "1 when the k-th last run was a JRA run, 0 for NAR or overseas",
        "none: 0 or 1",
        _HIST,
    ),
}


def _feature(
    name: str,
    formula: str,
    reasons: frozenset[Reason],
    *,
    inputs: tuple[str, ...] = _RUNS_IN,
    availability: str = _KNOWN,
    transform: str = "none",
    era_note: str = _ERA,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=availability,
        reasons=reasons,
        transform=transform,
        era_note=era_note,
    )


def _declarations() -> tuple[Feature, ...]:
    out = []
    for k in range(1, LAST_RUNS + 1):
        for item in ITEMS:
            formula, transform, reasons = _LAST_ITEM[item]
            figure = item == "figure"
            out.append(
                _feature(
                    f"last{k}_{item}",
                    formula.replace("k-th", {1: "1st", 2: "2nd", 3: "3rd"}.get(k, f"{k}th")),
                    reasons,
                    availability=_FIGURED if figure else _KNOWN,
                    transform=transform,
                    era_note=_ERA_FIGURE if figure else _ERA,
                )
            )
    decay = f"weights 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS)"
    change = {"inputs": _CHANGE_IN, "availability": _CARD}
    out += [
        _feature(
            "form_finish_pct_decayed",
            f"the decayed mean of finish_pct over every known run with one; {decay}",
            _HIST_NP,
        ),
        _feature(
            "form_margin_s_decayed",
            f"the decayed mean of margin_s over every known run with one; {decay}",
            _HIST_NP,
        ),
        _feature(
            "form_figure_decayed",
            f"the decayed mean of the speed figure over every known run with one; {decay}; "
            "history_absent when no run has a figure",
            _HIST,
            availability=_FIGURED,
            era_note=_ERA_FIGURE,
        ),
        _feature(
            "figure_best3",
            f"the best (highest) speed figure of the last {BEST_OF} known runs with one",
            _HIST,
            availability=_FIGURED,
            era_note=_ERA_FIGURE,
        ),
        _feature(
            "figure_trend",
            f"the least-squares slope of the speed figure over the last {TREND_RUNS} known runs "
            "with one, in run order (oldest 0); history_absent with fewer than two",
            _HIST,
            availability=_FIGURED,
            transform="none: s/km per run",
            era_note=_ERA_FIGURE,
        ),
        _feature(
            "style_early_pct",
            "the mean first-call position (running_positions[0] - 1) / (field_size - 1) over the "
            f"last {STYLE_RUNS} known runs with corner positions: 0 led, 1 last",
            _HIST_NP,
            transform="none: 0 to 1",
        ),
        _feature(
            "style_class",
            f"style_early_pct cut at {STYLE_CUTS} (a cut belongs to the class below it): 0 front "
            "runner, 1 prominent, 2 midfield, 3 rear",
            _HIST_NP,
            transform="ordinal 0 to 3",
        ),
        _feature(
            "style_last3f_rank_pct",
            "the mean within-race last-3F rank (rank - 1) / (runners with a last 3F - 1), ties "
            f"sharing the best rank, over the last {STYLE_RUNS} known runs with one (JRA only: NAR "
            "runs publish no last 3F); history_absent without a known JRA run",
            _HIST_NP,
            transform="none: 0 to 1",
        ),
        _feature(
            "form_vs_market_decayed",
            "the decayed mean over known JRA runs of (win_fav_rank - finish_pos) / (field_size - "
            f"1): positive when the horse beat its market rank; {decay}; history_absent without a "
            "known JRA run",
            _HIST_NP,
        ),
        _feature(
            "days_since_last_run",
            "days from the last known run's race_date to the race's",
            _HIST,
            transform="a spline basis of the days in the model step (spec 2.2)",
        ),
        _feature(
            "runs_since_layoff",
            f"the known runs since the last gap of at least {LAYOFF_DAYS} days (LAYOFF_DAYS) "
            "between two runs or the last run and the race: 0 first up; every known run when the "
            "horse never had a layoff (its career start begins a preparation)",
            _HIST,
            transform="none: a count",
        ),
        _feature("second_up", "1 when runs_since_layoff is 1, else 0", _HIST),
        _feature("third_up", "1 when runs_since_layoff is 2, else 0", _HIST),
        _feature(
            "class_change",
            "the card's class level minus the last known run's (CLASS_LEVELS: DEBUT = MAIDEN 0, "
            "C1 1, C2 2, C3 3, L = OP 4, G3 5, G2 6, G1 7); not_published where either class is "
            "not on the ladder (every NAR run)",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "distance_change_m",
            "the card's distance_m minus the last known run's",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "distance_band_change",
            f"1 when the card's SMILE band differs from the last known run's (upper bounds "
            f"{SMILE_BOUNDS} m: S, M, I, L, E), else 0",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "surface_change",
            "1 when the card's surface differs from the last known run's, else 0",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "venue_change",
            "1 when the race's venue (the spine's) differs from the last known run's, else 0",
            _HIST_NP,
        ),
        _feature(
            "direction_change",
            "1 when the race's course runs the other way from the last known run's (HANDEDNESS: "
            "left, right, or straight for Niigata's 1000 m), else 0; not_published for a venue "
            "without one on record (overseas)",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "jockey_change",
            "1 when the card's jockey_code differs from the last known run's, else 0 (a plain "
            "flag: the change by A/E waits for the connections concept)",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "trainer_change",
            "1 when the card's trainer_code differs from the last known run's, else 0",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "carried_weight_change_kg",
            "the card's actual_wt_kg minus the last known run's (any jurisdiction)",
            _HIST_CARD,
            **change,
        ),
        _feature(
            "apprentice_change",
            "1 when the runner's apprentice code (runner_extra) differs from its last known JRA "
            "run's, else 0; history_absent without a known JRA run",
            _HIST_CARD,
            inputs=_EXTRA_IN,
            availability=_EXTRA,
            era_note=_ERA_EXTRA,
        ),
        _feature(
            "blinkers_change",
            "1 when the runner's blinkers code (runner_extra) differs from its last known JRA "
            "run's, else 0; history_absent without a known JRA run",
            _HIST_CARD,
            inputs=_EXTRA_IN,
            availability=_EXTRA,
            era_note=_ERA_EXTRA,
        ),
        _feature(
            "race_projected_pace",
            "the share of front runners (style_class 0) among the race's runners with a style; "
            "structurally_undefined when every runner is a true debut, history_absent when none "
            "has a style otherwise",
            _HIST,
            transform="none: 0 to 1, the same for every runner of the race",
        ),
    ]
    for kind in ("dm", "tm"):
        upper = kind.upper()
        for item, text in (("value", "figure"), ("rank", "rank in the field")):
            out.append(
                _feature(
                    f"mining_{kind}_{item}",
                    f"JRA-VAN data mining {upper}'s {text} for the runner (mining_{kind}_{item}) "
                    "where its row was created by the decision time",
                    frozenset({NP, NY}),
                    inputs=("frame:spine", f"frame:mining_{kind}"),
                    availability=(
                        "mining_predictions rule: the row's created stamp "
                        f"(mining_{kind}_avail_utc) at or before the decision time, else "
                        "not_yet_available; no row (or a row without the item) not_published"
                    ),
                    era_note="mining predictions cover the frame's years (2003 on)",
                )
            )
    return tuple(out)


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The runs, with each run's figure and race-relative items, once per process
# ---------------------------------------------------------------------------------------------

_READ = (
    *speed_figure.INPUT_COLUMNS, "race_class", "field_size", "lbw_lengths", "running_positions",
    "win_odds", "win_fav_rank", "jockey_code", "trainer_code", "actual_wt_kg",
)  # fmt: skip


@dataclass(frozen=True)
class _History:
    """The development days' non-scratched runs of every runs file, sorted by horse code and newest
    first, with `horses` and `races` naming their codes."""

    key: tuple
    runs: pd.DataFrame
    horses: pd.Index
    races: pd.Index


_CACHE: list[_History] = []  # one entry: the last history read in this process


def _runs_folder() -> Path:
    return frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent


def _history() -> _History:
    """The runs with their figures, from the cache while the runs files, the holdout days and the
    figure's spec are unchanged."""
    files = year_files(_runs_folder())
    last = int(files[-1].stem) if files else RUNS_FIRST_YEAR
    start, end = date(RUNS_FIRST_YEAR, 1, 1), date(last, 12, 31)
    calendar = (start + timedelta(days=k) for k in range((end - start).days + 1))
    held = tuple(d for d in calendar if holdout.is_holdout_day(COUNTRY, d))
    stamps = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
    key = (stamps, held, json.dumps(speed_figure.SPEC, sort_keys=True))
    if _CACHE and _CACHE[0].key == key:
        return _CACHE[0]
    _CACHE.clear()
    if files:
        dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
        table = dataset.to_table(columns=list(_READ), filter=development_days(start, end))
    else:
        table = SCHEMA.empty_table().select(list(_READ))
    history = _enriched(key, table)
    _CACHE.append(history)
    return history


def _first_call(column: pa.ChunkedArray) -> np.ndarray:
    """The first position of each run's running_positions (NaN without one)."""
    lengths = pc.fill_null(pc.list_value_length(column), 0)
    has = pc.greater(lengths, 0).to_numpy(zero_copy_only=False)
    out = np.full(len(column), np.nan)
    if has.any():
        first = pc.list_element(column.filter(pa.array(has)), 0)
        out[has] = first.to_numpy(zero_copy_only=False)
    return np.where(out > 0, out, np.nan)


def _num(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _enriched(key: tuple, table: pa.Table) -> _History:
    """Every development-day run's figure (over all runs, scratched ones included, as the figure's
    contract has it), then the non-scratched runs with the items form reads."""
    first_call = _first_call(table.column("running_positions"))
    frame = table.drop_columns(["running_positions"]).to_pandas(
        strings_to_categorical=True, date_as_object=False
    )
    del table
    figures = speed_figure.figures(frame)
    keep = ~frame["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    race = pd.Categorical(frame["race_id"].astype(str))
    horse = pd.Categorical(frame["horse_id"].astype(str))
    race_code = race.codes.astype(np.int64)
    time, finish = _num(frame["finish_time_s"]), _num(frame["finish_pos"])
    field, fav = _num(frame["field_size"]), _num(frame["win_fav_rank"])
    jra = (frame["jurisdiction"] == "jra").to_numpy(dtype=bool, na_value=False)
    # the race's winning time (its finish_pos 1 runners') and each run's within-race last-3F rank
    winning = np.full(len(race.categories), np.nan)
    won = keep & (finish == 1) & np.isfinite(time)
    np.fmin.at(winning, race_code[won], time[won])
    last3f = _num(frame["last_3f_s"])
    ranked = keep & (last3f > 0)
    by_race = pd.Series(last3f[ranked]).groupby(race_code[ranked])
    rank = by_race.rank(method="min").to_numpy()
    count = by_race.transform("count").to_numpy()
    l3f_pct = np.full(len(frame), np.nan)
    odds = _num(frame["win_odds"])
    with np.errstate(divide="ignore", invalid="ignore"):
        l3f_pct[ranked] = np.where(count > 1, (rank - 1) / (count - 1), np.nan)
        finish_pct = np.where(field > 1, (finish - 1) / (field - 1), np.nan)
        early_pct = np.where(field > 1, (first_call - 1) / (field - 1), np.nan)
        market = np.where(jra & (field > 1), (fav - finish) / (field - 1), np.nan)
        ln_odds = np.where(jra & (odds > 0), np.log(odds), np.nan)
    runs = pd.DataFrame(
        {
            "horse": horse.codes.astype(np.int32),
            "race": race_code.astype(np.int32),
            "day": pd.to_datetime(frame["race_date"]).to_numpy("datetime64[D]").astype(np.int32),
            "avail": _utc_ns(frame["avail_utc"]),
            "is_jra": jra,
            "venue": frame["venue"],
            "distance": _num(frame["distance_m"]),
            "surface": frame["surface"],
            "class_level": _num(frame["race_class"].astype(object).map(CLASS_LEVELS)),
            "field_size": field,
            "finish_pct": finish_pct,
            "finish_known": np.isfinite(finish),
            "margin_lengths": _num(frame["lbw_lengths"]),
            "margin_s": time - winning[race_code],
            "ln_odds": ln_odds,
            "figure": figures["figure"].to_numpy(dtype=float),
            "figure_reason": pd.Categorical(figures["figure_reason"]),
            "early_pct": early_pct,
            "l3f_pct": l3f_pct,
            "market": market,
            "jockey": frame["jockey_code"],
            "trainer": frame["trainer_code"],
            "weight": _num(frame["actual_wt_kg"]),
        }
    )[keep]
    order = np.lexsort(
        (-runs["race"].to_numpy(), -runs["day"].to_numpy(), runs["horse"].to_numpy())
    )
    runs = runs.iloc[order].reset_index(drop=True)
    return _History(key, runs, pd.Index(horse.categories), pd.Index(race.categories))


def _utc_ns(values: pd.Series) -> np.ndarray:
    """Aware times as int64 nanoseconds since the epoch (NaT: the largest int64, never known)."""
    stamps = pd.to_datetime(values, utc=True).dt.tz_localize(None)
    out = stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return np.where(stamps.isna().to_numpy(), np.iinfo(np.int64).max, out)


def _take(values: pd.Series, index: np.ndarray) -> np.ndarray:
    """`values` at `index`, a categorical as its objects (None where missing)."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        codes = values.cat.codes.to_numpy()[index]
        labels = np.append(np.asarray(values.cat.categories, dtype=object), None)
        return labels[np.where(codes < 0, len(labels) - 1, codes)]
    return values.to_numpy()[index]


# ---------------------------------------------------------------------------------------------
# The current race: card, runner_extra and mining rows
# ---------------------------------------------------------------------------------------------


_LIVE_BLOCK_OVERLAY: ContextVar[dict[str, pd.DataFrame] | None] = ContextVar(
    "_LIVE_BLOCK_OVERLAY", default=None
)


@contextmanager
def live_block_overlay(blocks: Mapping[str, pd.DataFrame]) -> Iterator[None]:
    """Temporarily overlay live race-day runner block rows (`card`, `card_going`, `card_weights`)
    for races not yet ingested into historical `frame/runners/<block>/<year>.parquet` files."""
    token = _LIVE_BLOCK_OVERLAY.set({str(k): v.copy() for k, v in blocks.items()})
    try:
        yield
    finally:
        _LIVE_BLOCK_OVERLAY.reset(token)


def get_live_block_overlay(block: str) -> pd.DataFrame | None:
    active = _LIVE_BLOCK_OVERLAY.get()
    return None if active is None else active.get(block)


def _block_rows(
    block: str, columns: list[str], keys: pd.DataFrame, years: set[int], *, required: bool
) -> pd.DataFrame:
    """The frame block's rows (KEYS and `columns`) of `keys`, aligned to them (missing: null),
    from its files of `years`; a missing file is a FileNotFoundError when `required`, else no
    rows."""
    keys = keys.loc[:, list(KEYS)].astype(str).reset_index(drop=True)
    wanted = pa.array(sorted(set(keys["race_id"])), pa.string())
    tables = []
    overlay = get_live_block_overlay(block)
    for year in sorted(years):
        path = frame_dir() / "runners" / block / f"{year}.parquet"
        if not path.is_file():
            if required and overlay is None:
                build = f"horsetrack japan frame build --year {year} --block {block}"
                raise FileNotFoundError(f"{path} is missing: `{build}`")
            continue
        add_input(path)
        found = pq.read_table(
            path, columns=[*KEYS, *columns], filters=ds.field("race_id").isin(wanted)
        )
        tables.append(found.to_pandas())
    if overlay is not None and not overlay.empty:
        ov = overlay.copy().astype({k: str for k in KEYS if k in overlay.columns})
        for col_req in [*KEYS, *columns]:
            if col_req not in ov.columns:
                ov[col_req] = np.nan
        tables.append(ov[[*KEYS, *columns]])
    if not tables:
        return keys.reindex(columns=[*KEYS, *columns])
    found = pd.concat(tables, ignore_index=True).astype({k: str for k in KEYS})
    return keys.merge(found.drop_duplicates(list(KEYS), keep="last"), on=list(KEYS), how="left")


def _year_of(race_ids: np.ndarray) -> set[int]:
    return {int(str(r).split(":")[1][:4]) for r in race_ids}


def _strings(values: pd.Series) -> np.ndarray:
    return values.astype(object).where(values.notna(), None).to_numpy()


def _differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1.0 where a and b differ, 0.0 where equal, NaN where either is missing."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    missing = pd.isna(a) | pd.isna(b)
    return np.where(missing, np.nan, (a != b).astype(float))


def _band(distance: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(distance), np.searchsorted(SMILE_BOUNDS, distance, "left"), np.nan)


def _direction(venue: np.ndarray, surface: np.ndarray, distance: np.ndarray) -> np.ndarray:
    out = np.array([HANDEDNESS.get(v) for v in venue], dtype=object)
    straight = [(v, s, d) in STRAIGHT for v, s, d in zip(venue, surface, distance, strict=True)]
    out[np.asarray(straight, dtype=bool)] = "S"
    return out


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


class _Out:
    """The feature columns being built: values (float64) and reasons (a Reason's value or None)."""

    def __init__(self, base: np.ndarray) -> None:
        self.base, self.columns = base, {}

    def put(self, name: str, values: np.ndarray, reason: object, *, history: bool = True) -> None:
        """`values` with `reason` (a Reason, or reason values per row) where NaN; a history
        feature takes the row's own reason (unset horse, true debut) first."""
        values = np.asarray(values, dtype=float)
        if isinstance(reason, Reason):
            why = np.full(len(values), reason.value, dtype=object)
        else:
            why = np.asarray(reason, dtype=object)
        if history:
            why = np.where(pd.notna(self.base), self.base, why)
        self.columns[name] = values
        self.columns[name + REASON_SUFFIX] = np.where(np.isnan(values), why, None)


def _group_rank(group: np.ndarray) -> np.ndarray:
    """0, 1, 2 ... within each run of equal values of the sorted `group`."""
    index = np.arange(len(group))
    start = np.ones(len(group), dtype=bool)
    start[1:] = group[1:] != group[:-1]
    return index - np.maximum.accumulate(np.where(start, index, 0)) if len(group) else index


def _scatter(n: int, rows: np.ndarray, values: np.ndarray, fill: object = np.nan) -> np.ndarray:
    """An n-long array of `fill` with `values` at `rows`."""
    out = np.full(n, fill, dtype=object if fill is None or isinstance(fill, str) else float)
    out[rows] = values
    return out


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The form features of `rows` (keys, race_date, post_utc, venue) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the form rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    at = decision_utc(rows, decision).reset_index(drop=True)
    day_start = pd.to_datetime(rows["race_date"]).dt.tz_localize(TOKYO).dt.tz_convert("UTC")
    at_ns = _utc_ns(at.where(at.notna(), day_start))
    today = pd.to_datetime(rows["race_date"]).to_numpy("datetime64[D]").astype(np.int64)
    horse = rows["horse_id"].astype(str)
    unset = horse.str.fullmatch(UNSET_HORSE_ID.strip("^$")).to_numpy(dtype=bool)

    history = _history()
    for path in year_files(_runs_folder(), last_year):
        add_input(path)
    runs = history.runs
    code = np.where(unset, -1, history.horses.get_indexer(horse))
    # every (row, known run) pair: rows in order, each horse's runs newest first
    by_horse = runs["horse"].to_numpy()
    lo, hi = np.searchsorted(by_horse, code, "left"), np.searchsorted(by_horse, code, "right")
    length = np.where(code >= 0, hi - lo, 0)
    r = np.repeat(np.arange(n), length)
    run = np.repeat(lo - (np.cumsum(length) - length), length) + np.arange(len(r))
    known = runs["avail"].to_numpy()[run] <= at_ns[r]
    r, run = r[known], run[known]
    rank = _group_rank(r)
    col = {c: _take(runs[c], run) for c in runs.columns}
    count = np.bincount(r, minlength=n)
    has_runs = count > 0
    jra_count = np.bincount(r, weights=col["is_jra"].astype(float), minlength=n)
    base = np.where(unset, A.value, np.where(has_runs, None, U.value)).astype(object)
    out = _Out(base)

    # the last k runs; a k-th run the horse does not have is structurally undefined
    for k in range(1, LAST_RUNS + 1):
        pick = rank == k - 1
        rk = r[pick]

        def why(per_run: object, rk: np.ndarray = rk) -> np.ndarray:
            return _scatter(n, rk, per_run, U.value)

        def value(item: str, pick: np.ndarray = pick, rk: np.ndarray = rk) -> np.ndarray:
            return _scatter(n, rk, col[item][pick].astype(float))

        one = col["finish_known"][pick] & (col["field_size"][pick] <= 1)
        out.put(f"last{k}_finish_pct", value("finish_pct"), why(np.where(one, U.value, NP.value)))
        for item in ("margin_lengths", "margin_s", "field_size", "ln_odds"):
            out.put(f"last{k}_{item}", value(item), why(NP.value))
        out.put(f"last{k}_figure", value("figure"), why(col["figure_reason"][pick]))
        out.put(f"last{k}_is_jra", value("is_jra"), U)

    # decayed averages over every known run with the item
    weight = 0.5 ** ((today[r] - col["day"]) / HALF_LIFE_DAYS)

    def decayed(item: str) -> np.ndarray:
        x = col[item]
        ok = np.isfinite(x)
        total = np.bincount(r[ok], weights=weight[ok] * x[ok], minlength=n)
        mass = np.bincount(r[ok], weights=weight[ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(mass > 0, total / mass, np.nan)

    jra_only = np.where(jra_count > 0, NP.value, A.value).astype(object)
    out.put("form_finish_pct_decayed", decayed("finish_pct"), NP)
    out.put("form_margin_s_decayed", decayed("margin_s"), NP)
    out.put("form_figure_decayed", decayed("figure"), A)
    out.put("form_vs_market_decayed", decayed("market"), jra_only)

    # the last runs with an item: the figure's best and trend, the running style
    def latest(item: str, kept: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok = np.isfinite(col[item])
        rows_ok, x = r[ok], col[item][ok]
        nth = _group_rank(rows_ok)
        return rows_ok[nth < kept], x[nth < kept], nth[nth < kept]

    rr, x, _ = latest("figure", BEST_OF)
    best = np.full(n, -np.inf)
    np.maximum.at(best, rr, x)
    out.put("figure_best3", np.where(np.isfinite(best), best, np.nan), A)
    rr, y, nth = latest("figure", TREND_RUNS)
    m = np.bincount(rr, minlength=n).astype(float)
    pos = m[rr] - 1 - nth  # run order, the oldest 0
    sx, sy = np.bincount(rr, pos, n), np.bincount(rr, y, n)
    sxx, sxy = np.bincount(rr, pos * pos, n), np.bincount(rr, pos * y, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out.put(
            "figure_trend", np.where(m >= 2, (m * sxy - sx * sy) / (m * sxx - sx * sx), np.nan), A
        )

    def mean_of_latest(item: str) -> np.ndarray:
        rr, x, _ = latest(item, STYLE_RUNS)
        total, seen = np.bincount(rr, x, n), np.bincount(rr, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(seen > 0, total / seen, np.nan)

    early = mean_of_latest("early_pct")
    style = np.where(np.isnan(early), np.nan, np.searchsorted(STYLE_CUTS, early, "left"))
    out.put("style_early_pct", early, NP)
    out.put("style_class", style, NP)
    out.put("style_last3f_rank_pct", mean_of_latest("l3f_pct"), jra_only)

    # the layoff: the runs before the first gap of LAYOFF_DAYS or more, counting back from the race
    first = rank == 0
    previous = np.empty_like(col["day"])
    previous[1:] = col["day"][:-1]
    previous = np.where(first, today[r], previous)
    layoff = (previous - col["day"]) >= LAYOFF_DAYS
    seen = np.cumsum(layoff)
    group = np.cumsum(first) - 1
    before = seen - (seen - layoff)[first][group]  # layoffs from the race back to this run
    since = np.where(has_runs, np.bincount(r[before == 0], minlength=n), np.nan)
    r0 = r[first]
    out.put("days_since_last_run", _scatter(n, r0, today[r0] - col["day"][first]), U)
    out.put("runs_since_layoff", since, U)
    out.put("second_up", np.where(has_runs, since == 1, np.nan), U)
    out.put("third_up", np.where(has_runs, since == 2, np.nan), U)

    last = {c: v[first] for c, v in col.items()}
    _changes(out, rows, at_ns, r0, last, n)
    _equipment(out, rows, at_ns, r, col, history, jra_count)
    _projected_pace(out, rows, style, unset, has_runs)
    _mining(out, rows, at_ns)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse,
            **{c: out.columns[c] for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)},
        }
    )


def _changes(
    out: _Out, rows: pd.DataFrame, at_ns: np.ndarray, r0: np.ndarray, last: dict, n: int
) -> None:
    """The changes from the last known run (`last`, its items at the rows `r0`) to the card."""
    card = _block_rows(
        "card",
        ["race_class", "distance_m", "surface", "jockey_code", "trainer_code", "actual_wt_kg",
         "card_avail_utc", "has_card"],
        rows,
        _year_of(rows["race_id"].to_numpy()),
        required=True,
    )  # fmt: skip
    present = _num(card["has_card"]) == 1
    late = present & (_utc_ns(card["card_avail_utc"]) > at_ns)
    why = np.where(late, NY.value, NP.value).astype(object)

    def now(values: np.ndarray) -> np.ndarray:  # the card's value where it counts at d
        return np.where(present & ~late, values, None if values.dtype == object else np.nan)

    def before(item: str, fill: object = np.nan) -> np.ndarray:
        return _scatter(n, r0, last[item], fill)

    distance = now(_num(card["distance_m"]))
    surface = now(_strings(card["surface"]))
    venue = rows["venue"].astype(object).where(rows["venue"].notna(), None).to_numpy()
    level = now(_num(card["race_class"].astype(object).map(CLASS_LEVELS)))
    out.put("class_change", level - before("class_level"), why)
    out.put("distance_change_m", distance - before("distance"), why)
    band = _band(distance) - _band(before("distance"))
    out.put("distance_band_change", np.where(np.isnan(band), np.nan, band != 0), why)
    out.put("surface_change", _differs(surface, before("surface", None)), why)
    out.put("venue_change", _differs(venue, before("venue", None)), NP)
    here = _direction(venue, surface, distance)
    there = _direction(before("venue", None), before("surface", None), before("distance"))
    out.put("direction_change", _differs(here, there), why)
    out.put(
        "jockey_change", _differs(now(_strings(card["jockey_code"])), before("jockey", None)), why
    )
    trainer = now(_strings(card["trainer_code"]))
    out.put("trainer_change", _differs(trainer, before("trainer", None)), why)
    weight = now(_num(card["actual_wt_kg"]))
    out.put("carried_weight_change_kg", weight - before("weight"), why)


def _equipment(
    out: _Out,
    rows: pd.DataFrame,
    at_ns: np.ndarray,
    r: np.ndarray,
    col: dict,
    history: _History,
    jra_count: np.ndarray,
) -> None:
    """The blinkers and apprentice codes (runner_extra) against the last known JRA run's."""
    n = len(rows)
    jra = col["is_jra"].astype(bool)
    rows_jra, first = np.unique(r[jra], return_index=True)  # pairs are newest first per row
    past = pd.DataFrame(
        {
            "race_id": np.asarray(history.races, dtype=object)[col["race"][jra][first]],
            "horse_id": rows["horse_id"].astype(str).to_numpy()[rows_jra],
        }
    )
    items = ["runner_extra_blinkers_code", "runner_extra_apprentice_code"]
    stamps = ["runner_extra_avail_utc", "has_runner_extra"]
    current = _block_rows(
        "runner_extra", [*items, *stamps], rows, _year_of(rows["race_id"].to_numpy()), required=True
    )
    before = _block_rows(
        "runner_extra", items, past, _year_of(past["race_id"].to_numpy()), required=False
    )
    present = _num(current["has_runner_extra"]) == 1
    late = present & (_utc_ns(current["runner_extra_avail_utc"]) > at_ns)
    why = np.where(jra_count > 0, np.where(late, NY.value, NP.value), A.value).astype(object)
    for name, item in (("blinkers_change", items[0]), ("apprentice_change", items[1])):
        now = np.where(present & ~late, _strings(current[item]), None)
        then = _scatter(n, rows_jra, _strings(before[item]), None)
        out.put(name, _differs(now, then), why)


def _projected_pace(
    out: _Out, rows: pd.DataFrame, style: np.ndarray, unset: np.ndarray, has_runs: np.ndarray
) -> None:
    """The share of front runners among each race's runners with a style."""
    race, _ = pd.factorize(rows["race_id"].astype(str))
    styled = ~np.isnan(style)
    front = np.bincount(race, (styled & (style == 0)).astype(float))
    with_style = np.bincount(race, styled.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        pace = np.where(with_style > 0, front / with_style, np.nan)[race]
    all_debut = np.bincount(race, (~unset & ~has_runs).astype(float)) == np.bincount(race)
    out.put("race_projected_pace", pace, np.where(all_debut[race], U.value, A.value), history=False)


def _mining(out: _Out, rows: pd.DataFrame, at_ns: np.ndarray) -> None:
    """DM and TM where the runner's row was created by the decision time."""
    years = _year_of(rows["race_id"].to_numpy())
    for kind in ("dm", "tm"):
        p = f"mining_{kind}_"
        found = _block_rows(
            f"mining_{kind}",
            [p + "value", p + "rank", p + "avail_utc", f"has_mining_{kind}"],
            rows,
            years,
            required=True,
        )
        present = _num(found[f"has_mining_{kind}"]) == 1
        known = present & (_utc_ns(found[p + "avail_utc"]) <= at_ns)
        why = np.where(present & ~known, NY.value, NP.value).astype(object)
        for item in ("value", "rank"):
            out.put(p + item, np.where(known, _num(found[p + item]), np.nan), why, history=False)


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the runs known
    at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the form live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study (#1215, docs/experiments/missing-values-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
