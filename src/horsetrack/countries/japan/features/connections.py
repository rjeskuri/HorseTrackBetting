"""The concept `connections` (#1236; docs/feature-spec.md 2.3): the jockey's and the trainer's
decayed rates and A/E against the final price with their splits, the jockey-trainer pair, and the
trainer by the horse's run number.

A ride is a non-scratched row of the frame's long block `runs` in SPEC["jurisdictions"] (JRA only:
NAR and overseas rows carry other licensing bodies' codes for the people, the block holds only part
of their fields and no price, so they count only as the horse's history), known once its
`avail_utc` (00:00 JST of the day after its race_date) is at or before the decision time d, so no
ride of the race day counts and a value is the same at T-3 and T-10 unless the card is stamped
between them. Holdout days' runs are dropped in the scan. won = finish_pos 1, top3 = finish_pos
<= 3, q = (1/O) / sum_j (1/O_j) over the race's starters with a final win price O (spec 1.3). A
ride weighs w = 0.5 ** ((race day - ride day) / SPEC["half_life_days"]).

A cell (a person's rides of one kind) has `<cell>_starts` = sum w (0.0 for a known person without a
ride in it) and, with k = SPEC["prior_starts"] and the cell population's decayed means p (win), p3
(top 3), and over its priced rides p' (win) and qbar (q), pooled over every known ride of the kind
(all persons, the same weights):

    win = (sum w won + k p) / (starts + k),  top3 = (sum w top3 + k p3) / (starts + k)
    ae  = (sum' w won + k p') / (sum' w q + k qbar)   (sum' over the priced rides)

A cell without a ride has its rates missing, `history_absent`. The pair is shrunk toward the
product of the separate rates on the odds scale relative to the population, logit(m) =
logit(jockey_win) + logit(trainer_win) - logit(p) (top 3 alike with p3), its A/E toward
m_ae = jockey_ae x trainer_ae / (p' / qbar). The surface x distance (SMILE band), venue and run
number cells follow the race and runner; the situation cells (debut, layoff, transfer, class drop,
from the horse's any-jurisdiction history) and the jockey's price bands (final win odds,
PRICE_BANDS) are columns of the person, the same for every runner of the person on a day.

The race-day jockey and trainer are the card's codes where `has_card` is 1 and `card_avail_utc` is
at or before d, never the race's own runs row: a missing code makes that person's features (and
the pair's) `not_published`, a card stamped after d every feature of the runner
`not_yet_available`. The people masters are not read (static current values).

`SPEC` is the frozen pre-registration (family FAMILY, `freeze_spec`): one half-life and one prior
strength for the concept, chosen by `tune` on the early folds, the rides before
SPEC["tuned_until"] (2013-01-01: every tuning row precedes every quarter a wave-1 study scores on,
the training-span test's from 2016-Q1, the country scheme's from 2020-Q1, and the missing-value
study's around the 2014-06-07 reform, the Team-Nave start and recent years); #1236 chose 730 days
and 100 starts over SPEC["grid"] (its prior grid extended once past 100, the first run's edge).
`run_tuning` is that tuning run with its registry records and private report; `coverage_report`
the private reasons and coverage by year of the built store. History and live are one function:
the history builder hands it the year's spine, the live builder the day's card (`{"card": <the
day's spine rows>}`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

import horsetrack.core.eval.holdout as holdout
from horsetrack.core import paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features import form
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    BET,
    COUNTRY,
    DECISIONS,
    MANIFEST,
    _build_id,
    decision_utc,
    development_days,
    store_dir,
    year_files,
)
from horsetrack.countries.japan.frame.blocks.runs import RUNS_FIRST_YEAR, SCHEMA, UNSET_HORSE_ID
from horsetrack.countries.japan.frame.build import code_version
from horsetrack.countries.japan.frame.spec import add_input

NAME = "connections"
FAMILY = "japan-connections-v1"
SPEC = {
    "half_life_days": 730.0,
    "prior_starts": 100.0,
    "grid": {
        "half_life_days": [30.0, 60.0, 120.0, 180.0, 365.0, 730.0, 1460.0, 2920.0],
        "prior_starts": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
    },
    "tuned_until": "2013-01-01",
    "jurisdictions": ["jra"],
    "price_bands": {"fav": [1.0, 5.0], "mid": [5.0, 20.0], "long": [20.0, None]},
    "objective": (
        "chronological CV over calendar-year folds of the rides before tuned_until (the first year "
        "history only): the pooled mean Bernoulli log loss of four forecasts of each ride's win, "
        "the jockey's and the trainer's shrunk win rate and q x their shrunk A/E (priced rides, "
        "clipped to [1e-6, 1 - 1e-6]), each from the rides of earlier days"
    ),
}
PRICE_BANDS = {
    band: (float(lo), math.inf if hi is None else float(hi))
    for band, (lo, hi) in SPEC["price_bands"].items()
}  # band -> [lo, hi) of the final win odds
SITUATIONS = ("debut", "layoff", "transfer", "class_drop")
INDEX_CAP = 4  # run and campaign indices: 1, 2, 3, then 4 and later pooled
STATS = ("win", "top3", "ae", "starts")
SOURCES = ("jravan",)
METRIC = "logloss_win_forecasts"
EPOCH_HALF_LIVES = 256.0  # the running sums rebase every this many half-lives (2**256 is finite)
TOKYO = "Asia/Tokyo"
U, A = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT
NP, NY = Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE
X_COLUMNS = ("n", "won", "top3", "n_priced", "won_priced", "q")  # the summed items of a ride
_N, _WON, _TOP3, _NP, _WONP, _Q = range(len(X_COLUMNS))

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_INPUTS = ("frame:spine", "frame:runs", "frame:card")
_AVAIL = (
    "runs: a ride counts once its avail_utc (horse_runs: 00:00 JST of the day after its race_date) "
    "is at or before the decision time, post_utc minus 3 or 10 minutes, so no ride of the race day "
    "counts; holdout days' runs are dropped in the scan. card: the jockey, trainer, surface and "
    "distance count only where has_card is 1 and card_avail_utc is at or before the decision time "
    "(else every feature of the runner not_yet_available); never the race's own runs row"
)
_ERA = (
    "rides are JRA runs, dense from 1986 in the runs block; NAR and overseas runs count only as "
    "the horse's history (debut, layoff, transfer, class drop, run and campaign indices); a JRA "
    "race without final prices adds to the rates but not to the A/E"
)
_CELLS = {
    "": "every ride of the card's {who}",
    "surface_distance": (
        "the {who}'s rides on the race's surface and SMILE band (the card's surface and "
        f"distance_m; upper bounds {form.SMILE_BOUNDS} m)"
    ),
    "venue": "the {who}'s rides at the race's venue (the spine's)",
    "debut": "the {who}'s rides on a horse's first run in any jurisdiction (spec 1.5)",
    "layoff": (
        "the {who}'s rides first up after a layoff (the horse's previous run, any jurisdiction, "
        f"at least {form.LAYOFF_DAYS} days earlier)"
    ),
    "transfer": (
        "the {who}'s rides on the first run after a transfer (the horse's previous run, any "
        "jurisdiction, under another trainer_code)"
    ),
    "class_drop": (
        "the {who}'s rides on a class drop (the race's form.CLASS_LEVELS level below the horse's "
        "previous run's; a class off the ladder is no drop)"
    ),
}
_STAT = {
    "starts": "decayed starts: sum of w over the cell's known rides (0.0 for a known person "
    "without one)",
    "win": "(sum w won + k p) / (starts + k), p the cell population's decayed win rate",
    "top3": "(sum w top3 + k p3) / (starts + k), p3 the cell population's decayed top-3 rate",
    "ae": "A/E against the final price over the cell's priced rides: (sum w won + k p') / "
    "(sum w q + k qbar), p' and qbar the population's decayed win rate and mean q there",
}
_PAIR_STAT = {
    "starts": _STAT["starts"],
    "win": "(sum w won + k m) / (starts + k), logit(m) = logit(jockey_win) + logit(trainer_win) "
    "- logit(p), p the population's decayed win rate",
    "top3": "(sum w top3 + k m3) / (starts + k), logit(m3) = logit(jockey_top3) + "
    "logit(trainer_top3) - logit(p3)",
    "ae": "(sum w won + k qbar m_ae) / (sum w q + k qbar) over the priced rides, m_ae = "
    "jockey_ae x trainer_ae / (p' / qbar)",
}
_DECAY = (
    "w = 0.5 ** ((race day - ride day) / SPEC['half_life_days']), k = SPEC['prior_starts'] "
    f"(family {FAMILY})"
)


def _feature(name: str, formula: str, reasons: frozenset[Reason], transform: str) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=_INPUTS,
        availability=_AVAIL,
        reasons=reasons,
        transform=transform,
        era_note=_ERA,
    )


def _cell_features(cell: str, text: str, stats: dict, extra: frozenset[Reason]) -> list[Feature]:
    out = []
    for stat in STATS:
        reasons = frozenset({NP, NY}) | extra
        if stat != "starts":
            reasons |= {A}
        transform = "none: decayed starts" if stat == "starts" else "none: a shrunk rate"
        formula = f"{text}; {stats[stat]}; {_DECAY}"
        out.append(_feature(f"{cell}_{stat}", formula, reasons, transform))
    return out


def _declarations() -> tuple[Feature, ...]:
    out = []
    for who in ("jockey", "trainer"):
        for split, text in _CELLS.items():
            cell = f"{who}_{split}" if split else who
            out += _cell_features(cell, text.format(who=who), _STAT, frozenset())
        if who == "jockey":
            for band, (lo, hi) in PRICE_BANDS.items():
                text = f"the jockey's rides at final win odds in [{lo:g}, {hi:g}) (PRICE_BANDS)"
                out += _cell_features(f"jockey_price_{band}", text, _STAT, frozenset())
    pair = "the rides of the card's jockey with the card's trainer"
    out += _cell_features("jockey_trainer", pair, _PAIR_STAT, frozenset())
    run_index = (
        "the trainer's rides at the runner's run index with the trainer (1 + the horse's earlier "
        "runs, any jurisdiction, with that trainer_code: 1, 2, 3, then 4 and later pooled); "
        "history_absent for an unset horse_id"
    )
    out += _cell_features("trainer_run_index", run_index, _STAT, frozenset({A}))
    up_index = (
        "the trainer's rides at the runner's index in its campaign (1 + form's runs_since_layoff: "
        "1 first up after a layoff, 2, 3, then 4 and later pooled; a debut ride has none); "
        "history_absent for an unset horse_id, structurally_undefined for a true debut"
    )
    out += _cell_features("trainer_up_index", up_index, _STAT, frozenset({A, U}))
    return tuple(out)


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The rides: each with its items, situations and indices
# ---------------------------------------------------------------------------------------------

_READ = (
    "horse_id", "race_id", "race_date", "jurisdiction", "venue", "distance_m", "surface",
    "race_class", "jockey_code", "trainer_code", "is_scratched", "finish_pos", "win_odds",
    "avail_utc",
)  # fmt: skip


@dataclass(frozen=True)
class _Prepared:
    """`rides`: the rides (SPEC jurisdictions, not scratched), per column a numpy array; `runs`:
    every non-scratched run of any jurisdiction sorted by (horse, day), for the runner's indices;
    the Index of each coded column (`horse`, `jockey`, `trainer`, `venue`, `surface`)."""

    key: tuple
    rides: dict[str, np.ndarray]
    runs: dict[str, np.ndarray]
    codes: dict[str, pd.Index]


def _flag(values: pd.Series) -> np.ndarray:
    return values.astype("boolean").fillna(False).to_numpy(dtype=bool)


def _days(values: pd.Series) -> np.ndarray:
    return pd.to_datetime(values).to_numpy("datetime64[D]").astype(np.int64)


def _coded(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    cat = pd.Categorical(values.astype(object).where(values.notna(), None))
    return cat.codes.astype(np.int64), pd.Index(cat.categories)


def _prepare(frame: pd.DataFrame, key: tuple = ()) -> _Prepared:
    """The rides and runs of `frame`, a frame in the runs block's columns (any jurisdiction)."""
    f = frame.loc[~_flag(frame["is_scratched"])].reset_index(drop=True)
    codes, col = {}, {}
    for name in ("horse_id", "jockey_code", "trainer_code", "venue", "surface", "race_id"):
        col[name], codes[name.removesuffix("_id").removesuffix("_code")] = _coded(f[name])
    day = _days(f["race_date"])
    order = np.lexsort((col["race_id"], day, col["horse_id"]))
    horse, day = col["horse_id"][order], day[order]
    trainer = col["trainer_code"][order]
    level = form._num(f["race_class"].astype(object).map(form.CLASS_LEVELS))[order]
    first = np.r_[True, horse[1:] != horse[:-1]] if len(horse) else np.zeros(0, bool)
    prev = np.maximum(np.arange(len(horse)) - 1, 0)
    layoff = ~first & (day - day[prev] >= form.LAYOFF_DAYS)
    transfer = ~first & (trainer != trainer[prev]) & (trainer >= 0) & (trainer[prev] >= 0)
    with np.errstate(invalid="ignore"):
        class_drop = ~first & (level < level[prev])
    segment = np.cumsum(first | layoff) - 1  # a campaign starts at the debut or a layoff
    seg_start = np.flatnonzero(first | layoff)
    seg_pos = np.arange(len(horse)) - seg_start[segment] if len(horse) else segment
    with_trainer = pd.Series(np.zeros(len(horse))).groupby([horse, trainer]).cumcount().to_numpy()
    finish = form._num(f["finish_pos"])[order]
    odds = form._num(f["win_odds"])[order]
    jra = f["jurisdiction"].astype(object).isin(SPEC["jurisdictions"]).to_numpy(dtype=bool)[order]
    priced = jra & (odds > 0)
    race = col["race_id"][order]
    inverse = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    total = np.bincount(race, inverse, minlength=len(codes["race"]))
    runs = {
        "horse": horse,
        "day": day,
        "avail": form._utc_ns(f["avail_utc"])[order],
        "trainer": trainer,
        "seg_pos": seg_pos,
    }
    rides = {
        **{c: runs[c][jra] for c in ("day", "avail", "trainer")},
        "jockey": col["jockey_code"][order][jra],
        "venue": col["venue"][order][jra],
        "surface": col["surface"][order][jra],
        "band": _code_of(form._band(form._num(f["distance_m"])[order][jra])),
        "debut": first[jra],
        "layoff": layoff[jra],
        "transfer": transfer[jra],
        "class_drop": class_drop[jra],
        "run_index": np.minimum(with_trainer + 1, INDEX_CAP)[jra] - 1,
        "up_index": np.where(first, -1, np.minimum(seg_pos + 1, INDEX_CAP) - 1)[jra],
    }
    for band, (lo, hi) in PRICE_BANDS.items():
        rides[f"price_{band}"] = (priced & (odds >= lo) & (odds < hi))[jra]
    q = np.where(priced, inverse / np.where(total[race] > 0, total[race], 1.0), 0.0)
    rides["x"] = np.column_stack(
        [
            np.ones(len(horse)),
            finish == 1,
            finish <= 3,
            priced,
            priced & (finish == 1),
            q,
        ]
    ).astype(float)[jra]
    codes.pop("race")
    return _Prepared(key, rides, runs, codes)


def _code_of(values: np.ndarray) -> np.ndarray:
    """A float array of small codes as int64, NaN as -1."""
    return np.where(np.isfinite(values), values, -1).astype(np.int64)


_CACHE: list[_Prepared] = []  # one entry: the last rides read in this process


def _runs_folder() -> Path:
    return form._runs_folder()


def _history() -> _Prepared:
    """Every runs file's development-day rides, from the cache while the files, the holdout days
    and SPEC are unchanged."""
    files = year_files(_runs_folder())
    last = int(files[-1].stem) if files else RUNS_FIRST_YEAR
    start, end = date(RUNS_FIRST_YEAR, 1, 1), date(last, 12, 31)
    calendar = (start + timedelta(days=k) for k in range((end - start).days + 1))
    held = tuple(d for d in calendar if holdout.is_holdout_day(COUNTRY, d))
    stamps = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
    key = (stamps, held, json.dumps(SPEC, sort_keys=True))
    if _CACHE and _CACHE[0].key == key:
        return _CACHE[0]
    _CACHE.clear()
    if files:
        dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
        table = dataset.to_table(columns=list(_READ), filter=development_days(start, end))
    else:
        table = SCHEMA.empty_table().select(list(_READ))
    prepared = _prepare(table.to_pandas(date_as_object=False), key)
    _CACHE.append(prepared)
    return prepared


# ---------------------------------------------------------------------------------------------
# Decayed running sums
# ---------------------------------------------------------------------------------------------


def _running(key: np.ndarray, day: np.ndarray, x: np.ndarray, half_life: float) -> np.ndarray:
    """Per entry (sorted by key then day, one per pair), the sum over its key's entries up to it of
    x * 0.5 ** ((its day - their day) / half_life); rebased every EPOCH_HALF_LIVES half-lives so
    the scaled sums stay finite."""
    out = np.zeros_like(x)
    if not len(key):
        return out
    span = EPOCH_HALF_LIVES * half_life
    epoch = np.floor((day - day.min()) / span).astype(np.int64)
    base = day.min() + epoch * span
    is_start = np.r_[True, (key[1:] != key[:-1]) | (epoch[1:] != epoch[:-1])]
    starts, block = np.flatnonzero(is_start), np.cumsum(is_start) - 1
    scaled = x * np.exp2((day - base) / half_life)[:, None]
    csum = pd.DataFrame(scaled).groupby(block).cumsum().to_numpy()
    prev = starts - 1
    carried = (prev >= 0) & (key[np.maximum(prev, 0)] == key[starts])
    carry = np.zeros((len(starts), x.shape[1]))
    for m in np.unique(epoch[starts]):  # in time order: a carry is its key's sum before the block
        blocks = np.flatnonzero((epoch[starts] == m) & carried)
        p = prev[blocks]
        carry[blocks] = out[p] * np.exp2(-(base[starts[blocks]] - day[p]) / half_life)[:, None]
        rows = np.flatnonzero(epoch == m)
        decay = np.exp2(-(day[rows] - base[rows]) / half_life)[:, None]
        out[rows] = decay * (csum[rows] + carry[block[rows]])
    return out


def _last_known(key: np.ndarray, avail: np.ndarray, q_key: np.ndarray, q_at: np.ndarray):
    """Per query, the index of the last entry (sorted by key then avail) of its key with avail at
    or before its time; -1 without one (or for a query key below 0)."""
    if not len(key):
        return np.full(len(q_key), -1)
    stamps = np.unique(avail)
    width = len(stamps) + 1
    composite = key * width + np.searchsorted(stamps, avail)
    rank = np.searchsorted(stamps, q_at, "right") - 1
    pos = np.searchsorted(composite, q_key * width + rank, "right") - 1
    found = (pos >= 0) & (q_key >= 0) & (key[np.maximum(pos, 0)] == q_key)
    return np.where(found, pos, -1)


def _sums(
    key: np.ndarray,
    day: np.ndarray,
    avail: np.ndarray,
    x: np.ndarray,
    query: tuple[np.ndarray, np.ndarray, np.ndarray],
    half_life: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per query (key, day, time): the decayed sums of `x` over the rides of its key known at its
    time, weighted 0.5 ** ((its day - ride day) / half_life), and how many rides they are."""
    q_key, q_day, q_at = query
    sums, count = np.zeros((len(q_key), x.shape[1])), np.zeros(len(q_key), np.int64)
    keep = key >= 0
    order = np.lexsort((day[keep], key[keep]))
    key, day, avail, x = key[keep][order], day[keep][order], avail[keep][order], x[keep][order]
    if not len(key):
        return sums, count
    start = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (day[1:] != day[:-1])])
    e_key, e_day = key[start], day[start]
    e_avail = np.maximum.reduceat(avail, start)
    rides = np.diff(np.r_[start, len(key)])
    running = _running(e_key, e_day, np.add.reduceat(x, start, axis=0), half_life)
    total = np.cumsum(rides)
    first = np.r_[True, e_key[1:] != e_key[:-1]]
    e_count = total - (total - rides)[first][np.cumsum(first) - 1]
    at = _last_known(e_key, e_avail, q_key, q_at)
    hit = at >= 0
    e = at[hit]
    sums[hit] = running[e] * np.exp2(-(q_day[hit] - e_day[e]) / half_life)[:, None]
    count[hit] = e_count[e]
    return sums, count


def _composite(parts: list[tuple[np.ndarray, int]], n: int) -> np.ndarray:
    """One int64 key from (codes, size) parts; -1 where any code is below 0."""
    key, bad = np.zeros(n, np.int64), np.zeros(n, bool)
    for codes, size in parts:
        bad |= codes < 0
        key = key * size + np.maximum(codes, 0)
    return np.where(bad, -1, key)


def _rates(s: np.ndarray, pop: np.ndarray, k: float, target: tuple | None = None) -> dict:
    """win, top3 and ae of the sums `s` shrunk with `k` toward the population sums `pop` (or toward
    `target` = (m, m3, m_ae) for the pair), and the starts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p, p3 = pop[:, _WON] / pop[:, _N], pop[:, _TOP3] / pop[:, _N]
        p_ae, qbar = pop[:, _WONP] / pop[:, _NP], pop[:, _Q] / pop[:, _NP]
        m, m3, m_ae = (p, p3, p_ae / qbar) if target is None else target
        return {
            "win": (s[:, _WON] + k * m) / (s[:, _N] + k),
            "top3": (s[:, _TOP3] + k * m3) / (s[:, _N] + k),
            "ae": (s[:, _WONP] + k * qbar * m_ae) / (s[:, _Q] + k * qbar),
            "starts": s[:, _N].copy(),
        }


def _logit(p: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _cells() -> list[tuple[str, str, str, str | None]]:
    """(cell, person, split, ride mask) of every cell but the pair; a split follows the race or
    the runner, a mask keeps the rides of a situation or price band."""
    out = []
    for who in ("jockey", "trainer"):
        out += [(who, who, "", None), (f"{who}_surface_distance", who, "surface_distance", None),
                (f"{who}_venue", who, "venue", None),
                *((f"{who}_{s}", who, "", s) for s in SITUATIONS)]  # fmt: skip
        if who == "jockey":
            out += [(f"jockey_price_{b}", who, "", f"price_{b}") for b in PRICE_BANDS]
    return [*out, ("trainer_run_index", "trainer", "run_index", None),
            ("trainer_up_index", "trainer", "up_index", None)]  # fmt: skip


class _Out:
    """The feature columns being built: values (float64) and reasons (a Reason's value or None)."""

    def __init__(self) -> None:
        self.columns: dict[str, np.ndarray] = {}

    def cell(self, cell: str, stats: dict, count: np.ndarray, why: np.ndarray) -> None:
        """A cell's stats; `why` per row the reason the whole cell is missing (None: computed). A
        cell without a ride keeps starts 0.0 and has its rates `history_absent`, as is a rate the
        population cannot give."""
        rates_why = _either(why, count == 0, A)
        for stat in STATS:
            reason = why if stat == "starts" else rates_why
            values = np.where(pd.notna(reason), np.nan, np.asarray(stats[stat], dtype=float))
            self.columns[f"{cell}_{stat}"] = values
            self.columns[f"{cell}_{stat}{REASON_SUFFIX}"] = np.where(
                np.isnan(values), np.where(pd.notna(reason), reason, A.value), None
            )


def _either(first: np.ndarray, then: np.ndarray, reason: Reason) -> np.ndarray:
    """`first` where set, else `reason`'s value where `then`, else None."""
    return np.where(pd.notna(first), first, np.where(then, reason.value, None)).astype(object)


def _index_of(codes: pd.Index, values: np.ndarray) -> np.ndarray:
    """Each value's code in `codes`; -1 when missing or not among them."""
    return codes.get_indexer(pd.Index(values, dtype=object)).astype(np.int64)


def _runner_indices(
    prepared: _Prepared,
    horse_ids: pd.Series,
    unset: np.ndarray,
    trainer: np.ndarray,
    at_ns: np.ndarray,
    today: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The runner's run index with the card's trainer and its campaign index, as 0-based capped
    codes, each with its reason (an unset horse_id `history_absent`, a true debut's campaign
    `structurally_undefined`)."""
    runs = prepared.runs
    horse = np.where(unset, -1, _index_of(prepared.codes["horse"], horse_ids.to_numpy()))
    last = _last_known(runs["horse"], runs["avail"], horse, at_ns)
    known = last >= 0
    e = np.maximum(last, 0)
    gap = today - runs["day"][e]
    campaign = np.where(gap >= form.LAYOFF_DAYS, 1, runs["seg_pos"][e] + 2)
    trainers = len(prepared.codes["trainer"])
    pair = _composite([(runs["horse"], len(prepared.codes["horse"])), (runs["trainer"], trainers)],
                      len(runs["horse"]))  # fmt: skip
    order = np.lexsort((runs["day"], pair))
    pair, avail = pair[order], runs["avail"][order]
    rank = pd.Series(pair).groupby(pair).cumcount().to_numpy()
    query = _composite([(horse, len(prepared.codes["horse"])), (trainer, trainers)], len(horse))
    found = _last_known(pair, avail, query, at_ns)
    with_trainer = np.where(found >= 0, rank[np.maximum(found, 0)] + 1, 0)
    absent = np.where(unset, A.value, None).astype(object)
    return {
        "run_index": (np.minimum(with_trainer + 1, INDEX_CAP) - 1, absent),
        "up_index": (
            np.where(known, np.minimum(campaign, INDEX_CAP) - 1, -1),
            _either(absent, ~known, U),
        ),
    }


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The connections features of `rows` (keys, race_date, post_utc, venue) at `decision`."""
    missing = [c for c in form.ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the connections rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    at = decision_utc(rows, decision).reset_index(drop=True)
    day_start = pd.to_datetime(rows["race_date"]).dt.tz_localize(TOKYO).dt.tz_convert("UTC")
    at_ns = form._utc_ns(at.where(at.notna(), day_start))
    today = _days(rows["race_date"])
    horse_ids = rows["horse_id"].astype(str)
    unset = horse_ids.str.fullmatch(UNSET_HORSE_ID.strip("^$")).to_numpy(dtype=bool)

    prepared = _history()
    for path in year_files(_runs_folder(), last_year):
        add_input(path)
    card = form._block_rows(
        "card",
        ["distance_m", "surface", "jockey_code", "trainer_code", "card_avail_utc", "has_card"],
        rows,
        form._year_of(rows["race_id"].to_numpy()),
        required=True,
    )
    present = form._num(card["has_card"]) == 1
    late = present & (form._utc_ns(card["card_avail_utc"]) > at_ns)
    counted = present & ~late
    row_why = np.where(late, NY.value, np.where(present, None, NP.value)).astype(object)
    codes, size, why = {}, {}, {}
    for who in ("jockey", "trainer"):
        code = np.where(counted, form._strings(card[f"{who}_code"]), None)
        codes[who] = _index_of(prepared.codes[who], code)
        size[who] = len(prepared.codes[who])
        why[who] = _either(row_why, pd.isna(code), NP)
    surface = np.where(counted, form._strings(card["surface"]), None)
    band = _code_of(form._band(np.where(counted, form._num(card["distance_m"]), np.nan)))
    venue = form._strings(rows["venue"])
    runner = _runner_indices(prepared, horse_ids, unset, codes["trainer"], at_ns, today)

    # the rides known by the latest decision time of the rows (the sums only look back)
    known = prepared.rides["avail"] <= (at_ns.max() if n else np.iinfo(np.int64).min)
    rides = {c: v[known] for c, v in prepared.rides.items()}
    ns, nv = len(prepared.codes["surface"]), len(prepared.codes["venue"])
    splits = {  # split -> (ride parts, query parts, the reason the split is missing)
        "": ([], [], np.full(n, None, dtype=object)),
        "surface_distance": (
            [(rides["surface"], ns), (rides["band"], 5)],
            [(_index_of(prepared.codes["surface"], surface), ns), (band, 5)],
            _either(np.full(n, None), pd.isna(surface) | (band < 0), NP),
        ),
        "venue": (
            [(rides["venue"], nv)],
            [(_index_of(prepared.codes["venue"], venue), nv)],
            _either(np.full(n, None), pd.isna(venue), NP),
        ),
        **{
            index: ([(rides[index], INDEX_CAP)], [(code, INDEX_CAP)], reason)
            for index, (code, reason) in runner.items()
        },
    }
    h, k = float(SPEC["half_life_days"]), float(SPEC["prior_starts"])

    def sums(mask: str | None, ride_parts: list, query_parts: list) -> tuple:
        keep = np.ones(len(rides["day"]), bool) if mask is None else rides[mask]
        ride_key = _composite([(c[keep], s) for c, s in ride_parts], int(keep.sum()))
        query = (_composite(query_parts, n), today, at_ns)
        return _sums(ride_key, rides["day"][keep], rides["avail"][keep], rides["x"][keep], query, h)

    pops: dict[tuple, np.ndarray] = {}
    out, overall = _Out(), {}
    for cell, who, split, mask in _cells():
        ride_parts, query_parts, split_why = splits[split]
        if (mask, split) not in pops:  # one population per kind of ride, shared by the people
            pops[(mask, split)] = sums(mask, ride_parts, query_parts)[0]
        person = (rides[who], size[who])
        s, count = sums(mask, [person, *ride_parts], [(codes[who], size[who]), *query_parts])
        stats = _rates(s, pops[(mask, split)], k)
        out.cell(cell, stats, count, np.where(pd.notna(why[who]), why[who], split_why))
        if cell == who:
            overall[who] = stats

    # the pair, shrunk toward the product of the separate rates
    j, t, pop = overall["jockey"], overall["trainer"], pops[(None, "")]
    with np.errstate(invalid="ignore", divide="ignore"):
        p, p3 = pop[:, _WON] / pop[:, _N], pop[:, _TOP3] / pop[:, _N]
        target = (
            _sigmoid(_logit(j["win"]) + _logit(t["win"]) - _logit(p)),
            _sigmoid(_logit(j["top3"]) + _logit(t["top3"]) - _logit(p3)),
            j["ae"] * t["ae"] / (pop[:, _WONP] / pop[:, _Q]),
        )
    pair = [(rides["jockey"], size["jockey"]), (rides["trainer"], size["trainer"])]
    s, count = sums(None, pair, [(codes["jockey"], size["jockey"]),
                                 (codes["trainer"], size["trainer"])])  # fmt: skip
    pair_why = np.where(pd.notna(why["jockey"]), why["jockey"], why["trainer"])
    out.cell("jockey_trainer", _rates(s, pop, k, target), count, pair_why)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse_ids,
            **{c: out.columns[c] for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)},
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the rides known
    at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the connections live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study, wave 2
# (#1240, docs/experiments/missing-values-wave2-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)

# ---------------------------------------------------------------------------------------------
# The spec: tuning on the early folds, the freeze
# ---------------------------------------------------------------------------------------------


def freeze_spec(registry: Registry | None = None) -> str:
    """Freeze SPEC under FAMILY (the country registry when None) and return its hash."""
    registry = default_registry(COUNTRY) if registry is None else registry
    return registry.freeze_family(FAMILY, SPEC)


def _log_loss(forecast: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    f = np.clip(forecast, 1e-6, 1 - 1e-6)
    return -(outcome * np.log(f) + (1 - outcome) * np.log(1 - f))


def _scores(runs: pd.DataFrame, until: date, grid: dict | None = None) -> list[dict]:
    """Per (half-life, prior) of `grid` (None: SPEC's), the objective of SPEC["objective"] on the
    rows of `runs` before `until`: `loss` and `n` pooled over the scored folds and per fold."""
    grid = SPEC["grid"] if grid is None else grid
    before = pd.to_datetime(runs["race_date"]) < pd.Timestamp(until)
    prepared = _prepare(runs.loc[before.to_numpy()])
    rides = prepared.rides
    day = rides["day"]
    at = (day * 86_400 - 9 * 3_600) * 1_000_000_000  # 00:00 JST of the ride's day: earlier days
    year = day.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    scored = year > year.min() if len(year) else np.zeros(0, bool)
    won, priced, q = rides["x"][:, _WON], rides["x"][:, _NP] > 0, rides["x"][:, _Q]
    out = []
    for h in grid["half_life_days"]:
        people = {}
        for who in ("jockey", "trainer"):
            key = rides[who]
            people[who] = _sums(key, day, rides["avail"], rides["x"], (key, day, at), h)[0]
        zero = np.zeros(len(day), np.int64)
        pop = _sums(zero, day, rides["avail"], rides["x"], (zero, day, at), h)[0]
        for k in grid["prior_starts"]:
            losses, masks = [], []
            for s in people.values():
                r = _rates(s, pop, k)
                losses += [_log_loss(r["win"], won), _log_loss(q * r["ae"], won)]
                masks += [scored & np.isfinite(r["win"]), scored & priced & np.isfinite(r["ae"])]
            loss = np.concatenate([np.where(m, x, 0.0) for x, m in zip(losses, masks, strict=True)])
            mask = np.concatenate(masks)
            years = np.tile(year, len(masks))
            folds = {
                int(y): (float(loss[mask & (years == y)].mean()), int((mask & (years == y)).sum()))
                for y in np.unique(years[mask])
            }
            total = int(mask.sum())
            out.append(
                {
                    "half_life_days": h,
                    "prior_starts": k,
                    "loss": float(loss[mask].sum() / total) if total else math.inf,
                    "n": total,
                    "folds": folds,
                }
            )
    return out


def tune(runs: pd.DataFrame, *, until: date, grid: dict | None = None) -> dict:
    """The half-life and prior strength of `grid` (None: SPEC["grid"]) with the lowest objective
    on the rows of `runs` (the runs block's columns, any jurisdiction) before `until`, and on
    nothing else; the first of the grid's order on a tie."""
    scores = _scores(runs, until, grid)
    best = min(scores, key=lambda s: s["loss"])
    return {"half_life_days": best["half_life_days"], "prior_starts": best["prior_starts"]}


def _data_relative(path: Path) -> str:
    """`path` relative to the data dir when under it (no home path in the record), else its name."""
    path, root = Path(path).resolve(), paths.data_dir()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def _read_runs(until: date) -> tuple[pd.DataFrame, dict[str, str]]:
    """The runs block's development-day rows before `until` (the columns tuning reads) and a
    digest of the files' build ids."""
    files = year_files(_runs_folder(), until.year)
    builds = {path.name: _build_id(path) for path in files}
    keep = development_days(date(RUNS_FIRST_YEAR, 1, 1), until - timedelta(days=1))
    dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
    table = dataset.to_table(columns=list(_READ), filter=keep)
    digest = hashlib.sha256(json.dumps(builds, sort_keys=True).encode()).hexdigest()
    return table.to_pandas(date_as_object=False), {f"frame:runs<{until.isoformat()}": digest}


def _record(
    ticket: int, variant: str, params: dict, builds: dict, metrics: tuple, status: str, notes: dict
) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{ticket}",
        family_id=FAMILY,
        variant=variant,
        ticket=ticket,
        git_sha=code_version(),
        data_builds=builds,
        sources=SOURCES,
        fold_scheme="calendar-year folds before tuned_until, the first history only; walk-forward",
        components={"concept": "features/connections.py", "tuning": "connections._scores"},
        params=params,
        metrics=metrics,
        status=status,
        notes=notes,
    )


def run_tuning(
    *,
    ticket: int,
    report_path: Path | str,
    until: date | None = None,
    grid: dict | None = None,
    registry: Registry | None = None,
) -> dict:
    """Tune on the real runs before `until` (None: SPEC["tuned_until"]): one registry record per
    grid point (a failure is a `failed` record; `best_in_run` notes the grid's best) and the
    private report through `write_report`; the best values, the report path and the run ids."""
    registry = default_registry(COUNTRY) if registry is None else registry
    until = date.fromisoformat(SPEC["tuned_until"]) if until is None else until
    grid = SPEC["grid"] if grid is None else grid
    params = {"until": until.isoformat(), "grid": grid, "jurisdictions": SPEC["jurisdictions"]}
    try:
        runs, builds = _read_runs(until)
        scores = _scores(runs, until, grid)
        del runs
    except Exception as exc:
        failed = _record(ticket, "tuning", params, {}, (), "failed", {"error": f"{exc!r}"[:500]})
        registry.append(failed)
        raise
    best = min(scores, key=lambda s: s["loss"])
    path = write_report(report_path, _tuning_report(scores, best, params), sources=SOURCES)
    records = []
    for s in scores:
        metrics = (
            FoldMetric("all", METRIC, s["loss"], None, None, s["n"]),
            *(FoldMetric(str(y), METRIC, v, None, None, m) for y, (v, m) in s["folds"].items()),
        )
        variant = f"h{s['half_life_days']:g}-k{s['prior_starts']:g}"
        point = {**params, "half_life_days": s["half_life_days"], "prior_starts": s["prior_starts"]}
        notes = {"report": _data_relative(path), "best_in_run": str(s is best).lower()}
        records.append(_record(ticket, variant, point, builds, metrics, "scored", notes))
    run_ids = registry.append_many(records)
    return {
        "half_life_days": best["half_life_days"],
        "prior_starts": best["prior_starts"],
        "report": str(path),
        "run_ids": run_ids,
    }


def _tuning_report(scores: list[dict], best: dict, params: dict) -> str:
    years = sorted({y for s in scores for y in s["folds"]})
    lines = [
        f"# Connections tuning ({FAMILY})",
        "",
        f"Rides before {params['until']} ({', '.join(params['jurisdictions'])}); objective: "
        f"{SPEC['objective']}.",
        "",
        f"Best in this run's grid: half-life {best['half_life_days']:g} days, prior "
        f"{best['prior_starts']:g} starts "
        f"(pooled loss {best['loss']:.6f} over {best['n']} forecasts).",
        "",
        "| half-life | prior | loss | n |",
        "|---|---|---|---|",
        *(
            f"| {s['half_life_days']:g} | {s['prior_starts']:g} | {s['loss']:.6f} | {s['n']} |"
            for s in scores
        ),
        "",
        "Per fold (loss minus the chosen point's, by year):",
        "",
        "| half-life | prior | " + " | ".join(str(y) for y in years) + " |",
        "|---|---|" + "---|" * len(years),
    ]
    for s in scores:
        cells = [
            f"{s['folds'][y][0] - best['folds'][y][0]:+.5f}" if y in s["folds"] else "-"
            for y in years
        ]
        lines.append(f"| {s['half_life_days']:g} | {s['prior_starts']:g} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def coverage_report(report_path: Path | str) -> Path:
    """The built store's rows, coverage and reasons by year and decision time (from the
    manifests), written privately through `write_report`."""
    lines = [f"# Connections coverage ({FAMILY})", ""]
    for decision in DECISIONS:
        manifest = store_dir() / NAME / decision / MANIFEST
        if decision == BET and not manifest.is_file():  # #1290: BET built on its own
            continue
        years = json.loads(manifest.read_text(encoding="utf-8"))["years"]
        lines += [f"## {decision}", "", "| year | rows | feature | present | reasons |"]
        lines.append("|---|---|---|---|---|")
        for year, entry in years.items():
            rows = entry["rows"]
            for f in FEATURES:
                counts = entry["reasons"][f.name]
                absent = sum(counts.values())
                share = (rows - absent) / rows if rows else 0.0
                why = ", ".join(f"{r} {c}" for r, c in sorted(counts.items()) if c)
                lines.append(f"| {year} | {rows} | {f.name} | {share:.4f} | {why or '-'} |")
        lines.append("")
    return write_report(report_path, "\n".join(lines), sources=SOURCES)
