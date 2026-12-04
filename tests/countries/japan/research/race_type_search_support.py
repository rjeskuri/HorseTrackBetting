"""Synthetic ledgers, labels and reference maths for #1031's tests (test_race_type_discovery.py).

The bets are in the private bet ledgers' format (`research/bet_ledger.LEDGER_COLUMNS`, one settled
ticket a row, stake and paid in yen) and the labels in `research/race_types.history_labels`'
(race_id, race_date, checkpoint and every column of `SEGMENT_COLUMNS`, one row per race x
checkpoint). A meeting is a venue on a race day (`<day>-<venue>`); every race has a label row at
its checkpoint. Every value is made up (D21).

An option's payout rule `multiple(race) -> m` sets its expected return per yen staked on each
race: each ticket of 100 yen pays 100 * m / hit with probability `hit`, else 0, so the race's
expected return per 100 yen is 100 * m.

The reference maths is the test's own, never the code under test: each option's quarters split
by calendar quarter of race_date, each cell's races from the labels, and a cell's return per 100
yen (staked yen summed over its races' tickets), its meeting-clustered standard error (the
ratio estimator's cluster-robust variance) and normal one-sided p values, against 100 and against
the option's other races in the window (the cluster-robust variance of the difference). The tests
use these p values only to check their own premises (a planted cell far below any BH threshold,
noise far above), never to pin the module's exact figures.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd

LEDGER_COLUMNS = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
SEGMENT_COLUMNS = (
    "class_group",
    "surface",
    "distance_band",
    "field_band",
    "fav_band",
    "going",
    "venue",
    "handicap",
    "debut_maiden",
)
FAV_BANDS = ("le1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "gt5.0")
STAKE = 100.0
CHECKPOINT = 11


# --------------------------------------------------------------------------- calendar


def quarter_of(day: date) -> tuple[int, int]:
    """The calendar quarter (year, 1..4) of a race day."""
    return day.year, (day.month - 1) // 3 + 1


def quarter_start(year: int, quarter: int) -> date:
    return date(year, 3 * (quarter - 1) + 1, 1)


def quarter_end(year: int, quarter: int) -> date:
    following = date(year + 1, 1, 1) if quarter == 4 else date(year, 3 * quarter + 1, 1)
    return following - timedelta(days=1)


def quarter_days(year: int, quarter: int, n: int) -> list[date]:
    """`n` race days a week apart from the quarter's first day (n <= 13)."""
    assert 1 <= n <= 13
    first = quarter_start(year, quarter)
    days = [first + timedelta(days=7 * k) for k in range(n)]
    assert all(quarter_of(d) == (year, quarter) for d in days)
    return days


def next_quarter(year: int, quarter: int) -> tuple[int, int]:
    return (year + 1, 1) if quarter == 4 else (year, quarter + 1)


def quarters(first: tuple[int, int], n: int) -> list[tuple[int, int]]:
    out, q = [], first
    for _ in range(n):
        out.append(q)
        q = next_quarter(*q)
    return out


# --------------------------------------------------------------------------- races and labels


def make_races(
    meetings: Iterable[tuple[date, str, int]],
    label: Callable[[date, str, int, np.random.Generator], Mapping[str, str]],
    *,
    seed: int,
) -> pd.DataFrame:
    """One row per race of each (day, venue, n_races) meeting: race_id, race_date, meeting_id,
    race_no and every segment column, from `label(day, venue, race_no, rng)` (columns it does not
    give take a fixed filler level; venue is the meeting's)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day, venue, n_races in meetings:
        meeting = f"{day.isoformat()}-{venue}"
        for r in range(n_races):
            given = dict(label(day, venue, r, rng))
            row = {
                "race_id": f"{meeting}-R{r + 1:02d}",
                "race_date": day,
                "meeting_id": meeting,
                "race_no": r + 1,
                "class_group": "c1",
                "surface": "turf",
                "distance_band": "mile",
                "field_band": "large",
                "fav_band": "2.0-3.0",
                "going": "good",
                "venue": venue,
                "handicap": "no",
                "debut_maiden": "no",
            }
            row.update(given)
            rows.append(row)
    return pd.DataFrame(rows)


def labels_of(races: pd.DataFrame, checkpoint: int = CHECKPOINT) -> pd.DataFrame:
    """The races' labels in history_labels' format at one checkpoint."""
    out = races.loc[:, ["race_id", "race_date", *SEGMENT_COLUMNS]].copy()
    out.insert(2, "checkpoint", np.full(len(out), checkpoint, dtype=np.int64))
    return out.reset_index(drop=True)


def make_bets(
    races: pd.DataFrame,
    *,
    family_id: str,
    option_id: str,
    multiple: Callable[[Mapping[str, object]], float],
    hit: float,
    seed: int,
    tickets: int = 1,
    placebo: bool = False,
    checkpoint: int = CHECKPOINT,
    pool: str = "WIN",
) -> pd.DataFrame:
    """`tickets` settled tickets of 100 yen on every race of `races` (module docstring)."""
    rng = np.random.default_rng(seed)
    rows = []
    for race in races.to_dict("records"):
        m = float(multiple(race))
        for t in range(tickets):
            won = bool(rng.random() < hit)
            rows.append(
                {
                    "family_id": family_id,
                    "option_id": option_id,
                    "race_id": race["race_id"],
                    "race_date": race["race_date"],
                    "meeting_id": race["meeting_id"],
                    "checkpoint": checkpoint,
                    "pool": pool,
                    "combination": str(t + 1),
                    "stake": STAKE,
                    "paid": round(STAKE * m / hit, 6) if won else 0.0,
                    "placebo": placebo,
                }
            )
    out = pd.DataFrame(rows, columns=list(LEDGER_COLUMNS))
    return out.astype({"checkpoint": "int64", "stake": "float64", "paid": "float64"})


# --------------------------------------------------------------------------- reference split


def reference_discovery(bets: pd.DataFrame, share: float) -> pd.Series:
    """True on the rows of each option's first max(1, floor(share x its quarters)) quarters (its
    quarters with a bet, in date order); the test's own split."""
    quarter = bets["race_date"].map(quarter_of)
    out = pd.Series(False, index=bets.index)
    for _, rows in bets.groupby("option_id", sort=False).groups.items():
        qs = sorted(set(quarter.loc[rows]))
        keep = set(qs[: max(1, math.floor(share * len(qs)))])
        out.loc[rows] = quarter.loc[rows].isin(keep)
    return out


# --------------------------------------------------------------------------- cells


def cell_key(name: object) -> frozenset[tuple[str, str]]:
    """A cell's name ('column:level' pairs joined by '&', #1033's segment convention) as a set of
    (column, level) pairs; AssertionError for a malformed name."""
    assert isinstance(name, str) and name, name
    pairs = [part.split(":", 1) for part in name.split("&")]
    assert all(len(p) == 2 and p[0] and p[1] for p in pairs), name
    key = frozenset((c, v) for c, v in pairs)
    assert len(key) == len(pairs) and len({c for c, _ in key}) == len(pairs), name
    return key


def reference_cells(
    labels: pd.DataFrame, columns: Sequence[str], *, crossings: bool
) -> dict[frozenset[tuple[str, str]], set[str]]:
    """Every cell with at least one race among `labels`' races: each level of each column and,
    with crossings, each pair of levels of two different columns; its race ids."""
    cells: dict[frozenset[tuple[str, str]], set[str]] = {}
    records = labels.to_dict("records")
    for race in records:
        singles = [(c, str(race[c])) for c in columns]
        for pair in singles:
            cells.setdefault(frozenset([pair]), set()).add(str(race["race_id"]))
        if crossings:
            for a, b in itertools.combinations(singles, 2):
                cells.setdefault(frozenset([a, b]), set()).add(str(race["race_id"]))
    return cells


def reference_tested(
    bets: pd.DataFrame,
    labels: pd.DataFrame,
    columns: Sequence[str],
    *,
    crossings: bool,
    min_races: int,
    min_meetings: int,
) -> dict[frozenset[tuple[str, str]], tuple[int, int]]:
    """Each cell of one option's (discovery) bets with its (n_races, n_meetings), only the cells
    with at least `min_races` races and `min_meetings` meetings."""
    out = {}
    for key, n in reference_counts(bets, labels, columns, crossings=crossings).items():
        if n[0] >= min_races and n[1] >= min_meetings:
            out[key] = n
    return out


def reference_counts(
    bets: pd.DataFrame, labels: pd.DataFrame, columns: Sequence[str], *, crossings: bool
) -> dict[frozenset[tuple[str, str]], tuple[int, int]]:
    """(n_races, n_meetings) of every cell of one option's bets (at least one race)."""
    raced = labels[labels["race_id"].isin(set(bets["race_id"]))]
    meeting = bets.drop_duplicates("race_id").set_index("race_id")["meeting_id"]
    out = {}
    for key, races in reference_cells(raced, columns, crossings=crossings).items():
        out[key] = (len(races), len({meeting[r] for r in races}))
    return out


# --------------------------------------------------------------------------- reference statistics


def _per_race(bets: pd.DataFrame) -> pd.DataFrame:
    return bets.groupby("race_id").agg(
        stake=("stake", "sum"), paid=("paid", "sum"), meeting=("meeting_id", "first")
    )


def reference_return(bets: pd.DataFrame, races: Iterable[str]) -> float:
    """Return per 100 yen staked over the races' tickets."""
    per = _per_race(bets)
    per = per[per.index.isin(set(races))]
    return 100.0 * float(per["paid"].sum()) / float(per["stake"].sum())


def _residuals(per: pd.DataFrame) -> tuple[float, pd.Series]:
    ratio = float(per["paid"].sum()) / float(per["stake"].sum())
    e = (per["paid"] - ratio * per["stake"]) / float(per["stake"].sum())
    return ratio, e


def _phi_upper(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def reference_stats(bets: pd.DataFrame, races: Iterable[str]) -> dict[str, float]:
    """A cell's return per 100 yen, meeting-clustered SE and the two one-sided normal p values
    (H0 return <= 100; H0 return <= the option's other races in `bets`)."""
    per = _per_race(bets)
    inside = per.index.isin(set(races))
    cell, rest = per[inside], per[~inside]
    ratio, e = _residuals(cell)
    var = float((e.groupby(cell["meeting"]).sum() ** 2).sum())
    se = 100.0 * math.sqrt(var)
    out = {
        "n_races": float(len(cell)),
        "n_meetings": float(cell["meeting"].nunique()),
        "return_per_100": 100.0 * ratio,
        "se_per_100": se,
        "p_break_even": _phi_upper((100.0 * ratio - 100.0) / se) if se > 0 else math.nan,
    }
    if len(rest):
        rest_ratio, rest_e = _residuals(rest)
        d = pd.concat([e, -rest_e]).groupby(pd.concat([cell["meeting"], rest["meeting"]])).sum()
        se_d = 100.0 * math.sqrt(float((d**2).sum()))
        diff = 100.0 * (ratio - rest_ratio)
        out["p_beats_all_races"] = _phi_upper(diff / se_d) if se_d > 0 else math.nan
    else:
        out["p_beats_all_races"] = math.nan
    return out


def bh(pvalues: Sequence[float], q: float) -> np.ndarray:
    """Benjamini-Hochberg's step-up at `q` (the test's own copy, for premises only)."""
    p = np.asarray(pvalues, dtype=float)
    m = int(np.isfinite(p).sum())
    mask = np.zeros(p.shape, dtype=bool)
    if m == 0:
        return mask
    order = np.argsort(np.where(np.isfinite(p), p, np.inf), kind="stable")[:m]
    passing = np.flatnonzero(p[order] <= np.arange(1, m + 1) * q / m)
    if passing.size:
        mask[order[: passing[-1] + 1]] = True
    return mask


# --------------------------------------------------------------------------- the planted ledgers

PLANTED_COLUMNS = ("class_group", "surface", "going")
PLANTED_CELL = frozenset({("class_group", "maiden"), ("surface", "turf")})
PLANTED_QUARTERS = quarters((2018, 1), 8)  # 4 discovery, 4 confirmation at share 0.5
VENUES = ("Tokyo", "Kyoto")
RACES_PER_MEETING = 12
_CLASS = ["maiden"] * 4 + ["c1"] * 4 + ["c2"] * 4
_SURFACE = ["turf", "turf", "turf", "dirt"] + ["turf", "turf", "dirt", "dirt"] * 2


def planted_meetings(days_per_quarter: int = 5) -> list[tuple[date, str, int]]:
    """Two venues on each of 5 race days a quarter over 8 quarters: 80 meetings, 40 a half."""
    return [
        (day, venue, RACES_PER_MEETING)
        for year, q in PLANTED_QUARTERS
        for day in quarter_days(year, q, days_per_quarter)
        for venue in VENUES
    ]


def planted_races(seed: int) -> pd.DataFrame:
    """12 races a meeting: races 1-4 maiden (three on turf), 5-8 c1 and 9-12 c2 (two on turf
    each); the going is one level a race day (good or soft), the favourite's band at random."""
    goings: dict[date, str] = {}
    day_rng = np.random.default_rng(seed + 1000)

    def label(day, venue, r, rng):
        if day not in goings:
            goings[day] = str(day_rng.choice(["good", "soft"]))
        group = _CLASS[r]
        return {
            "class_group": group,
            "surface": _SURFACE[r],
            "going": goings[day],
            "fav_band": str(rng.choice(FAV_BANDS)),
            "debut_maiden": "yes" if group == "maiden" else "no",
        }

    return make_races(planted_meetings(), label, seed=seed)


def is_planted(race: Mapping[str, object]) -> bool:
    return race["class_group"] == "maiden" and race["surface"] == "turf"


def overlaps_planted(key: frozenset[tuple[str, str]]) -> bool:
    """Whether a cell can hold a maiden turf race: none of its pairs contradicts the plant."""
    plant = dict(PLANTED_CELL)
    return all(plant.get(column, level) == level for column, level in key)


# --------------------------------------------------------------------------- the small ledgers

# One quarter (2021-Q2, so every bet is in discovery: one scored quarter), nine race days before
# 2021-06-01, Tokyo and Kyoto with 8 races each, and Niigata with 3 races on two of the days.
SMALL_DAYS = quarter_days(2021, 2, 9)
SMALL_BASE = ["maiden", "maiden", "c1", "c1", "c2", "c2", "c3", "c3"]
# (day index, venue, race index) -> class group; the counts are the point:
SMALL_SPECIAL = {
    # graded: 3 races in 3 meetings (under 5 races)
    (0, "Tokyo", 7): "graded",
    (3, "Tokyo", 7): "graded",
    (6, "Tokyo", 7): "graded",
    # open: 5 races in 3 meetings (exactly the minimum of both)
    (1, "Kyoto", 6): "open",
    (1, "Kyoto", 7): "open",
    (4, "Kyoto", 6): "open",
    (4, "Kyoto", 7): "open",
    (7, "Kyoto", 7): "open",
    # debut: 4 races in 4 meetings (one race under the minimum)
    (2, "Tokyo", 0): "debut",
    (5, "Tokyo", 0): "debut",
    (8, "Kyoto", 0): "debut",
    (0, "Kyoto", 0): "debut",
}
NIIGATA_DAYS = (2, 6)  # Niigata: 6 races in 2 meetings (under 3 meetings)
SMALL_MIN_RACES, SMALL_MIN_MEETINGS = 5, 3


def small_meetings(days: Sequence[date] = SMALL_DAYS) -> list[tuple[date, str, int]]:
    out = []
    for i, day in enumerate(days):
        out += [(day, "Tokyo", 8), (day, "Kyoto", 8)]
        if i in NIIGATA_DAYS:
            out.append((day, "Niigata", 3))
    return out


def small_races(seed: int, days: Sequence[date] = SMALL_DAYS) -> pd.DataFrame:
    """The small fixture's races (comments above); surface turf on odd race numbers, the going
    one level a race day, the favourite's band at random."""
    index = {d: i for i, d in enumerate(days)}
    goings: dict[date, str] = {}
    day_rng = np.random.default_rng(seed + 2000)

    def label(day, venue, r, rng):
        if day not in goings:
            goings[day] = str(day_rng.choice(["good", "soft", "heavy"]))
        if venue == "Niigata":
            group = ("c1", "c2", "c3")[r]
        else:
            group = SMALL_SPECIAL.get((index[day], venue, r), SMALL_BASE[r])
        return {
            "class_group": group,
            "surface": "turf" if r % 2 == 0 else "dirt",
            "going": goings[day],
            "fav_band": str(rng.choice(FAV_BANDS)),
            "debut_maiden": "yes" if group in ("debut", "maiden") else "no",
        }

    return make_races(small_meetings(days), label, seed=seed)


def extra_race(day: date, seed: int, venue: str = "Tokyo") -> pd.DataFrame:
    """One more race (class c1, turf) on `day` at `venue`."""
    return make_races([(day, venue, 1)], lambda d, v, r, rng: {"class_group": "c1"}, seed=seed)
