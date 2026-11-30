"""The CK horse totals of 2003-10-04 to 2007-10-05, filled by subtraction (#918, epic #892).

JV-Data CK is point in time per entry only from `career.CK_START`, 2007-10-06 (the owner,
2026-11-30); before it only today's current-value masters exist. For a `ck_horse` runner on race
date d in [FRAME_START, CK_START):

- with an anchor, the horse's first CK snapshot on or after CK_START (at date A), each count is
  CK(A) minus the horse's results with race_date in [d, A); source 'subtracted';
- without one, the count of its own results with race_date < d (the `runs` block, `load_runs`:
  jravan `runners` and the form-history runs); source 'own_runs';
- with neither an anchor nor a run, every count is null and the source null.

CK is as of the card (race-day 00:00 JST), so neither total holds the race day's own result, and
no result on or after d enters a total (an anchored total takes off every result from d on).

Functions:

- `classify_conditions(runs)`: the CK conditions each run counts in (True, False, or null where
  it cannot be classified), one column per slug of `career.conditions('horse')`.
- `horse_totals(window_races, runs, ck)`: the totals above, one row per window runner.
- `overlap_check(runs, ck)`: where the methods overlap (snapshots on or after CK_START), the cells
  where CK disagrees with a derivation: 'subtracted' (each snapshot against the horse's next one
  minus its results in between) and 'own_runs' (each snapshot against the forward count of the
  horse's runs before it). Its `attrs` hold the cells compared and the cells left uncompared.
- `write_overlap_report(mismatches)`: the private `reports/frame-ck-backfill.md` (write_report).
- `block_totals(spine)`: the reads the `ck_horse` block makes for its window runners (CK anchors
  from every year on or after CK_START, the built runs with race_extras' トラックコード), after
  `require_runs`: a ValueError unless the runs block is built (record and file) for every year
  from the earliest anchored window runner's race date through the latest anchor year.
- `run_overlap_check(...)`: the overlap check on the data dir, a bucket of horses at a time; the
  `horsetrack japan frame ck-backfill-check` command.

Condition semantics (the test-author's rulings on #918):

- 総合 (overall) counts every run, JRA, NAR and overseas; every other condition counts JRA runs
  only, so 中央合計 (jra_total) is the sum of the surface x direction conditions and 障害 (jump).
- A jump run counts in jump, jump_<going> and <venue>_jump only; a flat run in
  <surface>_<direction>, <surface>_<going>, <surface>_<distance band> and <venue>_<surface>.
- トラックコード (race_extras' `ra_track_code`): 10 turf straight, 11-16 turf left, 17-22 turf
  right, 23 and 25 dirt left, 24 and 26 dirt right, 51-59 jump. The going codes 1-4 (the races'
  `GOINGS`) are good, slightly_heavy, heavy, bad. Finish 1-5 is first..fifth, 6 on unplaced; a
  scratched run (取消, 除外) counts nowhere.
- A run's surface is its race's `surface`, else its track code's. A condition is the conjunction
  of its parts (JRA, surface, direction, going, distance band, venue): False when a known part
  fails, else null when a part is unknown, else True. A run it cannot classify still counts, and
  only the conditions it might be in are null; a total that needs a null condition is null.

The coder's rulings (#918):

- A run that started but has no place (競走中止, 失格: finish_pos null, not scratched) counts as
  unplaced, as JRA's 着外 does; a run of an abandoned race (status 'abandoned') counts nowhere.
- トラックコード 29 (dirt straight) is dirt_straight; 27 and 28 (sand) are no CK surface, so a run
  on them has a null direction (and surface, unless its race names one).
- In the overlap check a cell whose derived value or CK value is null is not compared: it is no
  mismatch, and the report gives its count as uncompared.
- A jump run's going is its race's ダート馬場状態コード (race_extras' `ra_dirt_going_code`) where
  that is set, else the races' `going` (a jump race's turf code): the overlap check on the export
  showed CK's 障<going> follows the dirt code, and the turf code where the race has no dirt code.
  `read_runs` sets it; `classify_conditions` reads `going` as given.
- A subtracted count below zero is kept as computed, not clipped: the overlap check and the
  build's `negative_cells` count show it.
- The block refuses an incomplete runs table only where it could leak: the years [d, A) of the
  anchored window runners. An own-runs count reads the runs years that are built, since a runs
  year with no row writes no build record and so a missing year cannot be told from an empty one;
  a missing year there can only leave the count short.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from horsetrack.core import paths
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.frame.blocks import career
from horsetrack.countries.japan.frame.blocks import runs as runs_block
from horsetrack.countries.japan.frame.build import BUILD_DIR
from horsetrack.countries.japan.frame.spec import (
    FRAME_START,
    add_input,
    block_file,
    count,
    frame_dir,
    read_year,
)
from horsetrack.countries.japan.jravan.career_counts import CAREER, HORSE, PLACES
from horsetrack.countries.japan.jravan.races import GOINGS, SURFACES

CK_START = career.CK_START
SUBTRACTED, OWN_RUNS = "subtracted", "own_runs"
SOURCE_COLUMN = "ck_horse_source"
REPORT = "frame-ck-backfill.md"
REPORT_SOURCES = ("jravan",)
TRACK_TABLE, TRACK_COLUMN = "race_extras", "ra_track_code"
JUMP_GOING_COLUMN = "ra_dirt_going_code"  # ダート馬場状態コード: CK's going of a jump run
# the venue part of a <venue>_<surface> slug, by the runs' JRA venue code (config/jra.yaml)
VENUES = {
    "SAP": "sapporo", "HAK": "hakodate", "FKS": "fukushima", "NII": "niigata", "TOK": "tokyo",
    "NAK": "nakayama", "CKY": "chukyo", "KYO": "kyoto", "HSN": "hanshin", "KOK": "kokura",
}  # fmt: skip
GOING_SLUGS = dict(
    zip((GOINGS[c] for c in "1234"), ("good", "slightly_heavy", "heavy", "bad"), strict=True)
)
DIRECTIONS = {
    "10": "straight", "29": "straight",
    **{str(c): "left" for c in (*range(11, 17), 23, 25)},
    **{str(c): "right" for c in (*range(17, 23), 24, 26)},
}  # fmt: skip
SURFACE_SLUGS = ("turf", "dirt", "jump")
ABANDONED = "abandoned"
RUN_COLUMNS = (
    "horse_id", "race_id", "race_date", "jurisdiction", "venue", "race_no", "surface",
    "distance_m", "going", "finish_pos", "is_scratched", "status",
)  # fmt: skip
CK_COLUMNS = ("race_id", "race_date", "horse_id", "subject", "period", "condition", *PLACES)
UNPLACED = len(PLACES) - 1
_DAY_OFFSET = 1 << 19  # days around 1970-01-01 a key holds
_DAY_BITS = 20
_EARLIEST_DAY = -_DAY_OFFSET
_CK_START_DAY = int(np.datetime64(CK_START, "D").astype(np.int64))


# ---------------------------------------------------------------------------------------------
# Classification


def _facets(slug: str) -> list[tuple[str, object]] | None:
    """The parts of the condition `slug`, (field, value) to be equal (a band: (lo, hi)); None for
    a slug these semantics do not define."""
    if slug == "overall":
        return []
    if slug == "jra_total":
        return [("jra", True)]
    if slug in SURFACE_SLUGS:
        return [("jra", True), ("surface", slug)] if slug == "jump" else None
    head, _, rest = slug.partition("_")
    if head in VENUES.values():
        return (
            [("jra", True), ("venue", head), ("surface", rest)] if rest in SURFACE_SLUGS else None
        )
    if head not in SURFACE_SLUGS or not rest:
        return None
    parts: list[tuple[str, object]] = [("jra", True), ("surface", head)]
    if rest in ("left", "right", "straight") and head != "jump":
        return [*parts, ("direction", rest)]
    if rest in GOING_SLUGS.values():
        return [*parts, ("going", rest)]
    band = _band(rest)
    return None if band is None or head == "jump" else [*parts, ("band", band)]


def _band(text: str) -> tuple[float, float] | None:
    if text.startswith("le") and text[2:].isdigit():
        return (-np.inf, float(text[2:]))
    if text.startswith("ge") and text[2:].isdigit():
        return (float(text[2:]), np.inf)
    lo, _, hi = text.partition("_")
    return (float(lo), float(hi)) if lo.isdigit() and hi.isdigit() else None


def _text(values: Iterable) -> np.ndarray:
    """An object array of str, None where missing."""
    return np.array([None if _missing(v) else str(v) for v in values], dtype=object)


def _missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and value != value)


def _numbers(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def _fields(runs: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each run's jra, venue, surface, direction, going and distance (None / NaN unknown)."""
    jurisdiction = _text(runs["jurisdiction"])
    track = _text(runs[TRACK_COLUMN]) if TRACK_COLUMN in runs else np.full(len(runs), None, object)
    surface = _text(runs["surface"])
    by_track = np.array([SURFACES.get(t) if t is not None else None for t in track], dtype=object)
    surface = np.where(pd.isna(surface), by_track, surface)
    return {
        "jra": np.array([None if j is None else j == "jra" for j in jurisdiction], dtype=object),
        "venue": np.array([VENUES.get(v) for v in _text(runs["venue"])], dtype=object),
        "surface": surface,
        "direction": np.array([DIRECTIONS.get(t) for t in track], dtype=object),
        "going": np.array([GOING_SLUGS.get(g) for g in _text(runs["going"])], dtype=object),
        "distance": _numbers(runs["distance_m"]),
    }


def _membership(runs: pd.DataFrame, slugs: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per slug, (is in it, cannot tell) over the runs in order."""
    n = len(runs)
    fields = _fields(runs)
    known_eq: dict[tuple[str, object], tuple[np.ndarray, np.ndarray]] = {}
    out = []
    for slug in slugs:
        facets = _facets(slug)
        if facets is None:
            out.append((np.zeros(n, bool), np.ones(n, bool)))
            continue
        fails, unknown = np.zeros(n, bool), np.zeros(n, bool)
        for facet in facets:
            if facet not in known_eq:
                known_eq[facet] = _facet(fields, *facet)
            known, eq = known_eq[facet]
            fails |= known & ~eq
            unknown |= ~known
        na = unknown & ~fails
        out.append((~fails & ~na, na))
    return out


def _facet(
    fields: dict[str, np.ndarray], name: str, value: object
) -> tuple[np.ndarray, np.ndarray]:
    if name == "band":
        distance = fields["distance"]
        lo, hi = value  # type: ignore[misc]
        known = ~np.isnan(distance)
        return known, known & (distance >= lo) & (distance <= hi)
    values = fields[name]
    known = ~pd.isna(values)
    return known, np.array([v == value for v in values], dtype=bool) & known


def classify_conditions(runs: pd.DataFrame) -> pd.DataFrame:
    """The horse CK conditions each run counts in: one boolean column per slug of
    `career.conditions('horse')`, True, False or null (cannot be classified), on `runs`' index."""
    slugs = list(career.conditions(HORSE).values())
    columns = {}
    for slug, (inside, na) in zip(slugs, _membership(runs, slugs), strict=True):
        columns[slug] = pd.arrays.BooleanArray(inside, na)
    return pd.DataFrame(columns, index=runs.index)


# ---------------------------------------------------------------------------------------------
# Snapshots and prefix sums


def _days(values: Iterable) -> np.ndarray:
    """Days since 1970-01-01 (int64); ValueError on a missing date."""
    stamps = pd.to_datetime(pd.Series(np.asarray(list(values), dtype=object), dtype=object))
    if stamps.isna().any():
        raise ValueError("a race_date is missing")
    return stamps.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _key(codes: np.ndarray, days: np.ndarray) -> np.ndarray:
    return (codes.astype(np.int64) << _DAY_BITS) | (days.astype(np.int64) + _DAY_OFFSET)


@dataclass
class _Snapshots:
    """CK horse career snapshots on or after CK_START, sorted by (horse, day, race_id):
    `values` and `null` are (snapshot, slug, placing)."""

    horse: np.ndarray
    race: np.ndarray
    day: np.ndarray
    values: np.ndarray
    null: np.ndarray


def _snapshots(ck: pd.DataFrame, mapping: dict[str, str]) -> _Snapshots:
    subject, period = _text(ck["subject"]), _text(ck["period"])
    rows = ck.loc[(subject == HORSE) & (period == CAREER)]
    if len(rows):
        rows = rows.loc[_days(rows["race_date"]) >= _CK_START_DAY]
    j = len(mapping)
    if not len(rows):
        empty = np.array([], dtype=object)
        return _Snapshots(
            empty,
            empty,
            np.array([], np.int64),
            np.zeros((0, j, len(PLACES)), np.int64),
            np.ones((0, j, len(PLACES)), bool),
        )
    frame = pd.DataFrame(
        {
            "horse": _text(rows["horse_id"]),
            "day": _days(rows["race_date"]),
            "race": _text(rows["race_id"]),
            "condition": _text(rows["condition"]),
        }
    )
    cond = pd.Index(list(mapping)).get_indexer(frame["condition"].to_numpy(dtype=object))
    if (cond < 0).any():
        missing = sorted(set(frame["condition"].to_numpy(dtype=object)[cond < 0]), key=str)
        raise ValueError(
            f"career_counts: horse conditions {missing} not in {career.CONDITIONS_PATH}"
        )
    order = frame.sort_values(["horse", "day", "race"], kind="mergesort").index.to_numpy()
    horse = frame["horse"].to_numpy(dtype=object)[order]
    race = frame["race"].to_numpy(dtype=object)[order]
    day = frame["day"].to_numpy()[order]
    new = np.r_[True, (horse[1:] != horse[:-1]) | (race[1:] != race[:-1])]
    snap = np.cumsum(new) - 1
    k = int(snap[-1]) + 1
    cell = snap * j + cond[order]
    if len(np.unique(cell)) != len(cell):
        raise ValueError("career_counts: a horse snapshot repeats a condition")
    values = np.zeros((k * j, len(PLACES)), np.int64)
    null = np.ones((k * j, len(PLACES)), bool)
    for p, place in enumerate(PLACES):
        numbers = _numbers(rows[place])[order]
        known = ~np.isnan(numbers)
        values[cell, p] = np.where(known, numbers, 0).astype(np.int64)
        null[cell, p] = ~known
    first = np.flatnonzero(new)
    shape = (k, j, len(PLACES))
    return _Snapshots(
        horse[first], race[first], day[first], values.reshape(shape), null.reshape(shape)
    )


class _Prefix:
    """The counted runs sorted by (horse, day), with each slug's running counts per placing."""

    def __init__(self, runs: pd.DataFrame, slugs: Sequence[str], index: pd.Index) -> None:
        horse = _text(runs["horse_id"])
        self.has_runs = set(index.get_indexer(horse[~pd.isna(horse)]).tolist())
        scratched = runs["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        counted = ~scratched & ~pd.isna(horse)
        if "status" in runs:
            counted &= _text(runs["status"]) != ABANDONED
        kept = runs.loc[counted]
        days = _days(kept["race_date"]) if len(kept) else np.array([], np.int64)
        keys = _key(index.get_indexer(horse[counted]), days)
        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        finish = _numbers(kept["finish_pos"])
        place = np.where(
            np.isnan(finish), UNPLACED, np.clip(np.nan_to_num(finish, nan=6), 1, 6) - 1
        )
        self.place = place.astype(np.int64)[order]
        self.member = [(t[order], na[order]) for t, na in _membership(kept, slugs)]

    def at(self, codes: np.ndarray, days: np.ndarray) -> np.ndarray:
        """How many counted runs sort before (horse, day): a run on that day is not before it."""
        return np.searchsorted(self.keys, _key(codes, days), side="left")

    def first(self, codes: np.ndarray) -> np.ndarray:
        return self.at(codes, np.full(len(codes), _EARLIEST_DAY, np.int64))

    def running(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(counts, nulls), each (placing, run + 1): slug j's counted runs before each position."""
        inside, na = self.member[j]
        n = len(self.keys)
        counts = np.zeros((len(PLACES), n + 1), np.int64)
        nulls = np.zeros((len(PLACES), n + 1), np.int64)
        for p in range(len(PLACES)):
            at = self.place == p
            counts[p, 1:] = np.cumsum(inside & at)
            nulls[p, 1:] = np.cumsum(na & at)
        return counts, nulls


def _index(*groups: np.ndarray) -> pd.Index:
    every = np.concatenate([g[~pd.isna(g)] for g in groups]) if groups else np.array([], object)
    return pd.Index(pd.unique(every.astype(object)), dtype=object)


def _column(slug: str, place: str) -> str:
    return f"ck_horse_career_{slug}_{place}"


# ---------------------------------------------------------------------------------------------
# Totals


def horse_totals(window_races: pd.DataFrame, runs: pd.DataFrame, ck: pd.DataFrame) -> pd.DataFrame:
    """One row per window runner (`race_id, horse_id, race_date`, in order): `race_id`,
    `horse_id`, every `ck_horse_career_<slug>_<placing>` (Int64) and `ck_horse_source`."""
    mapping = career.conditions(HORSE)
    slugs = list(mapping.values())
    n = len(window_races)
    w_horse = _text(window_races["horse_id"])
    w_day = _days(window_races["race_date"]) if n else np.array([], np.int64)
    snaps = _snapshots(ck, mapping)
    first = (
        np.r_[True, snaps.horse[1:] != snaps.horse[:-1]] if len(snaps.horse) else np.array([], bool)
    )
    anchors = np.flatnonzero(first)
    index = _index(w_horse, snaps.horse, _text(runs["horse_id"]))
    prefix = _Prefix(runs, slugs, index)

    code = index.get_indexer(w_horse)
    anchor = pd.Index(snaps.horse[anchors], dtype=object).get_indexer(w_horse)
    anchored = anchor >= 0
    own = ~anchored & np.isin(code, list(prefix.has_runs))
    a = anchors[anchor[anchored]]
    lo = prefix.at(code, w_day)
    base = prefix.first(code)
    hi = prefix.at(code[anchored], snaps.day[a])

    out: dict[str, object] = {
        "race_id": pd.array(_text(window_races["race_id"]), dtype="string"),
        "horse_id": pd.array(w_horse, dtype="string"),
    }
    negative = 0
    for j, slug in enumerate(slugs):
        counts, nulls = prefix.running(j)
        values = np.zeros((len(PLACES), n), np.int64)
        null = np.ones((len(PLACES), n), bool)
        values[:, own] = counts[:, lo[own]] - counts[:, base[own]]
        null[:, own] = (nulls[:, lo[own]] - nulls[:, base[own]]) > 0
        between = counts[:, hi] - counts[:, lo[anchored]]
        values[:, anchored] = snaps.values[a, j, :].T - between
        null[:, anchored] = snaps.null[a, j, :].T | ((nulls[:, hi] - nulls[:, lo[anchored]]) > 0)
        negative += int(((values < 0) & ~null).sum())
        for p, place in enumerate(PLACES):
            out[_column(slug, place)] = pd.arrays.IntegerArray(values[p], null[p])
    source = np.where(anchored, SUBTRACTED, np.where(own, OWN_RUNS, None))
    out[SOURCE_COLUMN] = pd.array(source, dtype="string")
    count("negative_cells", negative)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# The overlap check

MISMATCH_COLUMNS = (
    "check",
    "horse_id",
    "race_id",
    "race_date",
    "condition",
    "placing",
    "ck",
    "derived",
)


def overlap_check(runs: pd.DataFrame, ck: pd.DataFrame) -> pd.DataFrame:
    """The cells where a CK snapshot on or after CK_START disagrees with a derivation, one row
    each (MISMATCH_COLUMNS): 'subtracted', the horse's next snapshot minus its results in between;
    'own_runs', the forward count of its runs before the snapshot. A null on either side is not
    compared. `attrs['compared']` and `attrs['uncompared']` hold the cells per check."""
    mapping = career.conditions(HORSE)
    slugs = list(mapping.values())
    snaps = _snapshots(ck, mapping)
    index = _index(snaps.horse, _text(runs["horse_id"]))
    prefix = _Prefix(runs, slugs, index)
    code = index.get_indexer(snaps.horse)
    lo, base = prefix.at(code, snaps.day), prefix.first(code)
    earlier = (
        np.flatnonzero(snaps.horse[1:] == snaps.horse[:-1]) if len(code) else np.array([], int)
    )
    later = earlier + 1
    found: list[pd.DataFrame] = []
    compared = {SUBTRACTED: 0, OWN_RUNS: 0}
    uncompared = {SUBTRACTED: 0, OWN_RUNS: 0}
    for j, slug in enumerate(slugs):
        counts, nulls = prefix.running(j)
        own = (counts[:, lo] - counts[:, base], (nulls[:, lo] - nulls[:, base]) > 0)
        between = counts[:, lo[later]] - counts[:, lo[earlier]]
        sub = (
            snaps.values[later, j, :].T - between,
            snaps.null[later, j, :].T | ((nulls[:, lo[later]] - nulls[:, lo[earlier]]) > 0),
        )
        for check, rows, (derived, null) in (
            (OWN_RUNS, np.arange(len(code)), own),
            (SUBTRACTED, earlier, sub),
        ):
            ck_values, ck_null = snaps.values[rows, j, :].T, snaps.null[rows, j, :].T
            usable = ~null & ~ck_null
            compared[check] += int(usable.sum())
            uncompared[check] += int((~usable).sum())
            p, i = np.nonzero(usable & (derived != ck_values))
            if len(i):
                r = rows[i]
                found.append(
                    pd.DataFrame(
                        {
                            "check": check,
                            "horse_id": snaps.horse[r],
                            "race_id": snaps.race[r],
                            "race_date": snaps.day[r].astype("datetime64[D]").astype(object),
                            "condition": slug,
                            "placing": np.array(PLACES, dtype=object)[p],
                            "ck": ck_values[p, i],
                            "derived": derived[p, i],
                        }
                    )
                )
    if found:
        out = pd.concat(found, ignore_index=True)
    else:
        out = pd.DataFrame({c: pd.Series(dtype=object) for c in MISMATCH_COLUMNS})
    out.attrs.update({"compared": compared, "uncompared": uncompared, "snapshots": len(code)})
    return out


def write_overlap_report(mismatches: pd.DataFrame, *, scope: str = "") -> Path:
    """The mismatches per check, condition and year, to the private
    `<reports dir>/frame-ck-backfill.md` (write_report; written when there are none too)."""
    lines = [
        "# Master frame: CK horse backfill overlap check (#918)",
        "",
        "Private (D21): built on JRA-VAN data.",
        "",
        "Where CK and the backfill's derivations overlap (CK snapshots from 2007-10-06): "
        "'subtracted' compares each snapshot with the horse's next one minus its results in "
        "between; 'own_runs' compares each snapshot with the forward count of the horse's runs "
        "before it. A cell with a null on either side is not compared.",
    ]
    if scope:
        lines += ["", f"Scope: {scope}"]
    attrs = mismatches.attrs
    if "compared" in attrs:
        lines += [
            "",
            "| check | cells compared | mismatching | uncompared (null) |",
            "|---|---|---|---|",
        ]
        for check in (SUBTRACTED, OWN_RUNS):
            bad = int((mismatches["check"] == check).sum()) if len(mismatches) else 0
            lines.append(
                f"| {check} | {attrs['compared'].get(check, 0)} | {bad} | "
                f"{attrs['uncompared'].get(check, 0)} |"
            )
        if "snapshots" in attrs:
            lines += ["", f"Snapshots read: {attrs['snapshots']}."]
    lines += ["", "## Mismatches per check, condition and year", ""]
    if not len(mismatches):
        lines.append("None: every compared cell agrees.")
    else:
        frame = mismatches.assign(
            year=pd.to_datetime(mismatches["race_date"]).dt.year,
            higher=(mismatches["ck"].astype("int64") > mismatches["derived"].astype("int64")),
        )
        grouped = frame.groupby(["check", "condition", "year"], sort=True)
        lines += [
            "| check | condition | year | cells | CK higher | CK lower |",
            "|---|---|---|---|---|---|",
        ]
        for (check, condition, year), part in grouped:
            up = int(part["higher"].sum())
            lines.append(
                f"| {check} | {condition} | {year} | {len(part)} | {up} | {len(part) - up} |"
            )
        lines += ["", "## Mismatches per check and placing", ""]
        lines += ["| check | placing | cells |", "|---|---|---|"]
        for (check, placing), part in frame.groupby(["check", "placing"], sort=True):
            lines.append(f"| {check} | {placing} | {len(part)} |")
    target = paths.reports_dir() / REPORT
    return write_report(target, "\n".join([*lines, ""]), sources=REPORT_SOURCES)


# ---------------------------------------------------------------------------------------------
# Reads: the block's and the check's


def _ck_where(horses: Sequence[str] | None = None) -> ds.Expression:
    where = (ds.field("subject") == HORSE) & (ds.field("period") == CAREER)
    where &= ds.field("race_date") >= pa.scalar(CK_START, pa.date32())
    if horses is not None:
        where &= ds.field("horse_id").isin(pa.array(list(horses), pa.string()))
    return where


def _last_year() -> int:
    return date.today().year


def read_anchors(horses: Iterable[str]) -> pd.DataFrame:
    """The career_counts horse rows of each horse's first snapshot on or after CK_START (a year at
    a time from CK_START, only the horses not yet anchored)."""
    remaining = sorted({str(h) for h in horses})
    first: dict[int, list[tuple[str, date]]] = {}
    for year in range(CK_START.year, _last_year() + 1):
        if not remaining:
            break
        found = read_year(
            career.TABLE,
            columns=["horse_id", "race_date"],
            year=year,
            source="jravan",
            start=CK_START,
            where=_ck_where(remaining),
        )
        if not found.num_rows:
            continue
        earliest = found.group_by("horse_id").aggregate([("race_date", "min")])
        pairs = list(
            zip(
                earliest["horse_id"].to_pylist(), earliest["race_date_min"].to_pylist(), strict=True
            )
        )
        first[year] = pairs
        anchored = {h for h, _ in pairs}
        remaining = [h for h in remaining if h not in anchored]
    parts = []
    for year, pairs in first.items():
        horses_y = [h for h, _ in pairs]
        days = pa.array(sorted({d for _, d in pairs}), pa.date32())
        where = _ck_where(horses_y) & ds.field("race_date").isin(days)
        parts.append(
            read_year(
                career.TABLE,
                columns=list(CK_COLUMNS),
                year=year,
                source="jravan",
                start=CK_START,
                where=where,
            )
        )
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in CK_COLUMNS})
    return pa.concat_tables(parts).to_pandas()


def read_runs(horses: Iterable[str] | None) -> pd.DataFrame:
    """The built runs of `horses` (every built year), RUN_COLUMNS with race_extras' track code
    (null where the file or the race's row is missing), and a jump run's `going` its race's
    ダート馬場状態コード (JUMP_GOING_COLUMN) where set, the going CK's 障<going> follows."""
    folder = frame_dir() / block_file(runs_block.BLOCKS[0], 0).parent
    for path in sorted(folder.glob("[0-9][0-9][0-9][0-9].parquet")) if folder.is_dir() else ():
        add_input(path)
    runs = runs_block.load_runs(columns=list(RUN_COLUMNS), horse_ids=horses)
    codes = _race_extras(runs)
    runs[TRACK_COLUMN] = codes[TRACK_COLUMN]
    pairs = zip(_text(runs["surface"]), _text(runs[TRACK_COLUMN]), strict=True)
    jump = np.array([(s or SURFACES.get(t or "")) == "jump" for s, t in pairs], dtype=bool)
    dirt = _text(codes[JUMP_GOING_COLUMN])
    use = jump & ~pd.isna(dirt)
    if use.any():
        going = runs["going"].astype(object)
        going.loc[use] = [GOINGS.get(c) for c in dirt[use]]
        runs["going"] = going
    count("jump_runs_on_turf_going", int((jump & ~use).sum()))
    return runs


def _race_extras(runs: pd.DataFrame) -> pd.DataFrame:
    """Each run's race_extras トラックコード and ダート馬場状態コード, null where it has none."""
    columns = [TRACK_COLUMN, JUMP_GOING_COLUMN]
    out = pd.DataFrame({c: pd.Series([None] * len(runs), dtype=object) for c in columns})
    out.index = runs.index
    path = paths.processed_dir("jravan") / f"{TRACK_TABLE}.parquet"
    jra = _text(runs["jurisdiction"]) == "jra"
    if not jra.any() or not path.is_file():
        count("runs_without_track_file", int(jra.sum()))
        return out
    ids = _text(runs["race_id"])[jra]
    by_year: dict[int, set[str]] = {}
    for race_id in ids:
        by_year.setdefault(int(race_id.split(":")[1][:4]), set()).add(race_id)
    first = date(runs_block.RUNS_FIRST_YEAR, 1, 1)
    codes: dict[str, tuple] = {}
    for year, races in sorted(by_year.items()):
        wanted = pa.array(sorted(races), pa.string())
        table = read_year(
            TRACK_TABLE,
            columns=["race_id", *columns],
            year=year,
            source="jravan",
            start=first,
            where=ds.field("race_id").isin(wanted),
        )
        rows = zip(*(table[c].to_pylist() for c in ["race_id", *columns]), strict=True)
        codes.update((race_id, tuple(rest)) for race_id, *rest in rows)
    blank = (None,) * len(columns)
    found = [codes.get(r, blank) for r in ids]
    for k, column in enumerate(columns):
        out.loc[jra, column] = [f[k] for f in found]
    count("runs_without_track_code", sum(f[0] is None for f in found))
    return out


def require_runs(window: pd.DataFrame, anchors: pd.DataFrame) -> None:
    """Refuse (a ValueError naming the years) unless the `runs` block is built, its build record
    and its file, for every year from the earliest race date of an anchored window runner through
    the latest anchor year of those runners' horses: the subtraction takes off every result in
    [d, A), and a year not built would leave its results inside the total. Nothing is required
    without an anchored window runner."""
    first = anchors.groupby(anchors["horse_id"].astype(str))["race_date"].min()
    horse = pd.Series(_text(window["horse_id"]), dtype=object)
    anchored = horse.isin(first.index).to_numpy(dtype=bool)
    if not anchored.any():
        return
    low = pd.Timestamp(window["race_date"].iloc[np.flatnonzero(anchored)].min()).year
    high = pd.Timestamp(first.loc[sorted(set(horse[anchored]))].max()).year
    block, root = runs_block.BLOCKS[0], frame_dir()
    missing = [
        y
        for y in range(low, high + 1)
        if not (root / BUILD_DIR / f"{block.name}-{y}.json").is_file()
        or not (root / block_file(block, y)).is_file()
    ]
    if missing:
        raise ValueError(
            f"ck_horse: the {block.name!r} block is not built for the years {missing}; the "
            f"backfill subtracts each anchored horse's results from its race date to its first CK "
            f"snapshot, so {block.name!r} must be built for {low} to {high} first "
            f"(horsetrack japan frame build --block {block.name} --year ...)"
        )


def block_totals(spine: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame] | None:
    """The `ck_horse` block's backfill: the spine positions of its runners on race dates in
    [FRAME_START, CK_START) and their `horse_totals` (in that order); None without such runners."""
    if not len(spine):
        return None
    day = _days(spine["race_date"])
    start = int(np.datetime64(FRAME_START, "D").astype(np.int64))
    at = np.flatnonzero((day >= start) & (day < _CK_START_DAY))
    if not len(at):
        return None
    window = spine.iloc[at][["race_id", "horse_id", "race_date"]].reset_index(drop=True)
    horses = sorted({h for h in _text(window["horse_id"]) if h is not None})
    anchors = read_anchors(horses)
    require_runs(window, anchors)
    totals = horse_totals(window, read_runs(horses), anchors)
    source = totals[SOURCE_COLUMN]
    count("window_runners", len(totals))
    count("window_subtracted", int((source == SUBTRACTED).sum()))
    count("window_own_runs", int((source == OWN_RUNS).sum()))
    count("window_without_source", int(source.isna().sum()))
    return at, totals


def run_overlap_check(
    *, first_year: int = CK_START.year, last_year: int = 2009, buckets: int = 10
) -> tuple[pd.DataFrame, Path]:
    """`overlap_check` over the CK horse snapshots of `first_year`..`last_year` (from CK_START),
    one bucket of horses (by the horse_id's last digit) at a time, and the report written."""
    if first_year < CK_START.year or last_year < first_year:
        raise ValueError(f"years {first_year}..{last_year}: from {CK_START.year} on, in order")
    if not 1 <= buckets <= 10:
        raise ValueError("buckets: 1 to 10 (by the horse_id's last digit)")
    digits = [str(d) for d in range(10)]
    groups = [digits[b::buckets] for b in range(buckets)]
    found, compared, uncompared, snapshots = [], {}, {}, 0
    for group in groups:
        mine = pc.ends_with(ds.field("horse_id"), pattern=group[0])
        for d in group[1:]:
            mine |= pc.ends_with(ds.field("horse_id"), pattern=d)
        ck = pa.concat_tables(
            [
                read_year(
                    career.TABLE,
                    columns=list(CK_COLUMNS),
                    year=y,
                    source="jravan",
                    start=CK_START,
                    where=_ck_where() & mine,
                )
                for y in range(first_year, last_year + 1)
            ]
        ).to_pandas()
        horses = sorted(set(ck["horse_id"].dropna().astype(str)))
        part = overlap_check(read_runs(horses), ck)
        for key, into in (("compared", compared), ("uncompared", uncompared)):
            for check, n in part.attrs[key].items():
                into[check] = into.get(check, 0) + n
        snapshots += part.attrs["snapshots"]
        found.append(part)
        del ck
    every = [f for f in found if len(f)]
    out = pd.concat(every, ignore_index=True) if every else found[0].iloc[0:0].copy()
    out.attrs.update({"compared": compared, "uncompared": uncompared, "snapshots": snapshots})
    scope = (
        f"CK horse career snapshots of {first_year} to {last_year} from "
        f"{CK_START.isoformat()} (development days); a horse's last snapshot of "
        f"{last_year} has no next one to subtract from."
    )
    return out, write_overlap_report(out, scope=scope)
