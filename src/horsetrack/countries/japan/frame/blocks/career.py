"""The CK career-count blocks (#904): `ck_horse`, `ck_jockey` and `ck_trainer`, one wide row per
spine runner from the jravan `career_counts` table (JV-Data CK, docs/specs/jravan.md "CK: career
counts (#407)"), point in time per entry from CK_START, 2007-10-06 (the owner, 2026-11-30).

Each block reads its subject's rows of the year on or after CK_START (`spec.read_year` with a
`where` on subject and race_date, only the columns it needs) and pivots them onto the spine by
(race_id, horse_id):

- `ck_<subject>_<period>_<slug>_<placing>` (int64): the count of one period (the horse's `career`;
  the jockey's and trainer's `this_year` and `career`), condition and placing (first to fifth,
  unplaced); null where the count is not a number or the runner has no row.
- `ck_jockey_id` / `ck_trainer_id` (string): the rows' subject_id; before CK_START, the
  runner's jravan jockey_code / trainer_code where the backfill gives it totals.
- `ck_<subject>_source` (string): 'ck' where the runner has rows; from FRAME_START to the day
  before CK_START, on `ck_horse` 'subtracted' or 'own_runs' (#918), on `ck_jockey` and
  `ck_trainer` 'subtracted' (#919; `frame/ck_backfill.py`).
- `ck_<subject>_avail_utc` (timestamp[us, UTC]): the career_counts rule, 00:00 Asia/Tokyo of
  race_date (`rules.avail_utc`); null where the runner has no row.
- `has_ck_<subject>` (int8): 1 where the table holds the runner's rows of that subject on a race on
  or after CK_START, else 0 with every other column but the keys null. Before CK_START, `ck_horse`
  takes #918's totals (`ck_backfill.block_totals`: the horse's first snapshot on or after CK_START
  minus its results from the race date on, else the count of its own runs before it), with has 1
  where the runner has either; `ck_jockey` and `ck_trainer` take #919's
  (`ck_backfill.people_block_totals`: the subject's first snapshot on or after CK_START minus its
  results from the race date on, and this_year its results since 1 January), with has 1 where
  the runner's jockey or trainer has that snapshot.

The slug of each condition comes from CONDITIONS_PATH (`frame/ck_conditions.yaml`, per subject),
read on every `columns()` and `build` call. A block declares one count column per period x mapped
condition x placing, whether or not the year holds that condition; a row whose condition its
subject's mapping lacks is a ValueError naming it, and no file of the block is written.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import yaml

from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.jravan.career_counts import CAREER, HORSE, PLACES, THIS_YEAR

TABLE = "career_counts"
CK_START = date(2007, 10, 6)  # CK is point in time per entry from this day (the owner, #904)
CONDITIONS_PATH = Path(__file__).resolve().parents[1] / "ck_conditions.yaml"
PERIODS = {HORSE: (CAREER,), "jockey": (THIS_YEAR, CAREER), "trainer": (THIS_YEAR, CAREER)}
SOURCE_TAG = "ck"
_SLUG = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_RULE = "career_counts: from 00:00 JST of race_date (availability.yaml); rows from 2007-10-06"
_UTC = "datetime64[us, UTC]"


def conditions(subject: str) -> dict[str, str]:
    """`subject`'s condition -> slug mapping, read from CONDITIONS_PATH now; ValueError for a
    missing subject, a slug that is not `[a-z0-9]+(_[a-z0-9]+)*` or a slug used twice."""
    data = yaml.safe_load(Path(CONDITIONS_PATH).read_text(encoding="utf-8"))
    mapping = data.get(subject) if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{CONDITIONS_PATH}: no CK condition mapping for {subject!r}")
    out = {str(k): v for k, v in mapping.items()}
    bad = [v for v in out.values() if not isinstance(v, str) or not _SLUG.fullmatch(v)]
    if bad:
        raise ValueError(f"{CONDITIONS_PATH}: {subject} slugs {bad} are not [a-z0-9_] slugs")
    slugs = list(out.values())
    repeated = sorted({s for s in slugs if slugs.count(s) > 1})
    if repeated:
        raise ValueError(f"{CONDITIONS_PATH}: {subject} slugs {repeated} repeat")
    return out


def _cells(subject: str, mapping: dict[str, str]) -> list[tuple[str, str, str]]:
    """(period, condition, slug) per count cell, in column order."""
    return [(p, c, s) for p in PERIODS[subject] for c, s in mapping.items()]


def _columns(subject: str) -> Callable[[], list[Column]]:
    block = f"ck_{subject}"

    def columns() -> list[Column]:
        out = [Column(k, "key", "string", f"spine (jravan/runners.{k})", _RULE) for k in KEYS]
        for period, condition, slug in _cells(subject, conditions(subject)):
            for place in PLACES:
                out.append(
                    Column(
                        f"{block}_{period}_{slug}_{place}",
                        "feature",
                        "int64",
                        f"jravan/{TABLE}.{place} (subject {subject}, period {period}, "
                        f"condition {condition})",
                        _RULE,
                        note="null where the count is not a number or the runner has no row",
                    )
                )
        if subject != HORSE:
            out.append(
                Column(f"{block}_id", "feature", "string", f"jravan/{TABLE}.subject_id", _RULE)
            )
        tags = (
            "'ck'; before 2007-10-06 'subtracted' or 'own_runs' (#918)"
            if subject == HORSE
            else "'ck'; before 2007-10-06 'subtracted' (#919)"
        )
        out += [
            Column(f"{block}_source", "feature", "string", f"jravan/{TABLE} ({tags})", _RULE),
            Column(
                f"{block}_avail_utc",
                "avail",
                "timestamp[us, UTC]",
                f"jravan/{TABLE}.race_date",
                _RULE,
                note="null where the runner has no row",
            ),
            Column(
                f"has_{block}",
                "has",
                "int8",
                f"jravan/{TABLE}",
                _RULE,
                note="1 where the runner has rows on a race from 2007-10-06, else 0",
            ),
        ]
        return out

    return columns


def _indices(values: pa.ChunkedArray, known: list[str], what: str) -> np.ndarray:
    """The position of each value in `known`; ValueError naming the values it lacks."""
    found = pc.index_in(values, value_set=pa.array(known, pa.string()))
    if found.null_count:
        missing = pc.unique(pc.filter(values, pc.is_null(found))).to_pylist()
        raise ValueError(f"{TABLE}: {what} {sorted(missing, key=str)} not in {CONDITIONS_PATH}")
    return np.asarray(found.to_numpy(), dtype=np.int64)


def _build(subject: str) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    block = f"ck_{subject}"

    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        mapping = conditions(subject)
        cells = _cells(subject, mapping)
        n = len(spine)
        wanted = (ds.field("subject") == subject) & (ds.field("race_date") >= CK_START)
        read = ["race_id", "horse_id", "subject_id", "period", "condition", *PLACES]
        long = read_year(TABLE, columns=read, year=year, source="jravan", where=wanted)
        count("rows_read", long.num_rows)
        cond = _indices(long["condition"], list(mapping), f"{subject} conditions")
        period = _indices(long["period"], list(PERIODS[subject]), f"{subject} periods")

        # each long row's spine position
        keys = {k: pa.array(spine[k].to_numpy(dtype=object), pa.string()) for k in KEYS}
        positions = pa.table({**keys, "pos": pa.array(np.arange(n, dtype=np.int64))})
        rows = pa.table({k: long[k] for k in KEYS}).append_column(
            "row", pa.array(np.arange(long.num_rows, dtype=np.int64))
        )
        joined = rows.join(positions, keys=list(KEYS), join_type="inner")
        row = np.asarray(joined["row"].to_numpy(), dtype=np.int64)
        pos = np.asarray(joined["pos"].to_numpy(), dtype=np.int64)
        count("rows_outside_spine", long.num_rows - len(row))
        del joined, rows, positions

        cell = (period[row] * len(mapping) + cond[row]) * n + pos  # column-major: a column's rows
        seen = np.zeros(len(cells) * n, dtype=bool)
        seen[cell] = True
        if int(seen.sum()) != len(cell):
            raise ValueError(f"{block} {year}: a runner repeats a (period, condition) row")
        del seen
        has = np.zeros(n, dtype=bool)
        has[pos] = True
        count("runners_with_rows", int(has.sum()))

        grids = {}
        for place in PLACES:
            values = long[place]
            valid = np.asarray(values.is_valid().to_numpy(), dtype=bool)
            filled = np.asarray(pc.fill_null(values, 0).to_numpy(), dtype=np.int64)
            grid, missing = np.zeros(len(cells) * n, np.int64), np.ones(len(cells) * n, bool)
            grid[cell], missing[cell] = filled[row], ~valid[row]
            grids[place] = (grid, missing)

        source = np.where(has, SOURCE_TAG, None).astype(object)
        ids = None if subject == HORSE else _subject_ids(long, row, pos, n, block)
        _backfill(subject, spine, cells, grids, has, source, ids)

        out: dict[str, object] = {k: spine[k].array for k in KEYS}
        for j, (period_name, _, slug) in enumerate(cells):
            part = slice(j * n, (j + 1) * n)
            for place in PLACES:
                grid, missing = grids[place]
                out[f"{block}_{period_name}_{slug}_{place}"] = pd.arrays.IntegerArray(
                    grid[part], missing[part]
                )
        if ids is not None:
            out[f"{block}_id"] = pd.array(ids, dtype="string")
        out[f"{block}_source"] = pd.array(source, dtype="string")
        avail = avail_utc(TABLE, spine).astype(_UTC)
        out[f"{block}_avail_utc"] = avail.where(has).array
        out[f"has_{block}"] = has.astype(np.int8)
        return pd.DataFrame(out)

    return build


def _backfill(
    subject: str,
    spine: pd.DataFrame,
    cells: list[tuple[str, str, str]],
    grids: dict[str, tuple[np.ndarray, np.ndarray]],
    has: np.ndarray,
    source: np.ndarray,
    ids: np.ndarray | None,
) -> None:
    """Put the totals of the runners from FRAME_START to the day before CK_START on them, in
    place: #918's for a horse (`ck_backfill.block_totals`), #919's for a jockey or trainer
    (`ck_backfill.people_block_totals`, and the runner's code as its id where it has totals):
    their counts, has 1 and the source where they have one."""
    from horsetrack.countries.japan.frame import ck_backfill  # it imports this module

    if subject == HORSE:
        filled = ck_backfill.block_totals(spine)
    else:
        filled = ck_backfill.people_block_totals(spine, subject)
    if filled is None:
        return
    at, totals = filled
    n = len(spine)
    for j, (period, _, slug) in enumerate(cells):
        for place in PLACES:
            values = totals[f"ck_{subject}_{period}_{slug}_{place}"].array
            grid, missing = grids[place]
            grid[j * n + at] = values.to_numpy(dtype=np.int64, na_value=0)
            missing[j * n + at] = np.asarray(values.isna(), dtype=bool)
    named = totals[f"ck_{subject}_source"]
    got = named.notna().to_numpy(dtype=bool)
    has[at[got]] = True
    source[at[got]] = named.to_numpy(dtype=object)[got]
    if ids is not None:
        ids[at[got]] = totals[f"ck_{subject}_id"].to_numpy(dtype=object)[got]


def _subject_ids(
    long: pa.Table, row: np.ndarray, pos: np.ndarray, n: int, block: str
) -> np.ndarray:
    """Each spine runner's subject_id (None without rows); ValueError when a runner's rows carry
    two."""
    encoded = long["subject_id"].take(pa.array(row)).combine_chunks().dictionary_encode()
    names = encoded.dictionary.to_pylist()
    none = len(names)  # a null id, or no row
    codes = np.asarray(pc.fill_null(encoded.indices, none).to_numpy(), dtype=np.int64)
    of = np.full(n, none, dtype=np.int64)
    of[pos] = codes
    if (of[pos] != codes).any():
        raise ValueError(f"{block}: a runner's rows carry more than one subject_id")
    return np.array([*names, None], dtype=object)[of]


BLOCKS = tuple(
    Block(
        name=f"ck_{subject}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=_build(subject),
        columns=_columns(subject),
    )
    for subject in PERIODS
)
