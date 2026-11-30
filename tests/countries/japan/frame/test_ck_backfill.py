"""Ticket #918: the CK horse totals of 2003-10-04 to 2007-10-05, filled by subtraction.

Contract pinned here (the coder follows it):

- `frame/ck_backfill.py` (`horsetrack.countries.japan.frame.ck_backfill`) holds:
  - `classify_conditions(runs: pd.DataFrame) -> pd.DataFrame`: one row per run, in the input's
    order and with its index; one column per horse CK condition slug (the values of
    `career.conditions("horse")`, i.e. `frame/ck_conditions.yaml`), each True (the run counts in
    that condition), False (it does not) or null (it cannot be classified for it). The input has
    `load_runs`' columns `horse_id, race_id, race_date, jurisdiction, venue, surface,
    distance_m, going, finish_pos, is_scratched` (`going` in the jravan races' vocabulary,
    `jravan.races.GOINGS`) plus `ra_track_code`, race_extras' トラックコード (null where the run's
    race has no race_extras row).
  - `horse_totals(window_races, runs, ck) -> pd.DataFrame`: `window_races` has `race_id,
    horse_id, race_date` (the window's runners); `runs` as above; `ck` the jravan
    `career_counts` long rows (`race_id, race_date, horse_id, subject, subject_id, period,
    condition` and the placing columns first..unplaced; jockey and trainer rows are ignored). One
    row per window runner with `race_id`, `horse_id`, the int counts
    `ck_horse_career_<slug>_<placing>` and `ck_horse_source`:
    - with an anchor (the horse's first CK row on or after 2007-10-06, at date A), the count at
      race date d is CK(A) minus the horse's results with race_date in [d, A); 'subtracted';
    - else the count of its own results with race_date < d; 'own_runs';
    - with neither an anchor nor a run in `runs`, every count null and the source null.
    CK rows before 2007-10-06 are never an anchor. A scratched run counts nowhere; finish 1-5 is
    first..fifth, 6 on unplaced. A count that needs a run's null condition is null.
  - `overlap_check(runs, ck) -> pd.DataFrame`, one row per mismatching cell with the columns
    `check` ('subtracted': each CK snapshot on or after 2007-10-06 against the horse's next one
    minus its results in between; 'own_runs': each snapshot against the forward count of the
    horse's runs before it), `horse_id`, `race_id`, `race_date` (the compared snapshot's),
    `condition` (the slug), `placing`, `ck` (CK's value) and `derived` (the other method's).
  - `write_overlap_report(mismatches) -> Path`: the private report
    `$HORSETRACK_DATA_DIR/reports/frame-ck-backfill.md` through `core.eval.reports.write_report`,
    the mismatches per condition and year (written when there are none too).
- The `ck_horse` block (`frame/blocks/career.py`) takes these values for runners from 2003-10-04
  to 2007-10-05, with `has_ck_horse` 1 and `ck_horse_source` 'subtracted' or 'own_runs' (a
  runner with neither keeps has 0); from 2007-10-06 it is CK as before, 'ck'.

Condition semantics used to derive the expected values (by hand, never by the code under test):
総合 (overall) counts every run, JRA, NAR and overseas; every other condition counts JRA runs
only, so that 中央合計 (jra_total) is the sum of the surface x direction conditions and 障害. A jump
run counts in jump, jump_<going> and <venue>_jump only; a flat run in <surface>_<direction> (from
the track code), <surface>_<going>, <surface>_<distance band> and <venue>_<surface>. The going
codes 1-4 are 良 good, 稍重 slightly_heavy, 重 heavy, 不良 bad.

Every value is synthetic, built in-test or under tmp_path; the holdout is a stand-in.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.frame.blocks import career
from horsetrack.countries.japan.frame.blocks import runs as runs_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.jravan import race_extras
from horsetrack.countries.japan.jravan.races import GOINGS

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame import ck_backfill

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs

CK_START = date(2007, 10, 6)  # the ticket's dates, restated
FRAME_START = date(2003, 10, 4)
PLACES = ("first", "second", "third", "fourth", "fifth", "unplaced")
HORSE_CONDITIONS = career.conditions("horse")  # the committed mapping: condition -> slug
SLUGS = tuple(HORSE_CONDITIONS.values())
SOURCE = "ck_horse_source"

VENUE_NAME = {
    "SAP": "sapporo", "HAK": "hakodate", "FKS": "fukushima", "NII": "niigata", "TOK": "tokyo",
    "NAK": "nakayama", "CKY": "chukyo", "KYO": "kyoto", "HSN": "hanshin", "KOK": "kokura",
}  # fmt: skip
GOING = {"good": GOINGS["1"], "slightly_heavy": GOINGS["2"], "heavy": GOINGS["3"],
         "bad": GOINGS["4"]}  # fmt: skip
# JV-Data トラックコード -> (surface, direction): 10 turf straight, 11-16 turf left, 17-22 turf
# right, 23 and 25 dirt left, 24 and 26 dirt right, 51-59 jump.
TRACKS = {
    "10": ("turf", "straight"), "11": ("turf", "left"), "12": ("turf", "left"),
    "17": ("turf", "right"), "18": ("turf", "right"), "23": ("dirt", "left"),
    "24": ("dirt", "right"), "25": ("dirt", "left"), "26": ("dirt", "right"),
    "51": ("jump", None), "54": ("jump", None), "55": ("jump", None), "56": ("jump", None),
}  # fmt: skip
BANDS = (  # (the band's top in metres, its slug part); ge2801 above
    (1200, "le1200"), (1400, "1201_1400"), (1600, "1401_1600"), (1800, "1601_1800"),
    (2000, "1801_2000"), (2200, "2001_2200"), (2400, "2201_2400"), (2800, "2401_2800"),
)  # fmt: skip
AUTO = "auto"


def band(distance: int) -> str:
    for top, name in BANDS:
        if distance <= top:
            return name
    return "ge2801"


def col(slug: str, place: str) -> str:
    return f"ck_horse_career_{slug}_{place}"


COUNT_COLUMNS = tuple(col(s, p) for s in SLUGS for p in PLACES)


def place_of(finish: int) -> str:
    return PLACES[finish - 1] if finish <= 5 else "unplaced"


# ---------------------------------------------------------------------------------------------
# Synthetic runs and CK rows
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    horse_id: str
    day: date
    venue: str = "TOK"
    track: str | None = "11"
    going: str | None = "good"  # a slug of GOING
    distance: int | None = 1600
    finish: int | None = 1
    race_no: int = 1
    jurisdiction: str = "jra"
    surface: str | None = AUTO  # AUTO: the track code's
    scratched: bool = False
    hide: tuple[str, ...] = ()  # fields shown to the code as null (the oracle sees them)

    @property
    def true_surface(self) -> str | None:
        if self.surface != AUTO:
            return self.surface
        return TRACKS[self.track][0] if self.track in TRACKS else None

    @property
    def race_id(self) -> str:
        return f"{self.jurisdiction}:{self.day.isoformat()}:{self.venue}:{self.race_no:02d}"


def truth_slugs(run: Run) -> set[str]:
    """The conditions `run` counts in, by the semantics in the module docstring."""
    if run.jurisdiction != "jra":
        return {"overall"}
    surface, venue = run.true_surface, VENUE_NAME[run.venue]
    out = {"overall", "jra_total"}
    if surface == "jump":
        return out | {"jump", f"jump_{run.going}", f"{venue}_jump"}
    direction = TRACKS[run.track][1]
    return out | {
        f"{surface}_{direction}",
        f"{surface}_{run.going}",
        f"{surface}_{band(run.distance)}",
        f"{venue}_{surface}",
    }


def counts(run: Run) -> bool:
    return not run.scratched and run.finish is not None


def truth(runs: Iterable[Run], horse: str, before: date) -> Counter:
    """(slug, placing) -> the horse's results with race_date < before."""
    out: Counter = Counter()
    for run in runs:
        if run.horse_id == horse and run.day < before and counts(run):
            for slug in truth_slugs(run):
                out[(slug, place_of(run.finish))] += 1
    return out


def cells(*parts: Mapping) -> dict[str, int]:
    """Every count column: the sum of `parts` ((slug, placing) -> n), 0 elsewhere."""
    return {col(s, p): sum(part.get((s, p), 0) for part in parts) for s in SLUGS for p in PLACES}


RUN_SCHEMA = pa.schema(
    [
        *(
            runs_block.SCHEMA.field(c)
            for c in (
                "horse_id",
                "race_id",
                "race_date",
                "jurisdiction",
                "venue",
                "race_no",
                "surface",
                "distance_m",
                "going",
                "finish_pos",
                "is_scratched",
            )
        ),  # fmt: skip
        pa.field("ra_track_code", pa.string()),
    ]
)
_NULLABLE = {pa.int64(): pd.Int64Dtype(), pa.bool_(): pd.BooleanDtype()}.get


def run_row(run: Run) -> dict:
    row = {
        "horse_id": run.horse_id,
        "race_id": run.race_id,
        "race_date": run.day,
        "jurisdiction": run.jurisdiction,
        "venue": run.venue,
        "race_no": run.race_no,
        "surface": run.true_surface,
        "distance_m": run.distance,
        "going": None if run.going is None else GOING.get(run.going, run.going),
        "finish_pos": None if run.scratched else run.finish,
        "is_scratched": run.scratched,
        "ra_track_code": run.track if run.jurisdiction == "jra" else None,
    }
    for name in run.hide:
        row[name] = None
    return row


def runs_frame(runs: Sequence[Run]) -> pd.DataFrame:
    """The runs as `load_runs` gives them (its types), with race_extras' track code."""
    rows = [run_row(r) for r in sorted(runs, key=lambda r: (r.horse_id, r.day, r.race_id))]
    return pa.Table.from_pylist(rows, schema=RUN_SCHEMA).to_pandas(types_mapper=_NULLABLE)


def snapshot(horse: str, race_id: str, values: Mapping) -> list[dict]:
    """A horse's CK rows on one race, every horse condition, `values` (slug, placing) -> n."""
    day = fs.day_of(race_id)
    return [
        {
            "race_id": race_id,
            "race_date": day,
            "horse_id": horse,
            "subject": "horse",
            "subject_id": horse,
            "period": "career",
            "condition": condition,
            **{p: values.get((slug, p), 0) for p in PLACES},
        }
        for condition, slug in HORSE_CONDITIONS.items()
    ]


def garbage(horse: str, race_id: str) -> list[dict]:
    """CK rows of a race before 2007-10-06: never a total's source."""
    return snapshot(horse, race_id, {(s, p): 9 for s in SLUGS for p in PLACES})


def people_rows(horse: str, race_id: str) -> list[dict]:
    """The runner's jockey and trainer rows, whose counts are no horse's."""
    out = []
    for subject, sid in (("jockey", "01001"), ("trainer", "00501")):
        for period in ("this_year", "career"):
            for condition in ("芝", "ダート", "障害"):
                out.append(
                    {
                        "race_id": race_id,
                        "race_date": fs.day_of(race_id),
                        "horse_id": horse,
                        "subject": subject,
                        "subject_id": sid,
                        "period": period,
                        "condition": condition,
                        **{p: 77 for p in PLACES},
                    }
                )
    return out


def ck_frame(rows: Sequence[dict]) -> pd.DataFrame:
    table = pa.Table.from_pylist(list(rows), schema=fs.CAREER_COUNTS_SCHEMA)
    return table.to_pandas(types_mapper=_NULLABLE)


def window_frame(keys: Iterable[tuple[str, str]]) -> pd.DataFrame:
    rows = [{"race_id": r, "horse_id": h, "race_date": fs.day_of(r)} for r, h in keys]
    return pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date"])


def plain(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def totals_by_key(frame: pd.DataFrame) -> dict[tuple[str, str], dict]:
    out = {}
    for record in frame.to_dict("records"):
        row = {k: plain(v) for k, v in record.items()}
        key = (row["race_id"], row["horse_id"])
        assert key not in out, f"{key} repeats"
        out[key] = row
    return out


def diff(got: Mapping, want: Mapping) -> dict:
    return {k: (got.get(k, "<missing>"), v) for k, v in want.items() if got.get(k, "<x>") != v}


def window_keys(runs: Iterable[Run]) -> list[tuple[str, str]]:
    return [(r.race_id, r.horse_id) for r in runs if FRAME_START <= r.day < CK_START]


# ---------------------------------------------------------------------------------------------
# Classification: each run to the CK conditions it counts in
# ---------------------------------------------------------------------------------------------

H0 = "2000100000"
# (run, the conditions besides overall and jra_total, worked out by hand)
CLASSIFIED = [
    (Run(H0, date(2004, 1, 5), "TOK", "11", "good", 1600), {"turf_left", "turf_good",
     "turf_1401_1600", "tokyo_turf"}),
    (Run(H0, date(2004, 1, 6), "NAK", "17", "slightly_heavy", 1200), {"turf_right",
     "turf_slightly_heavy", "turf_le1200", "nakayama_turf"}),
    (Run(H0, date(2004, 1, 7), "NII", "10", "heavy", 1000), {"turf_straight", "turf_heavy",
     "turf_le1200", "niigata_turf"}),
    (Run(H0, date(2004, 1, 8), "HSN", "18", "bad", 2800), {"turf_right", "turf_bad",
     "turf_2401_2800", "hanshin_turf"}),
    (Run(H0, date(2004, 1, 9), "KYO", "17", "good", 3200), {"turf_right", "turf_good",
     "turf_ge2801", "kyoto_turf"}),
    (Run(H0, date(2004, 1, 10), "SAP", "17", "good", 1400), {"turf_right", "turf_good",
     "turf_1201_1400", "sapporo_turf"}),
    (Run(H0, date(2004, 1, 11), "TOK", "12", "heavy", 2200), {"turf_left", "turf_heavy",
     "turf_2001_2200", "tokyo_turf"}),
    (Run(H0, date(2004, 1, 12), "KYO", "18", "good", 2401), {"turf_right", "turf_good",
     "turf_2401_2800", "kyoto_turf"}),
    (Run(H0, date(2004, 1, 13), "HAK", "24", "good", 1700), {"dirt_right", "dirt_good",
     "dirt_1601_1800", "hakodate_dirt"}),
    (Run(H0, date(2004, 1, 14), "CKY", "23", "slightly_heavy", 1201), {"dirt_left",
     "dirt_slightly_heavy", "dirt_1201_1400", "chukyo_dirt"}),
    (Run(H0, date(2004, 1, 15), "FKS", "24", "heavy", 2400), {"dirt_right", "dirt_heavy",
     "dirt_2201_2400", "fukushima_dirt"}),
    (Run(H0, date(2004, 1, 16), "KOK", "24", "bad", 2801), {"dirt_right", "dirt_bad",
     "dirt_ge2801", "kokura_dirt"}),
    (Run(H0, date(2004, 1, 17), "TOK", "25", "good", 2100), {"dirt_left", "dirt_good",
     "dirt_2001_2200", "tokyo_dirt"}),
    (Run(H0, date(2004, 1, 18), "NAK", "26", "bad", 1800), {"dirt_right", "dirt_bad",
     "dirt_1601_1800", "nakayama_dirt"}),
    (Run(H0, date(2004, 1, 19), "KYO", "24", "good", 2000), {"dirt_right", "dirt_good",
     "dirt_1801_2000", "kyoto_dirt"}),
    (Run(H0, date(2004, 2, 10), "HAK", "17", "good", 1800), {"turf_right", "turf_good",
     "turf_1601_1800", "hakodate_turf"}),
    (Run(H0, date(2004, 2, 11), "CKY", "11", "good", 2000), {"turf_left", "turf_good",
     "turf_1801_2000", "chukyo_turf"}),
    (Run(H0, date(2004, 2, 12), "FKS", "17", "good", 2400), {"turf_right", "turf_good",
     "turf_2201_2400", "fukushima_turf"}),
    (Run(H0, date(2004, 2, 13), "KOK", "17", "good", 2600), {"turf_right", "turf_good",
     "turf_2401_2800", "kokura_turf"}),
    (Run(H0, date(2004, 2, 14), "SAP", "24", "good", 1000), {"dirt_right", "dirt_good",
     "dirt_le1200", "sapporo_dirt"}),
    (Run(H0, date(2004, 2, 15), "NII", "23", "good", 1600), {"dirt_left", "dirt_good",
     "dirt_1401_1600", "niigata_dirt"}),
    (Run(H0, date(2004, 2, 16), "HSN", "24", "good", 2601), {"dirt_right", "dirt_good",
     "dirt_2401_2800", "hanshin_dirt"}),
    (Run(H0, date(2004, 1, 20), "NAK", "54", "good", 4100), {"jump", "jump_good",
     "nakayama_jump"}),
    (Run(H0, date(2004, 2, 20), "SAP", "54", "good", 2750), {"jump", "jump_good",
     "sapporo_jump"}),
    (Run(H0, date(2004, 2, 21), "HAK", "51", "bad", 2900), {"jump", "jump_bad",
     "hakodate_jump"}),
    (Run(H0, date(2004, 2, 22), "NII", "55", "heavy", 3250), {"jump", "jump_heavy",
     "niigata_jump"}),
    (Run(H0, date(2004, 2, 23), "TOK", "54", "slightly_heavy", 3110), {"jump",
     "jump_slightly_heavy", "tokyo_jump"}),
    (Run(H0, date(2004, 2, 24), "CKY", "56", "good", 3000), {"jump", "jump_good",
     "chukyo_jump"}),
    (Run(H0, date(2004, 2, 25), "KYO", "54", "good", 3930), {"jump", "jump_good",
     "kyoto_jump"}),
    (Run(H0, date(2004, 1, 21), "FKS", "51", "heavy", 3380), {"jump", "jump_heavy",
     "fukushima_jump"}),
    (Run(H0, date(2004, 1, 22), "KOK", "55", "slightly_heavy", 3390), {"jump",
     "jump_slightly_heavy", "kokura_jump"}),
    (Run(H0, date(2004, 1, 23), "HSN", "56", "bad", 3140), {"jump", "jump_bad",
     "hanshin_jump"}),
]  # fmt: skip
FORM = [  # NAR and overseas runs: overall only
    Run(H0, date(2004, 2, 1), "30", None, "good", 1600, jurisdiction="nar", surface="dirt"),
    Run(H0, date(2004, 2, 2), "44", None, "heavy", 1200, jurisdiction="nar", surface="turf"),
    Run(H0, date(2004, 2, 3), "A4", None, "good", 2400, jurisdiction="overseas", surface="turf"),
]


def membership(frame: pd.DataFrame, i: int) -> dict[str, object]:
    return {s: plain(frame[s].iloc[i]) for s in SLUGS}


def test_classify_conditions_maps_each_run_to_its_ck_conditions() -> None:
    assert set(VENUE_NAME.values()) == {s.rsplit("_", 1)[0] for s in SLUGS if s.endswith("_jump")
                                        and s != "jump"}  # fmt: skip
    table = [(run, {"overall", "jra_total"} | extra) for run, extra in CLASSIFIED]
    table += [(run, {"overall"}) for run in FORM]
    frame = runs_frame([run for run, _ in table])
    frame.index = pd.RangeIndex(100, 100 + len(frame))  # an index that is not the positions
    order = {r.race_id: i for i, r in enumerate(frame.itertuples())}  # race_id -> position

    out = ck_backfill.classify_conditions(frame)

    assert len(out) == len(frame) and list(out.index) == list(frame.index)
    assert set(SLUGS) <= set(out.columns)
    seen = set()
    for run, want in table:
        got = membership(out, order[run.race_id])
        assert got == {s: s in want for s in SLUGS}, (run.race_id, diff(got, {
            s: s in want for s in SLUGS}))  # fmt: skip
        seen |= want
    # the table reaches every venue, surface, direction, going and distance band but dirt_straight
    assert set(SLUGS) - seen == {"dirt_straight"}, set(SLUGS) - seen


# ---------------------------------------------------------------------------------------------
# DoD: subtraction from the first CK snapshot on or after 2007-10-06
# ---------------------------------------------------------------------------------------------

HA = "2003100001"
W0 = Run(HA, date(2005, 5, 7), "NAK", "17", "good", 2000, finish=2, race_no=10)
W1 = Run(HA, date(2006, 12, 10), "NAK", "17", "good", 2000, finish=1, race_no=11)
W2 = Run(HA, date(2007, 6, 1), "HSN", "17", "slightly_heavy", 1600, finish=1, race_no=9)
W3 = Run(HA, date(2007, 9, 29), "NAK", "24", "bad", 1800, finish=7, race_no=3)
A1 = Run(HA, date(2007, 10, 20), "KYO", "18", "good", 2200, finish=1, race_no=11)
A2 = Run(HA, date(2008, 3, 1), "NAK", "17", "good", 2000, finish=3, race_no=11)
HA_RUNS = (W0, W1, W2, W3, A1, A2)
# CK's history before the runs table holds it (pre-1986 runs, say): CK counts it, the runs not
HA_HIDDEN = {("turf_right", "first"): 3, ("turf_right", "second"): 1, ("overall", "first"): 5,
             ("jra_total", "first"): 5, ("overall", "unplaced"): 4}  # fmt: skip


def test_subtraction_from_the_first_snapshot_after_2007_10_06() -> None:
    anchor = cells(HA_HIDDEN, truth(HA_RUNS, HA, A1.day))
    assert anchor[col("turf_right", "first")] == 5  # the ticket's CK of 2007-10-20: 5 turf wins
    later = Counter(HA_HIDDEN)
    later[("turf_right", "first")] += 1  # a win the runs table lacks: anchoring here is wrong
    later[("overall", "first")] += 1
    ck_rows = [
        *garbage(HA, W0.race_id),
        *garbage(HA, W3.race_id),  # 2007-09-29: the day before the window ends, not CK's yet
        # each snapshot: the hidden history plus the visible results before its day
        *snapshot(HA, A1.race_id, Counter(HA_HIDDEN) + truth(HA_RUNS, HA, A1.day)),
        *snapshot(HA, A2.race_id, later + truth(HA_RUNS, HA, A2.day)),
        *people_rows(HA, A1.race_id),
    ]
    window = window_frame([(W0.race_id, HA), (W1.race_id, HA), (W2.race_id, HA),
                           (W3.race_id, HA)])  # fmt: skip

    got = totals_by_key(ck_backfill.horse_totals(window, runs_frame(HA_RUNS), ck_frame(ck_rows)))

    assert set(got) == {(W0.race_id, HA), (W1.race_id, HA), (W2.race_id, HA), (W3.race_id, HA)}
    w0, w1, w2, w3 = (got[(w.race_id, HA)] for w in (W0, W1, W2, W3))
    # the ticket's figures: both wins lie in [2006-12-10, A); only 2007-06-01's in [2007-06-01, A)
    assert w1[col("turf_right", "first")] == 3
    assert w2[col("turf_right", "first")] == 4
    assert w0[col("turf_right", "first")] == 3 and w3[col("turf_right", "first")] == 5
    # a second place takes off the second-place count, not the wins
    assert w0[col("turf_right", "second")] == 1 and w1[col("turf_right", "second")] == 2
    assert w1[col("overall", "first")] == 5 and w2[col("overall", "first")] == 6
    # each condition subtracts its own runs: the good-ground win of 2006-12-10, the soft one later
    assert w1[col("turf_good", "first")] == 0 and w2[col("turf_good", "first")] == 1
    assert w2[col("turf_slightly_heavy", "first")] == 0
    assert w3[col("turf_slightly_heavy", "first")] == 1
    assert w3[col("dirt_right", "unplaced")] == 0  # 2007-09-29's own result is not in its total
    for w in (W0, W1, W2, W3):
        row = got[(w.race_id, HA)]
        assert row[SOURCE] == "subtracted", w.race_id
        want = cells(HA_HIDDEN, truth(HA_RUNS, HA, w.day))
        assert not diff(row, want), (w.race_id, diff(row, want))


# ---------------------------------------------------------------------------------------------
# DoD: the own-runs fallback
# ---------------------------------------------------------------------------------------------

HC, HD, HE, HF, HG = "2001100002", "2002100003", "2004100004", "2003100005", "2002100006"
C_RUNS = (
    Run(HC, date(2003, 11, 2), "30", None, "good", 1600, finish=1, jurisdiction="nar",
        surface="dirt"),
    Run(HC, date(2004, 1, 10), "A4", None, "good", 2400, finish=3, jurisdiction="overseas",
        surface="turf"),
    Run(HC, date(2004, 3, 6), "TOK", "11", "good", 1400, finish=1, race_no=5),
    Run(HC, date(2004, 6, 12), "HAK", "17", "heavy", 1200, finish=4, race_no=6),
    Run(HC, date(2004, 9, 4), "NII", "10", "good", 1000, finish=None, scratched=True),
    Run(HC, date(2005, 2, 5), "KOK", "24", "bad", 1700, finish=8, race_no=2),
    Run(HC, date(2006, 1, 8), "NAK", "24", "good", 1800, finish=2, race_no=7),
    Run(HC, date(2007, 8, 11), "SAP", "17", "good", 2600, finish=1, race_no=11),
)  # fmt: skip
D_RUNS = (
    Run(HD, date(1999, 5, 2), "KYO", "17", "good", 2000, finish=5, race_no=4),
    Run(HD, date(2003, 10, 4), "TOK", "11", "slightly_heavy", 1800, finish=1, race_no=9),
    Run(HD, date(2004, 2, 15), "TOK", "25", "heavy", 1600, finish=2, race_no=3),
    Run(HD, date(2005, 11, 27), "KYO", "54", "good", 3170, finish=3, race_no=8),
    Run(HD, date(2006, 4, 9), "HSN", "18", "bad", 2400, finish=6, race_no=10),
    Run(HD, date(2007, 3, 25), "CKY", "23", "good", 1200, finish=1, race_no=1),
)  # fmt: skip
E_RUNS = (Run(HE, date(2006, 7, 1), "FKS", "17", "good", 1200, finish=1, race_no=1),)  # a debut
G_RUNS = (
    Run(HG, date(2005, 4, 3), "HSN", "17", "good", 1400, finish=1, race_no=11),
    Run(HG, date(2007, 11, 3), "KYO", "18", "good", 1600, finish=2, race_no=11),
)
G_HIDDEN = {("overall", "first"): 4, ("jra_total", "first"): 4, ("turf_right", "first"): 4}
F_RACE = "jra:2005-04-03:HSN:11"  # in the window, but no run and no CK row


def test_horses_without_a_later_snapshot_count_their_own_runs() -> None:
    every = (*C_RUNS, *D_RUNS, *E_RUNS, *G_RUNS)
    ck_rows = [
        *garbage(HC, C_RUNS[6].race_id),  # pre-2007-10-06 CK rows: no anchor, not a source
        *garbage(HD, D_RUNS[4].race_id),
        *snapshot(HG, G_RUNS[1].race_id, Counter(G_HIDDEN) + truth(G_RUNS, HG, G_RUNS[1].day)),
    ]
    keys = [k for k in window_keys(every) if not k[0].startswith(("nar:", "overseas:"))]
    keys.append((F_RACE, HF))
    got = totals_by_key(ck_backfill.horse_totals(window_frame(keys), runs_frame(every),
                                                 ck_frame(ck_rows)))  # fmt: skip

    assert set(got) == set(keys)
    c = {r.day: got[(r.race_id, HC)] for r in C_RUNS if (r.race_id, HC) in got}
    # by hand, 2006-01-08: the NAR win counts in overall, not in jra_total; the overseas third too
    jan = c[date(2006, 1, 8)]
    assert jan[col("overall", "first")] == 2 and jan[col("jra_total", "first")] == 1
    assert jan[col("overall", "third")] == 1 and jan[col("jra_total", "third")] == 0
    assert jan[col("turf_left", "first")] == 1 and jan[col("tokyo_turf", "first")] == 1
    assert jan[col("turf_right", "fourth")] == 1 and jan[col("turf_heavy", "fourth")] == 1
    assert jan[col("hakodate_turf", "fourth")] == 1 and jan[col("turf_le1200", "fourth")] == 1
    assert jan[col("dirt_right", "unplaced")] == 1 and jan[col("kokura_dirt", "unplaced")] == 1
    assert jan[col("dirt_1601_1800", "unplaced")] == 1 and jan[col("dirt_bad", "unplaced")] == 1
    assert jan[col("dirt_good", "first")] == 0  # the NAR win is in no JRA condition
    assert jan[col("niigata_turf", "first")] == 0 and jan[col("turf_straight", "first")] == 0
    assert jan[col("dirt_right", "second")] == 0  # its own result waits for the next race
    assert c[date(2007, 8, 11)][col("dirt_right", "second")] == 1
    assert c[date(2007, 8, 11)][col("nakayama_dirt", "second")] == 1
    assert c[date(2004, 3, 6)][col("overall", "first")] == 1
    assert c[date(2004, 3, 6)][col("jra_total", "first")] == 0

    for horse, own in ((HC, C_RUNS), (HD, D_RUNS), (HE, E_RUNS)):
        for race_id, h in window_keys(own):
            if h != horse or race_id.startswith(("nar:", "overseas:")):
                continue
            row = got[(race_id, horse)]
            assert row[SOURCE] == "own_runs", (race_id, horse)
            want = cells(truth(own, horse, fs.day_of(race_id)))
            assert not diff(row, want), (race_id, horse, diff(row, want))
    debut = got[(E_RUNS[0].race_id, HE)]
    assert {debut[c] for c in COUNT_COLUMNS} == {0}, "a debut has a zero career"
    # an anchored horse in the same call keeps its anchor
    g = got[(G_RUNS[0].race_id, HG)]
    assert g[SOURCE] == "subtracted" and g[col("turf_right", "first")] == 4
    # neither an anchor nor a run: no totals, no source
    assert got[(F_RACE, HF)][SOURCE] is None
    assert {got[(F_RACE, HF)][c] for c in COUNT_COLUMNS} == {None}


# ---------------------------------------------------------------------------------------------
# DoD: no result on or after the race date enters a total
# ---------------------------------------------------------------------------------------------

FLAT_TRACKS = ("10", "11", "12", "17", "18", "23", "24", "25", "26")
JUMP_TRACKS = ("51", "54", "55", "56")
DISTANCES = (1000, 1150, 1200, 1400, 1600, 1700, 1800, 2000, 2100, 2200, 2300, 2400, 2500,
             2600, 2800, 3000, 3200, 3600)  # fmt: skip


def generated(seed: int = 918) -> tuple[list[Run], list[dict], dict[str, Counter]]:
    """Ten horses' runs from 1999 to 2008: anchored ones with CK snapshots (their hidden
    history added) and retired ones without; returns runs, CK rows and each horse's hidden
    history."""
    rng = random.Random(seed)
    runs, ck_rows, hidden = [], [], {}
    start, end = date(2002, 1, 1), date(2008, 12, 31)
    for k in range(10):
        horse = f"20011{k:05d}"
        anchored = k % 2 == 0
        last = end if anchored else CK_START - timedelta(days=1)
        days = sorted(rng.sample(range((last - start).days + 1), rng.randint(7, 13)))
        own = []
        for j, offset in enumerate(days):
            day = start + timedelta(days=offset)
            kind = rng.random()
            venue = rng.choice(list(VENUE_NAME))
            going = rng.choice(list(GOING))
            finish = rng.randint(1, 14)
            if kind < 0.1:
                own.append(Run(horse, day, "30", None, going, rng.choice(DISTANCES),
                               finish=finish, jurisdiction="nar", surface="dirt"))  # fmt: skip
                continue
            track = rng.choice(JUMP_TRACKS) if kind < 0.2 else rng.choice(FLAT_TRACKS)
            distance = rng.randint(2750, 4250) if track in JUMP_TRACKS else rng.choice(DISTANCES)
            scratched = rng.random() < 0.1
            own.append(Run(horse, day, venue, track, going, distance,
                           finish=None if scratched else finish, race_no=1 + j % 12,
                           scratched=scratched))  # fmt: skip
        if anchored and not any(r.day >= CK_START and r.jurisdiction == "jra" for r in own):
            extra = date(2008, 12, 31) if own[-1].day < date(2008, 12, 31) else date(2008, 12, 30)
            own.append(Run(horse, extra, "TOK", "11", "good", 1600, finish=3, race_no=12))
        runs += own
        hidden[horse] = Counter()
        if anchored:
            for _ in range(rng.randint(2, 6)):
                hidden[horse][(rng.choice(SLUGS), rng.choice(PLACES))] += rng.randint(1, 4)
            post = [r for r in own if r.day >= CK_START and r.jurisdiction == "jra"]
            skip_first = rng.random() < 0.5 and len(post) > 1  # A is then the second one
            for r in post[1:] if skip_first else post:
                ck_rows += snapshot(horse, r.race_id, hidden[horse] + truth(own, horse, r.day))
                ck_rows += people_rows(horse, r.race_id)
        else:
            pre = [r for r in own if FRAME_START <= r.day and r.jurisdiction == "jra"]
            if pre:
                ck_rows += garbage(horse, pre[-1].race_id)
    return runs, ck_rows, hidden


def test_no_result_on_or_after_the_race_day_enters_a_total() -> None:
    runs, ck_rows, hidden = generated()
    keys = [k for k in window_keys(runs) if k[0].startswith("jra:")]
    anchored = {r["horse_id"] for r in ck_rows if r["race_date"] >= CK_START}
    assert len(keys) > 20 and anchored and {h for _, h in keys} - anchored  # both sources

    got = totals_by_key(ck_backfill.horse_totals(window_frame(keys), runs_frame(runs),
                                                 ck_frame(ck_rows)))  # fmt: skip

    assert set(got) == set(keys)
    for race_id, horse in keys:
        row = got[(race_id, horse)]
        source = "subtracted" if horse in anchored else "own_runs"
        assert row[SOURCE] == source, (race_id, horse)
        # exactly the results strictly before the race day (plus CK's hidden history)
        want = cells(hidden[horse], truth(runs, horse, fs.day_of(race_id)))
        assert not diff(row, want), (race_id, horse, source, diff(row, want))

    # a win on the race day itself never counts in that day's total
    own = [r for r in runs if (r.race_id, r.horse_id) in set(keys) and counts(r)]
    assert any(r.finish == 1 for r in own)
    for r in own:
        with_today = cells(hidden[r.horse_id], truth(runs, r.horse_id, r.day + timedelta(1)))
        row = got[(r.race_id, r.horse_id)]
        assert row[col("overall", place_of(r.finish))] == with_today[
            col("overall", place_of(r.finish))] - 1, r.race_id  # fmt: skip

    # results no total may use change (an anchored horse's from its anchor A on, which CK(A)
    # does not hold; a retired horse's last run, its own race's result): no total moves
    anchor = {h: min(r["race_date"] for r in ck_rows if r["horse_id"] == h and r["subject"] ==
                     "horse" and r["race_date"] >= CK_START) for h in anchored}  # fmt: skip
    last = {h: max(r.day for r in runs if r.horse_id == h) for h in hidden if h not in anchored}

    def unused(r: Run) -> bool:
        return r.day >= anchor[r.horse_id] if r.horse_id in anchor else r.day == last[r.horse_id]

    later = [replace(r, finish=1 if r.finish != 1 else 9, going="bad", track="24"
                     if r.track in FLAT_TRACKS else r.track) if unused(r) else r
             for r in runs]  # fmt: skip
    assert sum(map(unused, runs)) > len(anchored)
    again = totals_by_key(ck_backfill.horse_totals(window_frame(keys), runs_frame(later),
                                                   ck_frame(ck_rows)))  # fmt: skip
    assert again == got


# ---------------------------------------------------------------------------------------------
# DoD: the overlap report
# ---------------------------------------------------------------------------------------------

HR, HP, HQ, HO = "2004100021", "2004100022", "2005100023", "2003100024"
R_RUNS = (
    Run(HR, date(2006, 8, 5), "NII", "10", "good", 1000, finish=2, race_no=1),
    Run(HR, date(2007, 10, 13), "TOK", "11", "good", 1600, finish=1, race_no=5),
    Run(HR, date(2007, 11, 10), "TOK", "11", "heavy", 1800, finish=3, race_no=6),
    Run(HR, date(2008, 1, 12), "NAK", "17", "good", 2000, finish=2, race_no=7),
    Run(HR, date(2008, 3, 2), "NAK", "24", "bad", 1800, finish=6, race_no=8),
    Run(HR, date(2008, 4, 12), "HSN", "17", "good", 1600, finish=1, race_no=9),
)
R_SNAPSHOTS = (R_RUNS[1], R_RUNS[2], R_RUNS[4])  # 2008-01-12 has no CK row
P_RUNS = (
    Run(HP, date(2007, 10, 27), "TOK", "11", "good", 1600, finish=3, race_no=1),
    Run(HP, date(2007, 11, 3), "TOK", "11", "good", 2000, finish=1, race_no=11),
    Run(HP, date(2008, 2, 10), "KYO", "18", "good", 2400, finish=2, race_no=11),
)
Q_RUNS = (
    Run(HQ, date(2007, 12, 1), "NAK", "24", "good", 1800, finish=1, race_no=2),
    Run(HQ, date(2008, 5, 3), "HSN", "24", "good", 1400, finish=4, race_no=3),
)
O_RUNS = (
    Run(HO, date(2005, 5, 5), "TOK", "11", "good", 1600, finish=1, race_no=4),
    Run(HO, date(2007, 10, 14), "KYO", "17", "good", 1800, finish=2, race_no=10),
    Run(HO, date(2008, 1, 6), "KYO", "17", "good", 1800, finish=1, race_no=11),
)
O_HIDDEN = Counter({("overall", "first"): 2, ("jra_total", "first"): 2})
MISMATCH_COLUMNS = {"check", "horse_id", "race_id", "race_date", "condition", "placing", "ck",
                    "derived"}  # fmt: skip


def overlap_ck() -> list[dict]:
    rows = [*garbage(HR, R_RUNS[0].race_id)]
    for r in R_SNAPSHOTS:
        rows += snapshot(HR, r.race_id, truth(R_RUNS, HR, r.day))
    planted = truth(P_RUNS, HP, P_RUNS[1].day)
    assert planted[("tokyo_turf", "third")] == 1
    planted[("tokyo_turf", "third")] += 1  # CK says 2
    rows += snapshot(HP, P_RUNS[1].race_id, planted)
    rows += snapshot(HP, P_RUNS[2].race_id, truth(P_RUNS, HP, P_RUNS[2].day))
    planted = truth(Q_RUNS, HQ, Q_RUNS[1].day)
    assert planted[("dirt_good", "first")] == 1
    planted[("dirt_good", "first")] -= 1  # CK says 0
    rows += snapshot(HQ, Q_RUNS[1].race_id, planted)
    for r in O_RUNS[1:]:
        rows += snapshot(HO, r.race_id, O_HIDDEN + truth(O_RUNS, HO, r.day))
    rows += people_rows(HP, P_RUNS[1].race_id)
    return rows


def mismatch_set(frame: pd.DataFrame, check: str) -> set[tuple]:
    part = frame[frame["check"] == check]
    return {(r.horse_id, r.race_id, r.condition, r.placing) for r in part.itertuples()}


def test_the_overlap_check_reports_a_planted_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    every = (*R_RUNS, *P_RUNS, *Q_RUNS, *O_RUNS)

    found = ck_backfill.overlap_check(runs_frame(every), ck_frame(overlap_ck()))

    assert MISMATCH_COLUMNS <= set(found.columns)
    assert set(found["check"]) <= {"subtracted", "own_runs"}
    s1 = P_RUNS[1].race_id
    # subtracting P's later snapshot back to its earlier one finds the planted cell, nothing else
    assert mismatch_set(found, "subtracted") == {(HP, s1, "tokyo_turf", "third")}
    o1, o2 = O_RUNS[1].race_id, O_RUNS[2].race_id
    assert mismatch_set(found, "own_runs") == {
        (HP, s1, "tokyo_turf", "third"),
        (HQ, Q_RUNS[1].race_id, "dirt_good", "first"),
        (HO, o1, "overall", "first"), (HO, o1, "jra_total", "first"),  # CK's hidden history
        (HO, o2, "overall", "first"), (HO, o2, "jra_total", "first"),
    }  # fmt: skip
    rows = {(r.check, r.horse_id, r.condition): r for r in found.itertuples()}
    p = rows[("subtracted", HP, "tokyo_turf")]
    assert (int(p.ck), int(p.derived)) == (2, 1)
    assert pd.Timestamp(p.race_date).date() == P_RUNS[1].day
    q = rows[("own_runs", HQ, "dirt_good")]
    assert (int(q.ck), int(q.derived)) == (0, 1)

    path = ck_backfill.write_overlap_report(found)
    assert Path(path).resolve() == (root / "reports" / "frame-ck-backfill.md").resolve()
    text = Path(path).read_text(encoding="utf-8")
    for needle in ("tokyo_turf", "dirt_good", "2007", "2008"):
        assert needle in text, needle

    # a horse whose snapshots agree with its runs: no mismatch; the report is written anyway
    r_ck = [r for r in overlap_ck() if r["horse_id"] == HR]
    agree = ck_backfill.overlap_check(runs_frame(R_RUNS), ck_frame(r_ck))
    assert len(agree) == 0
    Path(path).unlink()
    assert Path(ck_backfill.write_overlap_report(agree)).is_file()


# ---------------------------------------------------------------------------------------------
# DoD: the ck_horse block: the window's backfill, CK's own values from 2007-10-06
# ---------------------------------------------------------------------------------------------

K1, K2, K3, K4 = "2003100011", "2002100012", "2005100013", "2005100014"
TOK03 = "jra:2005-06-05:TOK:03"
KYO11 = "jra:2007-10-20:KYO:11"
BLOCK_RUNS = (
    Run(K1, date(2005, 6, 5), "TOK", "11", "good", 1600, finish=1, race_no=3),
    Run(K1, date(2007, 6, 2), "HSN", "17", "slightly_heavy", 1800, finish=4, race_no=9),
    Run(K1, date(2007, 10, 20), "KYO", "18", "good", 2200, finish=2, race_no=11),
    Run(K1, date(2008, 1, 5), "KYO", "24", "good", 1800, finish=1, race_no=1),
    Run(K2, date(2004, 5, 1), "NAK", "24", "heavy", 1200, finish=3, race_no=2),
    Run(K2, date(2004, 8, 15), "30", None, "good", 1600, finish=1, race_no=5, jurisdiction="nar",
        surface="dirt"),
    Run(K2, date(2005, 6, 5), "TOK", "11", "good", 1600, finish=2, race_no=3),
    Run(K2, date(2006, 3, 4), "CKY", "23", "bad", 1400, finish=9, race_no=5),
    Run(K3, date(2007, 10, 20), "KYO", "18", "good", 2200, finish=5, race_no=11),
    Run(K4, date(2007, 10, 20), "KYO", "18", "good", 2200, finish=7, race_no=11),
)  # fmt: skip
K1_HIDDEN = Counter({("overall", "first"): 3, ("jra_total", "first"): 3,
                     ("turf_right", "first"): 3, ("kyoto_turf", "first"): 3})  # fmt: skip
K3_CK = {(s, p): (i * 7 + j) % 11 for i, s in enumerate(SLUGS) for j, p in enumerate(PLACES)}


def write_block_data(root: Path) -> None:
    races_schema, runners_schema = arrow_schema("races"), arrow_schema("runners")
    races: dict[bool, dict[str, dict]] = {True: {}, False: {}}
    runners: dict[bool, list[dict]] = {True: [], False: []}
    extras = {}
    numbers: Counter = Counter()
    for run in BLOCK_RUNS:
        jra = run.jurisdiction == "jra"
        meta = {
            "jurisdiction": run.jurisdiction,
            "race_id": run.race_id,
            "meeting_id": run.race_id.rsplit(":", 1)[0],
            "race_date": run.day,
            "venue": run.venue,
            "race_no": run.race_no,
            "season": str(run.day.year),
        }
        race = {**meta, "distance_m": run.distance, "surface": run.true_surface,
                "going": GOING[run.going], "post_time_local": "12:00", "status": "run"}  # fmt: skip
        races[jra][run.race_id] = {n: race.get(n) for n in races_schema.names}
        numbers[run.race_id] += 1
        runner = {**meta, "horse_id": run.horse_id, "horse_no": numbers[run.race_id],
                  "is_scratched": False, "finish_pos": run.finish}  # fmt: skip
        runners[jra].append({n: runner.get(n) for n in runners_schema.names})
        if jra:
            extras[run.race_id] = {"race_id": run.race_id, "race_date": run.day,
                                   "ra_track_code": run.track}  # fmt: skip
    folder = root / "processed" / "jravan"
    fs._write_days(folder / "races.parquet", list(races[True].values()), races_schema)
    fs._write_days(folder / "runners.parquet", runners[True], runners_schema)
    fs._write_days(folder / "form_races.parquet", list(races[False].values()), races_schema)
    fs._write_days(folder / "form_runners.parquet", runners[False], runners_schema)
    extras_schema = race_extras.schema()
    fs._write_days(
        folder / "race_extras.parquet",
        [{n: e.get(n) for n in extras_schema.names} for e in extras.values()],
        extras_schema,
    )
    k1 = [r for r in BLOCK_RUNS if r.horse_id == K1]
    ck_rows = [*garbage(K1, TOK03), *garbage(K2, TOK03)]
    for r in k1[2:]:
        ck_rows += snapshot(K1, r.race_id, K1_HIDDEN + truth(k1, K1, r.day))
    ck_rows += snapshot(K3, KYO11, K3_CK)
    ck_rows += people_rows(K1, KYO11)
    fs.write_career_counts(
        root,
        [
            fs.CK(
                r["race_id"],
                r["horse_id"],
                r["subject"],
                r["subject_id"],
                r["period"],
                r["condition"],
                tuple(r[p] for p in PLACES),
            )  # fmt: skip
            for r in ck_rows
        ],
    )


def block_rows(root: Path, year: int) -> dict[tuple[str, str], dict]:
    path = root / "processed" / "japan" / "frame" / "runners" / "ck_horse" / f"{year}.parquet"
    return {(r["race_id"], r["horse_id"]): r for r in fs.plain_rows(pq.read_table(path))}


def test_values_from_2007_10_06_are_cks_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    write_block_data(root)
    for year in range(2004, 2009):
        build_year(year, blocks=["runs"])

    build_year(2005, blocks=["ck_horse"])
    build_year(2007, blocks=["ck_horse"])

    k1 = [r for r in BLOCK_RUNS if r.horse_id == K1]
    k2 = [r for r in BLOCK_RUNS if r.horse_id == K2]
    y2005, y2007 = block_rows(root, 2005), block_rows(root, 2007)
    assert set(y2005) == {(TOK03, K1), (TOK03, K2)}
    hsn = k1[1].race_id
    assert set(y2007) == {(hsn, K1), (KYO11, K1), (KYO11, K3), (KYO11, K4)}

    # the window: K1 subtracted from its first snapshot, K2 from its own runs; has_ 1 for both
    cases = [
        (y2005[(TOK03, K1)], "subtracted", cells(K1_HIDDEN, truth(k1, K1, date(2005, 6, 5)))),
        (y2007[(hsn, K1)], "subtracted", cells(K1_HIDDEN, truth(k1, K1, date(2007, 6, 2)))),
        (y2005[(TOK03, K2)], "own_runs", cells(truth(k2, K2, date(2005, 6, 5)))),
    ]
    for row, source, want in cases:
        assert row["has_ck_horse"] == 1 and row[SOURCE] == source, (row["horse_id"], source)
        assert not diff(row, want), (row["race_id"], row["horse_id"], diff(row, want))
    assert y2005[(TOK03, K1)][col("turf_right", "first")] == 3  # not 9, the pre-2007 CK row
    assert y2005[(TOK03, K2)][col("overall", "first")] == 1  # the NAR win
    assert y2005[(TOK03, K2)][col("jra_total", "first")] == 0

    # from 2007-10-06: CK's own values, source 'ck'; a runner without CK rows keeps has_ 0
    for horse, want in ((K1, K1_HIDDEN + truth(k1, K1, date(2007, 10, 20))), (K3, K3_CK)):
        row = y2007[(KYO11, horse)]
        assert row["has_ck_horse"] == 1 and row[SOURCE] == "ck", horse
        assert not diff(row, cells(want)), (horse, diff(row, cells(want)))
    k4 = y2007[(KYO11, K4)]
    assert k4["has_ck_horse"] == 0 and k4[SOURCE] is None
    assert {k4[c] for c in COUNT_COLUMNS} == {None}


# ---------------------------------------------------------------------------------------------
# DoD (honesty): an unclassifiable run is counted, and its conditions are null
# ---------------------------------------------------------------------------------------------

HU, HV = "2002100031", "2003100032"


def test_an_unclassifiable_run_nulls_its_conditions_and_is_counted() -> None:
    # (run, the conditions it might be in: null; the ones it is known to be in: True)
    partial = [
        (Run(HU, date(2004, 4, 4), "TOK", "17", "good", 1600, hide=("surface", "ra_track_code")),
         {"jump", "turf_left", "turf_right", "turf_straight", "dirt_left", "dirt_right",
          "dirt_straight", "turf_good", "dirt_good", "jump_good", "turf_1401_1600",
          "dirt_1401_1600", "tokyo_turf", "tokyo_dirt", "tokyo_jump"}, set()),
        (Run(HU, date(2004, 4, 5), "NAK", "17", "heavy", 2000, hide=("ra_track_code",)),
         {"turf_left", "turf_right", "turf_straight"},
         {"turf_heavy", "turf_1801_2000", "nakayama_turf"}),
        (Run(HU, date(2004, 4, 6), "NAK", "99", "heavy", 2000, surface="turf"),
         {"turf_left", "turf_right", "turf_straight"},
         {"turf_heavy", "turf_1801_2000", "nakayama_turf"}),
        (Run(HU, date(2004, 4, 7), "KYO", "24", None, 1800),
         {"dirt_good", "dirt_slightly_heavy", "dirt_heavy", "dirt_bad"},
         {"dirt_right", "dirt_1601_1800", "kyoto_dirt"}),
        (Run(HU, date(2004, 4, 8), "HSN", "17", "bad", None),
         {f"turf_{name}" for _, name in BANDS} | {"turf_ge2801"},
         {"turf_right", "turf_bad", "hanshin_turf"}),
    ]  # fmt: skip
    frame = runs_frame([run for run, _, _ in partial])
    out = ck_backfill.classify_conditions(frame)
    for i, (run, unknown, known) in enumerate(partial):
        got = membership(out, i)
        assert frame["race_id"].iloc[i] == run.race_id
        assert got["overall"] is True and got["jra_total"] is True, run.race_id
        assert {s for s in unknown if got[s] is not None} == set(), (run.race_id, got)
        assert {s for s, v in got.items() if v is True} == {"overall", "jra_total"} | known, (
            run.race_id, got)  # fmt: skip

    # own runs: a win of unknown course still counts in overall; only its unknown cells are null
    u_runs = (
        Run(HU, date(2004, 4, 4), "NAK", "17", "heavy", 2000, finish=1,
            hide=("ra_track_code",)),  # really right-handed, shown without its track
        Run(HU, date(2004, 5, 5), "TOK", "11", "good", 1600, finish=1, race_no=2),
        Run(HU, date(2005, 1, 5), "TOK", "11", "good", 1600, finish=3, race_no=3),
    )  # fmt: skip
    # subtraction: an unknown run between d and A nulls d's cells; a race after it is whole again
    v_runs = (
        Run(HV, date(2005, 3, 6), "TOK", "11", "good", 1600, finish=4, race_no=4),
        Run(HV, date(2006, 5, 5), "SAP", "17", "good", 1800, finish=2, race_no=5,
            hide=("surface", "ra_track_code")),
        Run(HV, date(2007, 1, 6), "NAK", "24", "good", 1800, finish=1, race_no=6),
        Run(HV, date(2007, 10, 27), "KYO", "17", "good", 2000, finish=5, race_no=7),
    )  # fmt: skip
    v_hidden = Counter({("overall", "second"): 2, ("jra_total", "second"): 2})
    ck_rows = snapshot(HV, v_runs[3].race_id, v_hidden + truth(v_runs, HV, v_runs[3].day))
    keys = [(u_runs[2].race_id, HU), (v_runs[0].race_id, HV), (v_runs[2].race_id, HV)]
    got = totals_by_key(ck_backfill.horse_totals(window_frame(keys), runs_frame(u_runs + v_runs),
                                                 ck_frame(ck_rows)))  # fmt: skip

    u = got[keys[0]]
    assert u[SOURCE] == "own_runs"
    assert u[col("overall", "first")] == 2 and u[col("jra_total", "first")] == 2  # counted
    assert u[col("turf_heavy", "first")] == 1 and u[col("nakayama_turf", "first")] == 1
    assert u[col("tokyo_turf", "first")] == 1 and u[col("turf_good", "first")] == 1
    for direction in ("left", "right", "straight"):
        assert u[col(f"turf_{direction}", "first")] is None, direction

    v = got[keys[1]]
    assert v[SOURCE] == "subtracted"
    assert v[col("overall", "second")] == 2 and v[col("jra_total", "second")] == 2
    assert v[col("overall", "fourth")] == 0
    for slug in (
        "turf_right",
        "dirt_right",
        "jump",
        "turf_good",
        "dirt_good",
        "sapporo_turf",
        "sapporo_dirt",
        "turf_1601_1800",
    ):
        assert v[col(slug, "second")] is None, slug
    assert v[col("tokyo_turf", "fourth")] == 0 and v[col("turf_left", "fourth")] == 0
    later = got[keys[2]]
    want = cells(v_hidden, truth(v_runs, HV, v_runs[2].day))
    assert later[SOURCE] == "subtracted" and not diff(later, want), diff(later, want)


# ---------------------------------------------------------------------------------------------
# DoD (no look-ahead in the build): ck_horse refuses unbuilt runs years; runs is built first
# ---------------------------------------------------------------------------------------------
# BLOCK_RUNS: K1 is anchored (first CK snapshot 2007-10-20) with window runs on 2005-06-05 and
# 2007-06-02, so its 2005 total subtracts the results of 2005 to 2007; K2 has no anchor.

NAK02 = "jra:2004-05-01:NAK:02"  # K2's 2004 window runner
CKY05 = "jra:2006-03-04:CKY:05"  # K2's 2006 window runner


def fresh_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "data") -> Path:
    root = (tmp_path / name).resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    write_block_data(root)
    return root


def frame_root(root: Path) -> Path:
    return root / "processed" / "japan" / "frame"


def ck_file(root: Path, year: int) -> Path:
    return frame_root(root) / "runners" / "ck_horse" / f"{year}.parquet"


def ck_record(root: Path, year: int) -> Path:
    return frame_root(root) / "_build" / f"ck_horse-{year}.json"


def runs_file(root: Path, year: int) -> Path:
    return frame_root(root) / "long" / "runs" / f"{year}.parquet"


def runs_record(root: Path, year: int) -> Path:
    return frame_root(root) / "_build" / f"runs-{year}.json"


def assert_refused(year: int, missing: Sequence[int]) -> None:
    """build_year(year, ['ck_horse']) raises a ValueError naming the runs block and each year."""
    with pytest.raises(ValueError) as caught:
        build_year(year, blocks=["ck_horse"])
    message = str(caught.value)
    assert "runs" in message, message
    for y in missing:
        assert str(y) in message, (y, message)


def k1_window_rows_are_subtracted(root: Path) -> None:
    """K1's window rows hold CK(A) minus every result in [d, A): no same-day or later result."""
    k1 = [r for r in BLOCK_RUNS if r.horse_id == K1]
    for day, year in ((date(2005, 6, 5), 2005), (date(2007, 6, 2), 2007)):
        run = next(r for r in k1 if r.day == day)
        row = block_rows(root, year)[(run.race_id, K1)]
        want = cells(K1_HIDDEN, truth(k1, K1, day))
        assert row["has_ck_horse"] == 1 and row[SOURCE] == "subtracted", run.race_id
        assert not diff(row, want), (run.race_id, diff(row, want))
    early = block_rows(root, 2005)[(TOK03, K1)]
    assert early[col("tokyo_turf", "first")] == 0  # its own win that day
    assert early[col("hanshin_turf", "fourth")] == 0  # 2007-06-02, later than d
    assert early[col("turf_right", "first")] == 3
    assert block_rows(root, 2007)[(k1[1].race_id, K1)][col("hanshin_turf", "fourth")] == 0


def test_ck_horse_refuses_a_window_year_over_unbuilt_runs_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fresh_data(tmp_path, monkeypatch)

    # no runs built at all: K1's 2005 runner needs 2005 to 2007
    assert_refused(2005, [2005, 2006, 2007])
    assert not ck_file(root, 2005).exists() and not ck_record(root, 2005).exists()

    # the reviewer's order: runs and ck_horse a year at a time; 2005 finds 2006 and 2007 unbuilt
    for year in range(2004, 2009):
        if year == 2005:
            with pytest.raises(ValueError) as caught:
                build_year(year, blocks=["runs", "ck_horse"])
            message = str(caught.value)
            assert "runs" in message and "2006" in message and "2007" in message, message
            assert not ck_file(root, 2005).exists() and not ck_record(root, 2005).exists()
        else:
            build_year(year, blocks=["runs", "ck_horse"])
            assert ck_file(root, year).is_file(), year
    for year in range(2004, 2009):
        assert runs_file(root, year).is_file() and runs_record(root, year).is_file(), year

    # a runs year needs both its build record and its file
    aside = tmp_path / "aside"
    aside.mkdir()
    for path in (runs_record(root, 2006), runs_file(root, 2006)):
        moved = aside / path.name
        path.rename(moved)
        assert_refused(2005, [2006])
        assert not ck_file(root, 2005).exists() and not ck_record(root, 2005).exists()
        moved.rename(path)

    # every runs year built: the 2005 build goes through, with the subtracted totals
    build_year(2005, blocks=["ck_horse"])
    assert ck_record(root, 2005).is_file()
    k1_window_rows_are_subtracted(root)


def test_build_year_builds_runs_before_ck_horse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fresh_data(tmp_path, monkeypatch)
    # K1's 2007-06-02 runner needs runs of 2007 alone, which the same call builds: ck_horse named
    # first, runs second
    build_year(2007, blocks=["ck_horse", "runs"])
    assert runs_file(root, 2007).is_file() and ck_file(root, 2007).is_file()
    k1 = [r for r in BLOCK_RUNS if r.horse_id == K1]
    row = block_rows(root, 2007)[(k1[1].race_id, K1)]
    want = cells(K1_HIDDEN, truth(k1, K1, k1[1].day))
    assert row[SOURCE] == "subtracted" and not diff(row, want), diff(row, want)
    assert row[col("hanshin_turf", "fourth")] == 0  # that day's own fourth place


def test_the_build_command_builds_runs_for_every_year_before_ck_horse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fresh_data(tmp_path, monkeypatch)
    years = [a for y in range(2004, 2009) for a in ("--year", str(y))]
    result = CliRunner().invoke(
        app, ["japan", "frame", "build", "--block", "ck_horse", "--block", "runs", *years]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    for year in range(2004, 2009):
        assert runs_file(root, year).is_file() and ck_file(root, year).is_file(), year
    k1_window_rows_are_subtracted(root)
    k2 = [r for r in BLOCK_RUNS if r.horse_id == K2]
    row = block_rows(root, 2005)[(TOK03, K2)]
    want = cells(truth(k2, K2, date(2005, 6, 5)))
    assert row[SOURCE] == "own_runs" and not diff(row, want), diff(row, want)


def test_an_unanchored_window_runner_builds_without_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fresh_data(tmp_path, monkeypatch)
    # K2 has no CK snapshot on or after 2007-10-06: nothing to subtract, no runs year required
    for year, race_id in ((2004, NAK02), (2006, CKY05)):
        build_year(year, blocks=["ck_horse"])
        assert ck_file(root, year).is_file() and ck_record(root, year).is_file(), year
        assert not runs_file(root, year).exists()
        rows = block_rows(root, year)
        assert set(rows) == {(race_id, K2)}, (year, set(rows))
        row = rows[(race_id, K2)]
        assert row["has_ck_horse"] == 0 and row[SOURCE] is None, year
        assert {row[c] for c in COUNT_COLUMNS} == {None}, year


# =============================================================================================
# Ticket #919: the CK jockey and trainer totals of 2003-10-04 to 2007-10-05, by subtraction
# =============================================================================================
# Contract pinned here (the coder follows it):
#
# - `ck_backfill.people_totals(window_races, runs, ck, *, subject)`, `subject` 'jockey' or
#   'trainer'. `window_races` has `race_id, horse_id, race_date, jockey_code, trainer_code` (the
#   window's runners); `runs` the runs as above plus `jockey_code` and `trainer_code`; `ck` the
#   career_counts long rows (other subjects' rows ignored). One row per window runner, in order:
#   `race_id`, `horse_id`, the int counts `ck_<subject>_<period>_<slug>_<placing>` for both
#   periods (this_year, career) and every slug of `career.conditions(subject)`, and
#   `ck_<subject>_source`. The runner's subject is its `<subject>_code`; the subject's results
#   are the runs carrying that code (a trainer's two runners in one race are two results).
#   - With an anchor, the subject's first CK row (subject and subject_id) on or after
#     2007-10-06, at date A: career at d is CK(A)'s career minus the subject's results with
#     race_date in [d, A); this_year at d is career(d) minus career(1 January of d's year), i.e.
#     its results with race_date in [1 January, d). CK(A)'s own this_year is not the source.
#     Source 'subtracted'.
#   - Without one (no CK row of that subject on or after 2007-10-06, or no code), every count is
#     null and the source null (the ticket's default; the owner's master-total anchor is a
#     follow-up).
# - The conditions follow #918's semantics on the people's slugs: JRA runs only; a flat run counts
#   in <surface>, <surface>_<distance band> and <venue>_<surface>; a jump run in jump and
#   <venue>_jump. A scratched run counts nowhere; finish 1-5 is first..fifth, else unplaced.
# - `ck_backfill.people_overlap_check(runs, ck, *, subject)`: one row per mismatching cell, with
#   `check` ('subtracted'), `subject`, `subject_id`, `race_id`, `race_date` (the compared
#   snapshot's), `period`, `condition` (the slug), `placing`, `ck` (that snapshot's value) and
#   `derived` (the value the subject's next snapshot gives back at this one, after the results in
#   between), for both periods. CK rows before 2007-10-06 are never compared.
# - `ck_backfill.write_overlap_report(mismatches, *, people={subject: frame})` writes the jockey
#   and trainer checks into the same private report.
# - The `ck_jockey` and `ck_trainer` blocks take `people_totals` for runners from 2003-10-04 to
#   2007-10-05: has_ 1 and source 'subtracted' with an anchor, else has_ 0 and every column null.

PEOPLE = ("jockey", "trainer")
PERIOD_NAMES = ("this_year", "career")
PEOPLE_CONDITIONS = {s: career.conditions(s) for s in PEOPLE}
PEOPLE_SLUGS = {s: tuple(m.values()) for s, m in PEOPLE_CONDITIONS.items()}
PEOPLE_RUN_SCHEMA = pa.schema(
    [*RUN_SCHEMA, runs_block.SCHEMA.field("jockey_code"), runs_block.SCHEMA.field("trainer_code")]
)


@dataclass(frozen=True)
class Ride:
    run: Run
    jockey: str | None
    trainer: str | None

    def code(self, subject: str) -> str | None:
        return self.jockey if subject == "jockey" else self.trainer


def pcol(subject: str, period: str, slug: str, place: str) -> str:
    return f"ck_{subject}_{period}_{slug}_{place}"


def people_count_columns(subject: str) -> tuple[str, ...]:
    return tuple(
        pcol(subject, period, s, p)
        for period in PERIOD_NAMES
        for s in PEOPLE_SLUGS[subject]
        for p in PLACES
    )


def people_slugs_of(run: Run) -> set[str]:
    """The jockey/trainer conditions `run` counts in, by the semantics in the contract above."""
    if run.jurisdiction != "jra":
        return set()
    surface, venue = run.true_surface, VENUE_NAME[run.venue]
    if surface == "jump":
        return {"jump", f"{venue}_jump"}
    return {surface, f"{surface}_{band(run.distance)}", f"{venue}_{surface}"}


def people_truth(rides: Iterable[Ride], subject: str, code: str, lo: date, hi: date) -> Counter:
    """(slug, placing) -> the subject's results with lo <= race_date < hi."""
    out: Counter = Counter()
    for ride in rides:
        run = ride.run
        if ride.code(subject) == code and lo <= run.day < hi and counts(run):
            for slug in people_slugs_of(run):
                out[(slug, place_of(run.finish))] += 1
    return out


def pcells(subject: str, career_part: Mapping, this_year_part: Mapping) -> dict[str, int]:
    out = {}
    for period, part in (("career", career_part), ("this_year", this_year_part)):
        for s in PEOPLE_SLUGS[subject]:
            for p in PLACES:
                out[pcol(subject, period, s, p)] = part.get((s, p), 0)
    return out


def want_totals(rides: Sequence[Ride], subject: str, code: str, d: date, hidden: Mapping) -> dict:
    """The subject's expected window totals at d: career is its hidden history plus every result
    before d (what CK(A) minus the results in [d, A) leaves); this_year its results since 1 Jan."""
    career_part = Counter(hidden) + people_truth(rides, subject, code, date(1900, 1, 1), d)
    return pcells(subject, career_part, people_truth(rides, subject, code, date(d.year, 1, 1), d))


def people_snapshot(
    subject: str, code: str, race_id: str, horse: str, career_part: Mapping, this_year_part: Mapping
) -> list[dict]:
    """A subject's CK rows on one runner: both periods, every condition of its mapping."""
    day = fs.day_of(race_id)
    out = []
    for period, part in (("career", career_part), ("this_year", this_year_part)):
        for condition, slug in PEOPLE_CONDITIONS[subject].items():
            out.append(
                {
                    "race_id": race_id,
                    "race_date": day,
                    "horse_id": horse,
                    "subject": subject,
                    "subject_id": code,
                    "period": period,
                    "condition": condition,
                    **{p: part.get((slug, p), 0) for p in PLACES},
                }
            )
    return out


def people_garbage(subject: str, code: str, ride: Ride) -> list[dict]:
    """CK rows of a race before 2007-10-06: never an anchor, never compared."""
    nines = {(s, p): 99 for s in PEOPLE_SLUGS[subject] for p in PLACES}
    return people_snapshot(subject, code, ride.run.race_id, ride.run.horse_id, nines, nines)


def rides_frame(rides: Sequence[Ride]) -> pd.DataFrame:
    """The runs as `load_runs` gives them, with the jockey and trainer codes."""
    rows = []
    for ride in sorted(rides, key=lambda r: (r.run.horse_id, r.run.day, r.run.race_id)):
        rows.append({**run_row(ride.run), "jockey_code": ride.jockey, "trainer_code": ride.trainer})
    table = pa.Table.from_pylist(rows, schema=PEOPLE_RUN_SCHEMA)
    return table.to_pandas(types_mapper=_NULLABLE)


def people_window(rides: Iterable[Ride]) -> pd.DataFrame:
    rows = [
        {
            "race_id": r.run.race_id,
            "horse_id": r.run.horse_id,
            "race_date": r.run.day,
            "jockey_code": r.jockey,
            "trainer_code": r.trainer,
        }
        for r in rides
    ]
    return pd.DataFrame(
        rows, columns=["race_id", "horse_id", "race_date", "jockey_code", "trainer_code"]
    )


def people_totals(window: Sequence[Ride], rides: Sequence[Ride], ck_rows, subject: str) -> dict:
    out = ck_backfill.people_totals(
        people_window(window), rides_frame(rides), ck_frame(ck_rows), subject=subject
    )
    assert list(zip(out["race_id"], out["horse_id"], strict=True)) == [
        (r.run.race_id, r.run.horse_id) for r in window
    ], "one row per window runner, in order"
    return totals_by_key(out)


def in_window(rides: Iterable[Ride]) -> list[Ride]:
    return [r for r in rides if r.run.jurisdiction == "jra" and FRAME_START <= r.run.day < CK_START]


# ---------------------------------------------------------------------------------------------
# DoD: jockey and trainer totals fill the window where an anchor exists
# ---------------------------------------------------------------------------------------------

J1, T0 = "01011", "00611"
X = [f"20031010{k:02d}" for k in range(12)]  # a horse per ride
J1_RIDES = (
    Ride(Run(X[0], date(2005, 11, 20), "TOK", "11", "good", 1600, finish=1, race_no=11), J1, T0),
    Ride(Run(X[1], date(2006, 3, 5), "FKS", "24", "good", 1700, finish=2, race_no=9), J1, T0),
    Ride(Run(X[2], date(2006, 12, 24), "NAK", "17", "good", 2000, finish=3, race_no=10), J1, T0),
    Ride(Run(X[3], date(2007, 1, 6), "KYO", "24", "good", 1800, finish=1, race_no=3), J1, T0),
    Ride(Run(X[4], date(2007, 1, 6), "KYO", "18", "good", 2200, finish=2, race_no=11), J1, T0),
    Ride(Run(X[5], date(2007, 6, 2), "HSN", "54", "good", 3000, finish=5, race_no=8), J1, T0),
    Ride(Run(X[6], date(2007, 9, 30), "NAK", "24", "good", 1200, finish=10, race_no=2), J1, T0),
    Ride(Run(X[7], date(2007, 10, 7), "TOK", "11", "good", 1600, finish=1, race_no=5), J1, T0),
    Ride(Run(X[8], date(2007, 10, 13), "TOK", "25", "good", 1600, finish=4, race_no=6), J1, T0),
)
# r0 turf/turf_1401_1600/tokyo_turf 1st; r1 dirt/dirt_1601_1800/fukushima_dirt 2nd; r2 turf/
# turf_1801_2000/nakayama_turf 3rd; r3 dirt/dirt_1601_1800/kyoto_dirt 1st and r4 turf/
# turf_2001_2200/kyoto_turf 2nd on one day; r5 jump/hanshin_jump 5th; r6 dirt/dirt_le1200/
# nakayama_dirt unplaced; r7 is A (2007-10-07), r8 a later snapshot.
J1_ANCHOR = Counter({  # CK career at A (2007-10-07), by hand; every other cell 0
    ("turf", "first"): 41, ("turf", "second"): 30, ("turf", "third"): 12,
    ("dirt", "first"): 25, ("dirt", "second"): 15, ("dirt", "unplaced"): 60,
    ("jump", "fifth"): 4,
    ("turf_1401_1600", "first"): 8, ("turf_1801_2000", "third"): 4,
    ("turf_2001_2200", "second"): 5, ("dirt_1601_1800", "first"): 6,
    ("dirt_1601_1800", "second"): 2, ("dirt_le1200", "unplaced"): 11,
    ("tokyo_turf", "first"): 9, ("nakayama_turf", "third"): 2, ("kyoto_turf", "second"): 3,
    ("fukushima_dirt", "second"): 1, ("kyoto_dirt", "first"): 3,
    ("nakayama_dirt", "unplaced"): 7, ("hanshin_jump", "fifth"): 1,
})  # fmt: skip


def j1_ck_rows() -> list[dict]:
    a, later = J1_RIDES[7], J1_RIDES[8]
    fifties = {(s, p): 50 for s in PEOPLE_SLUGS["jockey"] for p in PLACES}
    drifted = Counter(J1_ANCHOR)
    drifted[("turf", "first")] += 1 + 5  # A's own win and five the runs table lacks
    drifted[("tokyo_turf", "first")] += 1
    return [
        *people_garbage("jockey", J1, J1_RIDES[5]),  # 2007-06-02: before CK is point in time
        # CK's this_year at A is no source of the window's this_year: 50s everywhere
        *people_snapshot("jockey", J1, a.run.race_id, a.run.horse_id, J1_ANCHOR, fifties),
        *people_snapshot("jockey", J1, later.run.race_id, later.run.horse_id, drifted, fifties),
        # the trainer's rows on A are no jockey's
        *people_snapshot("trainer", T0, a.run.race_id, a.run.horse_id, fifties, fifties),
        *snapshot(a.run.horse_id, a.run.race_id, {(s, p): 70 for s in SLUGS for p in PLACES}),
    ]


def test_jockey_career_is_subtracted_from_the_anchor() -> None:
    window = J1_RIDES[:7]
    got = people_totals(window, J1_RIDES, j1_ck_rows(), "jockey")

    r0, r1, r2, r3, r4, r5, r6 = (got[(r.run.race_id, r.run.horse_id)] for r in window)

    def c(row: dict, slug: str, place: str) -> int:
        return row[pcol("jockey", "career", slug, place)]

    # 2005-11-20: every ride in [2005-11-20, A) comes off
    assert c(r0, "turf", "first") == 40 and c(r0, "turf", "second") == 29
    assert c(r0, "turf", "third") == 11 and c(r0, "dirt", "first") == 24
    assert c(r0, "dirt", "second") == 14 and c(r0, "dirt", "unplaced") == 59
    assert c(r0, "jump", "fifth") == 3 and c(r0, "tokyo_turf", "first") == 8
    assert c(r0, "turf_1401_1600", "first") == 7 and c(r0, "dirt_1601_1800", "second") == 1
    # 2006-03-05: the 2005 win stays in
    assert c(r1, "turf", "first") == 41 and c(r1, "dirt", "second") == 14
    assert c(r1, "fukushima_dirt", "second") == 0
    # 2006-12-24: the Fukushima second is now behind it
    assert c(r2, "dirt", "second") == 15 and c(r2, "turf", "third") == 11
    assert c(r2, "nakayama_turf", "third") == 1
    # 2007-01-06, two rides on the day: neither's result is in either's total
    for row in (r3, r4):
        assert c(row, "turf", "third") == 12 and c(row, "turf", "second") == 29
        assert c(row, "dirt", "first") == 24 and c(row, "kyoto_turf", "second") == 2
        assert c(row, "kyoto_dirt", "first") == 2
    assert {k: v for k, v in r3.items() if k.startswith("ck_")} == {
        k: v for k, v in r4.items() if k.startswith("ck_")
    }
    # 2007-06-02 and 2007-09-30, the window's last Sunday
    assert c(r5, "turf", "second") == 30 and c(r5, "jump", "fifth") == 3
    assert c(r5, "hanshin_jump", "fifth") == 0
    assert c(r6, "dirt", "unplaced") == 59 and c(r6, "nakayama_dirt", "unplaced") == 6
    assert c(r6, "dirt_le1200", "unplaced") == 10 and c(r6, "jump", "fifth") == 4
    # not the later snapshot (turf first 47 there), not the 2007-06-02 rows (99s)
    assert {c(row, "turf", "first") for row in (r1, r2, r3, r4, r5, r6)} == {41}

    a_day = J1_RIDES[7].run.day
    for ride in window:
        row = got[(ride.run.race_id, ride.run.horse_id)]
        assert row["ck_jockey_source"] == "subtracted", ride.run.race_id
        d = ride.run.day
        career_part = J1_ANCHOR - people_truth(J1_RIDES, "jockey", J1, d, a_day)
        want = pcells("jockey", career_part, people_truth(J1_RIDES, "jockey", J1,
                                                          date(d.year, 1, 1), d))  # fmt: skip
        assert set(people_count_columns("jockey")) <= set(row), "both periods, every slug"
        assert not diff(row, want), (ride.run.race_id, diff(row, want))


# ---------------------------------------------------------------------------------------------
# DoD: this_year resets at the year start
# ---------------------------------------------------------------------------------------------

T2, J5, J6 = "00622", "01055", "01066"
Y = [f"20041020{k:02d}" for k in range(10)]
RESET_RIDES = (
    Ride(Run(Y[0], date(2004, 3, 7), "NAK", "24", "good", 1800, finish=1, race_no=4), J5, T2),
    Ride(Run(Y[1], date(2004, 12, 26), "NAK", "17", "good", 2500, finish=2, race_no=11), J6, T2),
    Ride(Run(Y[2], date(2004, 12, 31), "TOK", "25", "good", 1600, finish=3, race_no=6), J6, T2),
    # 1 January: two runners of one race, both the trainer's
    Ride(Run(Y[3], date(2005, 1, 1), "KYO", "18", "good", 1400, finish=1, race_no=11), J5, T2),
    Ride(Run(Y[4], date(2005, 1, 1), "KYO", "18", "good", 1400, finish=4, race_no=11), J6, T2),
    Ride(Run(Y[5], date(2005, 1, 5), "KYO", "24", "good", 1200, finish=6, race_no=2), J6, T2),
    Ride(Run(Y[6], date(2006, 1, 8), "NAK", "17", "good", 2000, finish=1, race_no=9), J6, T2),
    Ride(Run(Y[7], date(2007, 10, 8), "TOK", "11", "good", 1600, finish=2, race_no=7), J6, T2),
)
RESET_HIDDEN = {
    "trainer": Counter({("turf", "first"): 30, ("dirt", "first"): 22}),
    "jockey": Counter({("turf", "second"): 17, ("dirt", "third"): 9}),
}


def reset_ck_rows() -> list[dict]:
    a = RESET_RIDES[7]
    rows = []
    for subject, code in (("trainer", T2), ("jockey", J6), ("jockey", J5)):
        if code == J5:
            continue  # J5 has no CK row on or after 2007-10-06
        before = people_truth(RESET_RIDES, subject, code, date(1900, 1, 1), a.run.day)
        this = people_truth(RESET_RIDES, subject, code, date(2007, 1, 1), a.run.day)
        rows += people_snapshot(subject, code, a.run.race_id, a.run.horse_id,
                                RESET_HIDDEN[subject] + before, this)  # fmt: skip
    return rows


def test_this_year_counts_results_since_1_january() -> None:
    window = in_window(RESET_RIDES)
    assert len(window) == 7
    trainer = people_totals(window, RESET_RIDES, reset_ck_rows(), "trainer")
    by_day = {r.run.day: trainer[(r.run.race_id, r.run.horse_id)] for r in window}

    def ty(row: dict, slug: str, place: str, subject: str = "trainer") -> int:
        return row[pcol(subject, "this_year", slug, place)]

    def cr(row: dict, slug: str, place: str, subject: str = "trainer") -> int:
        return row[pcol(subject, "career", slug, place)]

    # 2004-12-26: the March win; 2004-12-31: the March win and the 26 December second
    assert ty(by_day[date(2004, 12, 26)], "dirt", "first") == 1
    assert ty(by_day[date(2004, 12, 26)], "turf", "second") == 0
    assert ty(by_day[date(2004, 12, 31)], "dirt", "first") == 1
    assert ty(by_day[date(2004, 12, 31)], "turf", "second") == 1
    # 1 January: the reset, and the day's own results wait for the next race day
    jan1 = [trainer[(r.run.race_id, r.run.horse_id)] for r in window if r.run.day.month == 1
            and r.run.day.day == 1]  # fmt: skip
    assert len(jan1) == 2
    for row in jan1:
        assert {row[c] for c in people_count_columns("trainer") if "_this_year_" in c} == {0}
        assert cr(row, "dirt", "first") == 23 and cr(row, "turf", "second") == 1  # no reset
        assert cr(row, "dirt", "third") == 1
    # 5 January: both 1 January runners count, from 1 January itself
    jan5 = by_day[date(2005, 1, 5)]
    assert ty(jan5, "turf", "first") == 1 and ty(jan5, "turf", "fourth") == 1
    assert ty(jan5, "kyoto_turf", "first") == 1 and ty(jan5, "turf_1201_1400", "fourth") == 1
    assert ty(jan5, "dirt", "first") == 0 and ty(jan5, "dirt", "third") == 0  # 2004's are gone
    assert cr(jan5, "turf", "first") == 31 and cr(jan5, "dirt", "first") == 23
    # 2006-01-08: nothing yet in 2006, while the career holds everything before it
    jan8 = by_day[date(2006, 1, 8)]
    assert {jan8[c] for c in people_count_columns("trainer") if "_this_year_" in c} == {0}
    assert cr(jan8, "turf", "first") == 31 and cr(jan8, "dirt", "unplaced") == 1

    jockey = people_totals(window, RESET_RIDES, reset_ck_rows(), "jockey")
    j5 = jockey[(RESET_RIDES[5].run.race_id, RESET_RIDES[5].run.horse_id)]  # J6 on 2005-01-05
    assert ty(j5, "turf", "fourth", "jockey") == 1 and ty(j5, "turf", "first", "jockey") == 0
    assert ty(j5, "dirt", "third", "jockey") == 0 and cr(j5, "dirt", "third", "jockey") == 10

    for subject, got in (("trainer", trainer), ("jockey", jockey)):
        for ride in window:
            code = ride.code(subject)
            row = got[(ride.run.race_id, ride.run.horse_id)]
            if code == J5:
                assert row["ck_jockey_source"] is None, ride.run.race_id
                continue
            assert row[f"ck_{subject}_source"] == "subtracted", (subject, ride.run.race_id)
            want = want_totals(RESET_RIDES, subject, code, ride.run.day, RESET_HIDDEN[subject])
            assert not diff(row, want), (subject, ride.run.race_id, diff(row, want))


# ---------------------------------------------------------------------------------------------
# DoD: a subject without an anchor has null totals
# ---------------------------------------------------------------------------------------------

J7, J8 = "01077", "01088"


def test_a_subject_without_an_anchor_has_null_totals() -> None:
    z = [f"20051030{k:02d}" for k in range(6)]
    rides = (
        Ride(Run(z[0], date(2005, 4, 3), "HSN", "17", "good", 1400, finish=1, race_no=11), J7, J7),
        Ride(Run(z[1], date(2006, 4, 9), "HSN", "24", "good", 1800, finish=2, race_no=4), J7, J7),
        Ride(Run(z[2], date(2006, 4, 9), "HSN", "18", "good", 2000, finish=3, race_no=9), None,
             None),
        Ride(Run(z[3], date(2006, 5, 6), "TOK", "11", "good", 1600, finish=1, race_no=3), J1, J8),
        # after the window: the codes J7 and J8 here as trainers only; J1 as jockey
        Ride(Run(z[4], date(2007, 10, 20), "KYO", "18", "good", 2200, finish=1, race_no=11), J1,
             J7),
        Ride(Run(z[5], date(2007, 11, 3), "KYO", "24", "good", 1800, finish=2, race_no=5), J1, J8),
    )  # fmt: skip
    a = rides[4].run
    ones = {(s, p): 1 for s in PEOPLE_SLUGS["jockey"] for p in PLACES}
    ck_rows = [
        *people_garbage("jockey", J7, rides[1]),  # J7's jockey rows: before 2007-10-06 only
        *people_snapshot("trainer", J7, a.race_id, a.horse_id, ones, ones),  # a trainer's code
        *people_snapshot("trainer", J8, rides[5].run.race_id, rides[5].run.horse_id, ones, ones),
        *people_snapshot(
            "jockey", J1, a.race_id, a.horse_id, Counter({("turf", "first"): 12}), Counter()
        ),  # fmt: skip
    ]
    window = in_window(rides)

    jockey = people_totals(window, rides, ck_rows, "jockey")

    for ride in window[:3]:  # J7 twice (no jockey row from 2007-10-06), and no code at all
        row = jockey[(ride.run.race_id, ride.run.horse_id)]
        assert row["ck_jockey_source"] is None, ride.run.race_id
        assert {row[c] for c in people_count_columns("jockey")} == {None}, ride.run.race_id
    j1 = jockey[(rides[3].run.race_id, rides[3].run.horse_id)]  # an anchored jockey alongside
    assert j1["ck_jockey_source"] == "subtracted"
    assert j1[pcol("jockey", "career", "turf", "first")] == 11
    assert j1[pcol("jockey", "this_year", "turf", "first")] == 0

    trainer = people_totals(window, rides, ck_rows, "trainer")
    # the trainers J7 and J8 are anchored by their trainer rows; the codeless runner is not
    for ride, anchored in zip(window, (True, True, False, True), strict=True):
        row = trainer[(ride.run.race_id, ride.run.horse_id)]
        if not anchored:
            assert row["ck_trainer_source"] is None
            assert {row[c] for c in people_count_columns("trainer")} == {None}
            continue
        assert row["ck_trainer_source"] == "subtracted", ride.run.race_id
        anchor_day = a.day if ride.trainer == J7 else rides[5].run.day
        career_part = Counter(ones) - people_truth(rides, "trainer", ride.trainer,
                                                   ride.run.day, anchor_day)  # fmt: skip
        assert row[pcol("trainer", "career", "turf", "first")] == career_part[("turf", "first")]


# ---------------------------------------------------------------------------------------------
# DoD (broad): both subjects over generated rides, against the hand oracle
# ---------------------------------------------------------------------------------------------


def generated_people(seed: int = 919) -> tuple[list[Ride], list[dict], dict, set]:
    """Rides of four jockeys and four trainers from 2003-06 to 2008-06, two runners a race; the
    last jockey and trainer ride only before 2007-10-06. Every JRA runner from 2007-10-06 carries
    its jockey's and trainer's CK rows: career = hidden history + results before the day (+ k on
    the subject's k-th snapshot day after its first, history the runs table lacks), this_year =
    results since 1 January. Returns rides, CK rows, hidden histories and the anchored codes."""
    rng = random.Random(seed)
    jockeys, trainers = ["01101", "01102", "01103", "01104"], ["00801", "00802", "00803", "00804"]
    start, end = date(2003, 6, 1), date(2008, 6, 30)
    rides: list[Ride] = []
    for i, offset in enumerate(sorted(rng.sample(range((end - start).days + 1), 80))):
        day = start + timedelta(days=offset)
        late = day >= CK_START
        kind = rng.random()
        venue = rng.choice(list(VENUE_NAME))
        track = rng.choice(JUMP_TRACKS) if kind < 0.2 else rng.choice(FLAT_TRACKS)
        distance = rng.randint(2750, 4250) if track in JUMP_TRACKS else rng.choice(DISTANCES)
        pair = rng.sample(jockeys[:3] if late else jockeys, 2)
        finishes = rng.sample(range(1, 15), 2)
        for k in range(2):
            trainer = rng.choice(trainers[:3] if late else trainers)
            horse = f"20021{i:03d}{k:02d}"
            if kind > 0.92:
                run = Run(horse, day, "30", None, "good", distance if track in FLAT_TRACKS else
                          1600, finish=finishes[k], race_no=1 + i % 12, jurisdiction="nar",
                          surface="dirt")  # fmt: skip
            else:
                scratched = rng.random() < 0.08
                run = Run(horse, day, venue, track, rng.choice(list(GOING)), distance,
                          finish=None if scratched else finishes[k], race_no=1 + i % 12,
                          scratched=scratched)  # fmt: skip
            rides.append(Ride(run, pair[k], trainer))
    hidden = {}
    for subject, codes in (("jockey", jockeys), ("trainer", trainers)):
        for code in codes:
            h = Counter()
            for _ in range(rng.randint(2, 6)):
                h[(rng.choice(PEOPLE_SLUGS[subject]), rng.choice(PLACES))] += rng.randint(1, 9)
            hidden[(subject, code)] = h
    ck_rows: list[dict] = []
    anchored: set = set()
    for subject in PEOPLE:
        for code in {r.code(subject) for r in rides}:
            post = [r for r in rides if r.code(subject) == code and r.run.day >= CK_START
                    and r.run.jurisdiction == "jra"]  # fmt: skip
            days = sorted({r.run.day for r in post})
            for r in post:
                d = r.run.day
                drift = Counter({(PEOPLE_SLUGS[subject][0], "first"): days.index(d)})
                career_part = hidden[(subject, code)] + drift + people_truth(
                    rides, subject, code, date(1900, 1, 1), d)  # fmt: skip
                this = people_truth(rides, subject, code, date(d.year, 1, 1), d)
                ck_rows += people_snapshot(subject, code, r.run.race_id, r.run.horse_id,
                                           career_part, this)  # fmt: skip
            if post:
                anchored.add((subject, code))
            early = [r for r in rides if r.code(subject) == code and r.run.day < CK_START
                     and r.run.jurisdiction == "jra"]  # fmt: skip
            if early:
                ck_rows += people_garbage(subject, code, early[-1])
    return rides, ck_rows, hidden, anchored


def test_people_totals_follow_the_anchor_for_jockeys_and_trainers() -> None:
    rides, ck_rows, hidden, anchored = generated_people()
    window = in_window(rides)
    assert len(window) > 60
    for subject in PEOPLE:
        mine = {(s, c) for s, c in anchored if s == subject}
        assert len(mine) == 3, (subject, mine)  # the fourth rides only before 2007-10-06
        got = people_totals(window, rides, ck_rows, subject)
        sources = Counter()
        for ride in window:
            code = ride.code(subject)
            row = got[(ride.run.race_id, ride.run.horse_id)]
            if (subject, code) not in anchored:
                assert row[f"ck_{subject}_source"] is None, (subject, ride.run.race_id)
                assert {row[c] for c in people_count_columns(subject)} == {None}
                sources["none"] += 1
                continue
            assert row[f"ck_{subject}_source"] == "subtracted", (subject, ride.run.race_id)
            want = want_totals(rides, subject, code, ride.run.day, hidden[(subject, code)])
            assert not diff(row, want), (subject, ride.run.race_id, diff(row, want))
            sources["subtracted"] += 1
        assert sources["none"] > 3 and sources["subtracted"] > 30, (subject, sources)


# ---------------------------------------------------------------------------------------------
# DoD: the overlap report covers both subjects
# ---------------------------------------------------------------------------------------------

JO1, JO2, TO1, TO2 = "01031", "01032", "00731", "00732"
Z = [f"20061040{k:02d}" for k in range(13)]
O_RIDES = (
    Ride(Run(Z[0], date(2007, 3, 4), "NAK", "17", "good", 2000, finish=1, race_no=5), JO1, TO2),
    Ride(Run(Z[1], date(2007, 9, 29), "HSN", "24", "good", 1400, finish=2, race_no=3), JO2, TO1),
    Ride(Run(Z[2], date(2007, 10, 7), "TOK", "11", "good", 1200, finish=2, race_no=6), JO1, TO1),
    Ride(Run(Z[3], date(2007, 10, 7), "TOK", "25", "good", 1600, finish=1, race_no=9), JO2, TO2),
    Ride(Run(Z[4], date(2007, 11, 3), "KOK", "24", "good", 1700, finish=3, race_no=4), JO1, TO1),
    Ride(Run(Z[5], date(2007, 12, 22), "NAK", "54", "good", 3200, finish=4, race_no=8), JO1, TO2),
    Ride(Run(Z[6], date(2007, 12, 23), "NAK", "17", "good", 2500, finish=1, race_no=11), JO2, TO1),
    Ride(Run(Z[7], date(2008, 1, 13), "KYO", "18", "good", 1200, finish=6, race_no=2), JO1, TO1),
    Ride(Run(Z[8], date(2008, 1, 14), "KYO", "24", "good", 1800, finish=1, race_no=10), JO2, TO2),
    Ride(Run(Z[9], date(2008, 2, 3), "KYO", "18", "good", 2000, finish=2, race_no=7), JO2, TO2),
    Ride(Run(Z[10], date(2008, 2, 3), "KYO", "24", "good", 1400, finish=5, race_no=8), JO1, TO1),
    Ride(Run(Z[11], date(2007, 11, 10), "30", None, "good", 1600, finish=1, jurisdiction="nar",
             surface="dirt"), JO1, TO1),
)  # fmt: skip
NO_CK = {Z[4], Z[8], Z[11]}  # rides with no CK row: between snapshots, taken off by the check
O_PEOPLE_HIDDEN = {
    ("jockey", JO1): Counter({("turf", "first"): 120, ("dirt", "second"): 80,
                              ("turf_le1200", "second"): 6, ("tokyo_turf", "second"): 3}),
    ("jockey", JO2): Counter({("dirt", "first"): 15, ("kyoto_dirt", "first"): 2}),
    ("trainer", TO1): Counter({("dirt", "first"): 200, ("dirt_1601_1800", "first"): 30}),
    ("trainer", TO2): Counter({("jump", "fourth"): 5}),
}  # fmt: skip
# (subject, code, period, slug, placing): +1 on the subject's first snapshot (2007-10-07)
PLANTS = {
    ("jockey", JO1, "career", "turf_le1200", "second"),
    ("jockey", JO1, "this_year", "tokyo_turf", "second"),
    ("trainer", TO1, "career", "dirt_1601_1800", "first"),
    ("trainer", TO1, "this_year", "kokura_dirt", "third"),
}
PEOPLE_MISMATCH_COLUMNS = {"check", "subject", "subject_id", "race_id", "race_date", "period",
                           "condition", "placing", "ck", "derived"}  # fmt: skip


def overlap_people_ck(plants: set = PLANTS) -> list[dict]:
    rows = [*people_garbage("jockey", JO2, O_RIDES[1]), *people_garbage("trainer", TO1, O_RIDES[1])]
    first = O_RIDES[2].run.race_id  # JO1's and TO1's first snapshot
    for ride in O_RIDES:
        if ride.run.horse_id in NO_CK or ride.run.day < CK_START:
            continue
        d = ride.run.day
        for subject in PEOPLE:
            code = ride.code(subject)
            career_part = O_PEOPLE_HIDDEN[(subject, code)] + people_truth(
                O_RIDES, subject, code, date(1900, 1, 1), d)  # fmt: skip
            this = people_truth(O_RIDES, subject, code, date(d.year, 1, 1), d)
            if ride.run.race_id == first:
                for s, c, period, slug, place in plants:
                    if (s, c) == (subject, code):
                        part = career_part if period == "career" else this
                        part[(slug, place)] += 1
            rows += people_snapshot(subject, code, ride.run.race_id, ride.run.horse_id,
                                    career_part, this)  # fmt: skip
    return rows


def test_the_overlap_check_covers_jockeys_and_trainers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    runs, ck = rides_frame(O_RIDES), ck_frame(overlap_people_ck())

    found = {s: ck_backfill.people_overlap_check(runs, ck, subject=s) for s in PEOPLE}

    first = O_RIDES[2].run
    for subject, frame in found.items():
        assert PEOPLE_MISMATCH_COLUMNS <= set(frame.columns), subject
        assert set(frame["check"]) <= {"subtracted"} and set(frame["subject"]) <= {subject}
        got = {(r.subject, r.subject_id, r.period, r.condition, r.placing) for r in
               frame.itertuples()}  # fmt: skip
        assert got == {p for p in PLANTS if p[0] == subject}, (subject, got)
        assert set(frame["race_id"]) == {first.race_id}, subject
        assert {pd.Timestamp(d).date() for d in frame["race_date"]} == {first.day}
    values = {(r.subject, r.period): (int(r.ck), int(r.derived)) for f in found.values()
              for r in f.itertuples()}  # fmt: skip
    # by hand at 2007-10-07: JO1's hidden 6 le1200 seconds (the 2007-03-04 run is 2000 m) and no
    # Tokyo turf second this year; TO1's hidden 30 dirt 1601-1800 wins, no Kokura dirt third
    assert values == {
        ("jockey", "career"): (7, 6),
        ("jockey", "this_year"): (1, 0),
        ("trainer", "career"): (31, 30),
        ("trainer", "this_year"): (1, 0),
    }

    horse = ck_backfill.overlap_check(runs, ck)
    path = ck_backfill.write_overlap_report(horse, people=found)
    assert Path(path).resolve() == (root / "reports" / "frame-ck-backfill.md").resolve()
    text = Path(path).read_text(encoding="utf-8")
    for needle in ("jockey", "trainer", "this_year", "career", "turf_le1200", "tokyo_turf",
                   "dirt_1601_1800", "kokura_dirt", "2007"):  # fmt: skip
        assert needle in text, needle

    # snapshots that agree with the rides (the cross-year pair included): no mismatch either
    # side, and the report still names both subjects
    clean = ck_frame(overlap_people_ck(set()))
    agree = {s: ck_backfill.people_overlap_check(runs, clean, subject=s) for s in PEOPLE}
    assert {s: len(f) for s, f in agree.items()} == {"jockey": 0, "trainer": 0}
    Path(path).unlink()
    text = Path(ck_backfill.write_overlap_report(horse, people=agree)).read_text(encoding="utf-8")
    assert "jockey" in text and "trainer" in text


# ---------------------------------------------------------------------------------------------
# DoD: the ck_jockey and ck_trainer blocks take the window's totals
# ---------------------------------------------------------------------------------------------

JB1, JB2, JB9, TB1, TB2, TB9 = "01201", "01202", "01209", "00901", "00902", "00909"
P = [f"20031050{k:02d}" for k in range(8)]
KYO11B = "jra:2007-10-20:KYO:11"
BLOCK_RIDES = (
    Ride(Run(P[6], date(2005, 2, 12), "KOK", "24", "good", 1200, finish=3, race_no=7), JB1, TB1),
    Ride(Run(P[0], date(2005, 6, 5), "TOK", "11", "good", 1600, finish=1, race_no=3), JB1, TB1),
    Ride(Run(P[1], date(2005, 6, 5), "TOK", "11", "good", 1600, finish=4, race_no=3), JB9, TB9),
    Ride(Run(P[2], date(2006, 7, 2), "FKS", "24", "good", 1700, finish=2, race_no=5), JB1, TB1),
    Ride(Run(P[1], date(2006, 8, 15), "30", None, "good", 1600, finish=1, race_no=5,
             jurisdiction="nar", surface="dirt"), None, None),
    Ride(Run(P[0], date(2007, 9, 29), "NAK", "24", "bad", 1800, finish=7, race_no=3), JB1, TB9),
    Ride(Run(P[3], date(2007, 10, 20), "KYO", "18", "good", 2200, finish=1, race_no=11), JB1, TB1),
    Ride(Run(P[4], date(2007, 10, 20), "KYO", "18", "good", 2200, finish=3, race_no=11), JB2, TB2),
)  # fmt: skip
BLOCK_HIDDEN = {
    ("jockey", JB1): Counter({("turf", "first"): 40, ("dirt", "third"): 11,
                              ("tokyo_turf", "first"): 6}),
    ("trainer", TB1): Counter({("dirt", "second"): 25, ("fukushima_dirt", "second"): 3}),
}  # fmt: skip
JB2_CK = {(s, p): (i * 5 + j) % 13 for i, s in enumerate(PEOPLE_SLUGS["jockey"])
          for j, p in enumerate(PLACES)}  # fmt: skip


def write_people_block_data(root: Path) -> None:
    races_schema, runners_schema = arrow_schema("races"), arrow_schema("runners")
    races: dict[bool, dict[str, dict]] = {True: {}, False: {}}
    runners: dict[bool, list[dict]] = {True: [], False: []}
    extras = {}
    numbers: Counter = Counter()
    for ride in BLOCK_RIDES:
        run = ride.run
        jra = run.jurisdiction == "jra"
        meta = {
            "jurisdiction": run.jurisdiction,
            "race_id": run.race_id,
            "meeting_id": run.race_id.rsplit(":", 1)[0],
            "race_date": run.day,
            "venue": run.venue,
            "race_no": run.race_no,
            "season": str(run.day.year),
        }
        race = {**meta, "distance_m": run.distance, "surface": run.true_surface,
                "going": GOING[run.going], "post_time_local": "12:00", "status": "run"}  # fmt: skip
        races[jra][run.race_id] = {n: race.get(n) for n in races_schema.names}
        numbers[run.race_id] += 1
        runner = {**meta, "horse_id": run.horse_id, "horse_no": numbers[run.race_id],
                  "is_scratched": False, "finish_pos": run.finish, "jockey_code": ride.jockey,
                  "trainer_code": ride.trainer}  # fmt: skip
        runners[jra].append({n: runner.get(n) for n in runners_schema.names})
        if jra:
            extras[run.race_id] = {"race_id": run.race_id, "race_date": run.day,
                                   "ra_track_code": run.track}  # fmt: skip
    folder = root / "processed" / "jravan"
    fs._write_days(folder / "races.parquet", list(races[True].values()), races_schema)
    fs._write_days(folder / "runners.parquet", runners[True], runners_schema)
    fs._write_days(folder / "form_races.parquet", list(races[False].values()), races_schema)
    fs._write_days(folder / "form_runners.parquet", runners[False], runners_schema)
    extras_schema = race_extras.schema()
    fs._write_days(
        folder / "race_extras.parquet",
        [{n: e.get(n) for n in extras_schema.names} for e in extras.values()],
        extras_schema,
    )
    a, other = BLOCK_RIDES[6], BLOCK_RIDES[7]
    ck_rows = [*people_garbage("jockey", JB9, BLOCK_RIDES[2]),
               *people_garbage("trainer", TB9, BLOCK_RIDES[2])]  # fmt: skip
    for subject, code in (("jockey", JB1), ("trainer", TB1)):
        d = a.run.day
        career_part = BLOCK_HIDDEN[(subject, code)] + people_truth(
            BLOCK_RIDES, subject, code, date(1900, 1, 1), d)  # fmt: skip
        this = people_truth(BLOCK_RIDES, subject, code, date(d.year, 1, 1), d)
        ck_rows += people_snapshot(subject, code, a.run.race_id, a.run.horse_id, career_part, this)
    ck_rows += people_snapshot("jockey", JB2, other.run.race_id, other.run.horse_id, JB2_CK,
                               Counter(JB2_CK))  # fmt: skip
    ck_rows += people_snapshot("trainer", TB2, other.run.race_id, other.run.horse_id, Counter(),
                               JB2_CK)  # fmt: skip
    fs.write_career_counts(
        root,
        [
            fs.CK(
                r["race_id"],
                r["horse_id"],
                r["subject"],
                r["subject_id"],
                r["period"],
                r["condition"],
                tuple(r[p] for p in PLACES),
            )  # fmt: skip
            for r in ck_rows
        ],
    )


def people_block_rows(root: Path, subject: str, year: int) -> dict[tuple[str, str], dict]:
    path = frame_root(root) / "runners" / f"ck_{subject}" / f"{year}.parquet"
    return {(r["race_id"], r["horse_id"]): r for r in fs.plain_rows(pq.read_table(path))}


def test_ck_jockey_and_trainer_blocks_take_the_window_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    write_people_block_data(root)
    for year in range(2005, 2008):
        build_year(year, blocks=["runs"])
    for year in range(2005, 2008):
        build_year(year, blocks=["ck_jockey", "ck_trainer"])

    rows = {(s, y): people_block_rows(root, s, y) for s in PEOPLE for y in range(2005, 2008)}
    anchored = {("jockey", JB1), ("trainer", TB1)}
    checked = Counter()
    for ride in BLOCK_RIDES:
        run = ride.run
        if run.jurisdiction != "jra" or run.day >= CK_START:
            continue
        for subject in PEOPLE:
            code = ride.code(subject)
            row = rows[(subject, run.day.year)][(run.race_id, run.horse_id)]
            columns = people_count_columns(subject)
            if (subject, code) in anchored:
                want = want_totals(BLOCK_RIDES, subject, code, run.day,
                                   BLOCK_HIDDEN[(subject, code)])  # fmt: skip
                assert row[f"has_ck_{subject}"] == 1, (subject, run.race_id)
                assert row[f"ck_{subject}_source"] == "subtracted", (subject, run.race_id)
                assert not diff(row, want), (subject, run.race_id, diff(row, want))
                checked["subtracted"] += 1
            else:  # JB9 and TB9: CK rows before 2007-10-06 only
                assert row[f"has_ck_{subject}"] == 0, (subject, run.race_id)
                assert row[f"ck_{subject}_source"] is None, (subject, run.race_id)
                assert {row[c] for c in columns} == {None}, (subject, run.race_id)
                checked["none"] += 1
    assert checked == {"subtracted": 7, "none": 3}, checked

    # by hand: JB1 on 2005-06-05 has the Kokura dirt third of 2005-02-12 this year, and its
    # career is its hidden history plus that third (the day's own win waits)
    j = rows[("jockey", 2005)][(BLOCK_RIDES[1].run.race_id, P[0])]
    assert j[pcol("jockey", "this_year", "kokura_dirt", "third")] == 1
    assert j[pcol("jockey", "career", "dirt", "third")] == 12
    assert j[pcol("jockey", "career", "turf", "first")] == 40
    assert j[pcol("jockey", "career", "tokyo_turf", "first")] == 6
    t = rows[("trainer", 2007)][(BLOCK_RIDES[5].run.race_id, P[0])]  # TB9's: no anchor
    assert t["has_ck_trainer"] == 0

    # from 2007-10-06: CK's own values, source 'ck'
    for subject, career_part, this in (
        ("jockey", JB2_CK, JB2_CK),  # JB2's rows
        ("trainer", {}, JB2_CK),  # TB2's rows
    ):
        row = rows[(subject, 2007)][(KYO11B, P[4])]
        assert row[f"has_ck_{subject}"] == 1 and row[f"ck_{subject}_source"] == "ck", subject
        assert not diff(row, pcells(subject, career_part, this)), subject
