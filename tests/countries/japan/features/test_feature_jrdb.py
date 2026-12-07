"""Ticket #1213: the JRDB curated concept `jrdb` (docs/feature-spec.md 1.1, 1.2, 1.3, 1.5, 2.7).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.features.jrdb`,
its `CONCEPT` (name "jrdb") registered in `registry.default_registry()` and built through
`store.build_concept("jrdb", decision, year)`:

- Inputs: the spine, the frame blocks `jrdb_kyi`, `jrdb_cyb`, `jrdb_kka` (each with
  `jrdb_<fam>_avail_utc` and `has_jrdb_<fam>`) and `board_<cp>` for every cp of
  `frame.checkpoints.CHECKPOINTS` (`board_<cp>_win_odds`, `board_<cp>_avail_utc`,
  `has_board_<cp>`), plus the frame's `runs` block if it wants outcomes. Of the JRDB blocks it reads
  only the columns named below, `jrdb_kyi_base_odds` and `jrdb_kyi_base_place_odds`.
- `INDICES` and `CODES`: two explicit tuples of frame columns `jrdb_<fam>_<field>` (fam kyi, cyb or
  kka), disjoint, never inferred from the parser's kind. Each is a feature of the same name: an
  index the block's number, a code a native categorical string (a code the parser read as a number,
  1.0, is "1"; a code read as text keeps its text), never a number (spec 1.3: no ordinal reading
  of a code field without an established order). INDICES holds at least the KYI idm, total, info,
  training, stable, pace and position indices and CYB's workout and fitness indices; CODES at least
  KYI's running_style, distance_aptitude, pace_forecast and grazing_farm_rank and CYB's
  fitness_change. No known code field (KNOWN_CODE_FIELDS below) is an index or any non-code
  feature.
- `KKA_GROUPS`: the KKA condition groups g (at least jra, surface, jockey), read from
  `jrdb_kka_<g>_1st/_2nd/_3rd/_out`; features `jrdb_kka_<g>_starts` (1st+2nd+3rd+out),
  `jrdb_kka_<g>_win_rate` and `jrdb_kka_<g>_top3_rate`, each rate shrunk toward a population mean
  (one prior per group shared by the rows of a race) with no future leakage: a later race day's
  data never changes an earlier row. Exposure 0 gives the population mean itself (a value, no
  reason); as exposure grows at a fixed raw rate, the rate moves strictly toward the raw rate.
- `jrdb_printed`: 1 where KYI printed the runner and it is available at the decision time, 0
  where KYI did not print it (has_jrdb_kyi = 0); never missing for those rows.
- Availability (spec 1.1, ruling 4): a JRDB item counts only where `jrdb_<fam>_avail_utc` is at or
  before the decision time, post_utc minus 3 or 10 minutes. Missing reasons: the family did not
  print the runner, or the item is blank: `not_published`; available after the decision:
  `not_yet_available`; a missing item on a race day before `COVERAGE[<fam>]` (a dict of the first
  race day per family, keys "kyi", "cyb", "kka"): `source_not_yet_existing`.
- Market-relative (ruling 6): `jrdb_base_odds_log_ratio` = ln(jrdb_kyi_base_odds / board win
  odds), the board being, per runner, the `board_<cp>` row whose `avail_utc` is the latest at or
  before the decision time (by avail, never by the checkpoint's label; two rows with one avail go
  to the later name in CHECKPOINTS order, never the string max); none eligible: NaN,
  `not_yet_available`; base odds missing: as the KYI item's reason. `jrdb_idm_rank_gap` and
  `jrdb_total_index_rank_gap`: the index's rank in the race (1 = highest) minus the price rank (1
  = lowest eligible board odds), both ranked over the race's runners with both values.
- The year-pack check's excluded-field list (`jrdb.yearpack.check`): an excluded field is never
  built as a value: its feature, and every feature derived from it, is absent from the store or
  all null.

Every value here is synthetic (D21), under tmp_path with HORSETRACK_DATA_DIR pointing there; field
names are the public ones of `research/jrdb_mining.py` and the ticket. Expected values are worked
out from the fixture below, by hand or from first principles, never by calling the code under test.
"""

from __future__ import annotations

import json
import math
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.frame.checkpoints import CHECKPOINTS

# isort: split
# (its own block: the modules this ticket creates)
from horsetrack.countries.japan.features import jrdb
from horsetrack.countries.japan.features.registry import default_registry
from horsetrack.countries.japan.features.store import build_concept
from horsetrack.countries.japan.jrdb import yearpack

# isort: split
# (its own block: the sibling helper module)
import feature_store_synth as syn
from feature_store_synth import TOKYO, Starter

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
MINUTES = {"T-3": 3, "T-10": 10}
NAME = "jrdb"
PRINTED = "jrdb_printed"
RATIO = "jrdb_base_odds_log_ratio"
RANK_GAPS = {
    "jrdb_kyi_idm": "jrdb_idm_rank_gap",
    "jrdb_kyi_total_index": "jrdb_total_index_rank_gap",
}
BASE = "jrdb_kyi_base_odds"
BASE_PLACE = "jrdb_kyi_base_place_odds"
FAMILIES = ("kyi", "cyb", "kka")
PLACES = ("1st", "2nd", "3rd", "out")
REQUIRED_INDICES = {
    *(f"jrdb_kyi_{f}" for f in ("idm", "total_index", "info_index", "training_index")),
    *(f"jrdb_kyi_{f}" for f in ("stable_index", "pace_index", "position_index")),
    "jrdb_cyb_workout_index",
    "jrdb_cyb_fitness_index",
}
REQUIRED_CODES = {
    *(f"jrdb_kyi_{f}" for f in ("running_style", "distance_aptitude", "pace_forecast")),
    "jrdb_kyi_grazing_farm_rank",
    "jrdb_cyb_fitness_change",
}
KNOWN_CODE_FIELDS = (
    *(f"jrdb_kyi_{f}" for f in ("running_style", "distance_aptitude", "improvement", "rotation")),
    *(f"jrdb_kyi_specific_mark_{i}" for i in range(1, 6)),
    *(f"jrdb_kyi_overall_mark_{i}" for i in range(1, 6)),
    *(f"jrdb_kyi_{f}" for f in ("training_arrow_code", "stable_eval_code", "hoof_code")),
    *(f"jrdb_kyi_{f}" for f in ("heavy_aptitude_code", "class_code", "apprentice_code")),
    *(f"jrdb_kyi_{f}" for f in ("condition_class", "sex_code", "pace_forecast")),
    "jrdb_kyi_grazing_farm_rank",
    "jrdb_cyb_fitness_change",
)
TEXT_CODES = {"jrdb_kyi_pace_forecast", "jrdb_kyi_grazing_farm_rank", "jrdb_cyb_fitness_change"}
REQUIRED_GROUPS = {"jra", "surface", "jockey"}
CP_FACTOR = {"eve": 1.30, "morning": 1.25, "t60": 1.20, "t30": 1.15, "t20": 1.10}
CP_FACTOR |= {"t11": 1.05, "t6": 1.00}
CP_MINUTES = {"t60": 60, "t30": 30, "t20": 20, "t11": 11, "t6": 6}
CP_MINUTES |= {f"t{k}": k for k in (55, 50, 45, 40, 35, 25, 15, 10, 5, 4, 3, 2, 1)}  # #1199 grid
NOT_PUBLISHED, NOT_YET, NOT_EXISTING = (
    "not_published",
    "not_yet_available",
    "source_not_yet_existing",
)
MISSING = object()  # an override that leaves the generic value


# ------------------------------------------------------------------------------------------------
# The synthetic runners: what each JRDB family and each board prints about them
# ------------------------------------------------------------------------------------------------


@dataclass
class Runner:
    """A spine row and its JRDB rows: a family dict holds overrides of the generic values (None:
    a blank item), and None for a family means it did not print the runner; `avail` holds an
    avail offset from post_utc per family (default 00:00 JST of the race day); `board` per cp the
    win odds (None: no row at that checkpoint; a cp it leaves out has the generic odds of
    CP_FACTOR, and no row where CP_FACTOR has none), `board_avail` per cp an offset from post_utc
    (needed for 'open')."""

    starter: Starter
    kyi: dict | None = field(default_factory=dict)
    cyb: dict | None = field(default_factory=dict)
    kka: dict | None = field(default_factory=dict)
    avail: dict[str, timedelta] = field(default_factory=dict)
    board: dict[str, float | None] = field(default_factory=dict)
    board_avail: dict[str, timedelta] = field(default_factory=dict)


def horse(n: int) -> str:
    return f"2002100{n:03d}"


R0 = "jra:2003-11-01:TOK:05"
R1 = "jra:2004-05-01:TOK:11"  # the rank race
R2 = "jra:2004-05-01:TOK:01"  # t6 stamped after T-3, t11 after T-10; KYI gaps
R4 = "jra:2004-05-02:KYO:05"  # one runner without a t6 row
R3 = "jra:2004-05-08:KYO:03"  # the KKA shrinkage race, no board at all
R5 = "jra:2004-05-02:KYO:09"  # grid boards: t4 the latest at T-3, t15 at T-10 (no t11 row)
R6 = "jra:2004-05-02:KYO:10"  # checkpoints sharing one avail: the later grid name wins
SAT, NEXT_SAT = date(2004, 5, 1), date(2004, 5, 8)
LATE = {"t6": timedelta(minutes=-2), "t11": timedelta(minutes=-9)}
NO_BOARD = dict.fromkeys(CHECKPOINTS, None)

R1_IDM = (70.0, 55.0, 62.0, 48.0, 51.0, None)
R1_TOTAL = (60.0, 65.0, 50.0, 45.0, 40.0, 55.0)
R1_BASE = (2.4, 3.0, 6.0, 9.0, 15.0, 5.0)
R1_T6 = (2.0, 3.5, 5.0, 8.0, 20.0, 4.0)
R1_T11 = (3.5, 2.0, 5.0, 20.0, 8.0, 4.5)
R1_STYLE = (1.0, 2.0, 3.0, 1.0, 2.0, 0.0)
R1_PACE = ("H", "M", "S", "M", "H", "S")
R1_FARM = ("A", "C", "B", None, "Z", "A")
# KKA jra counts (1st, 2nd, 3rd, out) in R3: two at exposure 0, raw rate 1 and raw rate 0 chains
R3_JRA = ((0, 0, 0, 0), (0, 0, 0, 0), (3, 0, 0, 0), (30, 0, 0, 0), (300, 0, 0, 0))
R3_JRA += ((0, 0, 0, 3), (0, 0, 0, 30), (0, 0, 0, 300))
R5_IDM = (50.0, 60.0, 40.0, 70.0)
R5_TOTAL = (30.0, 20.0, 50.0, 40.0)
R5_BASE = (9.0, 3.0, 8.0, 5.0)
R5_T4 = (6.0, 2.5, 12.0, 4.0)  # stamped post - 3.5 min: after t6 (post - 5.5), before T-3
R5_T15 = (5.0, 10.0, 2.0, 7.5)  # post - 14.5 min: the latest before T-10 once t11 is absent
R6_BASE = (9.0, 22.0, 7.0)


def r1_runner(i: int) -> Runner:
    kyi = {
        "jrdb_kyi_idm": R1_IDM[i],
        "jrdb_kyi_total_index": R1_TOTAL[i],
        BASE: R1_BASE[i],
        "jrdb_kyi_running_style": R1_STYLE[i],
        "jrdb_kyi_pace_forecast": R1_PACE[i],
        "jrdb_kyi_grazing_farm_rank": R1_FARM[i],
    }
    return Runner(
        Starter(R1, horse(10 + i), i + 1, "15:40"),
        kyi=kyi,
        board={"t6": R1_T6[i], "t11": R1_T11[i]},
    )


def r5_runner(i: int) -> Runner:
    kyi = {"jrdb_kyi_idm": R5_IDM[i], "jrdb_kyi_total_index": R5_TOTAL[i], BASE: R5_BASE[i]}
    return Runner(
        Starter(R5, horse(50 + i), i + 1, "14:35"),
        kyi=kyi,
        board={"t4": R5_T4[i], "t15": R5_T15[i], "t11": None},
    )


def minutes(k: float) -> timedelta:
    return timedelta(minutes=k)


R6_RUNNERS = (
    Runner(  # t15 and t10 share an avail before T-10; t5 and t4 one before T-3
        Starter(R6, horse(60), 1, "15:10"),
        kyi={BASE: R6_BASE[0]},
        board={"t15": 4.0, "t10": 6.0, "t5": 8.0, "t4": 4.5, "t11": None},
        board_avail={
            "t15": minutes(-12),
            "t10": minutes(-12),
            "t5": minutes(-4),
            "t4": minutes(-4),
        },
    ),
    Runner(  # open and eve share an avail the evening before; no later board
        Starter(R6, horse(61), 2, "15:10"),
        kyi={BASE: R6_BASE[1]},
        board=NO_BOARD | {"open": 9.0, "eve": 11.0},
        board_avail={"open": timedelta(hours=-20), "eve": timedelta(hours=-20)},
    ),
    Runner(  # t20 and t15 share an avail before T-10
        Starter(R6, horse(62), 3, "15:10"),
        kyi={BASE: R6_BASE[2]},
        board={"t20": 13.0, "t15": 14.0, "t11": None},
        board_avail={"t20": minutes(-16), "t15": minutes(-16)},
    ),
)


RUNNERS = (
    Runner(Starter(R0, horse(1), 1, "12:20")),
    Runner(Starter(R0, horse(2), 2, "12:20")),
    *(r1_runner(i) for i in range(6)),
    Runner(Starter(R2, horse(21), 1, "10:05"), kyi=None, board_avail=LATE),  # KYI did not print
    Runner(  # KYI stamped after T-10, before T-3
        Starter(R2, horse(22), 2, "10:05"),
        avail={"kyi": timedelta(minutes=-5)},
        board_avail=LATE,
    ),
    Runner(  # CYB did not print; KYI's base odds blank
        Starter(R2, horse(23), 3, "10:05"), kyi={BASE: None}, cyb=None, board_avail=LATE
    ),
    Runner(Starter(R2, horse(24), 4, "10:05"), board_avail=LATE),
    Runner(Starter(R4, horse(31), 1, "12:00")),
    Runner(Starter(R4, horse(32), 2, "12:00"), board={"t6": None}),  # no t6 row
    Runner(Starter(R4, horse(33), 3, "12:00")),
    *(r5_runner(i) for i in range(4)),
    *R6_RUNNERS,
    *(
        Runner(
            Starter(R3, horse(40 + i), i + 1, "11:10"),
            kka={f"jrdb_kka_jra_{p}": c for p, c in zip(PLACES, counts, strict=True)},
            board=NO_BOARD,
        )
        for i, counts in enumerate(R3_JRA)
    ),
    Runner(Starter(R3, horse(49), 9, "11:10"), kka=None, board=NO_BOARD),  # KKA did not print
)


def crc(*parts: object) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def family_of(column: str) -> str:
    fam = column.split("_")[1]
    assert column.startswith("jrdb_") and fam in FAMILIES, column
    return fam


def kka_columns() -> list[str]:
    return [f"jrdb_kka_{g}_{p}" for g in jrdb.KKA_GROUPS for p in PLACES]


def block_columns(fam: str) -> list[str]:
    named = [c for c in (*jrdb.INDICES, *jrdb.CODES) if family_of(c) == fam]
    if fam == "kyi":
        named += [BASE, BASE_PLACE]
    if fam == "kka":
        named += [c for c in kka_columns() if c not in named]
    return named


def generic(column: str, row: int, s: Starter) -> object:
    """A deterministic value per column and runner: indices distinct within a race, codes as the
    parser gives them (num-kind as a float, text-kind as text), KKA counts, base odds."""
    if column in jrdb.CODES:
        return (
            "ABCDE"[crc(column, s.horse_id) % 5]
            if column in TEXT_CODES
            else float(crc(column, s.horse_id) % 6)
        )
    if column.startswith("jrdb_kka_") and column.rsplit("_", 1)[1] in PLACES:
        return float(crc(column, s.horse_id) % (20 if column.endswith("_out") else 5))
    if column in (BASE, BASE_PLACE):
        return 2.0 + 2.5 * s.horse_no + (0.5 if column == BASE_PLACE else 0.0)
    return 10.0 + ((crc(column) + 37 * row) % 997) / 10.0


def value_of(r: Runner, column: str, row: int) -> object:
    """The block's value of `column` for runner `r` (None: blank or not printed)."""
    printed = getattr(r, family_of(column))
    if printed is None:
        return None
    given = printed.get(column, MISSING)
    return generic(column, row, r.starter) if given is MISSING else given


def avail_of(r: Runner, fam: str) -> datetime | None:
    if getattr(r, fam) is None:
        return None
    if fam in r.avail:
        return r.starter.post_utc + r.avail[fam]
    return datetime.combine(r.starter.day, time(0, 0), TOKYO).astimezone(timezone.utc)


def board_odds(r: Runner, cp: str) -> float | None:
    if cp in r.board:
        return r.board[cp]
    if cp not in CP_FACTOR:  # a grid checkpoint the runner does not set: no row
        return None
    return (2.0 + 1.5 * r.starter.horse_no) * CP_FACTOR[cp]


def board_avail(r: Runner, cp: str) -> datetime | None:
    if board_odds(r, cp) is None:
        return None
    post, day = r.starter.post_utc, r.starter.day
    if cp in r.board_avail:
        return post + r.board_avail[cp]
    if cp == "eve":
        return datetime.combine(day - timedelta(days=1), time(18, 0), TOKYO).astimezone(
            timezone.utc
        )
    if cp == "morning":
        return datetime.combine(day, time(7, 5), TOKYO).astimezone(timezone.utc)
    return post - timedelta(minutes=CP_MINUTES[cp] - 0.5)


def frame_file(data: Path, block: str, year: int) -> Path:
    return syn.frame_path(data, "runners", block, f"{year}.parquet")


def write_blocks(data: Path, runners: tuple[Runner, ...]) -> None:
    """The spine (and runs) and, per year, the jrdb_kyi, jrdb_cyb, jrdb_kka and board blocks, one
    row per spine row in the spine's order."""
    syn.write_frame(data, [r.starter for r in runners])
    utc = pa.timestamp("us", tz="UTC")
    for year in sorted({r.starter.day.year for r in runners}):
        order = syn.spine_order(r.starter for r in runners if r.starter.day.year == year)
        ranked = {s.key: i for i, s in enumerate(order)}
        rows = sorted(
            (r for r in runners if r.starter.day.year == year), key=lambda r: ranked[r.starter.key]
        )
        keys = {
            "race_id": pa.array([r.starter.race_id for r in rows], pa.string()),
            "horse_id": pa.array([r.starter.horse_id for r in rows], pa.string()),
        }
        for fam in FAMILIES:
            columns = dict(keys)
            for name in block_columns(fam):
                values = [value_of(r, name, ranked[r.starter.key]) for r in rows]
                text = any(isinstance(v, str) for v in values)
                columns[name] = pa.array(values, pa.string() if text else pa.float64())
            columns[f"jrdb_{fam}_avail_utc"] = pa.array([avail_of(r, fam) for r in rows], utc)
            columns[f"has_jrdb_{fam}"] = pa.array(
                [0 if getattr(r, fam) is None else 1 for r in rows], pa.int8()
            )
            path = frame_file(data, f"jrdb_{fam}", year)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), path)
        for cp in CHECKPOINTS:
            b = f"board_{cp}"
            odds = [board_odds(r, cp) for r in rows]
            stamps = [board_avail(r, cp) for r in rows]
            columns = dict(keys)
            columns[f"{b}_stamp_utc"] = pa.array(stamps, utc)
            columns[f"{b}_win_odds"] = pa.array(odds, pa.float32())
            columns[f"{b}_avail_utc"] = pa.array(stamps, utc)
            columns[f"has_{b}"] = pa.array([0 if o is None else 1 for o in odds], pa.int8())
            path = frame_file(data, b, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), path)


def run_check(data: Path) -> None:
    """The year-pack check over an empty raw/jrdb: its (empty) excluded-field list written."""
    raw = data / "raw" / "jrdb"
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / "manifest.json").exists():
        (raw / "manifest.json").write_text('{"files": [], "missing": []}', encoding="utf-8")
    yearpack.check()


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.stand_in(monkeypatch, set())
    for fam in FAMILIES:  # every family covers the synthetic years
        monkeypatch.setitem(jrdb.COVERAGE, fam, date(1999, 1, 1))
    write_blocks(root, RUNNERS)
    run_check(root)
    return root


# ------------------------------------------------------------------------------------------------
# Expected values, from the fixture and first principles
# ------------------------------------------------------------------------------------------------


def decision_at(r: Runner, decision: str) -> datetime:
    return r.starter.post_utc - timedelta(minutes=MINUTES[decision])


def row_index(runners: tuple[Runner, ...]) -> dict[tuple[str, str], int]:
    out = {}
    for year in {r.starter.day.year for r in runners}:
        order = syn.spine_order(r.starter for r in runners if r.starter.day.year == year)
        out |= {s.key: i for i, s in enumerate(order)}
    return out


ROW = row_index(RUNNERS)


def item(r: Runner, column: str, decision: str) -> tuple[object, str | None]:
    """A JRDB item at the decision time: (value, None) or (None, reason)."""
    fam = family_of(column)
    if getattr(r, fam) is None:
        return None, NOT_PUBLISHED
    if avail_of(r, fam) > decision_at(r, decision):
        return None, NOT_YET
    value = value_of(r, column, ROW[r.starter.key])
    return (None, NOT_PUBLISHED) if value is None else (value, None)


def eligible_odds(r: Runner, decision: str) -> tuple[str, float] | None:
    """(cp, odds) of the board row with the latest avail at or before the decision time; one
    avail on several rows goes to the later checkpoint in CHECKPOINTS order."""
    at = decision_at(r, decision)
    found = [(board_avail(r, cp), cp) for cp in CHECKPOINTS if board_avail(r, cp) is not None]
    found = [(a, CHECKPOINTS.index(cp), cp) for a, cp in found if a <= at]
    if not found:
        return None
    cp = max(found)[2]
    return cp, float(board_odds(r, cp))


def code_text(value: object) -> str:
    return value if isinstance(value, str) else str(int(value))


def rank_gaps(index: str, decision: str, year: int) -> dict[tuple[str, str], float]:
    """Per runner of the year with both values (outside R4, whose boards mix), index rank
    (1 = highest) minus price rank (1 = lowest odds) within its race."""
    out: dict[tuple[str, str], float] = {}
    for race in {r.starter.race_id for r in RUNNERS if r.starter.day.year == year} - {R4}:
        both = []
        for r in (r for r in RUNNERS if r.starter.race_id == race):
            value, _ = item(r, index, decision)
            odds = eligible_odds(r, decision)
            if value is not None and odds is not None:
                both.append((r.starter.key, float(value), odds[1]))
        values, prices = [b[1] for b in both], [b[2] for b in both]
        assert len(set(values)) == len(values) and len(set(prices)) == len(prices), race
        for key, value, price in both:
            out[key] = float(sum(v > value for v in values) - sum(p < price for p in prices))
    return out


def is_string_type(t: pa.DataType) -> bool:
    if pa.types.is_dictionary(t):
        t = t.value_type
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def is_number_type(t: pa.DataType) -> bool:
    return pa.types.is_floating(t) or pa.types.is_integer(t)


def store_table(data: Path, decision: str, year: int) -> pa.Table:
    return pq.read_table(syn.store_path(data, NAME, decision, year))


def rows_of(data: Path, decision: str, year: int) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, NAME, decision, year))


def assert_missing(row: dict, name: str, reason: str, where: object) -> None:
    assert syn.isnull(row[name]), (where, name, row[name])
    assert row[f"{name}__reason"] == reason, (where, name, row[f"{name}__reason"])


def assert_present(row: dict, name: str, where: object) -> None:
    assert not syn.isnull(row[name]), (where, name, row[f"{name}__reason"])
    assert syn.isnull(row[f"{name}__reason"]), (where, name, row[f"{name}__reason"])


def by_race(race: str) -> list[Runner]:
    return [r for r in RUNNERS if r.starter.race_id == race]


# ------------------------------------------------------------------------------------------------
# Declarations
# ------------------------------------------------------------------------------------------------


def test_the_concept_is_registered_with_explicit_disjoint_index_and_code_lists() -> None:
    concept = default_registry().concept(NAME)
    names = {f.name for f in concept.features}
    assert isinstance(jrdb.INDICES, tuple) and isinstance(jrdb.CODES, tuple)
    assert set(jrdb.INDICES).isdisjoint(jrdb.CODES)
    assert REQUIRED_INDICES <= set(jrdb.INDICES)
    assert REQUIRED_CODES <= set(jrdb.CODES)
    assert REQUIRED_GROUPS <= set(jrdb.KKA_GROUPS)
    kka = {
        f"jrdb_kka_{g}_{s}" for g in jrdb.KKA_GROUPS for s in ("starts", "win_rate", "top3_rate")
    }
    assert {*jrdb.INDICES, *jrdb.CODES, *kka, PRINTED, RATIO, *RANK_GAPS.values()} <= names
    for column in KNOWN_CODE_FIELDS:  # a code field is a code or nothing, never an index
        assert column not in jrdb.INDICES, column
        assert column in jrdb.CODES or column not in names, column


# ------------------------------------------------------------------------------------------------
# The build: every index, code and KKA count, both decision times, both years
# ------------------------------------------------------------------------------------------------


def test_indices_codes_kka_and_printed_follow_availability_at_both_decision_times(
    data: Path,
) -> None:
    for decision in DECISIONS:
        for year in (2003, 2004):
            build_concept(NAME, decision, year)
            rows = rows_of(data, decision, year)
            runners = [r for r in RUNNERS if r.starter.day.year == year]
            assert set(rows) == {r.starter.key for r in runners}, (decision, year)
            for r in runners:
                row, where = rows[r.starter.key], (decision, r.starter.key)
                for column in (*jrdb.INDICES, *jrdb.CODES):
                    value, reason = item(r, column, decision)
                    if reason is not None:
                        assert_missing(row, column, reason, where)
                    elif column in jrdb.CODES:
                        assert row[column] == code_text(value), (where, column, row[column])
                    else:
                        assert float(row[column]) == pytest.approx(value), (where, column)
                    assert syn.isnull(row[f"{column}__reason"]) == (reason is None), where
                for g in jrdb.KKA_GROUPS:
                    counts = [item(r, f"jrdb_kka_{g}_{p}", decision) for p in PLACES]
                    reasons = {why for _, why in counts if why is not None}
                    for suffix in ("starts", "win_rate", "top3_rate"):
                        name = f"jrdb_kka_{g}_{suffix}"
                        if reasons:
                            assert len(reasons) == 1, (where, name, reasons)
                            assert_missing(row, name, next(iter(reasons)), where)
                            continue
                        assert_present(row, name, where)
                        if suffix == "starts":
                            assert float(row[name]) == sum(v for v, _ in counts), (where, name)
                        else:
                            assert 0.0 <= float(row[name]) <= 1.0, (where, name, row[name])
                if r.kyi is None:
                    assert float(row[PRINTED]) == 0.0, where
                    assert syn.isnull(row[f"{PRINTED}__reason"]), where
                elif avail_of(r, "kyi") <= decision_at(r, decision):
                    assert float(row[PRINTED]) == 1.0, where
                    assert syn.isnull(row[f"{PRINTED}__reason"]), where


def test_kyi_published_after_the_decision_is_not_yet_available_at_t10_only(data: Path) -> None:
    late = by_race(R2)[1].starter.key
    for decision, present in (("T-3", True), ("T-10", False)):
        build_concept(NAME, decision, 2004)
        row = rows_of(data, decision, 2004)[late]
        for column in ("jrdb_kyi_idm", "jrdb_kyi_running_style", RATIO):
            if present:
                assert_present(row, column, (decision, column))
            else:
                assert_missing(row, column, NOT_YET, (decision, column))
        assert_present(row, "jrdb_cyb_workout_index", decision)  # CYB on time either way


def test_a_family_that_did_not_print_the_runner_is_not_published_the_others_stay(
    data: Path,
) -> None:
    build_concept(NAME, "T-3", 2004)
    rows = rows_of(data, "T-3", 2004)
    no_kyi, no_cyb = by_race(R2)[0].starter.key, by_race(R2)[2].starter.key
    for column in ("jrdb_kyi_idm", "jrdb_kyi_pace_forecast", RATIO, *RANK_GAPS.values()):
        assert_missing(rows[no_kyi], column, NOT_PUBLISHED, column)
    assert float(rows[no_kyi][PRINTED]) == 0.0
    assert_present(rows[no_kyi], "jrdb_cyb_fitness_index", "cyb")
    for column in ("jrdb_cyb_workout_index", "jrdb_cyb_fitness_change"):
        assert_missing(rows[no_cyb], column, NOT_PUBLISHED, column)
    assert_present(rows[no_cyb], "jrdb_kyi_idm", "kyi")
    assert_missing(rows[no_cyb], RATIO, NOT_PUBLISHED, "blank base odds")


def test_a_missing_item_before_the_familys_coverage_is_source_not_yet_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = (tmp_path / "cov").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.stand_in(monkeypatch, set())
    for fam in FAMILIES:
        monkeypatch.setitem(jrdb.COVERAGE, fam, date(1999, 1, 1))
    monkeypatch.setitem(jrdb.COVERAGE, "kka", date(2004, 5, 2))  # KKA starts the day after SAT
    runners = tuple(
        Runner(
            r.starter,
            kyi=r.kyi,
            cyb=r.cyb,
            kka=None if r.starter.day == SAT else r.kka,
            avail=r.avail,
            board=r.board,
            board_avail=r.board_avail,
        )  # fmt: skip
        for r in RUNNERS
    )
    write_blocks(root, runners)
    run_check(root)

    build_concept(NAME, "T-10", 2004)

    rows = rows_of(root, "T-10", 2004)
    assert set(rows) == {r.starter.key for r in runners if r.starter.day.year == 2004}
    for r in (r for r in runners if r.starter.day.year == 2004):
        name = "jrdb_kka_jra_win_rate"
        if r.starter.day == SAT:
            assert_missing(rows[r.starter.key], name, NOT_EXISTING, r.starter.key)
        elif r.kka is None:
            assert_missing(rows[r.starter.key], name, NOT_PUBLISHED, r.starter.key)
        else:
            assert_present(rows[r.starter.key], name, r.starter.key)


# ------------------------------------------------------------------------------------------------
# DoD 3: no ordinal reading of a code field
# ------------------------------------------------------------------------------------------------


def test_every_code_is_stored_as_a_string_and_every_other_feature_as_a_number(data: Path) -> None:
    for decision in DECISIONS:
        build_concept(NAME, decision, 2004)
        table = store_table(data, decision, 2004)
        for f in default_registry().concept(NAME).features:
            kind = table.schema.field(f.name).type
            if f.name in jrdb.CODES:
                assert is_string_type(kind), (f.name, kind)
            else:
                assert is_number_type(kind), (f.name, kind)
        rows = syn.by_key(table.to_pandas())
        for i, r in enumerate(by_race(R1)):
            row = rows[r.starter.key]
            assert row["jrdb_kyi_running_style"] == f"{R1_STYLE[i]:.0f}", (decision, i)
            assert row["jrdb_kyi_pace_forecast"] == R1_PACE[i], (decision, i)
            if R1_FARM[i] is None:
                assert_missing(row, "jrdb_kyi_grazing_farm_rank", NOT_PUBLISHED, i)
            else:
                assert row["jrdb_kyi_grazing_farm_rank"] == R1_FARM[i], (decision, i)


# ------------------------------------------------------------------------------------------------
# KKA: shrunk rates plus exposure, no future leakage
# ------------------------------------------------------------------------------------------------


def test_kka_rates_start_at_the_population_mean_and_move_toward_the_raw_rate(data: Path) -> None:
    build_concept(NAME, "T-10", 2004)
    rows = rows_of(data, "T-10", 2004)
    race = by_race(R3)
    for suffix in ("win_rate", "top3_rate"):
        name = f"jrdb_kka_jra_{suffix}"
        rate = [float(rows[r.starter.key][name]) for r in race[:8]]
        for r in race[:8]:
            assert_present(rows[r.starter.key], name, (name, r.starter.key))
        prior = rate[0]
        assert 0.0 < prior < 1.0 and rate[1] == pytest.approx(prior), (name, rate)
        ones, zeros = rate[2:5], rate[5:8]  # exposure 3, 30, 300 at raw rate 1, then raw rate 0
        assert prior < ones[0] < ones[1] < ones[2] <= 1.0, (name, rate)
        assert prior > zeros[0] > zeros[1] > zeros[2] >= 0.0, (name, rate)
        assert_missing(rows[race[8].starter.key], name, NOT_PUBLISHED, name)
    starts = [float(rows[r.starter.key]["jrdb_kka_jra_starts"]) for r in race[:8]]
    assert starts == [0.0, 0.0, 3.0, 30.0, 300.0, 3.0, 30.0, 300.0]


def test_a_later_race_days_kka_never_changes_an_earlier_row(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_concept(NAME, "T-10", 2004)
    earlier = {k: v for k, v in rows_of(data, "T-10", 2004).items() if syn.day_of_key(k) < NEXT_SAT}
    assert earlier

    heavy = {f"jrdb_kka_{g}_1st": 900.0 for g in jrdb.KKA_GROUPS}
    heavy |= {f"jrdb_kka_{g}_{p}": 0.0 for g in jrdb.KKA_GROUPS for p in PLACES[1:]}
    runners = tuple(
        Runner(
            r.starter,
            kyi=r.kyi,
            cyb=r.cyb,
            kka=heavy,
            avail=r.avail,
            board=r.board,
            board_avail=r.board_avail,
        )
        if r.starter.day == NEXT_SAT
        else r  # fmt: skip
        for r in RUNNERS
    )
    write_blocks(data, runners)
    build_concept(NAME, "T-10", 2004)

    again = rows_of(data, "T-10", 2004)
    for key, row in earlier.items():
        for name, value in row.items():
            same = (syn.isnull(value) and syn.isnull(again[key][name])) or value == again[key][name]
            assert same, (key, name, value, again[key][name])


# ------------------------------------------------------------------------------------------------
# Market-relative: the latest eligible board by avail, index rank against price rank
# ------------------------------------------------------------------------------------------------


def test_base_odds_ratio_uses_the_latest_board_eligible_at_each_decision_time(data: Path) -> None:
    expected_cp = {  # worked out by hand from the fixture's board stamps
        ("T-3", R1): "t6",
        ("T-10", R1): "t11",
        ("T-3", R2): "t11",  # t6 stamped at post - 2 min, after T-3
        ("T-10", R2): "t20",  # t11 stamped at post - 9 min, after T-10
    }
    for decision in DECISIONS:
        build_concept(NAME, decision, 2004)
        rows = rows_of(data, decision, 2004)
        for r in (r for r in RUNNERS if r.starter.day.year == 2004):
            row, where = rows[r.starter.key], (decision, r.starter.key)
            base, why = item(r, BASE, decision)
            odds = eligible_odds(r, decision)
            if (decision, r.starter.race_id) in expected_cp and odds is not None:
                assert odds[0] == expected_cp[(decision, r.starter.race_id)], where
            if why is not None:
                assert_missing(row, RATIO, why, where)
            elif odds is None:
                assert_missing(row, RATIO, NOT_YET, where)
            else:
                want = math.log(base / odds[1])
                assert float(row[RATIO]) == pytest.approx(want, rel=1e-6, abs=1e-6), (where, odds)
                assert syn.isnull(row[f"{RATIO}__reason"]), where
    # R4's second runner has no t6 row: at T-3 it takes its t11 price
    build_concept(NAME, "T-3", 2004)
    r = by_race(R4)[1]
    got = float(rows_of(data, "T-3", 2004)[r.starter.key][RATIO])
    assert got == pytest.approx(math.log(7.0 / 5.25), rel=1e-6, abs=1e-6)  # base 7.0, t11 5.25


def test_a_grid_checkpoint_board_prices_the_ratio_and_the_rank_gap(data: Path) -> None:
    """R5, by hand: t4 is each runner's latest eligible board at T-3 and t15 at T-10 (t10 is
    stamped after T-10 and t11 is absent); idm ranks (3, 2, 4, 1), total ranks (3, 4, 1, 2), t4
    price ranks (3, 1, 4, 2), t15 price ranks (2, 4, 1, 3)."""
    hand = {
        "T-3": (
            "t4",
            R5_T4,
            {"jrdb_kyi_idm": (0, 1, 0, -1), "jrdb_kyi_total_index": (0, 3, -3, 0)},
        ),
        "T-10": (
            "t15",
            R5_T15,
            {"jrdb_kyi_idm": (1, -2, 3, -2), "jrdb_kyi_total_index": (1, 0, 0, -1)},
        ),
    }
    for decision, (cp, odds, gaps) in hand.items():
        build_concept(NAME, decision, 2004)
        rows = rows_of(data, decision, 2004)
        for i, r in enumerate(by_race(R5)):
            row, where = rows[r.starter.key], (decision, i)
            assert eligible_odds(r, decision) == (cp, odds[i]), where
            want = math.log(R5_BASE[i] / odds[i])
            assert float(row[RATIO]) == pytest.approx(want, rel=1e-6, abs=1e-6), (where, row[RATIO])
            for index, gap in RANK_GAPS.items():
                assert float(row[gap]) == gaps[index][i], (where, gap, row[gap])


def test_an_avail_tie_goes_to_the_later_checkpoint_in_grid_order_not_the_string_max(
    data: Path,
) -> None:
    hand = {  # R6, by hand: (decision, runner) -> (cp, odds); the string max in each comment
        ("T-3", 0): ("t4", 4.5),  # t5 and t4 at post - 4 ("t5" > "t4", odds 8.0)
        ("T-10", 0): ("t10", 6.0),  # t15 and t10 at post - 12 ("t15", odds 4.0)
        ("T-3", 1): ("eve", 11.0),  # open and eve the evening before ("open", odds 9.0)
        ("T-10", 1): ("eve", 11.0),
        ("T-3", 2): ("t6", 6.5),  # its generic t6, (2 + 1.5 * 3) * 1.00, after the tie
        ("T-10", 2): ("t15", 14.0),  # t20 and t15 at post - 16 ("t20", odds 13.0)
    }
    race = by_race(R6)
    for decision in DECISIONS:
        build_concept(NAME, decision, 2004)
        rows = rows_of(data, decision, 2004)
        for i, r in enumerate(race):
            cp, odds = hand[(decision, i)]
            assert eligible_odds(r, decision) == (cp, odds), (decision, i)
            want = math.log(R6_BASE[i] / odds)
            got = float(rows[r.starter.key][RATIO])
            assert got == pytest.approx(want, rel=1e-6, abs=1e-6), (decision, i, cp, got)


def test_index_rank_minus_price_rank_within_the_race(data: Path) -> None:
    hand = {  # R1, worked out by hand: idm over the five runners with an idm, total over all six
        ("T-3", "jrdb_kyi_idm"): (0, 1, -1, 1, -1, None),
        ("T-10", "jrdb_kyi_idm"): (-1, 2, -1, 0, 0, None),
        ("T-3", "jrdb_kyi_total_index"): (1, -1, 0, 0, 0, 0),
        ("T-10", "jrdb_kyi_total_index"): (0, 0, 0, -1, 1, 0),
    }
    for decision in DECISIONS:
        build_concept(NAME, decision, 2004)
        rows = rows_of(data, decision, 2004)
        for index, gap in RANK_GAPS.items():
            for i, r in enumerate(by_race(R1)):
                want = hand[(decision, index)][i]
                if want is None:
                    assert_missing(rows[r.starter.key], gap, NOT_PUBLISHED, (decision, gap, i))
                else:
                    assert float(rows[r.starter.key][gap]) == want, (decision, gap, i)
            expected = rank_gaps(index, decision, 2004)
            assert expected, (decision, index)
            for key, want in expected.items():
                assert float(rows[key][gap]) == want, (decision, gap, key)
            for r in (r for r in RUNNERS if r.starter.day.year == 2004):
                if r.starter.race_id != R4 and r.starter.key not in expected:
                    assert syn.isnull(rows[r.starter.key][gap]), (decision, gap, r.starter.key)


# ------------------------------------------------------------------------------------------------
# The year-pack check's excluded fields are never built as values
# ------------------------------------------------------------------------------------------------


def _kyi_pack_with_revised_idm(data: Path) -> None:
    """A KYI year pack and a real-time day file of 2025-01-05 whose idm differs on one row."""
    layout = [("venue_code", 2, "skip"), ("year", 2, "skip"), ("kai", 1, "skip")]
    layout += [("nichi", 1, "skip"), ("race_no", 2, "skip"), ("horse_no", 2, "num")]
    layout += [("idm", 5, "num"), ("running_style", 1, "num"), ("eol", 2, "skip")]
    lines, pos = ["name,start,length,kind,added,label"], 1
    for name, length, kind in layout:
        lines.append(f"{name},{pos},{length},{kind},2000-01-01,{name}")
        pos += length
    spec = data / "jrdb" / "specs" / "kyi.csv"
    spec.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def body(idm_first: str) -> bytes:
        recs = [f"0525151101{idm_first:>5}1", "0525151102 52.52"]
        return b"".join(r.encode("ascii") + b"\r\n" for r in recs)

    raw = data / "raw" / "jrdb"
    (raw / "KYI").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / "KYI" / "KYI_2025.zip", "w") as z:
        z.writestr("KYI250105.txt", body("48"))
    with zipfile.ZipFile(raw / "KYI" / "KYI250105.zip", "w") as z:
        z.writestr("KYI250105.txt", body("47.5"))
    files = [
        {"file": "KYI/KYI_2025.zip", "fetched_utc": "2026-11-20T03:00:00+00:00"},
        {"file": "KYI/KYI250105.zip", "fetched_utc": "2025-01-04T11:00:00+00:00"},
    ]
    (raw / "manifest.json").write_text(json.dumps({"files": files, "missing": []}), "utf-8")


def test_a_field_the_year_pack_check_excludes_is_never_built_as_a_value(data: Path) -> None:
    _kyi_pack_with_revised_idm(data)
    result = yearpack.check()
    fields = json.loads(Path(result.excluded).read_text(encoding="utf-8"))["fields"]
    assert {(e["family"], e["field"]) for e in fields} == {("KYI", "idm")}

    build_concept(NAME, "T-3", 2004)

    table = store_table(data, "T-3", 2004)
    for name in ("jrdb_kyi_idm", RANK_GAPS["jrdb_kyi_idm"]):
        if name in table.column_names:
            assert table.column(name).null_count == table.num_rows, name
    total = table.column("jrdb_kyi_total_index")
    assert total.null_count < table.num_rows  # the fields not excluded are still built
