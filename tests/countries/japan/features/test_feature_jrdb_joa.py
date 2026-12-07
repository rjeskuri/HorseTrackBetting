"""Ticket #1225: the JRDB JOA feature concept `jrdb_joa` (docs/feature-spec.md 1.1, 1.2, 1.3, 2.7).

Contract pinned here (the coder follows it), module
`horsetrack.countries.japan.features.jrdb_joa`, its `CONCEPT` (name "jrdb_joa") registered in
`registry.default_registry()` beside `jrdb` and built through
`store.build_concept("jrdb_joa", decision, year)`:

- Inputs: the spine, the frame block `jrdb_joa` (with `jrdb_joa_avail_utc`, `has_jrdb_joa`), the
  `board_<cp>` blocks of `frame.checkpoints.CHECKPOINTS` and the year-pack check's excluded-field
  list. No other JRDB block is read.
- `INDICES` (numbers, the BB marks among them: spec 2.7) and `CODES` (`ls_eval`, `em`: native
  categorical strings, a code read as 1.0 is "1"): two explicit, disjoint tuples; each is a feature
  named as its frame column. A printed 0 is a value.
- The other features: `jrdb_joa_printed`, `jrdb_joa_base_odds_log_ratio`,
  `jrdb_joa_ls_index_rank_gap`, `jrdb_joa_cid_rank_gap`. The raw base odds, place odds and the
  horse name are not features.
- An item counts only where `jrdb_joa_avail_utc` is at or before post_utc minus 3 or 10 minutes
  (00:00 JST of the race day without a post time). A missing item's reason, first match: field
  excluded by the year-pack check, or column missing from the block: `build_failure`; race day
  before 2003-10-04: `source_not_yet_existing`; runner not printed: `not_published`; printed after
  the decision: `not_yet_available`; blank: `not_published`.
- `jrdb_joa_printed`: 1 printed and available, 0 not printed (from 2003-10-04); missing
  `not_yet_available` when printed late, `source_not_yet_existing` before coverage.
- Ratio: ln(base odds / win odds of the runner's board row with the latest avail at or before the
  decision, positive odds only). Base odds missing: the item's reason; base odds not positive:
  `not_published`; no eligible board: `not_yet_available`.
- Rank gaps: the index's rank in the race (1 = highest) minus the price rank (1 = lowest eligible
  odds), over the race's runners with both, ties taking the lowest rank. Index missing: its reason;
  no eligible board: `not_yet_available`.

Every value here is synthetic (D21), under tmp_path with HORSETRACK_DATA_DIR pointing there; column
names are those of docs/specs/frame-dictionary.md. Expected values are worked out from the fixture,
by hand or from first principles, never by calling the code under test.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.frame.checkpoints import CHECKPOINTS

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import jrdb_joa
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
NAME = "jrdb_joa"
BLOCK = "jrdb_joa"
AVAIL = "jrdb_joa_avail_utc"
HAS = "has_jrdb_joa"
HORSE_NAME = "jrdb_joa_horse_name"
BASE = "jrdb_joa_base_odds"
BASE_PLACE = "jrdb_joa_base_place_odds"
LS = "jrdb_joa_ls_index"
CID = "jrdb_joa_cid"
LS_EVAL = "jrdb_joa_ls_eval"
EM = "jrdb_joa_em"
MARKS = ("jrdb_joa_stable_bb_mark", "jrdb_joa_jockey_bb_mark")
INDICES = (
    "jrdb_joa_cid_training_score",
    "jrdb_joa_cid_stable_score",
    "jrdb_joa_cid_score",
    CID,
    LS,
    MARKS[0],
    "jrdb_joa_stable_bb_win_return",
    "jrdb_joa_stable_bb_top2_rate",
    MARKS[1],
    "jrdb_joa_jockey_bb_win_return",
    "jrdb_joa_jockey_bb_top2_rate",
)
CODES = (LS_EVAL, EM)
PRINTED = "jrdb_joa_printed"
RATIO = "jrdb_joa_base_odds_log_ratio"
LS_GAP = "jrdb_joa_ls_index_rank_gap"
CID_GAP = "jrdb_joa_cid_rank_gap"
GAPS = (LS_GAP, CID_GAP)

FIRST_DAY = date(2003, 10, 4)  # docs/feature-spec.md 2.7
CP_FACTOR = {"eve": 1.30, "morning": 1.25, "t60": 1.20, "t30": 1.15, "t20": 1.10}
CP_FACTOR |= {"t11": 1.05, "t6": 1.00}
CP_MINUTES = {"t60": 60, "t30": 30, "t20": 20, "t11": 11, "t6": 6}
CP_MINUTES |= {f"t{k}": k for k in (55, 50, 45, 40, 35, 25, 15, 10, 5, 4, 3, 2, 1)}  # #1199 grid
NOT_PUBLISHED = "not_published"
NOT_YET = "not_yet_available"
NOT_EXISTING = "source_not_yet_existing"
BROKEN = "build_failure"


# ------------------------------------------------------------------------------------------------
# The synthetic runners
# ------------------------------------------------------------------------------------------------


@dataclass
class Runner:
    """A spine row: `joa` overrides the generic JOA values (None value: blank; `joa` None: not
    printed); `avail` an offset from post_utc (default 00:00 JST of the race day); `board` per
    checkpoint the win odds (None: no row; a checkpoint it leaves out has the generic odds of
    CP_FACTOR, and no row where CP_FACTOR has none), `board_avail` per checkpoint an offset from
    post_utc (needed for 'open'); `no_post`: the spine has no post time."""

    starter: Starter
    n: int
    joa: dict | None = field(default_factory=dict)
    avail: timedelta | None = None
    board: dict[str, float | None] = field(default_factory=dict)
    board_avail: dict[str, timedelta] = field(default_factory=dict)
    no_post: bool = False


def runner(race: str, n: int, horse_no: int, post: str, **kw) -> Runner:
    return Runner(Starter(race, f"2002100{n:03d}", horse_no, post), n, **kw)


R_PRE = "jra:2003-09-28:NAK:11"  # the week before JOA's first race day
R_FIRST = "jra:2003-10-04:HSN:11"  # JOA's first race day
R1 = "jra:2004-05-01:TOK:11"  # the rank race
R2 = "jra:2004-05-01:TOK:01"  # availability edges; t6 stamped after T-3, t11 after T-10
R_NOPOST = "jra:2004-05-02:KYO:05"
R_2005 = "jra:2005-05-07:TOK:01"  # a year without a single printed code
R_GRID = "jra:2004-05-02:KYO:09"  # grid boards: t4 the latest at T-3, t15 at T-10 (no t11 row)

R1_LS = (8.0, 12.5, 10.0, 6.0, 9.0, None)
R1_CID = (14.0, 11.0, 11.0, 9.0, 7.0, 12.0)  # the second and third tie
R1_BASE = (2.4, 3.0, 6.0, 9.0, 15.0, 5.0)
R1_T6 = (2.0, 3.5, 5.0, 8.0, 20.0, 4.0)
R1_T11 = (3.5, 2.0, 5.0, 20.0, 8.0, 4.5)
R1_EVAL = ("A", "B", "C", None, "A", "C")
R1_EM = (None, "1", None, None, "1", None)
LATE = {"t6": timedelta(minutes=-2), "t11": timedelta(minutes=-9)}
NO_BOARD = dict.fromkeys(CHECKPOINTS, None)
G_LS = (11.0, 7.0, 15.0, 9.0)
G_CID = (20.0, 26.0, 18.0, 26.0)  # the second and fourth tie
G_BASE = (6.0, 9.0, 4.0, 10.0)
G_T4 = (3.0, 7.5, 2.2, 12.0)  # stamped post - 3.5 min: after the generic t6 (post - 5.5)
G_T15 = (8.0, 2.8, 15.0, 4.4)  # post - 14.5 min: the latest before T-10 once t11 is absent

RUNNERS = (
    runner(R_PRE, 1, 1, "15:35", joa=None),
    runner(R_PRE, 2, 2, "15:35", joa={LS: None, EM: None}),
    runner(R_FIRST, 3, 1, "15:35", joa=None),
    runner(R_FIRST, 4, 2, "15:35", joa={EM: "1"}),
    runner(R_FIRST, 5, 3, "15:35", joa={LS: None, EM: None}),
    *(
        runner(
            R1,
            10 + i,
            i + 1,
            "15:40",
            joa={
                LS: R1_LS[i],
                CID: R1_CID[i],
                BASE: R1_BASE[i],
                LS_EVAL: R1_EVAL[i],
                EM: R1_EM[i],
            },
            board={"t6": R1_T6[i], "t11": R1_T11[i]},
        )
        for i in range(6)
    ),
    runner(R2, 21, 1, "10:05", joa=None, board_avail=LATE),
    # printed between T-10 and T-3, one item blank
    runner(R2, 22, 2, "10:05", joa={EM: None}, avail=timedelta(minutes=-5), board_avail=LATE),
    # printed exactly at T-10; its t20 odds are not positive
    runner(R2, 23, 3, "10:05", avail=timedelta(minutes=-10), board={"t20": 0.0}, board_avail=LATE),
    # printed exactly at T-3; a mark of 0
    runner(
        R2,
        24,
        4,
        "10:05",
        joa={MARKS[0]: 0.0, MARKS[1]: None},
        avail=timedelta(minutes=-3),
        board_avail=LATE,
    ),
    runner(R2, 25, 5, "10:05", joa={BASE: None}, board_avail=LATE),
    runner(R2, 26, 6, "10:05", joa={BASE: 0.0}, board_avail=LATE),
    runner(R2, 27, 7, "10:05", joa={BASE: -1.5}, board_avail=LATE),
    runner(R2, 28, 8, "10:05", board=NO_BOARD),
    runner(R_NOPOST, 31, 1, "12:00", joa={BASE: 7.0}, no_post=True),
    *(
        runner(
            R_GRID,
            51 + i,
            i + 1,
            "14:35",
            joa={LS: G_LS[i], CID: G_CID[i], BASE: G_BASE[i]},
            board={"t4": G_T4[i], "t15": G_T15[i], "t11": None},
        )
        for i in range(4)
    ),
    runner(R_2005, 41, 1, "12:00", joa=None),
)
YEARS = (2003, 2004, 2005)


def generic(column: str, r: Runner) -> object:
    if column == LS_EVAL:
        return "ABC"[r.n % 3]
    if column == EM:
        return "1"
    if column == HORSE_NAME:
        return f"synthetic {r.n}"
    if column in MARKS:
        return float(1 + (r.n + MARKS.index(column)) % 5)
    if column in (BASE, BASE_PLACE):
        return 2.0 + 2.5 * r.starter.horse_no + (0.5 if column == BASE_PLACE else 0.0)
    return 100.0 * (1 + INDICES.index(column)) + r.n + 0.5


def value_of(r: Runner, column: str) -> object:
    if r.joa is None:
        return None
    return r.joa[column] if column in r.joa else generic(column, r)


def midnight(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), TOKYO).astimezone(timezone.utc)


def avail_of(r: Runner) -> datetime | None:
    if r.joa is None:
        return None
    return midnight(r.starter.day) if r.avail is None else r.starter.post_utc + r.avail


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


def write_blocks(data: Path, drop: Collection[str] = ()) -> None:
    """The spine and, per year, the jrdb_joa block (without the columns in `drop`) and the board
    blocks, one row per spine row in the spine's order. In 2003 `em` is written as a number."""
    syn.write_frame(data, [r.starter for r in RUNNERS])
    utc = pa.timestamp("us", tz="UTC")
    for year in YEARS:
        by_key = {r.starter.key: r for r in RUNNERS if r.starter.day.year == year}
        rows = [by_key[s.key] for s in syn.spine_order(r.starter for r in by_key.values())]

        spine = syn.frame_path(data, "runners", "spine", f"{year}.parquet")
        table = pq.read_table(spine)
        posts = [None if r.no_post else r.starter.post_utc for r in rows]
        at = table.schema.get_field_index("post_utc")
        pq.write_table(table.set_column(at, "post_utc", pa.array(posts, utc)), spine)

        keys = {
            "race_id": pa.array([r.starter.race_id for r in rows], pa.string()),
            "horse_id": pa.array([r.starter.horse_id for r in rows], pa.string()),
        }
        columns = dict(keys)
        for name in (HORSE_NAME, BASE, BASE_PLACE, *INDICES, *CODES):
            if name in drop:
                continue
            values = [value_of(r, name) for r in rows]
            if name == EM and year == 2003:
                values = [None if v is None else float(v) for v in values]
                columns[name] = pa.array(values, pa.float64())
            else:
                text = name in (HORSE_NAME, *CODES)
                columns[name] = pa.array(values, pa.string() if text else pa.float64())
        columns[AVAIL] = pa.array([avail_of(r) for r in rows], utc)
        columns[HAS] = pa.array([0 if r.joa is None else 1 for r in rows], pa.int8())
        path = syn.frame_path(data, "runners", BLOCK, f"{year}.parquet")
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
            path = syn.frame_path(data, "runners", b, f"{year}.parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), path)


def write_excluded(*pairs: tuple[str, str]) -> None:
    """The year-pack check's excluded-field list, in the format `jrdb.yearpack` documents."""
    path = yearpack.excluded_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [{"family": fam, "field": name} for fam, name in pairs]
    path.write_text(json.dumps({"fields": fields}), encoding="utf-8")


@pytest.fixture
def bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic blocks, without an excluded-field list."""
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.stand_in(monkeypatch, set())
    write_blocks(root)
    return root


@pytest.fixture
def data(bare: Path) -> Path:
    write_excluded()
    return bare


# ------------------------------------------------------------------------------------------------
# Expected values, from the fixture and first principles
# ------------------------------------------------------------------------------------------------


def decision_at(r: Runner, decision: str) -> datetime:
    if r.no_post:
        return midnight(r.starter.day)
    return r.starter.post_utc - timedelta(minutes=MINUTES[decision])


def known(r: Runner, decision: str) -> bool:
    return r.joa is not None and avail_of(r) <= decision_at(r, decision)


def item(r: Runner, column: str, decision: str) -> tuple[object, str | None]:
    """A JOA item at the decision time: (value, None) or (None, reason)."""
    if known(r, decision) and value_of(r, column) is not None:
        return value_of(r, column), None
    if r.starter.day < FIRST_DAY:
        return None, NOT_EXISTING
    if r.joa is None:
        return None, NOT_PUBLISHED
    return None, NOT_PUBLISHED if known(r, decision) else NOT_YET


def eligible_odds(r: Runner, decision: str) -> tuple[str, float] | None:
    """(cp, odds) of the positive board row with the latest avail at or before the decision; one
    avail on several rows goes to the later checkpoint in CHECKPOINTS order."""
    at = decision_at(r, decision)
    found = [
        (board_avail(r, cp), CHECKPOINTS.index(cp), cp)
        for cp in CHECKPOINTS
        if (board_odds(r, cp) or 0.0) > 0 and board_avail(r, cp) <= at
    ]
    if not found:
        return None
    cp = max(found)[2]
    return cp, float(board_odds(r, cp))


def rows_of(data: Path, decision: str, year: int) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, NAME, decision, year))


def by_n(n: int) -> Runner:
    return next(r for r in RUNNERS if r.n == n)


def built(data: Path, decision: str) -> dict[int, dict]:
    """Every year built at `decision`; the store rows by runner number."""
    out: dict[int, dict] = {}
    for year in YEARS:
        build_concept(NAME, decision, year)
        rows = rows_of(data, decision, year)
        runners = [r for r in RUNNERS if r.starter.day.year == year]
        assert set(rows) == {r.starter.key for r in runners}, (decision, year)
        out |= {r.n: rows[r.starter.key] for r in runners}
    return out


def assert_missing(row: dict, name: str, reason: str, where: object) -> None:
    assert syn.isnull(row[name]), (where, name, row[name])
    assert row[f"{name}__reason"] == reason, (where, name, row[f"{name}__reason"])


def assert_value(row: dict, name: str, want: object, where: object) -> None:
    assert not syn.isnull(row[name]), (where, name, row[f"{name}__reason"])
    assert syn.isnull(row[f"{name}__reason"]), (where, name, row[f"{name}__reason"])
    if isinstance(want, str):
        assert row[name] == want, (where, name, row[name], want)
    else:
        assert float(row[name]) == pytest.approx(want, rel=1e-6, abs=1e-6), (where, name)


def is_string_type(t: pa.DataType) -> bool:
    if pa.types.is_dictionary(t):
        t = t.value_type
    return pa.types.is_string(t) or pa.types.is_large_string(t)


# ------------------------------------------------------------------------------------------------
# Declarations
# ------------------------------------------------------------------------------------------------


def test_the_concept_is_registered_beside_jrdb_with_explicit_disjoint_lists() -> None:
    registry = default_registry()
    assert {"jrdb", NAME} <= set(registry.concepts())
    assert isinstance(jrdb_joa.INDICES, tuple) and isinstance(jrdb_joa.CODES, tuple)
    assert sorted(jrdb_joa.INDICES) == sorted(INDICES)
    assert sorted(jrdb_joa.CODES) == sorted(CODES)
    names = [f.name for f in registry.concept(NAME).features]
    assert sorted(names) == sorted((*INDICES, *CODES, PRINTED, RATIO, *GAPS))


# ------------------------------------------------------------------------------------------------
# The build at both decision times
# ------------------------------------------------------------------------------------------------


def test_items_and_the_printed_flag_follow_availability_at_both_decision_times(
    data: Path,
) -> None:
    for decision in DECISIONS:
        rows = built(data, decision)
        for r in RUNNERS:
            row, where = rows[r.n], (decision, r.n)
            for column in (*INDICES, *CODES):
                value, reason = item(r, column, decision)
                if reason is None:
                    assert_value(row, column, value, where)
                else:
                    assert_missing(row, column, reason, where)
            if known(r, decision):
                assert_value(row, PRINTED, 1.0, where)
            elif r.starter.day < FIRST_DAY:
                assert_missing(row, PRINTED, NOT_EXISTING, where)
            elif r.joa is None:
                assert_value(row, PRINTED, 0.0, where)
            else:
                assert_missing(row, PRINTED, NOT_YET, where)


def test_the_named_reasons_and_the_availability_edges(data: Path) -> None:
    t3, t10 = built(data, "T-3"), built(data, "T-10")
    assert_missing(t3[1], LS, NOT_EXISTING, "2003-09-28, not printed")
    assert_missing(t3[2], LS, NOT_EXISTING, "2003-09-28, blank")
    assert_missing(t3[3], LS, NOT_PUBLISHED, "2003-10-04, not printed")
    assert_missing(t3[5], LS, NOT_PUBLISHED, "2003-10-04, blank")
    assert_value(t3[3], PRINTED, 0.0, "2003-10-04, not printed")
    assert_value(t3[22], LS, value_of(by_n(22), LS), "printed at post - 5, T-3")
    assert_missing(t3[22], EM, NOT_PUBLISHED, "blank, printed in time")
    assert_missing(t10[22], LS, NOT_YET, "printed at post - 5, T-10")
    assert_missing(t10[22], EM, NOT_YET, "blank, printed too late")
    for decision, rows in (("T-3", t3), ("T-10", t10)):
        assert_value(rows[23], PRINTED, 1.0, (decision, "printed exactly at T-10"))
    assert_value(t3[24], PRINTED, 1.0, "printed exactly at T-3")
    assert_missing(t10[24], PRINTED, NOT_YET, "printed exactly at T-3, T-10")
    assert_value(t3[24], MARKS[0], 0.0, "a mark of 0 is a value")
    assert_missing(t3[24], MARKS[1], NOT_PUBLISHED, "a blank mark")


def test_codes_are_stored_as_strings_and_everything_else_as_numbers(data: Path) -> None:
    for decision in DECISIONS:
        rows = built(data, decision)
        for year in YEARS:  # 2003 has em read as a number, 2005 not a single code
            schema = pq.read_schema(syn.store_path(data, NAME, decision, year))
            for name in CODES:
                assert is_string_type(schema.field(name).type), (year, name, schema.field(name))
            for name in (*INDICES, PRINTED, RATIO, *GAPS):
                kind = schema.field(name).type
                assert pa.types.is_floating(kind) or pa.types.is_integer(kind), (year, name, kind)
        assert rows[4][EM] == "1", (decision, rows[4][EM])
        for i in range(6):
            for name, want in ((LS_EVAL, R1_EVAL[i]), (EM, R1_EM[i])):
                if want is None:
                    assert_missing(rows[10 + i], name, NOT_PUBLISHED, (decision, i))
                else:
                    assert_value(rows[10 + i], name, want, (decision, i))


# ------------------------------------------------------------------------------------------------
# Market-relative
# ------------------------------------------------------------------------------------------------


def test_base_odds_ratio_uses_the_latest_board_eligible_at_each_decision_time(data: Path) -> None:
    # the checkpoint each runner must be priced at, worked out by hand from the board stamps
    hand = {("T-3", 10): "t6", ("T-10", 10): "t11", ("T-3", 23): "t11", ("T-10", 23): "t30"}
    hand |= {("T-3", 22): "t11", ("T-3", 24): "t11"}  # t6 stamped at post - 2, after T-3
    hand |= {("T-3", 31): "eve", ("T-10", 31): "eve"}  # no post time: 00:00 JST of the race day
    for decision in DECISIONS:
        rows = built(data, decision)
        for r in RUNNERS:
            row, where = rows[r.n], (decision, r.n)
            base, why = item(r, BASE, decision)
            odds = eligible_odds(r, decision)
            if (decision, r.n) in hand:
                assert odds is not None and odds[0] == hand[(decision, r.n)], (where, odds)
            if why is not None:
                assert_missing(row, RATIO, why, where)
            elif base <= 0:
                assert_missing(row, RATIO, NOT_PUBLISHED, where)
            elif odds is None:
                assert_missing(row, RATIO, NOT_YET, where)
            else:
                assert_value(row, RATIO, math.log(base / odds[1]), (where, odds))
        # R1 by hand: base 2.4 over the t6 price 2.0 at T-3, over the t11 price 3.5 at T-10
        assert_value(rows[10], RATIO, math.log(2.4 / (2.0 if decision == "T-3" else 3.5)), decision)
        assert_missing(rows[28], RATIO, NOT_YET, (decision, "no board row"))


def test_a_grid_checkpoint_board_prices_the_ratio_and_the_rank_gaps(data: Path) -> None:
    """R_GRID, by hand: t4 (post - 3.5) is each runner's latest eligible board at T-3, after the
    generic t6; t15 (post - 14.5) at T-10, t11 being absent and t10 not written. ls ranks
    (2, 4, 1, 3), cid ranks (3, 1, 4, 1) with the tie, t4 price ranks (2, 3, 1, 4), t15 price
    ranks (3, 1, 4, 2)."""
    hand = {
        "T-3": ("t4", G_T4, {LS_GAP: (0, 1, 0, -1), CID_GAP: (1, -2, 3, -3)}),
        "T-10": ("t15", G_T15, {LS_GAP: (-1, 3, -3, 1), CID_GAP: (0, 0, 0, -1)}),
    }
    race = [r for r in RUNNERS if r.starter.race_id == R_GRID]
    assert len(race) == 4
    for decision, (cp, odds, gaps) in hand.items():
        build_concept(NAME, decision, 2004)
        rows = rows_of(data, decision, 2004)
        for i, r in enumerate(race):
            row, where = rows[r.starter.key], (decision, i)
            assert eligible_odds(r, decision) == (cp, odds[i]), where
            assert_value(row, RATIO, math.log(G_BASE[i] / odds[i]), where)
            for gap, want in gaps.items():
                assert_value(row, gap, float(want[i]), (where, gap))


def test_index_rank_minus_price_rank_within_the_race(data: Path) -> None:
    hand = {  # R1: ls over the five runners with an ls_index, cid over all six (one tie)
        ("T-3", LS_GAP): (3, -1, -1, 1, -2, None),
        ("T-10", LS_GAP): (2, 0, -1, 0, -1, None),
        ("T-3", CID_GAP): (0, 1, -1, 0, 0, -1),
        ("T-10", CID_GAP): (-1, 2, -1, -1, 1, -1),
    }
    for decision in DECISIONS:
        rows = built(data, decision)
        for gap in GAPS:
            for i, want in enumerate(hand[(decision, gap)]):
                if want is None:
                    assert_missing(rows[10 + i], gap, NOT_PUBLISHED, (decision, gap, i))
                else:
                    assert_value(rows[10 + i], gap, float(want), (decision, gap, i))
            assert_missing(rows[1], gap, NOT_EXISTING, (decision, gap))
            assert_missing(rows[21], gap, NOT_PUBLISHED, (decision, gap))
            assert_missing(rows[28], gap, NOT_YET, (decision, gap, "no board row"))
            assert not syn.isnull(rows[26][gap]), (decision, gap, "needs no base odds")
        assert syn.isnull(rows[22][LS_GAP]) == (decision == "T-10"), (decision, rows[22][LS_GAP])


# ------------------------------------------------------------------------------------------------
# The year-pack check's excluded-field list; a column the block lacks
# ------------------------------------------------------------------------------------------------


def test_the_concept_refuses_to_build_without_the_excluded_field_list(bare: Path) -> None:
    for decision in DECISIONS:
        with pytest.raises(FileNotFoundError, match="yearpack"):
            build_concept(NAME, decision, 2004)
        assert not syn.store_path(bare, NAME, decision, 2004).exists()


def test_excluded_fields_and_missing_columns_are_build_failures(bare: Path) -> None:
    write_blocks(bare, drop={MARKS[1]})
    write_excluded(("JOA", "ls_index"), ("JOA", "base_odds"), ("JOA", "em"), ("KYI", "cid"))

    rows = built(bare, "T-3")

    broken = (LS, LS_GAP, RATIO, EM, MARKS[1])
    for r in RUNNERS:  # the first reason of all, before coverage and not printed too
        for name in broken:
            assert_missing(rows[r.n], name, BROKEN, r.n)
    row = rows[10]  # what is built from other fields stays; a KYI exclusion is not a JOA one
    assert_value(row, CID, R1_CID[0], "cid")
    assert_value(row, CID_GAP, 0.0, "cid gap")
    assert_value(row, LS_EVAL, R1_EVAL[0], "ls_eval")
    assert_value(row, MARKS[0], value_of(by_n(10), MARKS[0]), "stable mark")
    assert_value(row, PRINTED, 1.0, "printed")
