"""Ticket #1199: JRA-VAN history vs Team-Nave on the grid's overlap (`teamnave/grid_parity.py`).

Contract pinned here (the coder follows it):

- `horsetrack.countries.japan.teamnave.grid_parity` declares `CHECKPOINTS == ('t15', 't10', 't5',
  't4', 't3', 't2', 't1')`, the grid t-checkpoints of at most 15 minutes, taken from
  `frame.checkpoints` (GRID and MINUTES), never a literal of its own.
- `agreement(board, teamnave, checkpoint) -> pd.DataFrame`, pure. `board` holds `race_id`,
  `horse_id` and, for `checkpoint` cp, `board_<cp>_stamp_utc`, `board_<cp>_win_odds`,
  `board_<cp>_place_lo`, `board_<cp>_place_hi` and `has_board_<cp>` (the built JRA-VAN block's
  columns); `teamnave` the same keys and `tn_late_<cp>_stamp_utc`, `..._win_odds`,
  `..._place_lo`, `..._place_hi`, `has_tn_late_<cp>`. Other columns (another checkpoint's) are
  ignored. A checkpoint off CHECKPOINTS is a ValueError. It returns one row per pool, 'WIN' and
  'PLACE', with:
  - `checkpoint`, `pool`;
  - coverage: a runner is on a source for a pool when that source prices it there (WIN:
    win_odds not null; PLACE: place_lo not null), so a runner scratched on one board (has 1, null
    odds) is on the other source only; a race is on a source when one of its runners is.
    `races_both`, `races_jravan_only`, `races_teamnave_only`, `races_neither` and the same four
    `runners_*` counts, over every race and runner of the two frames;
  - `equal_stamp_share`: the share of the races on both whose stamps are equal (a race's stamp on
    a source: the latest stamp_utc of its runners on it);
  - `stamp_gap_median_min`, `stamp_gap_q10_min`, `stamp_gap_q90_min`: over the races on both, the
    JRA-VAN stamp minus the Team-Nave stamp in minutes (negative: JRA-VAN's board is older), its
    median and its 10% and 90% quantiles (linear interpolation, numpy's default);
  - `agree_share`: the share of the runners on both whose odds agree (WIN: win_odds; PLACE:
    place_lo and place_hi both), and `agree_share_equal_stamp`, the same over the runners on both
    in races with equal stamps. The coder picks the tolerance and states it; here odds equal to
    the 0.1 (the JRA-VAN side float32, the Team-Nave side float64) agree and odds 10% or more
    apart do not.
  - A share or a gap over nothing is null (NaN).
- `run(*, years=None, registry=None, path=None) -> GridParityRun` (`.path`, `.run_id`,
  `.agreement`: one row per (checkpoint, pool) over every year read, the columns above): reads
  the built block files `<data dir>/processed/japan/frame/runners/{board_<cp>,tn_late_<cp>}/
  <YYYY>.parquet` for every cp in CHECKPOINTS, one year at a time, column-scoped (only the
  columns above are written here); `years` None reads every year from 2020 that has those files.
  Only races from 2020-09-26 (Team-Nave's first day) count, and a holdout day's races
  (`is_holdout_day`, looked up at the call) are dropped and named nowhere. The report goes
  through `core.eval.reports.write_report` (default under `$HORSETRACK_DATA_DIR/reports/`;
  sources include 'teamnave' and 'jravan', so a path in the repository is refused,
  `LicensedOutputInRepo`). Every run appends one registry record (`registry` None:
  `default_registry('japan')`), its family frozen first, ticket 1199, sources including
  'teamnave' and 'jravan', status 'scored'; a failed run appends a 'failed' record and raises.
- The command `horsetrack japan teamnave grid-parity` runs `run()` on the defaults.

All data is synthetic (D21): the odds below are made up, and the expected counts, shares and
gaps are worked out by hand from them, never from the code under test.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import env, paths
from horsetrack.core.eval import reports
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.frame import checkpoints

MODULE = "horsetrack.countries.japan.teamnave.grid_parity"
OVERLAP = ("t15", "t10", "t5", "t4", "t3", "t2", "t1")
POOLS = ("WIN", "PLACE")
COUNTS = (
    "races_both",
    "races_jravan_only",
    "races_teamnave_only",
    "races_neither",
    "runners_both",
    "runners_jravan_only",
    "runners_teamnave_only",
    "runners_neither",
)
SHARES = (
    "equal_stamp_share",
    "stamp_gap_median_min",
    "stamp_gap_q10_min",
    "stamp_gap_q90_min",
    "agree_share",
    "agree_share_equal_stamp",
)


# ---------------------------------------------------------------------------------------------
# Synthetic boards: per race, each source's board at a checkpoint
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Side:
    """One source's board of a race at a checkpoint: stamped `off` minutes before the post (None:
    no board, has 0), each runner's odds (None: unpriced, e.g. scratched on that board)."""

    off: int | None = None
    win: tuple[float | None, ...] = ()
    lo: tuple[float | None, ...] = ()
    hi: tuple[float | None, ...] = ()


NONE = Side()


@dataclass(frozen=True)
class Race:
    race_id: str
    post: str  # post_utc
    runners: int

    @property
    def post_utc(self) -> datetime:
        return datetime.fromisoformat(self.post.replace("Z", "+00:00")).astimezone(timezone.utc)

    def horse(self, h: int) -> str:
        return f"20{self.race_id[-8:].replace(':', '')}{h:02d}"


def table(prefix: str, cp: str, races: list[Race], sides: dict[str, Side], kind: pa.DataType):
    """The columns of block `<prefix>_<cp>` for `races`, one row per runner in key order."""
    name = f"{prefix}_{cp}"
    cols: dict[str, list] = {
        "race_id": [],
        "horse_id": [],
        f"{name}_stamp_utc": [],
        f"{name}_win_odds": [],
        f"{name}_place_lo": [],
        f"{name}_place_hi": [],
        f"has_{name}": [],
    }
    for race in sorted(races, key=lambda r: r.race_id):
        side = sides.get(race.race_id, NONE)
        for h in range(race.runners):
            cols["race_id"].append(race.race_id)
            cols["horse_id"].append(race.horse(h + 1))
            on = side.off is not None
            stamp = race.post_utc - timedelta(minutes=side.off) if on else None
            cols[f"{name}_stamp_utc"].append(stamp)
            cols[f"{name}_win_odds"].append(side.win[h] if on else None)
            cols[f"{name}_place_lo"].append(side.lo[h] if on else None)
            cols[f"{name}_place_hi"].append(side.hi[h] if on else None)
            cols[f"has_{name}"].append(1 if on else 0)
    types = {
        "race_id": pa.string(),
        "horse_id": pa.string(),
        f"{name}_stamp_utc": pa.timestamp("us", tz="UTC"),
        f"{name}_win_odds": kind,
        f"{name}_place_lo": kind,
        f"{name}_place_hi": kind,
        f"has_{name}": pa.int8(),
    }
    return pa.table({k: pa.array(v, type=types[k]) for k, v in cols.items()})


Spec = dict[str, tuple[Side, Side]]  # race_id -> (JRA-VAN side, Team-Nave side)


def frames(races: list[Race], specs: dict[str, Spec]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The board and Team-Nave frames holding every checkpoint of `specs`."""
    board = tn = None
    for cp, spec in specs.items():
        b = table("board", cp, races, {r: s[0] for r, s in spec.items()}, pa.float32())
        t = table("tn_late", cp, races, {r: s[1] for r, s in spec.items()}, pa.float64())
        if board is None:
            board, tn = b, t
            continue
        for column in b.column_names[2:]:
            board = board.append_column(column, b.column(column))
        for column in t.column_names[2:]:
            tn = tn.append_column(column, t.column(column))
    assert board is not None and tn is not None
    return board.to_pandas(), tn.to_pandas()


def rid(n: int) -> str:
    return f"jra:2021-05-01:TOK:{n:02d}"


RACES = [
    Race(rid(n), f"2021-05-01T{1 + (n - 1) // 2:02d}:{30 * ((n - 1) % 2):02d}Z", runners)
    for n, runners in ((1, 4), (2, 3), (3, 2), (4, 2), (5, 2), (6, 3), (7, 2))
]
R01_JV = Side(6, (2.1, 4.5, 7.8, 15.2), (1.1, 1.5, 2.0, 3.2), (1.3, 1.9, 2.8, 4.6))
R02_JV = Side(6, (3.3, 8.4, 5.6), (1.2, 2.4, 1.8), (1.6, 3.9, 3.5))
R03_JV = Side(6, (1.9, 2.9), (1.0, 1.2), (1.2, 1.5))
R04_TN = (Side(5, (5.0, 1.6), (1.8, 1.0), (2.6, 1.1)), Side(1, (5.0, 1.6), (1.8, 1.0), (2.6, 1.1)))
R06_JV = Side(6, (4.0, 2.2, None), (1.3, 1.1, None), (2.0, 1.4, None))  # horse 3 scratched
R07_JV = Side(12, (3.0, 6.6), (1.2, None), (1.5, None))  # horse 2's PLACE row unpriced
SPECS: dict[str, Spec] = {
    "t5": {
        # equal stamps, every price agrees
        rid(1): (R01_JV, R01_JV),
        # JRA-VAN a minute older; WIN horse 2 and PLACE horse 3's hi disagree
        rid(2): (R02_JV, Side(5, (3.3, 6.1, 5.6), (1.2, 2.4, 1.8), (1.6, 3.9, 4.4))),
        rid(3): (R03_JV, NONE),  # JRA-VAN only
        rid(4): (NONE, R04_TN[0]),  # Team-Nave only
        rid(5): (NONE, NONE),  # neither
        # Team-Nave two minutes older; horse 3 is Team-Nave's only; PLACE horse 1's lo disagrees
        rid(6): (R06_JV, Side(8, (4.0, 2.2, 9.9), (1.9, 1.1, 2.5), (2.0, 1.4, 3.8))),
        # equal stamps; WIN horse 1 disagrees; PLACE horse 2 is Team-Nave's only
        rid(7): (R07_JV, Side(12, (3.9, 6.6), (1.2, 2.0), (1.5, 2.7))),
    },
    "t1": {
        # JRA-VAN holds its T-6 board at t1 (no later one before post-close); Team-Nave's moved
        rid(1): (
            R01_JV,
            Side(1, (2.4, 4.5, 6.9, 18.0), (1.4, 1.5, 2.0, 3.2), (1.6, 1.9, 2.8, 4.6)),
        ),
        rid(2): (R02_JV, Side(2, (3.3, 8.4, 5.6), (1.2, 2.4, 1.8), (1.6, 3.9, 3.5))),
        rid(3): (R03_JV, Side(1, (2.6, 2.2), (1.0, 1.2), (1.2, 1.9))),
        rid(4): (NONE, R04_TN[1]),
        rid(5): (NONE, NONE),
        rid(6): (R06_JV, Side(6, (4.0, 2.2, 9.9), (1.3, 1.1, 2.5), (2.0, 1.4, 3.8))),
        rid(7): (R07_JV, Side(3, (3.9, 6.6), (1.2, 2.0), (1.5, 2.7))),
    },
}
# (checkpoint, pool) -> the expected row, by hand from SPECS
WANT: dict[tuple[str, str], dict[str, float]] = {
    ("t5", "WIN"): {
        **dict(zip(COUNTS, (4, 1, 1, 1, 11, 2, 3, 2), strict=True)),
        "equal_stamp_share": 2 / 4,  # races 1 and 7 of 1, 2, 6, 7
        "stamp_gap_median_min": 0.0,  # gaps -1, 0, 0, 2
        "stamp_gap_q10_min": -0.7,
        "stamp_gap_q90_min": 1.4,
        "agree_share": 9 / 11,  # 4 + 2 + 2 + 1
        "agree_share_equal_stamp": 5 / 6,  # races 1 (4 of 4) and 7 (1 of 2)
    },
    ("t5", "PLACE"): {
        **dict(zip(COUNTS, (4, 1, 1, 1, 10, 2, 4, 2), strict=True)),
        "equal_stamp_share": 2 / 4,
        "stamp_gap_median_min": 0.0,
        "stamp_gap_q10_min": -0.7,
        "stamp_gap_q90_min": 1.4,
        "agree_share": 8 / 10,  # 4 + 2 + 1 + 1
        "agree_share_equal_stamp": 5 / 5,  # race 1's four and race 7's horse 1
    },
    ("t1", "WIN"): {
        **dict(zip(COUNTS, (5, 0, 1, 1, 13, 0, 3, 2), strict=True)),
        "equal_stamp_share": 1 / 5,  # race 6 of 1, 2, 3, 6, 7
        "stamp_gap_median_min": -5.0,  # gaps -9, -5, -5, -4, 0
        "stamp_gap_q10_min": -7.4,
        "stamp_gap_q90_min": -1.6,
        "agree_share": 7 / 13,  # 1 + 3 + 0 + 2 + 1
        "agree_share_equal_stamp": 2 / 2,
    },
    ("t1", "PLACE"): {
        **dict(zip(COUNTS, (5, 0, 1, 1, 12, 0, 4, 2), strict=True)),
        "equal_stamp_share": 1 / 5,
        "stamp_gap_median_min": -5.0,
        "stamp_gap_q10_min": -7.4,
        "stamp_gap_q90_min": -1.6,
        "agree_share": 10 / 12,  # 3 + 3 + 1 + 2 + 1
        "agree_share_equal_stamp": 2 / 2,
    },
}


def by_pool(result: pd.DataFrame) -> dict[str, dict]:
    rows = result.to_dict("records")
    assert sorted(r["pool"] for r in rows) == sorted(POOLS), rows
    return {r["pool"]: r for r in rows}


def nan(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value)


def check(row: dict, want: dict[str, float], where: object) -> None:
    for name in COUNTS:
        assert int(row[name]) == want[name], (where, name, row[name], want[name])
    for name in SHARES:
        if nan(want[name]):
            assert nan(row[name]), (where, name, row[name])
        else:
            assert float(row[name]) == pytest.approx(want[name], abs=1e-9), (where, name, row[name])


def grid_parity() -> ModuleType:
    """The module under test, imported per test (red until #1199 lands)."""
    return importlib.import_module(MODULE)


# ---------------------------------------------------------------------------------------------
# The checkpoints both sources cover come from the grid
# ---------------------------------------------------------------------------------------------


def test_the_compared_checkpoints_are_the_grids_of_15_minutes_or_less() -> None:
    gp = grid_parity()
    derived = tuple(
        cp for cp in checkpoints.GRID if cp in checkpoints.MINUTES and checkpoints.MINUTES[cp] <= 15
    )
    assert tuple(gp.CHECKPOINTS) == derived == OVERLAP


# ---------------------------------------------------------------------------------------------
# agreement: coverage, equal stamps, the stamp gap and odds agreement per pool
# ---------------------------------------------------------------------------------------------


def test_agreement_counts_coverage_stamps_gaps_and_odds_per_pool_and_checkpoint() -> None:
    gp = grid_parity()
    board, tn = frames(RACES, SPECS)
    before = (board.copy(), tn.copy())
    for cp in ("t5", "t1"):
        rows = by_pool(gp.agreement(board, tn, cp))
        for pool in POOLS:
            assert rows[pool]["checkpoint"] == cp
            check(rows[pool], WANT[(cp, pool)], (cp, pool))
    # pure: the inputs are untouched
    pd.testing.assert_frame_equal(board, before[0])
    pd.testing.assert_frame_equal(tn, before[1])


def test_agreement_reads_only_the_named_checkpoints_columns() -> None:
    gp = grid_parity()
    # each checkpoint on its own frames gives the same rows as on the frames holding both
    for cp in ("t5", "t1"):
        board, tn = frames(RACES, {cp: SPECS[cp]})
        rows = by_pool(gp.agreement(board, tn, cp))
        for pool in POOLS:
            check(rows[pool], WANT[(cp, pool)], (cp, pool))
    # the same boards under another overlap name are the same agreement
    board, tn = frames(RACES, {"t15": SPECS["t5"], "t10": SPECS["t1"]})
    for cp, source in (("t15", "t5"), ("t10", "t1")):
        rows = by_pool(gp.agreement(board, tn, cp))
        for pool in POOLS:
            assert rows[pool]["checkpoint"] == cp
            check(rows[pool], WANT[(source, pool)], (cp, pool))


def test_agreement_over_no_race_on_both_has_null_shares_and_gaps() -> None:
    gp = grid_parity()
    races = [r for r in RACES if r.race_id in (rid(3), rid(4), rid(5))]
    spec = {r: s for r, s in SPECS["t5"].items() if r in (rid(3), rid(4), rid(5))}
    board, tn = frames(races, {"t5": spec})
    rows = by_pool(gp.agreement(board, tn, "t5"))
    for pool in POOLS:
        want = dict(zip(COUNTS, (0, 1, 1, 1, 0, 2, 2, 2), strict=True))
        check(rows[pool], {**want, **dict.fromkeys(SHARES, float("nan"))}, pool)


@pytest.mark.parametrize("name", ["t11", "t6", "t20", "t30", "t60", "morning", "open", "t7"])
def test_agreement_refuses_a_checkpoint_off_the_overlap(name: str) -> None:
    gp = grid_parity()
    board, tn = frames(RACES, {"t5": SPECS["t5"]})
    with pytest.raises(ValueError):
        gp.agreement(board, tn, name)


# ---------------------------------------------------------------------------------------------
# run: the built frame files, the private report and the registry record
# ---------------------------------------------------------------------------------------------

HELD_DAY = date(2021, 5, 8)
BEFORE = Race("jra:2020-06-06:TOK:01", "2020-06-06T02:00Z", 2)  # before Team-Nave's first day
P2 = Race("jra:2020-10-03:NAK:01", "2020-10-03T03:00Z", 2)
Q1 = Race("jra:2021-05-01:TOK:01", "2021-05-01T01:00Z", 2)
Q2 = Race("jra:2021-05-01:TOK:02", "2021-05-01T01:30Z", 2)
HELD = Race("jra:2021-05-08:TOK:01", "2021-05-08T01:00Z", 2)  # a holdout day's race
P2_SIDE = Side(6, (2.5, 4.0), (1.2, 1.6), (1.5, 2.2))
HELD_SIDE = Side(6, (2.2, 3.4), (1.1, 1.5), (1.3, 2.0))
RUN_YEARS: dict[int, tuple[list[Race], Spec]] = {
    2020: (
        [BEFORE, P2],
        {
            BEFORE.race_id: (Side(6, (2.0, 3.0), (1.1, 1.3), (1.4, 1.8)), NONE),
            P2.race_id: (P2_SIDE, P2_SIDE),
        },
    ),
    2021: (
        [Q1, Q2, HELD],
        {
            # Team-Nave a minute newer; WIN horse 2 disagrees, PLACE agrees
            Q1.race_id: (
                Side(6, (3.1, 5.5), (1.3, 1.9), (1.7, 2.6)),
                Side(5, (3.1, 7.0), (1.3, 1.9), (1.7, 2.6)),
            ),
            Q2.race_id: (Side(6, (4.4, 2.1), (1.5, 1.1), (2.0, 1.3)), NONE),
            HELD.race_id: (HELD_SIDE, HELD_SIDE),
        },
    ),
}
# every compared checkpoint has the same boards here, so the same row, by hand: races P2 and Q1
# on both (P2 with equal stamps; Q1's gap -1 min), Q2 JRA-VAN's only; neither the race before
# 2020-09-26 nor the holdout day's counts
RUN_WANT = {
    "WIN": {
        **dict(zip(COUNTS, (2, 1, 0, 0, 4, 2, 0, 0), strict=True)),
        "equal_stamp_share": 0.5,
        "stamp_gap_median_min": -0.5,
        "stamp_gap_q10_min": -0.9,
        "stamp_gap_q90_min": -0.1,
        "agree_share": 3 / 4,
        "agree_share_equal_stamp": 1.0,
    },
    "PLACE": {
        **dict(zip(COUNTS, (2, 1, 0, 0, 4, 2, 0, 0), strict=True)),
        "equal_stamp_share": 0.5,
        "stamp_gap_median_min": -0.5,
        "stamp_gap_q10_min": -0.9,
        "stamp_gap_q90_min": -0.1,
        "agree_share": 1.0,
        "agree_share_equal_stamp": 1.0,
    },
}


@dataclass
class World:
    data: Path
    repo: Path
    held: set[date]
    monkeypatch: pytest.MonkeyPatch
    asked: list[date] = field(default_factory=list)

    def stand_in(self) -> Callable[[str, date], bool]:
        def is_holdout_day(country: str, day: date) -> bool:
            day = day.date() if isinstance(day, datetime) else day
            self.asked.append(day)
            return country == "japan" and day in self.held

        return is_holdout_day

    def load(self) -> ModuleType:
        module = grid_parity()
        if hasattr(module, "is_holdout_day"):
            self.monkeypatch.setattr(module, "is_holdout_day", self.stand_in())
        return module


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    data, repo = (tmp_path / "data").resolve(), (tmp_path / "repo").resolve()
    data.mkdir()
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    out = World(data, repo, {HELD_DAY}, monkeypatch)
    monkeypatch.setattr(holdout_module, "is_holdout_day", out.stand_in())
    return out


def block_path(data: Path, name: str, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / name / f"{year}.parquet"


def write_frame(data: Path) -> None:
    """The board_<cp> and tn_late_<cp> files of every compared checkpoint, 2020 and 2021."""
    for year, (races, spec) in RUN_YEARS.items():
        for cp in OVERLAP:
            for prefix, side, kind in (("board", 0, pa.float32()), ("tn_late", 1, pa.float64())):
                path = block_path(data, f"{prefix}_{cp}", year)
                path.parent.mkdir(parents=True, exist_ok=True)
                sides = {r: s[side] for r, s in spec.items()}
                pq.write_table(table(prefix, cp, races, sides, kind), path)


def registry_text(world: World) -> str:
    path = world.data / "registry" / "japan.jsonl"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def test_run_scores_every_overlap_checkpoint_from_the_frame_files(world: World) -> None:
    write_frame(world.data)
    gp = world.load()
    registry = default_registry("japan")
    count = len(registry.records())

    result = gp.run()

    got = result.agreement.to_dict("records")
    assert {(r["checkpoint"], r["pool"]) for r in got} == {(c, p) for c in OVERLAP for p in POOLS}
    assert len(got) == len(OVERLAP) * len(POOLS)
    for row in got:
        check(row, RUN_WANT[row["pool"]], (row["checkpoint"], row["pool"]))
    # the private report, outside the repository; the holdout day named nowhere
    path = Path(result.path)
    assert path.is_file() and reports.is_inside(path, world.data / "reports")
    text = path.read_text(encoding="utf-8")
    for token in (HELD.race_id, HELD_DAY.isoformat(), HELD_DAY.strftime("%Y%m%d")):
        assert token not in text, f"the report names the holdout day: {token}"
        assert token not in registry_text(world), f"the registry names the holdout day: {token}"
    assert HELD_DAY in world.asked, "is_holdout_day was never asked about the held day"
    # one registry record, its family frozen first
    records = registry.records()
    assert len(records) == count + 1
    record = records[-1]
    assert record.ticket == 1199
    assert record.status == "scored"
    assert {"teamnave", "jravan"} <= {s.lower().replace("-", "") for s in record.sources}
    assert registry.frozen_spec(record.family_id) is not None
    assert result.run_id


def test_run_reads_only_the_years_asked(world: World) -> None:
    write_frame(world.data)
    gp = world.load()
    result = gp.run(years=[2021])
    # 2021 alone: Q1 on both (gap -1 min), Q2 JRA-VAN's only, the holdout race dropped
    want = dict(zip(COUNTS, (1, 1, 0, 0, 2, 2, 0, 0), strict=True))
    for row in result.agreement.to_dict("records"):
        where = (row["checkpoint"], row["pool"])
        for name, value in want.items():
            assert int(row[name]) == value, (where, name, row[name])
        assert float(row["equal_stamp_share"]) == pytest.approx(0.0), where
        assert float(row["stamp_gap_median_min"]) == pytest.approx(-1.0), where
        agree = 0.5 if row["pool"] == "WIN" else 1.0
        assert float(row["agree_share"]) == pytest.approx(agree), where


def test_the_report_is_refused_inside_the_repository_and_the_failure_recorded(
    world: World,
) -> None:
    write_frame(world.data)
    gp = world.load()
    registry = default_registry("japan")
    count = len(registry.records())
    inside = world.repo / "docs" / "teamnave-grid-parity.md"
    with pytest.raises(reports.LicensedOutputInRepo):
        gp.run(path=inside)
    assert not inside.exists()
    records = registry.records()
    assert len(records) == count + 1
    assert records[-1].status == "failed" and records[-1].ticket == 1199


def test_a_run_without_frame_files_fails_and_is_recorded(world: World) -> None:
    gp = world.load()
    registry = default_registry("japan")
    count = len(registry.records())
    with pytest.raises((OSError, ValueError, RuntimeError, LookupError)):
        gp.run(years=[2022])
    records = registry.records()
    assert len(records) == count + 1
    assert records[-1].status == "failed" and records[-1].ticket == 1199


def test_the_grid_parity_command_runs_and_appends_a_record(world: World) -> None:
    from typer.testing import CliRunner

    from horsetrack.cli import app

    write_frame(world.data)
    world.load()
    registry = default_registry("japan")
    count = len(registry.records())

    result = CliRunner().invoke(app, ["japan", "teamnave", "grid-parity"])

    assert result.exit_code == 0, result.output
    assert len(registry.records()) == count + 1
    assert registry.records()[-1].ticket == 1199
    assert [p for p in (world.data / "reports").rglob("*") if p.is_file()], "no report written"
