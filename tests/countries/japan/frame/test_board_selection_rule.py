"""Ticket #1258: the board blocks `board_<cp>` take, at each checkpoint's fixed decision time, the
latest coherent board of each pool available by then (availability first, never stitched), under
a versioned rule.

Contract pinned here (the coder follows it; docs/feature-spec.md 2.1 as amended 2026-12-06):

- `frame.blocks.board.block(cp, *, rule)` gives `board_<cp>` under rule 1 or 2 (any other is a
  ValueError); the registry's `board_<cp>` blocks are rule 2's. Rule 1 is the block as #900/#1199
  built it, kept for frozen studies: the JRA-VAN lag file (`reports/jravan-board-lag.json`) and
  `checkpoint_rows`' rule 1, its columns unchanged.
- Rule 2 reads the logger lag model, `board.snapshot.load_board_lag()` (`reports/
  logger-board-lag.json` when it exists, #1257), each pool's lag `load_board_lag(pool=P)` (the
  file's `pools[P]`, else its top level); the file is an input of the build record. At cp the
  decision time d is post - k min (t<k>), 00:00 JST of the race date (eve) or 09:00 JST (morning),
  never moved by the lag. Each pool's board is its latest stamp out by d (stamp + the pool's lag_s
  <= d, inclusive) and not post-close, priced (a page without a price passed over for the latest
  older priced one, the runners that page names 'SCR' staying scratched), taken whole and only
  it: a runner the board lacks has a null price, never one from an older stamp, and a pool total
  comes from its own pool's board only. 'open' is each pool's first board (age 0).
- Rule 2's columns are rule 1's and four more, all kind "feature": `_win_avail_utc` (the Win
  board's stamp + the WIN lag), `_place_stamp_utc`, `_place_age_s` (d - the Place stamp, seconds)
  and `_place_avail_utc` (the Place stamp + the PLACE lag). `_stamp_utc` and `_age_s` are the
  race's Win board's (every runner of the race the same); `_win_odds` comes from the Win board,
  `_place_lo`/`_place_hi` from the Place board; `_scratched` is true where the runner is scratched
  on either board or on a page passed over, its prices then null. `_avail_utc` (the "avail"
  column, the mask's) is the latest availability among the boards used (Win, Place and the four
  pools' totals), so at t<k>, eve and morning every availability is at or before d and the frame
  mask never hides a chosen board.

All data is synthetic, under tmp_path (HORSETRACK_DATA_DIR points there); the lag values are made
up (D21). Expected values are worked out from the stamps below and the lags, never from the code
under test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.logger.compact import SCHEMA

# isort: split
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import board as board_block
from horsetrack.countries.japan.frame.blocks import captures as captures_block
from horsetrack.countries.japan.frame.build import BUILD_DIR, build_year
from horsetrack.countries.japan.frame.spec import frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs

YEAR = 2025
DAY = date(2025, 3, 8)
POOL_TOTAL = "__pool__"
WIN, PLACE, QN, BQ = "WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA"
POOL_COLUMNS = {
    WIN: "win_pool_yen",
    PLACE: "place_pool_yen",
    BQ: "bracket_pool_yen",
    QN: "quinella_pool_yen",
}
OLD_SUFFIXES = (
    "stamp_utc",
    "age_s",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    *POOL_COLUMNS.values(),
    "avail_utc",
)
NEW_SUFFIXES = ("win_avail_utc", "place_stamp_utc", "place_age_s", "place_avail_utc")
GRID = (
    "open",
    "eve",
    "morning",
    "t60",
    "t55",
    "t50",
    "t45",
    "t40",
    "t35",
    "t30",
    "t25",
    "t20",
    "t15",
    "t10",
    "t5",
    "t4",
    "t3",
    "t2",
    "t1",
)
CPS = (*GRID, "t11", "t6")
T_CPS = tuple(cp for cp in CPS if cp.startswith("t"))
MINUTES = {cp: int(cp[1:]) for cp in T_CPS}
# the logger lag model (#1257): its top level (the WIN values) and a PLACE entry; QUINELLA and
# BRACKET_QUINELLA have none and take the top level
LOGGER_TOP = BoardLag(lag_s=210, post_close_min=3)
LOGGER_PLACE = BoardLag(lag_s=100, post_close_min=3)
# #791's JRA-VAN file: rule 1's lag, never read by rule 2
JRAVAN = BoardLag(lag_s=60, post_close_min=3)
WIN_SHIFT, PLACE_SHIFT = 4, 2  # ceil(210 / 60), ceil(100 / 60): minutes back from post - k


# ---------------------------------------------------------------------------------------------
# The synthetic races
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Race:
    race_id: str
    post: str  # post_time_local, JST wall clock
    runners: int
    stamps: tuple[datetime, ...]
    lacks: frozenset[tuple[datetime, str, str]] = field(default_factory=frozenset)
    dashes: frozenset[tuple[datetime, str]] = field(default_factory=frozenset)  # unpriced pages
    marks: frozenset[tuple[datetime, str, int]] = field(default_factory=frozenset)  # 'SCR' rows

    @property
    def post_utc(self) -> datetime:
        post = fs.post_utc_of(DAY, self.post)
        assert post is not None
        return post

    @property
    def race_no(self) -> int:
        return fs.race_no_of(self.race_id)

    @property
    def horses(self) -> tuple[str, ...]:
        return tuple(f"2022{self.race_no:02d}{h:04d}" for h in range(1, self.runners + 1))

    def m(self, stamp: datetime) -> int:
        """Whole minutes from `stamp` to the post (every stamp here is a whole minute)."""
        return int((self.post_utc - stamp).total_seconds() // 60)

    def before(self, minutes: int) -> datetime:
        return self.post_utc - timedelta(minutes=minutes)


def win(h: int, m: int) -> float:
    return round(2.0 + h + 0.01 * m, 3)


def place(h: int, m: int) -> tuple[float, float]:
    lo = round(1.1 + 0.1 * h + 0.001 * m, 4)
    return lo, round(lo + 0.5, 4)


def total(pool: str, m: int) -> float:
    base = {WIN: 1_000_000, PLACE: 400_000, QN: 2_500_000, BQ: 300_000}
    return float(base[pool] + 100 * m)


def at_jst(day: date, hour: int, minute: int = 0) -> datetime:
    return fs.post_utc_of(day, f"{hour}:{minute:02d}")  # type: ignore[return-value]


def every_minute(post: str, first: int) -> tuple[datetime, ...]:
    p = fs.post_utc_of(DAY, post)
    assert p is not None
    return tuple(p - timedelta(minutes=m) for m in range(first, 0, -1))


# post 15:40 JST: a board of every pool every minute from post - 70 to post - 1
R1 = Race("jra:2025-03-08:NAK:11", "15:40", 3, every_minute("15:40", 70))
# post 10:10 JST: two boards each before 00:00 JST and 09:00 JST, a minute apart from the decision
EVE = date(2025, 3, 7)
R2 = Race(
    "jra:2025-03-08:NAK:01",
    "10:10",
    3,
    (
        at_jst(EVE, 23, 50),
        at_jst(EVE, 23, 57),
        at_jst(DAY, 8, 50),
        at_jst(DAY, 8, 57),
        at_jst(DAY, 9, 0),
        at_jst(DAY, 9, 40),
        at_jst(DAY, 10, 5),
    ),
)
# post 12:30 JST: the post - 8 board lacks horse 2's WIN row and the WIN total
_R3 = fs.post_utc_of(DAY, "12:30")
assert _R3 is not None
R3 = Race(
    "jra:2025-03-08:NAK:05",
    "12:30",
    3,
    tuple(_R3 - timedelta(minutes=m) for m in (12, 10, 8, 1)),
    lacks=frozenset(
        {(_R3 - timedelta(minutes=8), WIN, "2"), (_R3 - timedelta(minutes=8), WIN, POOL_TOTAL)}
    ),
)
# post 13:40 JST: the post - 8 WIN page is all dashes and names horse 3 'SCR'; its PLACE page
# there is priced, horse 3 included
_R4 = fs.post_utc_of(DAY, "13:40")
assert _R4 is not None
R4 = Race(
    "jra:2025-03-08:NAK:07",
    "13:40",
    3,
    tuple(_R4 - timedelta(minutes=m) for m in (12, 10, 8)),
    dashes=frozenset({(_R4 - timedelta(minutes=8), WIN)}),
    marks=frozenset({(_R4 - timedelta(minutes=8), WIN, 3)}),
)
RACES = (R1, R2, R3, R4)
BY_ID = {r.race_id: r for r in RACES}


def race_rows(race: Race) -> list[dict]:
    rows = []
    post = race.post_utc
    for stamp in race.stamps:
        m = race.m(stamp)
        base = {
            "race_id": race.race_id,
            "venue": fs.venue_of(race.race_id),
            "race_no": race.race_no,
            "snapshot_utc": stamp,
            "fetched_utc": None,
            "source_update_utc": None,
            "post_utc": post,
            "minutes_to_post": float(m),
            "odds": None,
            "odds_hi": None,
            "investment": None,
            "status_raw": None,
            "is_final_capture": False,
            "dividend": None,
            "is_refund": None,
        }

        def add(
            pool: str, comb: str, values: dict, stamp: datetime = stamp, base: dict = base
        ) -> None:
            if (stamp, pool, comb) not in race.lacks:
                rows.append(base | {"pool": pool, "combination": comb} | values)

        for h in range(1, race.runners + 1):
            for pool in (WIN, PLACE):
                if (stamp, pool, h) in race.marks:
                    add(pool, str(h), {"status_raw": "SCR"})
                elif (stamp, pool) in race.dashes:
                    add(pool, str(h), {})
                elif pool == WIN:
                    add(pool, str(h), {"odds": win(h, m)})
                else:
                    lo, hi = place(h, m)
                    add(pool, str(h), {"odds": lo, "odds_hi": hi})
        for a in range(1, race.runners + 1):
            for b in range(a + 1, race.runners + 1):
                add(QN, f"{a},{b}", {"odds": round(5.0 + a + b + 0.01 * m, 3)})
        add(BQ, "1,2", {"odds": round(7.0 + 0.01 * m, 3)})
        for pool in POOL_COLUMNS:
            add(pool, POOL_TOTAL, {"investment": total(pool, m)})
    return rows


def write_day(data: Path) -> None:
    rows = [r for race in RACES for r in race_rows(race)]
    rows.sort(key=lambda r: (r["race_id"], r["pool"], r["combination"], r["snapshot_utc"]))
    path = data / "processed" / "jravan" / "odds_timeseries" / f"{DAY.isoformat()}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)


def lag_entry(lag: BoardLag) -> dict:
    return {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min}


def write_lags(data: Path) -> None:
    reports = data / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    logger = {
        **lag_entry(LOGGER_TOP),
        "pools": {WIN: lag_entry(LOGGER_TOP), PLACE: lag_entry(LOGGER_PLACE)},
        "family_id": "japan-logger-lag-v1",
        "note": "synthetic",
    }
    (reports / "logger-board-lag.json").write_text(json.dumps(logger), encoding="utf-8")
    jravan = {**lag_entry(JRAVAN), "note": "synthetic"}
    (reports / "jravan-board-lag.json").write_text(json.dumps(jravan), encoding="utf-8")


def spine() -> pd.DataFrame:
    rows = [
        {
            "race_id": race.race_id,
            "horse_id": horse,
            "race_date": DAY,
            "venue": fs.venue_of(race.race_id),
            "race_no": race.race_no,
            "horse_no": n,
            "post_utc": race.post_utc,
            "era_pre_reform": 0,
        }
        for race in RACES
        for n, horse in enumerate(race.horses, start=1)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    monkeypatch.setattr(
        captures_block, "is_holdout_day", holdout_module.is_holdout_day, raising=False
    )
    write_day(root)
    write_lags(root)
    return root


def built(cp: str, rule: int | None = None) -> dict[tuple[str, int], dict]:
    """(race_id, horse_no) -> the runner's board_<cp> row, built in process on the spine: the
    registry's block (rule None) or `board.block(cp, rule=rule)`."""
    block = (
        frame_blocks.registry()[f"board_{cp}"] if rule is None else board_block.block(cp, rule=rule)
    )
    frame = block.build(YEAR, spine())
    rows = fs.plain_rows(pa.Table.from_pandas(frame, preserve_index=False))
    keys = spine()
    assert [r["race_id"] for r in rows] == keys["race_id"].tolist(), cp
    return dict(zip(zip(keys["race_id"], keys["horse_no"], strict=True), rows, strict=True))


def col(row: dict, cp: str, suffix: str) -> object:
    return row[f"board_{cp}_{suffix}"]


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def decision(race: Race, cp: str) -> datetime:
    if cp in MINUTES:
        return race.post_utc - timedelta(minutes=MINUTES[cp])
    return at_jst(DAY, 9) if cp == "morning" else at_jst(DAY, 0)


def check(row: dict, cp: str, want: dict, label: object) -> None:
    assert row[f"has_board_{cp}"] == 1, label
    for suffix, value in want.items():
        got = col(row, cp, suffix)
        if value is None:
            assert missing(got), (label, suffix, got)
        elif isinstance(value, datetime):
            assert got == value, (label, suffix, got, value)
        elif isinstance(value, bool):
            assert bool(got) is value, (label, suffix, got)
        else:
            # prices are float32 in the file
            assert got == pytest.approx(value, rel=1e-6, abs=1e-9), (label, suffix, got, value)


# ---------------------------------------------------------------------------------------------
# Availability first, per pool, at every t<k>
# ---------------------------------------------------------------------------------------------


def test_each_pool_takes_its_latest_board_out_by_post_minus_k(data: Path) -> None:
    """R1, a board of every pool every minute: at t<k> the Win board is the one stamped
    post - (k + 4) min (out at stamp + 210 s), the Place board post - (k + 2) min (stamp + 100 s),
    the Quinella and bracket totals at the top-level lag (Win's stamp)."""
    for cp in T_CPS:
        k = MINUTES[cp]
        rows = built(cp)
        w, p = k + WIN_SHIFT, k + PLACE_SHIFT
        d = decision(R1, cp)
        win_at, place_at = R1.before(w), R1.before(p)
        win_out = win_at + timedelta(seconds=LOGGER_TOP.lag_s)
        place_out = place_at + timedelta(seconds=LOGGER_PLACE.lag_s)
        for h in range(1, R1.runners + 1):
            lo, hi = place(h, p)
            want = {
                "stamp_utc": win_at,
                "age_s": (d - win_at).total_seconds(),
                "win_odds": win(h, w),
                "win_avail_utc": win_out,
                "place_stamp_utc": place_at,
                "place_age_s": (d - place_at).total_seconds(),
                "place_lo": lo,
                "place_hi": hi,
                "place_avail_utc": place_out,
                "scratched": False,
                "win_pool_yen": total(WIN, w),
                "place_pool_yen": total(PLACE, p),
                "quinella_pool_yen": total(QN, w),
                "bracket_pool_yen": total(BQ, w),
                "avail_utc": max(win_out, place_out),
            }
            check(rows[(R1.race_id, h)], cp, want, (cp, h))
    # the ticket's example: t3 reads the Win board stamped post - 7 (out post - 3.5), not post - 3;
    # its age 240 s, the Place board's 120 s, and the block is out 20 s before post - 3
    row = built("t3")[(R1.race_id, 1)]
    assert col(row, "t3", "stamp_utc") == R1.before(7)
    assert col(row, "t3", "age_s") == pytest.approx(240.0)
    assert col(row, "t3", "place_age_s") == pytest.approx(120.0)
    assert col(row, "t3", "avail_utc") == R1.before(3) - timedelta(seconds=20)
    # open: each pool's first board (post - 70), at age 0
    row = built("open")[(R1.race_id, 1)]
    assert col(row, "open", "stamp_utc") == R1.before(70)
    assert col(row, "open", "place_stamp_utc") == R1.before(70)
    assert col(row, "open", "age_s") == pytest.approx(0.0)
    assert col(row, "open", "place_age_s") == pytest.approx(0.0)


def test_rule_1_still_takes_the_latest_stamp_by_post_minus_k_under_the_jravan_lag(
    data: Path,
) -> None:
    """The frozen block (rule 1) reads the JRA-VAN file and today's rule even with the logger's
    file beside it: R1 at t3 is the post - 3 board, out at post - 2 (after its checkpoint)."""
    row = built("t3", rule=1)[(R1.race_id, 2)]
    assert row["has_board_t3"] == 1
    assert col(row, "t3", "stamp_utc") == R1.before(3)
    assert col(row, "t3", "win_odds") == pytest.approx(win(2, 3))
    assert col(row, "t3", "place_lo") == pytest.approx(place(2, 3)[0])
    assert col(row, "t3", "avail_utc") == R1.before(3) + timedelta(seconds=JRAVAN.lag_s)
    assert not any(f"board_t3_{s}" in row for s in NEW_SUFFIXES), sorted(row)


# ---------------------------------------------------------------------------------------------
# eve and morning by availability
# ---------------------------------------------------------------------------------------------


def test_eve_and_morning_take_each_pools_board_out_by_midnight_and_nine_jst(data: Path) -> None:
    """R2: at eve (00:00 JST) the 23:57 JST boards are out for Place (23:58:40) but not for Win
    (00:00:30), so Win reads 23:50 JST; at morning (09:00 JST) Win reads 08:50 and Place 08:57,
    never the 09:00 JST board itself. Rule 1 takes 23:57 JST and 09:00 JST for both."""
    cases = {
        "eve": (at_jst(EVE, 23, 50), at_jst(EVE, 23, 57)),
        "morning": (at_jst(DAY, 8, 50), at_jst(DAY, 8, 57)),
    }
    old = {"eve": at_jst(EVE, 23, 57), "morning": at_jst(DAY, 9, 0)}
    for cp, (win_at, place_at) in cases.items():
        d = decision(R2, cp)
        rows = built(cp)
        w, p = R2.m(win_at), R2.m(place_at)
        win_out = win_at + timedelta(seconds=LOGGER_TOP.lag_s)
        place_out = place_at + timedelta(seconds=LOGGER_PLACE.lag_s)
        for h in range(1, R2.runners + 1):
            lo, hi = place(h, p)
            want = {
                "stamp_utc": win_at,
                "age_s": 600.0,
                "win_odds": win(h, w),
                "win_avail_utc": win_out,
                "place_stamp_utc": place_at,
                "place_age_s": 180.0,
                "place_lo": lo,
                "place_hi": hi,
                "place_avail_utc": place_out,
                "win_pool_yen": total(WIN, w),
                "place_pool_yen": total(PLACE, p),
                "quinella_pool_yen": total(QN, w),
                "avail_utc": place_out,
            }
            assert (d - win_at).total_seconds() == want["age_s"]  # by hand
            check(rows[(R2.race_id, h)], cp, want, (cp, h))
        legacy = built(cp, rule=1)
        for h in range(1, R2.runners + 1):
            assert col(legacy[(R2.race_id, h)], cp, "stamp_utc") == old[cp], (cp, h)


# ---------------------------------------------------------------------------------------------
# Coherent boards: never stitched; a page without a price passed over
# ---------------------------------------------------------------------------------------------


def test_a_partial_board_is_taken_as_it_is_and_never_filled_from_an_older_stamp(
    data: Path,
) -> None:
    """R3 at t3: both pools read post - 8 (the newest out by post - 3 and not post-close). It
    lacks horse 2's WIN row and the WIN total: horse 2 has no Win price (its Place price stands,
    its stamp the race's Win board's) and the WIN total is null. Rule 1 fills both from
    post - 10."""
    partial, older = R3.before(8), R3.before(10)
    rows = built("t3")
    for h in (2, 1, 3):
        lo, hi = place(h, 8)
        want = {
            "win_odds": None if h == 2 else win(h, 8),
            "win_pool_yen": None,
            "stamp_utc": partial,
            "age_s": 300.0,
            "place_stamp_utc": partial,
            "place_lo": lo,
            "place_hi": hi,
            "scratched": False,
            "place_pool_yen": total(PLACE, 8),
            "quinella_pool_yen": total(QN, 8),
        }
        check(rows[(R3.race_id, h)], "t3", want, h)
    two = built("t3", rule=1)[(R3.race_id, 2)]
    assert col(two, "t3", "win_odds") == pytest.approx(win(2, 10))
    assert col(two, "t3", "stamp_utc") == older
    assert col(two, "t3", "win_pool_yen") == pytest.approx(total(WIN, 10))


def test_a_page_without_a_price_is_passed_over_and_the_scratch_it_names_stays(data: Path) -> None:
    """R4 at t3: the post - 8 WIN page is out by post - 3 but has no price, so Win reads post - 10
    (its prices and its total); horse 3, whom that page names 'SCR', stays scratched with no
    prices though post - 10 prices it. Place reads its own post - 8 board. Rule 1 reads the
    dashes: no Win price for anyone."""
    rows = built("t3")
    for h in (1, 2):
        lo, hi = place(h, 8)
        want = {
            "stamp_utc": R4.before(10),
            "age_s": 420.0,
            "win_odds": win(h, 10),
            "place_stamp_utc": R4.before(8),
            "place_lo": lo,
            "place_hi": hi,
            "scratched": False,
            "win_pool_yen": total(WIN, 10),
            "place_pool_yen": total(PLACE, 8),
        }
        check(rows[(R4.race_id, h)], "t3", want, h)
    three = {"scratched": True, "win_odds": None, "place_lo": None, "place_hi": None}
    check(rows[(R4.race_id, 3)], "t3", three, 3)
    legacy = built("t3", rule=1)
    for h in (1, 2):
        assert missing(col(legacy[(R4.race_id, h)], "t3", "win_odds")), h


# ---------------------------------------------------------------------------------------------
# The invariant: nothing chosen is out after its checkpoint
# ---------------------------------------------------------------------------------------------


def test_every_availability_is_at_or_before_the_checkpoint_time(data: Path) -> None:
    for cp in CPS:
        if cp == "open":
            continue
        rows = built(cp)
        boarded = 0
        for (race_id, h), row in rows.items():
            if row[f"has_board_{cp}"] != 1:
                continue
            boarded += 1
            d = decision(BY_ID[race_id], cp)
            for suffix in ("avail_utc", "win_avail_utc", "place_avail_utc"):
                got = col(row, cp, suffix)
                if missing(got):
                    continue
                assert got <= d, (cp, race_id, h, suffix, got, d)
            for stamp, out in (
                ("stamp_utc", "win_avail_utc"),
                ("place_stamp_utc", "place_avail_utc"),
            ):
                if not missing(col(row, cp, stamp)):
                    assert col(row, cp, stamp) < col(row, cp, out), (cp, race_id, h, stamp)
        assert boarded > 0, cp
    # rule 1 does not hold it: R1's t3 board is out after post - 3
    row = built("t3", rule=1)[(R1.race_id, 1)]
    assert col(row, "t3", "avail_utc") > decision(R1, "t3")


# ---------------------------------------------------------------------------------------------
# The rule is versioned; the lag model is an input
# ---------------------------------------------------------------------------------------------


def test_the_rule_2_columns_are_rule_1s_and_each_pools_own_stamp_age_and_availability(
    data: Path,
) -> None:
    for cp in CPS:
        name = f"board_{cp}"
        old = [c.name for c in board_block.block(cp, rule=1).columns()]
        assert set(old) == {
            "race_id",
            "horse_id",
            *(f"{name}_{s}" for s in OLD_SUFFIXES),
            f"has_{name}",
        }, cp
        new = board_block.block(cp, rule=2).columns()
        assert {c.name for c in new} == {*old, *(f"{name}_{s}" for s in NEW_SUFFIXES)}, cp
        kinds = {c.name: c.kind for c in new}
        assert kinds[f"{name}_avail_utc"] == "avail" and kinds[f"has_{name}"] == "has", cp
        for suffix in NEW_SUFFIXES:
            assert kinds[f"{name}_{suffix}"] == "feature", (cp, suffix)
    # the file is the dictionary: the registered block's frame has its declared columns in order
    frame = frame_blocks.registry()["board_t3"].build(YEAR, spine())
    declared = [c.name for c in frame_blocks.registry()["board_t3"].columns()]
    assert list(frame.columns) == declared
    assert set(declared) >= {f"board_t3_{s}" for s in NEW_SUFFIXES}


def test_the_build_record_names_the_lag_model_it_was_built_under(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_year: the registered (rule 2) board_t3 records the logger lag file with its sha256
    and not the JRA-VAN one; rule 1 records the JRA-VAN file and not the logger's."""
    races = [fs.Race(r.race_id, r.post) for r in RACES]
    runners = [
        fs.Runner(r.race_id, horse, n) for r in RACES for n, horse in enumerate(r.horses, start=1)
    ]
    fs.write_store(data, races, runners)
    logger_key, jravan_key = "reports/logger-board-lag.json", "reports/jravan-board-lag.json"

    def inputs() -> dict:
        record = json.loads((frame_dir() / BUILD_DIR / f"board_t3-{YEAR}.json").read_text())
        return record["inputs"]

    def sha(key: str) -> str:
        return hashlib.sha256((data / key).read_bytes()).hexdigest()

    build_year(YEAR, blocks=["board_t3"])
    got = inputs()
    assert got.get(logger_key) == {"sha256": sha(logger_key), "of": "file"}, sorted(got)
    assert jravan_key not in got, sorted(got)
    monkeypatch.setattr(
        board_block, "BLOCKS", tuple(board_block.block(cp, rule=1) for cp in CPS), raising=True
    )
    build_year(YEAR, blocks=["board_t3"])
    got = inputs()
    assert got.get(jravan_key) == {"sha256": sha(jravan_key), "of": "file"}, sorted(got)
    assert logger_key not in got, sorted(got)
