"""Ticket #1130: the Team-Nave late-board blocks `tn_late_t15` ... `tn_late_t1` of the master frame.

Contract pinned here (the coder follows it):

- `frame/blocks/tn_late.py` declares, in `blocks.registry()`, one `runners` block `tn_late_t<k>`
  per k in (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1), rule 'avail', first_year 2020 (data from
  2020-09-26), 'teamnave' among its sources.
- They read the store table `teamnave_odds` (`processed/teamnave/teamnave_odds/<KIND>/<YYYY>.
  parquet`, `teamnave.tables.SCHEMA`, a row group per race day), kinds TAN (Win) and FUKU
  (Place), through the frame's read path (`spec.read_year` -> `read_store_table`): holdout days
  dropped, their row groups never read, even when the spine handed in names such a day.
- The lag is `board.snapshot.load_board_lag()` of `$HORSETRACK_DATA_DIR/reports/
  jravan-board-lag.json`, as the sibling board blocks read it (`captures.board_lag()`).
- Per spine runner (joined on horse_no = the row's `combination`), per pool, the board at k is the
  pool's latest *timed* snapshot (stamp_utc not null; a `PRE-LAST-ODDS` / `LAST-ODDS` label row is
  never picked) with stamp_utc <= post - k, post the spine's post_utc. Columns of `tn_late_t<k>`:
  - `_stamp_utc`: the picked Win snapshot's stamp;
  - `_age_s`: (post - k) - `_stamp_utc`, in seconds;
  - `_win_odds` (Win), `_place_lo`, `_place_hi` (Place odds, odds_hi): null where scratched;
  - `_scratched`: the runner's row is scratched on the picked board;
  - `_prev_stamp_utc`, `_prev_win_odds`: the timed Win snapshot just before the picked one (its
    stamp, the runner's odds on it); null without one or where the runner is scratched on it;
  - `_n_snapshots_10m`: the number of timed Win snapshots of the race stamped in the window
    (post - k - 10 min, post - k] (open at the older end, closed at post - k); 0 is a value;
  - `_post_close`: `_stamp_utc` is fewer than `post_close_min` minutes before the post (the board
    is kept, never dropped, decision 3a vs the ask for post - 2 and post - 1);
  - `tn_late_t<k>_avail_utc`: the latest of the picked Win and Place stamps + lag_s;
  - `has_tn_late_t<k>` (int8): 1 where the runner has a row on the picked board, else 0 with every
    other column null.
  No other column (keys first).
- Vendor gaps (`teamnave.gaps.vendor_gap`, the committed `config/teamnave.yaml`): a race in a
  `final_only` gap, and (the pinned rule for `partial`) a race in a `partial` gap, is missing at
  every k (has_ 0, every value null), whatever timed rows the table holds for it.

All data is synthetic, under tmp_path (HORSETRACK_DATA_DIR points there); the lag values are made
up (D21). Expected values are derived here from each race's snapshot offsets (minutes before the
post) and the price formulas below, never from the code under test. The gap races use the gap
days published in the committed config (2024-02-10 final_only; 2024-07-27 NII 12 and 2024-11-03
partial).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.teamnave.tables import SCHEMA as TN_SCHEMA

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import spine as spine_block
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.check import check_frame
from horsetrack.countries.japan.frame.load import load_frame
from horsetrack.countries.japan.frame.mask import decision_times, mask_at
from horsetrack.countries.japan.frame.spec import block_file, frame_dir

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

TOKYO = ZoneInfo("Asia/Tokyo")
YEAR = 2024
KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
NAMES = tuple(f"tn_late_t{k}" for k in KS)
KEYS = ("race_id", "horse_id")
SUFFIXES = (
    "stamp_utc",
    "age_s",
    "win_odds",
    "place_lo",
    "place_hi",
    "scratched",
    "prev_stamp_utc",
    "prev_win_odds",
    "n_snapshots_10m",
    "post_close",
    "avail_utc",
)
LABELS = ("PRE-LAST-ODDS", "LAST-ODDS")
LAG_A = BoardLag(lag_s=45, post_close_min=3)
LAG_B = BoardLag(lag_s=130, post_close_min=6)


def value_columns(k: int) -> list[str]:
    return [f"tn_late_t{k}_{s}" for s in SUFFIXES]


def all_columns(k: int) -> list[str]:
    return [*KEYS, *value_columns(k), f"has_tn_late_t{k}"]


# ---------------------------------------------------------------------------------------------
# The synthetic Team-Nave races
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TN:
    race_id: str
    post: str  # post_time_local, JST wall clock
    horses: tuple[str, ...]  # horse_ids on the boards; horse_no is the position + 1
    tan: tuple[int, ...]  # timed Win snapshots, minutes before the post, oldest first
    fuku: tuple[int, ...]  # timed Place snapshots, minutes before the post, oldest first
    labels: bool = True  # PRE-LAST-ODDS and LAST-ODDS rows in both pools
    scratched_at: tuple[tuple[int, int], ...] = ()  # (horse_no, offset): scratched at <= offset
    gap: bool = False  # in a vendor gap of the committed config: missing at every k
    extra: tuple[Runner, ...] = field(default_factory=tuple)  # spine runners on no board

    @property
    def day(self) -> date:
        return fs.day_of(self.race_id)

    @property
    def post_utc(self) -> datetime:
        post = fs.post_utc_of(self.day, self.post)
        assert post is not None
        return post

    @property
    def race_no(self) -> int:
        return fs.race_no_of(self.race_id)

    @property
    def nos(self) -> range:
        return range(1, len(self.horses) + 1)

    def stamp(self, offset: int) -> datetime:
        return self.post_utc - timedelta(minutes=offset)

    def scratched(self, h: int, offset: int) -> bool:
        return any(n == h and offset <= at for n, at in self.scratched_at)


def win_odds(race: TN, h: int, offset: int) -> float:
    return round(1.5 + 2.0 * h + 0.05 * offset + 0.01 * race.race_no + 0.001 * race.day.day, 3)


def place_odds(race: TN, h: int, offset: int) -> tuple[float, float]:
    lo = round(1.0 + 0.3 * h + 0.02 * offset + 0.001 * race.race_no, 3)
    return lo, round(lo + 0.4 + 0.1 * h, 3)


LABEL_WIN = 900.0  # + horse_no: a label snapshot's Win price, never on a board
LABEL_PLACE = 800.0

# 2024-06-01, post 15:40 JST = 06:40Z. Win and Place stamps differ at several k; horse 4 is
# scratched from the post - 6 min snapshots on; a spine runner 6 is on no board.
RA = TN(
    "jra:2024-06-01:TOK:11",
    "15:40",
    ("2021100111", "2021100112", "2021100113", "2021100114", "2021100115"),
    tan=(40, 25, 16, 13, 11, 10, 8, 6, 5, 3, 1),
    fuku=(40, 25, 16, 12, 11, 9, 7, 6, 4, 2, 1),
    scratched_at=((4, 6),),
    extra=(Runner("jra:2024-06-01:TOK:11", "2021100116", 6),),
)
# 2024-06-01, post 16:20 JST = 07:20Z: sparse boards, a pick older than its 10-minute window
RB = TN(
    "jra:2024-06-01:TOK:12",
    "16:20",
    ("2021100121", "2021100122", "2021100123"),
    tan=(30, 18, 2),
    fuku=(30, 18, 2),
)
# 2024-06-02, post 10:35 JST: only the two label snapshots, no timed board
RC = TN(
    "jra:2024-06-02:HAN:02",
    "10:35",
    ("2021200021", "2021200022", "2021200023"),
    tan=(),
    fuku=(),
)
# 2024-06-02, post 10:05 JST: the history starts at post - 7 min (no board at k >= 8)
RD = TN(
    "jra:2024-06-02:HAN:01",
    "10:05",
    ("2021200011", "2021200012", "2021200013", "2021200014"),
    tan=(7, 4, 1),
    fuku=(7, 4, 1),
    labels=False,
)
# the vendor's gaps (committed config): timed rows in the table all the same
G_FINAL = TN(
    "jra:2024-02-10:TOK:01",
    "10:05",
    ("2021300011", "2021300012", "2021300013"),
    tan=(20, 12, 6, 2),
    fuku=(20, 12, 6, 2),
    gap=True,
)
G_RACE = TN(  # partial, this race only
    "jra:2024-07-27:NII:12",
    "16:25",
    ("2021400121", "2021400122", "2021400123"),
    tan=(20, 12, 6, 2),
    fuku=(20, 12, 6, 2),
    gap=True,
)
G_BESIDE = TN(  # the same day and venue as G_RACE, not in a gap
    "jra:2024-07-27:NII:11",
    "15:45",
    ("2021400111", "2021400112", "2021400113"),
    tan=(20, 12, 6, 2),
    fuku=(20, 12, 6, 2),
)
G_DAY = TN(  # partial, the whole day
    "jra:2024-11-03:TOK:11",
    "15:40",
    ("2021500111", "2021500112", "2021500113"),
    tan=(20, 12, 6, 2),
    fuku=(20, 12, 6, 2),
    gap=True,
)
RACES = (RA, RB, RC, RD, G_FINAL, G_RACE, G_BESIDE, G_DAY)
# the first year with data: 2020-09-26 is the first day
R2020 = TN(
    "jra:2020-09-26:NAK:11",
    "15:25",
    ("2017100111", "2017100112"),
    tan=(12, 9, 3),
    fuku=(12, 9, 3),
)
# a day the holdout stand-in holds (in the holdout test only)
RH = TN(
    "jra:2024-06-08:TOK:11",
    "15:40",
    ("2021600111", "2021600112", "2021600113"),
    tan=(20, 12, 6, 2),
    fuku=(20, 12, 6, 2),
)
# a spine race with no Team-Nave row at all
RE = Race("jra:2024-06-02:HAN:03", "11:05")
RE_RUNNERS = (Runner(RE.race_id, "2021200031", 1), Runner(RE.race_id, "2021200032", 2))
# a race on a late day (no spine race) that pads the files past the held day's row group
PAD = "jra:2024-12-28:NAK:12"
PAD_ROWS = 2400


def by_race(races: tuple[TN, ...]) -> dict[str, TN]:
    return {r.race_id: r for r in races}


def stamp_label(when: datetime) -> str:
    return when.astimezone(TOKYO).strftime("%Y%m%d%H%M")


def tn_rows(race: TN, kind: str) -> list[dict]:
    """The race's `teamnave_odds` rows of one kind, in `teamnave.tables.SCHEMA`."""
    offsets = race.tan if kind == "TAN" else race.fuku
    rows = []

    def row(seq: int, label: str, stamp: datetime | None, h: int, odds, hi, scr: bool) -> dict:
        return {
            "race_id": race.race_id,
            "race_date": race.day,
            "kind": kind,
            "seq": seq,
            "stamp_label": label,
            "stamp_utc": stamp,
            "combination": str(h),
            "odds": odds,
            "odds_hi": hi,
            "scratched": scr,
            "is_holdout_day": False,
        }

    for seq, offset in enumerate(offsets):
        when = race.stamp(offset)
        for h in race.nos:
            scr = race.scratched(h, offset)
            if kind == "TAN":
                odds, hi = (None, None) if scr else (win_odds(race, h, offset), None)
            else:
                odds, hi = (None, None) if scr else place_odds(race, h, offset)
            rows.append(row(seq, stamp_label(when), when, h, odds, hi, scr))
    if race.labels:
        for i, label in enumerate(LABELS):
            for h in race.nos:
                if kind == "TAN":
                    odds, hi = LABEL_WIN + h + i, None
                else:
                    odds, hi = LABEL_PLACE + h + i, LABEL_PLACE + h + i + 0.5
                rows.append(row(len(offsets) + i, label, None, h, odds, hi, False))
    return rows


def pad_rows(kind: str) -> list[dict]:
    post = fs.post_utc_of(fs.day_of(PAD), "16:25")
    assert post is not None
    out = []
    for i in range(PAD_ROWS):
        when = post - timedelta(minutes=PAD_ROWS - i)
        out.append(
            {
                "race_id": PAD,
                "race_date": fs.day_of(PAD),
                "kind": kind,
                "seq": i,
                "stamp_label": stamp_label(when),
                "stamp_utc": when,
                "combination": "1",
                "odds": 2.0 + i / 1000,
                "odds_hi": 2.5 + i / 1000 if kind == "FUKU" else None,
                "scratched": False,
                "is_holdout_day": False,
            }
        )
    return out


def tn_path(data: Path, kind: str, year: int) -> Path:
    return data / "processed" / "teamnave" / "teamnave_odds" / kind / f"{year}.parquet"


def write_teamnave(data: Path, races: tuple[TN, ...], held: frozenset[date] = frozenset()) -> None:
    """Each kind and year's file, one row group per race day (as the builder writes them),
    uncompressed and without dictionaries so the pad day keeps the footer read off earlier days."""
    for kind in ("TAN", "FUKU"):
        for year in sorted({r.day.year for r in races}):
            rows = [x for r in races if r.day.year == year for x in tn_rows(r, kind)]
            if year == YEAR:
                rows += pad_rows(kind)
            for x in rows:
                x["is_holdout_day"] = x["race_date"] in held
            rows.sort(key=lambda x: (x["race_date"], x["race_id"]))
            path = tn_path(data, kind, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(
                path, TN_SCHEMA, compression="none", use_dictionary=False
            ) as writer:
                for day in sorted({x["race_date"] for x in rows}):
                    part = pa.Table.from_pylist(
                        [x for x in rows if x["race_date"] == day], schema=TN_SCHEMA
                    )
                    writer.write_table(part, row_group_size=part.num_rows)


def write_lag(data: Path, lag: BoardLag) -> None:
    path = data / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")


def store_of(races: tuple[TN, ...]) -> tuple[list[Race], list[Runner]]:
    out_races = [Race(r.race_id, r.post) for r in races] + [RE]
    runners = [Runner(r.race_id, h, n) for r in races for n, h in enumerate(r.horses, 1)]
    runners += [x for r in races for x in r.extra] + list(RE_RUNNERS)
    return out_races, runners


def world(data: Path, races: tuple[TN, ...], held: frozenset[date] = frozenset()) -> None:
    fs.write_store(data, *store_of(races))
    write_teamnave(data, races, held)


def tn_module():
    return importlib.import_module("horsetrack.countries.japan.frame.blocks.tn_late")


def hold(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days, for the store reader and the block alike."""
    asked = fs.stand_in(monkeypatch, held)
    monkeypatch.setattr(tn_module(), "is_holdout_day", holdout_module.is_holdout_day, raising=False)
    return asked


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    world(root, (*RACES, R2020))
    write_lag(root, LAG_A)
    return root


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(data: Path, lag: BoardLag, year: int = YEAR) -> dict[int, dict[tuple, dict]]:
    """Build every tn_late block of `year` under `lag`; k -> (race_id, horse_id) -> row."""
    write_lag(data, lag)
    for name in NAMES:
        block_of(name)
    build_year(year, blocks=list(NAMES))
    races, runners = store_of((*RACES, R2020))
    keys = [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(races, runners, year)]
    out = {}
    for k, name in zip(KS, NAMES, strict=True):
        path = frame_dir() / block_file(block_of(name), year)
        rows = fs.plain_rows(pq.read_table(path))
        assert [(r["race_id"], r["horse_id"]) for r in rows] == keys, name
        out[k] = {(r["race_id"], r["horse_id"]): r for r in rows}
    return out


def missing(value: object) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def utc_of(value: object) -> datetime:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.to_pydatetime()


def col(row: dict, k: int, suffix: str) -> object:
    return row[f"tn_late_t{k}_{suffix}"]


# ---------------------------------------------------------------------------------------------
# The expected boards, from the offsets
# ---------------------------------------------------------------------------------------------


def pick(offsets: tuple[int, ...], k: int) -> int | None:
    """The latest timed snapshot stamped at or before post - k: the smallest offset >= k."""
    eligible = [o for o in offsets if o >= k]
    return min(eligible) if eligible else None


def expected(race: TN, h: int, k: int, lag: BoardLag) -> dict | None:
    if race.gap or h not in race.nos:
        return None
    w, p = pick(race.tan, k), pick(race.fuku, k)
    if w is None:
        assert p is None, "the fixtures keep Win and Place starting together"
        return None
    assert p is not None
    scr = race.scratched(h, w)
    assert scr == race.scratched(h, p), "the fixtures keep Win and Place scratched together"
    lo, hi = place_odds(race, h, p)
    older = [o for o in race.tan if o > w]
    prev = min(older) if older else None
    return {
        "stamp_utc": race.stamp(w),
        "age_s": float((w - k) * 60),
        "win_odds": None if scr else win_odds(race, h, w),
        "place_lo": None if scr else lo,
        "place_hi": None if scr else hi,
        "scratched": scr,
        "prev_stamp_utc": None if prev is None else race.stamp(prev),
        "prev_win_odds": (
            None if prev is None or race.scratched(h, prev) else win_odds(race, h, prev)
        ),
        "n_snapshots_10m": sum(1 for o in race.tan if k <= o < k + 10),
        "post_close": w < lag.post_close_min,
        "avail_utc": race.stamp(min(w, p)) + timedelta(seconds=lag.lag_s),
    }


def check_row(row: dict, want: dict | None, k: int, label: object) -> None:
    flag = row[f"has_tn_late_t{k}"]
    if want is None:
        assert flag == 0, label
        for name in value_columns(k):
            assert missing(row[name]), (label, name, row[name])
        return
    assert flag == 1, label
    for suffix in ("stamp_utc", "avail_utc", "prev_stamp_utc"):
        got = col(row, k, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert not missing(got) and utc_of(got) == want[suffix], (label, suffix, got)
    assert col(row, k, "age_s") == pytest.approx(want["age_s"], abs=1e-6), label
    assert bool(col(row, k, "scratched")) is want["scratched"], label
    assert bool(col(row, k, "post_close")) is want["post_close"], label
    assert col(row, k, "n_snapshots_10m") == want["n_snapshots_10m"], label
    for suffix in ("win_odds", "place_lo", "place_hi", "prev_win_odds"):
        got = col(row, k, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert got == pytest.approx(want[suffix], rel=1e-6), (label, suffix, got)


def check_all(rows: dict[int, dict[tuple, dict]], lag: BoardLag, races: tuple[TN, ...]) -> None:
    found = by_race(races)
    for k in KS:
        for (race_id, horse_id), row in rows[k].items():
            label = (k, lag, race_id, horse_id)
            race = found.get(race_id)
            if race is None or horse_id not in race.horses:
                check_row(row, None, k, label)
                continue
            h = race.horses.index(horse_id) + 1
            check_row(row, expected(race, h, k, lag), k, label)


# ---------------------------------------------------------------------------------------------
# The blocks are registered
# ---------------------------------------------------------------------------------------------


def test_twelve_tn_late_blocks_are_registered(data: Path) -> None:
    found = frame_blocks.registry()
    mine = sorted(n for n in found if n.startswith("tn_late"))
    assert mine == sorted(NAMES), mine
    for name in NAMES:
        block = found[name]
        assert (block.panel, block.rule) == ("runners", "avail"), name
        assert block.first_year == 2020, name
        assert "teamnave" in block.sources, (name, block.sources)
        declared = [c.name for c in block.columns()]
        k = int(name.rsplit("t", 1)[1])
        assert declared[:2] == list(KEYS), (name, declared)
        assert sorted(declared) == sorted(all_columns(k)), (name, declared)
        kinds = {c.name: c.kind for c in block.columns()}
        assert kinds[f"tn_late_t{k}_avail_utc"] == "avail", name
        assert kinds[f"has_tn_late_t{k}"] == "has", name
        assert not any(c.kind == "label" for c in block.columns()), name


# ---------------------------------------------------------------------------------------------
# DoD: the board stamped <= post - k at every k; NaN without one
# ---------------------------------------------------------------------------------------------


def test_each_k_takes_the_latest_timed_board_stamped_by_post_minus_k(data: Path) -> None:
    for lag in (LAG_A, LAG_B):
        rows = built(data, lag)
        check_all(rows, lag, RACES)  # every runner at every k, under both lags
    # by hand, TOK:11 (post 06:40Z), horse 1: k 9 takes the post - 10 Win board and the post - 9
    # Place board; k 4 the post - 5 Win board
    rows = built(data, LAG_A)
    one = (RA.race_id, RA.horses[0])
    assert utc_of(col(rows[9][one], 9, "stamp_utc")) == fs.utc("2024-06-01T06:30:00Z")
    assert col(rows[9][one], 9, "win_odds") == pytest.approx(win_odds(RA, 1, 10))
    assert col(rows[9][one], 9, "place_lo") == pytest.approx(place_odds(RA, 1, 9)[0])
    assert col(rows[4][one], 4, "age_s") == pytest.approx(60)
    # a stamp exactly at post - k is on the k board: TOK:11's post - 11 snapshot at k 11
    assert utc_of(col(rows[11][one], 11, "stamp_utc")) == fs.utc("2024-06-01T06:29:00Z")
    assert col(rows[11][one], 11, "age_s") == pytest.approx(0)
    # different k, different boards: TOK:11's Win odds move with k
    values = [col(rows[k][one], k, "win_odds") for k in KS]
    assert len({round(v, 6) for v in values}) == len({pick(RA.tan, k) for k in KS}), values


def test_a_missing_board_is_null_never_a_later_stamp_or_another_k(data: Path) -> None:
    rows = built(data, LAG_A)
    # HAN:01's history starts at post - 7: no board at k 15 to 8, never the later snapshot
    for k in KS:
        for horse_id in RD.horses:
            row = rows[k][(RD.race_id, horse_id)]
            want = 1 if k <= 7 else 0
            assert row[f"has_tn_late_t{k}"] == want, (k, horse_id)
            if not want:
                assert all(missing(row[c]) for c in value_columns(k)), (k, horse_id)
    # a spine race without a Team-Nave row, and a runner no board names
    for k in KS:
        for key in [(r.race_id, r.horse_id) for r in RE_RUNNERS] + [
            (x.race_id, x.horse_id) for x in RA.extra
        ]:
            row = rows[k][key]
            assert row[f"has_tn_late_t{k}"] == 0, (k, key)
            assert all(missing(row[c]) for c in value_columns(k)), (k, key)
    # HAN:01 at k 7: no Win snapshot before the picked one
    row = rows[7][(RD.race_id, RD.horses[0])]
    assert missing(col(row, 7, "prev_stamp_utc")) and missing(col(row, 7, "prev_win_odds"))


# ---------------------------------------------------------------------------------------------
# DoD: label snapshots are never picked; a scratched runner reads scratched with null odds
# ---------------------------------------------------------------------------------------------


def test_label_snapshots_are_never_picked(data: Path) -> None:
    rows = built(data, LAG_A)
    # a race with only PRE-LAST-ODDS and LAST-ODDS: no board at any k
    for k in KS:
        for horse_id in RC.horses:
            row = rows[k][(RC.race_id, horse_id)]
            assert row[f"has_tn_late_t{k}"] == 0, (k, horse_id)
            assert all(missing(row[c]) for c in value_columns(k)), (k, horse_id)
    # no label price anywhere, though TOK:11 and TOK:12 carry label rows after their last stamp
    for k in KS:
        for row in rows[k].values():
            for suffix in ("win_odds", "prev_win_odds", "place_lo", "place_hi"):
                value = col(row, k, suffix)
                assert missing(value) or value < LABEL_PLACE, (k, suffix, value)
            if row[f"has_tn_late_t{k}"] == 1:
                assert not missing(col(row, k, "stamp_utc")), k


def test_a_scratched_runner_reads_scratched_with_null_odds(data: Path) -> None:
    rows = built(data, LAG_A)
    four = (RA.race_id, RA.horses[3])
    for k in KS:
        row = rows[k][four]
        assert row[f"has_tn_late_t{k}"] == 1, k  # scratched, still on the board
        scr = pick(RA.tan, k) <= 6
        assert bool(col(row, k, "scratched")) is scr, k
        for suffix in ("win_odds", "place_lo", "place_hi"):
            assert missing(col(row, k, suffix)) is scr, (k, suffix)
    # k 7 takes post - 8 (priced); k 6 post - 6 (scratched), its previous post - 8 priced; k 5
    # post - 5, its previous post - 6 scratched
    assert col(rows[7][four], 7, "win_odds") == pytest.approx(win_odds(RA, 4, 8))
    assert col(rows[6][four], 6, "prev_win_odds") == pytest.approx(win_odds(RA, 4, 8))
    assert missing(col(rows[5][four], 5, "prev_win_odds"))
    # the race's other runners stay priced
    assert col(rows[5][(RA.race_id, RA.horses[2])], 5, "win_odds") == pytest.approx(
        win_odds(RA, 3, 5)
    )


# ---------------------------------------------------------------------------------------------
# The previous board and the 10-minute count
# ---------------------------------------------------------------------------------------------


def test_prev_board_and_the_ten_minute_count(data: Path) -> None:
    rows = built(data, LAG_A)
    # (race, k) -> (prev offset or None, count in (post - k - 10, post - k]), by hand
    cases = {
        (RA, 15): (25, 1),  # [15, 25): 16; post - 25 is the open end
        (RA, 11): (13, 3),  # 16, 13, 11
        (RA, 6): (8, 5),  # 13, 11, 10, 8, 6; 16 is the open end
        (RA, 1): (3, 6),  # 10, 8, 6, 5, 3, 1; 11 is the open end
        (RB, 15): (30, 1),
        (RB, 8): (30, 0),  # the pick (post - 18) lies on the window's open end
        (RB, 3): (30, 0),
        (RB, 2): (18, 1),
        (RD, 4): (7, 2),
    }
    for (race, k), (prev, n) in cases.items():
        for h, horse_id in enumerate(race.horses, start=1):
            row = rows[k][(race.race_id, horse_id)]
            label = (race.race_id, k, h)
            assert row[f"has_tn_late_t{k}"] == 1, label
            assert utc_of(col(row, k, "prev_stamp_utc")) == race.stamp(prev), label
            if race.scratched(h, prev):  # TOK:11's horse 4 from post - 6 on
                assert missing(col(row, k, "prev_win_odds")), label
            else:
                got = col(row, k, "prev_win_odds")
                assert got == pytest.approx(win_odds(race, h, prev)), label
            assert col(row, k, "n_snapshots_10m") == n, label


# ---------------------------------------------------------------------------------------------
# post_close: carried as a flag, the board kept
# ---------------------------------------------------------------------------------------------


def test_post_close_flags_the_board_and_keeps_it(data: Path) -> None:
    one = (RA.race_id, RA.horses[0])
    # (lag, k) -> post_close, TOK:11's Win picks: k 1 -> 1, k 2 and 3 -> 3, k 4 -> 5, k 6 -> 6
    cases = {
        (LAG_A, 1): True,
        (LAG_A, 2): False,  # post - 3 is not fewer than 3 minutes before the post
        (LAG_A, 3): False,
        (LAG_A, 6): False,
        (LAG_B, 1): True,
        (LAG_B, 4): True,  # post - 5 under post_close_min 6
        (LAG_B, 5): True,
        (LAG_B, 6): False,
        (LAG_B, 15): False,
    }
    for lag in (LAG_A, LAG_B):
        rows = built(data, lag)
        for (case_lag, k), flag in cases.items():
            if case_lag != lag:
                continue
            row = rows[k][one]
            assert row[f"has_tn_late_t{k}"] == 1, (lag, k)  # never dropped
            assert bool(col(row, k, "post_close")) is flag, (lag, k)
            assert not missing(col(row, k, "win_odds")), (lag, k)


# ---------------------------------------------------------------------------------------------
# DoD: avail_utc is stamp + lag_s; mask_at hides a k's board before its avail
# ---------------------------------------------------------------------------------------------


def test_avail_is_the_latest_stamp_plus_lag(data: Path) -> None:
    for lag in (LAG_A, LAG_B):
        rows = built(data, lag)
        one = (RA.race_id, RA.horses[0])
        # k 9: Win post - 10, Place post - 9 -> the later, post - 9, + lag
        assert utc_of(col(rows[9][one], 9, "avail_utc")) == fs.utc(
            "2024-06-01T06:31:00Z"
        ) + timedelta(seconds=lag.lag_s)
        # k 10: Win post - 10, Place post - 11 -> post - 10 + lag
        assert utc_of(col(rows[10][one], 10, "avail_utc")) == fs.utc(
            "2024-06-01T06:30:00Z"
        ) + timedelta(seconds=lag.lag_s)
        # k 15 at TOK:12: post - 18 + lag
        row = rows[15][(RB.race_id, RB.horses[1])]
        assert utc_of(col(row, 15, "avail_utc")) == fs.utc("2024-06-01T07:02:00Z") + timedelta(
            seconds=lag.lag_s
        )


def test_mask_at_hides_a_boards_values_before_its_avail(data: Path) -> None:
    lag = LAG_B
    rows = built(data, lag)
    registry = frame_blocks.registry()
    for k in (11, 9, 2):
        name = f"tn_late_t{k}"
        blocks = {"spine": registry["spine"], name: registry[name]}
        frame = load_frame([YEAR], groups=[name], blocks=blocks)
        avail = pd.to_datetime(frame[f"{name}_avail_utc"], utc=True)
        has = frame[f"has_{name}"].to_numpy() == 1
        assert has.sum() > 0, k
        win = f"{name}_win_odds"
        priced = has & frame[win].notna().to_numpy()
        # a second before each board's avail: every board hidden
        before = avail.where(has) - pd.Timedelta(seconds=1)
        t = before.fillna(pd.Timestamp("2024-01-01", tz="UTC"))
        masked = mask_at(frame, t, blocks=blocks)
        assert (masked[f"has_{name}"].to_numpy()[has] == 0).all(), k
        assert masked[win].isna().to_numpy()[has].all(), k
        # at its avail: shown with its values
        t = avail.fillna(pd.Timestamp("2024-01-01", tz="UTC"))
        masked = mask_at(frame, t, blocks=blocks)
        assert (masked[f"has_{name}"].to_numpy()[has] == 1).all(), k
        assert (masked[win].to_numpy()[priced] == frame[win].to_numpy()[priced]).all(), k
        # at post - k: shown exactly where stamp + lag_s <= post - k
        at = decision_times(frame, k)
        masked = mask_at(frame, at, blocks=blocks)
        for i in range(len(frame)):
            key = (frame["race_id"].iloc[i], frame["horse_id"].iloc[i])
            if not has[i]:
                continue
            known = utc_of(col(rows[k][key], k, "avail_utc")) <= utc_of(at.iloc[i])
            assert masked[f"has_{name}"].iloc[i] == int(known), (k, key)
        # both outcomes occur at post - k (lag 130 s): TOK:11 at k 11 (stamp post - 11) is hidden,
        # TOK:12 at k 11 (stamp post - 18) is shown
        if k == 11:
            pairs = zip(frame["race_id"], frame["horse_id"], strict=True)
            index = {key: i for i, key in enumerate(pairs)}
            assert masked[f"has_{name}"].iloc[index[(RA.race_id, RA.horses[0])]] == 0
            assert masked[f"has_{name}"].iloc[index[(RB.race_id, RB.horses[0])]] == 1


# ---------------------------------------------------------------------------------------------
# Vendor gaps: missing, never "no change"
# ---------------------------------------------------------------------------------------------


def test_vendor_gap_races_are_missing_at_every_k(data: Path) -> None:
    rows = built(data, LAG_A)
    for race in (G_FINAL, G_RACE, G_DAY):
        for k in KS:
            for horse_id in race.horses:
                row = rows[k][(race.race_id, horse_id)]
                assert row[f"has_tn_late_t{k}"] == 0, (race.race_id, k, horse_id)
                assert all(missing(row[c]) for c in value_columns(k)), (race.race_id, k)
    # the race beside the partial race's gap (same day, venue) is read as usual
    for k in KS:
        for h, horse_id in enumerate(G_BESIDE.horses, start=1):
            row = rows[k][(G_BESIDE.race_id, horse_id)]
            check_row(row, expected(G_BESIDE, h, k, LAG_A), k, (G_BESIDE.race_id, k))
            assert row[f"has_tn_late_t{k}"] == 1, (k, horse_id)


# ---------------------------------------------------------------------------------------------
# DoD: built for every year with data; the frame's check passes
# ---------------------------------------------------------------------------------------------


def test_files_build_for_each_year_and_pass_the_frame_check(data: Path) -> None:
    registry = frame_blocks.registry()
    blocks = {"spine": registry["spine"], **{n: registry[n] for n in NAMES}}
    for year, races in ((2020, (R2020,)), (YEAR, RACES)):
        rows = built(data, LAG_A, year)
        check_all(rows, LAG_A, races)
        result = check_frame([year], blocks=blocks)
        assert result.failures == [], (year, result.failures)
        for name in NAMES:
            path = frame_dir() / block_file(registry[name], year)
            schema = pq.read_schema(path)
            declared = {c.name: c for c in registry[name].columns()}
            assert schema.names == list(declared), (year, name)
            assert schema.field(f"has_{name}").type == pa.int8(), name
            avail = schema.field(f"{name}_avail_utc").type
            assert pa.types.is_timestamp(avail) and avail.tz in ("UTC", "+00:00"), name
            assert pa.types.is_timestamp(schema.field(f"{name}_stamp_utc").type), name
            assert pa.types.is_timestamp(schema.field(f"{name}_prev_stamp_utc").type), name
    # 2020's race (the first day with data) has its boards
    rows = built(data, LAG_A, 2020)
    assert rows[3][(R2020.race_id, R2020.horses[0])]["has_tn_late_t3"] == 1


# ---------------------------------------------------------------------------------------------
# DoD: no holdout day is read (D14)
# ---------------------------------------------------------------------------------------------


def test_holdout_day_is_never_read(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    races = (*RACES, RH)
    held = frozenset({RH.day})
    world(data, races, held)
    full_spine = spine_block.build_spine(YEAR)  # the held day in it, built before the hold
    assert RH.race_id in set(full_spine["race_id"])
    registry = frame_blocks.registry()
    with monkeypatch.context() as mp:
        asked = hold(mp, held)
        spies = {kind: fs.ByteSpy(mp, tn_path(data, kind, YEAR).parent) for kind in ("TAN", "FUKU")}
        for k in KS:
            name = f"tn_late_t{k}"
            frame = registry[name].build(YEAR, full_spine.copy())
            assert len(frame) == len(full_spine), k
            held_rows = frame.loc[frame["race_id"] == RH.race_id]
            assert len(held_rows) == len(RH.horses), k
            assert (held_rows[f"has_{name}"] == 0).all(), k
            for c in value_columns(k):
                assert held_rows[c].isna().all(), (k, c)
            dev = frame.loc[frame["race_id"] == RA.race_id]
            assert (dev[f"has_{name}"] == 1).sum() == len(RA.horses), k
        assert RH.day in set(asked), "the holdout rule was not asked about the held day"
        for kind, spy in spies.items():
            layout, read = spy.groups_read(f"{YEAR}.parquet")
            held_groups = {g for g, days in enumerate(layout.days) if RH.day in days}
            dev_groups = {g for g, days in enumerate(layout.days) if fs.day_of(RA.race_id) in days}
            assert len(held_groups) == 1 and len(dev_groups) == 1, (kind, layout.days)
            assert not layout.touched(layout.footer) & held_groups, (
                f"{kind}: the fixture is too small, its footer read covers the held day"
            )
            assert not read & held_groups, f"{kind}: the held day's row group was read"
            assert dev_groups <= read, f"{kind}: the development day was not read"
        # the build under the hold: no held row, the rest as before
        rows = built(data, LAG_A)
        for k in KS:
            assert not any(key[0] == RH.race_id for key in rows[k]), k
        check_all(rows, LAG_A, RACES)
