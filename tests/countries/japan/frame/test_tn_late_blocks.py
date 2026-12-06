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

Ticket #1147 (the one availability rule with Team-Nave's own lag) amends the contract above:

- `tn_late.RULES == (1, 2)`; `tn_late.block(k, *, rule=2) -> Block` gives `tn_late_t<k>` under
  that rule; the registered blocks (`BLOCKS`) are rule 2's. Rule 1 is the #1130/#1141 block,
  kept so frozen builds stay reproducible: the contract above as it stood (the JRA-VAN lag file,
  the latest stamp whatever its prices, the snapshot before it by position, every snapshot in the
  window counted, `avail_utc` the later stamp + lag, `post_close` from post_close_min), its
  columns the eleven above.
- Rule 2's lag is Team-Nave's calibrated lag, `teamnave.parity.load_lag()`: the private file
  `$HORSETRACK_DATA_DIR/reports/teamnave-board-lag.json` (`parity.LAG_FILE`), JSON with at least
  `lag_s` and `adverse_lag_s` (seconds, numbers; extra keys ignored). It is read first: without it
  the build raises `parity.TeamNaveLagUnknown` before any Team-Nave file is opened. The JRA-VAN
  lag file is never read (its absence changes nothing; a decoy one is written here).
- Rule 2 picks each pool's board with `board.availability.board_available` on the race's rows of
  that pool (a Team-Nave row is out at its stamp + lag_s), decision post - k + lag_s, cutoff
  post - k: the latest board stamped by the cutoff with a price, repeated polls of one stamp one
  board (its last poll's prices), a board without a price (a page of dashes: odds null, not
  scratched) passed over for the older priced one, the runners a passed-over board names
  scratched staying scratched. Win and Place are picked apart: Place never moves a Win column.
- Rule 2's columns are rule 1's eleven and `_win_avail_utc` (the Win board's stamp + lag_s),
  `_place_stamp_utc`, `_place_age_s` ((post - k) - the Place stamp, seconds) and
  `_place_avail_utc` (the Place stamp + lag_s), each null without that pool's board, all of kind
  "feature". `_avail_utc` (the block's "avail" column, the mask's) stays the later of the Win and
  Place availabilities, so no value shows before it is out. `_scratched` and the null odds cover
  the newer scratches too. `_prev_stamp_utc` / `_prev_win_odds` are the board `board_available`
  names at the same decision with the cutoff one minute before the picked Win stamp (a board of
  another stamp, never another poll of the same one). `_n_snapshots_10m` counts the distinct
  priced Win boards out by the decision stamped in (post - k - 10 min, post - k].
  `_post_close` is "the named board (stamp_utc) is out, stamp + lag_s, at or after the post".

Ticket #1258 (the latest coherent pool board available at the decision) amends it again:

- `tn_late.RULES == (1, 2, 3)`; the registered blocks (`BLOCKS`) are rule 3's, its columns rule
  2's. Rules 1 and 2 stay selectable with `tn_late.block(k, rule=...)`; the tests above pin rule 2
  (the `data` fixture puts `block(k, rule=2)` in the registry's place) and rule 1 (`built`).
- Rule 3: the decision is the cutoff, post - k min, never moved by a lag. A Team-Nave row is out
  at its stamp + the logger lag model's lag of its pool (`board.snapshot.load_board_lag(pool=)`,
  WIN for TAN and PLACE for FUKU, `reports/logger-board-lag.json`, an input of the build), never
  Team-Nave's own calibrated lag. Each pool's board is the one `board_available` names at
  decision = cutoff = post - k with that lag, so every board used is out by post - k:
  `_stamp_utc`, `_age_s` and `_win_avail_utc` (stamp + the WIN lag) are the Win board's,
  `_place_stamp_utc`, `_place_age_s`, `_place_avail_utc` (stamp + the PLACE lag) the Place
  board's, `_avail_utc` the later availability.
"""

from __future__ import annotations

import hashlib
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
from horsetrack.countries.japan.frame.build import BUILD_DIR, build_year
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
SUFFIXES_V1 = (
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
NEW_SUFFIXES = ("win_avail_utc", "place_stamp_utc", "place_age_s", "place_avail_utc")  # #1147
SUFFIXES = (*SUFFIXES_V1, *NEW_SUFFIXES)
TIME_SUFFIXES = ("stamp_utc", "avail_utc", "prev_stamp_utc", "win_avail_utc", "place_stamp_utc",
                 "place_avail_utc")  # fmt: skip
LABELS = ("PRE-LAST-ODDS", "LAST-ODDS")
# rule 1 (frozen): the JRA-VAN lag file's BoardLag
LAG_A = BoardLag(lag_s=45, post_close_min=3)
LAG_B = BoardLag(lag_s=130, post_close_min=6)


@dataclass(frozen=True)
class TNLag:
    """Team-Nave's calibrated lag as the private lag file holds it (#1147; made-up values)."""

    lag_s: float
    adverse_lag_s: float


# rule 2: Team-Nave's lag. TN_A is fractional (a median of an even count); TN_B is exactly three
# minutes, so a board stamped post - 3 is out exactly at the post.
TN_A = TNLag(lag_s=79.5, adverse_lag_s=102.0)
TN_B = TNLag(lag_s=180.0, adverse_lag_s=240.0)
JRAVAN_DECOY = BoardLag(lag_s=165, post_close_min=9)  # never read by rule 2
TN_DECOY = TNLag(lag_s=7.0, adverse_lag_s=11.0)  # never read by rule 1
TN_LAG_FILE = "teamnave-board-lag.json"


def value_columns(k: int, rule: int = 2) -> list[str]:
    return [f"tn_late_t{k}_{s}" for s in (SUFFIXES if rule == 2 else SUFFIXES_V1)]


def all_columns(k: int, rule: int = 2) -> list[str]:
    return [*KEYS, *value_columns(k, rule), f"has_tn_late_t{k}"]


# ---------------------------------------------------------------------------------------------
# The synthetic Team-Nave races
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TN:
    race_id: str
    post: str  # post_time_local, JST wall clock
    horses: tuple[str, ...]  # horse_ids on the boards; horse_no is the position + 1
    # timed Win snapshots, minutes before the post, oldest first; an offset repeated is the same
    # stamp polled again (#1147), each poll's prices its own
    tan: tuple[int, ...]
    fuku: tuple[int, ...]  # timed Place snapshots, minutes before the post, oldest first
    labels: bool = True  # PRE-LAST-ODDS and LAST-ODDS rows in both pools
    scratched_at: tuple[tuple[int, int], ...] = ()  # (horse_no, offset): scratched at <= offset
    gap: bool = False  # in a vendor gap of the committed config: missing at every k
    extra: tuple[Runner, ...] = field(default_factory=tuple)  # spine runners on no board
    # Win offsets whose board is a page of dashes (#1147): every runner unpriced (odds null), the
    # scratched runners still flagged scratched
    dash: tuple[int, ...] = ()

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


def win_odds(race: TN, h: int, offset: int, poll: int = 0) -> float:
    base = 1.5 + 2.0 * h + 0.05 * offset + 0.01 * race.race_no + 0.001 * race.day.day
    return round(base + 0.3 * poll, 3)


def place_odds(race: TN, h: int, offset: int, poll: int = 0) -> tuple[float, float]:
    lo = round(1.0 + 0.3 * h + 0.02 * offset + 0.001 * race.race_no + 0.1 * poll, 3)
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
# #1147, 2024-06-01, post 15:00 JST = 06:00Z: the Win stamp post - 8 polled three times (each
# poll's prices its own), the Win board stamped post - 5 a page of dashes naming horse 2
# scratched (horse 2 scratched in both pools from post - 5 on), Place stamped at post - 10 and
# post - 6 where Win has none (Place newer than Win at k 10 and 6) and Win at post - 9 where Place
# has none
RF = TN(
    "jra:2024-06-01:TOK:10",
    "15:00",
    ("2021100101", "2021100102", "2021100103", "2021100104", "2021100105"),
    tan=(14, 12, 9, 8, 8, 8, 5, 4, 3, 2),
    fuku=(14, 12, 10, 8, 6, 5, 4, 3, 2),
    scratched_at=((2, 5),),
    dash=(5,),
)
RACES = (RA, RB, RC, RD, RF, G_FINAL, G_RACE, G_BESIDE, G_DAY)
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
        poll = offsets[:seq].count(offset)  # the same stamp polled again
        dashes = kind == "TAN" and offset in race.dash
        for h in race.nos:
            scr = race.scratched(h, offset)
            if scr or dashes:
                odds, hi = None, None
            elif kind == "TAN":
                odds, hi = win_odds(race, h, offset, poll), None
            else:
                odds, hi = place_odds(race, h, offset, poll)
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
    """The JRA-VAN lag file (#791's format): rule 1's lag."""
    path = data / "reports" / "jravan-board-lag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min, "note": "synthetic"}
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_tn_lag(data: Path, lag: TNLag) -> None:
    """Team-Nave's calibrated lag file (#1147): rule 2's lag."""
    path = data / "reports" / TN_LAG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lag_s": lag.lag_s, "adverse_lag_s": lag.adverse_lag_s, "note": "synthetic"}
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


REGISTERED = tn_module().BLOCKS  # the registry's tn_late blocks, as imported (#1258: rule 3's)


def hold(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days, for the store reader and the block alike."""
    asked = fs.stand_in(monkeypatch, held)
    monkeypatch.setattr(tn_module(), "is_holdout_day", holdout_module.is_holdout_day, raising=False)
    return asked


@pytest.fixture
def registered_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic world under the registry's own blocks (#1258: rule 3's)."""
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    hold(monkeypatch, frozenset())
    world(root, (*RACES, R2020))
    write_tn_lag(root, TN_A)
    write_lag(root, JRAVAN_DECOY)
    return root


@pytest.fixture
def data(registered_data: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic world under rule 2, which #1147's tests pin (#1258 moves the registry to rule
    3): `tn_late.block(k, rule=2)` stands in the registry's place."""
    module = tn_module()
    monkeypatch.setattr(module, "BLOCKS", tuple(module.block(k, rule=2) for k in KS))
    return registered_data


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(
    data: Path,
    lag: TNLag | BoardLag,
    year: int = YEAR,
    *,
    rule: int = 2,
    ks: tuple[int, ...] = KS,
) -> dict[int, dict[tuple, dict]]:
    """Build the tn_late blocks of `ks` for `year` under `lag`; k -> (race_id, horse_id) -> row.
    Rule 2 (the registered blocks) reads Team-Nave's lag file, `lag` a TNLag, a decoy JRA-VAN lag
    file beside it; rule 1 (`tn_late.block(k, rule=1)` put in the registry's place) reads the
    JRA-VAN lag file, `lag` a BoardLag, a decoy Team-Nave lag file beside it."""
    names = [f"tn_late_t{k}" for k in ks]
    if rule == 2:
        assert isinstance(lag, TNLag)
        write_tn_lag(data, lag)
        write_lag(data, JRAVAN_DECOY)
        return _built(year, ks, names)
    assert isinstance(lag, BoardLag)
    write_lag(data, lag)
    write_tn_lag(data, TN_DECOY)
    module = tn_module()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, "BLOCKS", tuple(module.block(k, rule=1) for k in KS))
        return _built(year, ks, names)


def _built(year: int, ks: tuple[int, ...], names: list[str]) -> dict[int, dict[tuple, dict]]:
    for name in names:
        block_of(name)
    build_year(year, blocks=names)
    races, runners = store_of((*RACES, R2020))
    keys = [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(races, runners, year)]
    out = {}
    for k, name in zip(ks, names, strict=True):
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


def offsets_of(race: TN, kind: str) -> tuple[int, ...]:
    return race.tan if kind == "TAN" else race.fuku


def last_poll(race: TN, kind: str, offset: int) -> int:
    return offsets_of(race, kind).count(offset) - 1


def priced_board(race: TN, kind: str, offset: int) -> bool:
    """The board stamped `offset` carries a price (a page of dashes does not)."""
    if kind == "TAN" and offset in race.dash:
        return False
    return any(not race.scratched(h, offset) for h in race.nos)


def board_pick(race: TN, kind: str, k: int) -> tuple[int | None, frozenset[int]]:
    """Rule 2: the latest priced board stamped at or before post - k (out at stamp + lag by the
    decision post - k + lag: whole-minute stamps make that the same set), and the runners the
    newer boards passed over (pages of dashes) name scratched."""
    newer: set[int] = set()
    for offset in sorted(set(offsets_of(race, kind))):
        if offset < k:
            continue
        if priced_board(race, kind, offset):
            return offset, frozenset(newer)
        newer |= {h for h in race.nos if race.scratched(h, offset)}
    return None, frozenset(newer)


def expected(race: TN, h: int, k: int, lag: TNLag) -> dict | None:
    """Rule 2's row (#1147) for runner `h` at k, from the offsets alone."""
    if race.gap or h not in race.nos:
        return None
    shift = timedelta(seconds=lag.lag_s)
    w, w_newer = board_pick(race, "TAN", k)
    p, p_newer = board_pick(race, "FUKU", k)
    if w is None and p is None:
        return None
    scr = (w is not None and (race.scratched(h, w) or h in w_newer)) or (
        p is not None and (race.scratched(h, p) or h in p_newer)
    )
    named = w if w is not None else p
    prev, prev_newer = (None, frozenset()) if w is None else board_pick(race, "TAN", w + 1)
    win = None if w is None or scr else win_odds(race, h, w, last_poll(race, "TAN", w))
    if p is None or scr:
        lo, hi = None, None
    else:
        lo, hi = place_odds(race, h, p, last_poll(race, "FUKU", p))
    if prev is None or race.scratched(h, prev) or h in prev_newer:
        prev_odds = None
    else:
        prev_odds = win_odds(race, h, prev, last_poll(race, "TAN", prev))
    win_avail = None if w is None else race.stamp(w) + shift
    place_avail = None if p is None else race.stamp(p) + shift
    return {
        "stamp_utc": race.stamp(named),
        "age_s": float((named - k) * 60),
        "win_odds": win,
        "place_lo": lo,
        "place_hi": hi,
        "scratched": scr,
        "prev_stamp_utc": None if prev is None else race.stamp(prev),
        "prev_win_odds": prev_odds,
        "n_snapshots_10m": sum(
            1 for o in set(race.tan) if k <= o < k + 10 and priced_board(race, "TAN", o)
        ),
        "post_close": race.stamp(named) + shift >= race.post_utc,
        "avail_utc": max(t for t in (win_avail, place_avail) if t is not None),
        "win_avail_utc": win_avail,
        "place_stamp_utc": None if p is None else race.stamp(p),
        "place_age_s": None if p is None else float((p - k) * 60),
        "place_avail_utc": place_avail,
    }


def expected_v1(race: TN, h: int, k: int, lag: BoardLag) -> dict | None:
    """Rule 1's row (#1130/#1141, frozen) for runner `h` at k: each pool's latest snapshot stamped
    at or before post - k whatever its prices (the last poll of its stamp), the snapshot before it
    by position, every snapshot in the window counted, the later stamp + the JRA-VAN lag."""
    if race.gap or h not in race.nos:
        return None
    w, p = pick(race.tan, k), pick(race.fuku, k)
    if w is None:
        assert p is None, "the fixtures keep Win and Place starting together"
        return None
    assert p is not None
    snaps = [(o, race.tan[:i].count(o)) for i, o in enumerate(race.tan)]  # (offset, poll)
    at = max(i for i, (o, _) in enumerate(snaps) if o == w)  # the last poll of the stamp
    scr = race.scratched(h, w) or race.scratched(h, p)
    unpriced = scr or w in race.dash
    lo, hi = place_odds(race, h, p, last_poll(race, "FUKU", p))
    prev = snaps[at - 1] if at > 0 else None
    if prev is None or race.scratched(h, prev[0]) or prev[0] in race.dash:
        prev_odds = None
    else:
        prev_odds = win_odds(race, h, prev[0], prev[1])
    return {
        "stamp_utc": race.stamp(w),
        "age_s": float((w - k) * 60),
        "win_odds": None if unpriced else win_odds(race, h, w, snaps[at][1]),
        "place_lo": None if scr else lo,
        "place_hi": None if scr else hi,
        "scratched": scr,
        "prev_stamp_utc": None if prev is None else race.stamp(prev[0]),
        "prev_win_odds": prev_odds,
        "n_snapshots_10m": sum(1 for o in race.tan if k <= o < k + 10),
        "post_close": w < lag.post_close_min,
        "avail_utc": race.stamp(min(w, p)) + timedelta(seconds=lag.lag_s),
    }


def check_row(row: dict, want: dict | None, k: int, label: object, rule: int = 2) -> None:
    flag = row[f"has_tn_late_t{k}"]
    if want is None:
        assert flag == 0, label
        for name in value_columns(k, rule):
            assert missing(row[name]), (label, name, row[name])
        return
    assert flag == 1, label
    for suffix in (s for s in TIME_SUFFIXES if s in want):
        got = col(row, k, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert not missing(got) and utc_of(got) == want[suffix], (label, suffix, got)
    for suffix in (s for s in ("age_s", "place_age_s") if s in want):
        got = col(row, k, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert got == pytest.approx(want[suffix], abs=1e-6), (label, suffix, got)
    assert bool(col(row, k, "scratched")) is want["scratched"], label
    assert bool(col(row, k, "post_close")) is want["post_close"], label
    assert col(row, k, "n_snapshots_10m") == want["n_snapshots_10m"], label
    for suffix in ("win_odds", "place_lo", "place_hi", "prev_win_odds"):
        got = col(row, k, suffix)
        if want[suffix] is None:
            assert missing(got), (label, suffix, got)
        else:
            assert got == pytest.approx(want[suffix], rel=1e-6), (label, suffix, got)


def check_all(
    rows: dict[int, dict[tuple, dict]],
    lag: TNLag | BoardLag,
    races: tuple[TN, ...],
    *,
    rule: int = 2,
) -> None:
    found = by_race(races)
    want_of = expected if rule == 2 else expected_v1
    for k in rows:
        for (race_id, horse_id), row in rows[k].items():
            label = (k, lag, race_id, horse_id)
            race = found.get(race_id)
            if race is None or horse_id not in race.horses:
                check_row(row, None, k, label, rule)
                continue
            h = race.horses.index(horse_id) + 1
            check_row(row, want_of(race, h, k, lag), k, label, rule)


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
        for suffix in NEW_SUFFIXES:  # #1147: Win's and Place's own availability are features
            assert kinds[f"tn_late_t{k}_{suffix}"] == "feature", (name, suffix)
        assert not any(c.kind == "label" for c in block.columns()), name
    # #1147: the frozen rule 1 keeps its name, its eleven columns and its kinds; #1258 adds rule 3
    module = tn_module()
    assert tuple(module.RULES) == (1, 2, 3)
    registered = {block.name: block for block in REGISTERED}
    assert sorted(registered) == sorted(NAMES)
    for k in KS:
        old = module.block(k, rule=1)
        assert old.name == f"tn_late_t{k}" and (old.panel, old.rule) == ("runners", "avail")
        assert sorted(c.name for c in old.columns()) == sorted(all_columns(k, rule=1)), k
        new = module.block(k, rule=2)
        assert sorted(c.name for c in new.columns()) == sorted(all_columns(k)), k
        assert [c.name for c in found[f"tn_late_t{k}"].columns()] == [
            c.name for c in new.columns()
        ], f"the stand-in tn_late_t{k} is not rule 2's"
        # #1258: rule 3, the registered block, has rule 2's columns and kinds
        third = module.block(k, rule=3)
        assert third.name == f"tn_late_t{k}" and (third.panel, third.rule) == ("runners", "avail")
        assert {c.name: c.kind for c in third.columns()} == {c.name: c.kind for c in new.columns()}
        assert [c.name for c in registered[f"tn_late_t{k}"].columns()] == [
            c.name for c in third.columns()
        ], f"the registered tn_late_t{k} is not rule 3's"


# ---------------------------------------------------------------------------------------------
# DoD: the board stamped <= post - k at every k; NaN without one
# ---------------------------------------------------------------------------------------------


def test_each_k_takes_the_latest_timed_board_stamped_by_post_minus_k(data: Path) -> None:
    builds = {}
    for lag in (TN_B, TN_A):
        builds[lag] = rows = built(data, lag)
        check_all(rows, lag, RACES)  # every runner at every k, under both Team-Nave lags
    # by hand, TOK:11 (post 06:40Z), horse 1: k 9 takes the post - 10 Win board and the post - 9
    # Place board; k 4 the post - 5 Win board
    rows = builds[TN_A]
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


# ---------------------------------------------------------------------------------------------
# #1147: Team-Nave's own lag, never the JRA-VAN one; the frozen rule 1 kept
# ---------------------------------------------------------------------------------------------


def test_rule_2_reads_team_naves_lag_file_and_never_the_jravan_one(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registered blocks need no JRA-VAN lag file: removed, they build, every availability the
    Team-Nave lag after its stamp (79.5 s, kept to the half second). Without Team-Nave's lag file
    the build stops (TeamNaveLagUnknown) before any Team-Nave file is opened."""
    from horsetrack.countries.japan.teamnave import parity

    assert parity.LAG_FILE == TN_LAG_FILE
    (data / "reports" / "jravan-board-lag.json").unlink()  # the fixture's decoy
    write_tn_lag(data, TN_A)
    rows = _built(YEAR, (6, 2), ["tn_late_t6", "tn_late_t2"])
    check_all(rows, TN_A, RACES)
    one = (RA.race_id, RA.horses[0])
    # k 6: Win and Place both stamped post - 6 (06:34Z), out 79.5 s later
    out = fs.utc("2024-06-01T06:34:00Z") + timedelta(seconds=79.5)
    for suffix in ("avail_utc", "win_avail_utc", "place_avail_utc"):
        assert utc_of(col(rows[6][one], 6, suffix)) == out, suffix
    (data / "reports" / TN_LAG_FILE).unlink()
    with monkeypatch.context() as mp:
        spies = {kind: fs.ByteSpy(mp, tn_path(data, kind, YEAR).parent) for kind in ("TAN", "FUKU")}
        with pytest.raises(parity.TeamNaveLagUnknown):
            build_year(YEAR, blocks=["tn_late_t6"])
        for kind, spy in spies.items():
            assert not spy.opened, f"{kind} was opened before the missing lag stopped the build"


def test_rule_2_build_record_names_team_naves_lag_file_as_an_input(data: Path) -> None:
    """frame.md: the lag file is an input of the build record (the same inputs give the same
    bytes). Rule 2's record names Team-Nave's lag file with its sha256 and never the JRA-VAN one;
    a new calibration (`teamnave parity` rewriting the file) changes the recorded hash with the
    avail columns. Rule 1's record names the JRA-VAN lag file and never Team-Nave's."""
    tn_key, jv_key = f"reports/{TN_LAG_FILE}", "reports/jravan-board-lag.json"
    one = (RA.race_id, RA.horses[0])
    seen = {}
    for lag in (TN_A, TN_B):
        rows = built(data, lag, ks=(6, 2))
        digest = hashlib.sha256((data / "reports" / TN_LAG_FILE).read_bytes()).hexdigest()
        for name in ("tn_late_t6", "tn_late_t2"):
            inputs = fs.read_json(frame_dir() / BUILD_DIR / f"{name}-{YEAR}.json")["inputs"]
            assert inputs.get(tn_key) == {"sha256": digest, "of": "file"}, (name, sorted(inputs))
            assert jv_key not in inputs, (name, sorted(inputs))
        seen[lag] = (digest, utc_of(col(rows[6][one], 6, "avail_utc")))
    assert seen[TN_A][0] != seen[TN_B][0] and seen[TN_A][1] != seen[TN_B][1], seen
    built(data, LAG_A, rule=1, ks=(6,))
    inputs = fs.read_json(frame_dir() / BUILD_DIR / f"tn_late_t6-{YEAR}.json")["inputs"]
    jv_digest = hashlib.sha256((data / "reports" / "jravan-board-lag.json").read_bytes())
    assert inputs.get(jv_key) == {"sha256": jv_digest.hexdigest(), "of": "file"}, sorted(inputs)
    assert tn_key not in inputs, sorted(inputs)


def test_the_frozen_rule_1_blocks_keep_the_jravan_lag_and_the_old_picks(data: Path) -> None:
    """`tn_late.block(k, rule=1)` builds what #1130/#1141 built: the JRA-VAN lag file's lag (a
    decoy Team-Nave file beside it), each pool's latest stamp whatever its prices, the snapshot
    before it by position, every snapshot in the window counted, avail the later stamp + lag,
    post_close from post_close_min; rule 2 differs where TOK:10's repeated polls and its page of
    dashes make them differ."""
    builds = {}
    for lag in (LAG_B, LAG_A):
        builds[lag] = rows = built(data, lag, rule=1)
        check_all(rows, lag, RACES, rule=1)
        for k in KS:
            for row in rows[k].values():
                assert not any(f"tn_late_t{k}_{s}" in row for s in NEW_SUFFIXES), k
    rows = builds[LAG_A]
    one = (RF.race_id, RF.horses[0])
    # k 7: the third poll of post - 8, its "previous" snapshot the second poll of the same stamp
    assert utc_of(col(rows[7][one], 7, "prev_stamp_utc")) == RF.stamp(8)
    assert col(rows[7][one], 7, "prev_win_odds") == pytest.approx(win_odds(RF, 1, 8, 1))
    assert col(rows[7][one], 7, "n_snapshots_10m") == 6  # 14, 12, 9 and three polls of 8
    # k 5: the page of dashes stamped post - 5 is picked, no price on it
    assert utc_of(col(rows[5][one], 5, "stamp_utc")) == RF.stamp(5)
    assert missing(col(rows[5][one], 5, "win_odds"))
    # the JRA-VAN lag: post - 5 + 45 s
    assert utc_of(col(rows[5][one], 5, "avail_utc")) == RF.stamp(5) + timedelta(seconds=45)
    now = built(data, TN_A, ks=(7, 5))
    assert utc_of(col(now[7][one], 7, "prev_stamp_utc")) == RF.stamp(9)
    assert col(now[7][one], 7, "n_snapshots_10m") == 4  # 14, 12, 9, 8: one board a stamp
    assert utc_of(col(now[5][one], 5, "stamp_utc")) == RF.stamp(8)
    assert col(now[5][one], 5, "win_odds") == pytest.approx(win_odds(RF, 1, 8, 2))


def test_a_missing_board_is_null_never_a_later_stamp_or_another_k(data: Path) -> None:
    rows = built(data, TN_A)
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
    rows = built(data, TN_A)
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
    rows = built(data, TN_A)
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
    rows = built(data, TN_A)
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
    # #1147, TOK:10: the previous board and the path come from the boards the rule can pick (one
    # board a stamp, a page of dashes none): (k) -> (pick, prev, count), by hand
    rf = {
        8: (8, 9, 4),  # 14, 12, 9, 8 (three polls, one board); the prev is never post - 8 again
        7: (8, 9, 4),
        5: (8, 9, 4),  # post - 5 is dashes: passed over, never counted
        4: (4, 8, 4),  # 12, 9, 8, 4; the prev skips the dashes to post - 8's last poll
        3: (3, 4, 5),  # 12, 9, 8, 4, 3
        1: (2, 3, 5),  # 9, 8, 4, 3, 2
    }
    for k, (w, prev, n) in rf.items():
        for h, horse_id in enumerate(RF.horses, start=1):
            row = rows[k][(RF.race_id, horse_id)]
            label = (RF.race_id, k, h)
            assert utc_of(col(row, k, "stamp_utc")) == RF.stamp(w), label
            assert utc_of(col(row, k, "prev_stamp_utc")) == RF.stamp(prev), label
            assert col(row, k, "n_snapshots_10m") == n, label
            # horse 2 is scratched from post - 5 on: at k 4 the dashes stamped post - 5 name it,
            # so on the previous board (post - 8) it reads scratched too
            if h == 2 and prev <= 8 and k <= 5:
                assert missing(col(row, k, "prev_win_odds")), label
            else:
                want = win_odds(RF, h, prev, last_poll(RF, "TAN", prev))
                assert col(row, k, "prev_win_odds") == pytest.approx(want), label


def test_repeated_polls_and_a_page_of_dashes_take_the_board_the_rule_picks(data: Path) -> None:
    """TOK:10 by hand: a stamp polled three times is one board with its last poll's prices; the
    page of dashes stamped post - 5 is passed over for post - 8, and the scratch it names (horse
    2) holds on that older board; a dash is no scratch (horses 1, 3, 4, 5 keep post - 8's
    prices); Place is its own board (post - 5, horse 2 scratched there)."""
    rows = built(data, TN_B, ks=(8, 5))
    for h, horse_id in enumerate(RF.horses, start=1):
        at8 = rows[8][(RF.race_id, horse_id)]
        assert utc_of(col(at8, 8, "stamp_utc")) == RF.stamp(8), h
        assert col(at8, 8, "win_odds") == pytest.approx(win_odds(RF, h, 8, 2)), h
        assert not bool(col(at8, 8, "scratched")), h
        at5 = rows[5][(RF.race_id, horse_id)]
        assert at5["has_tn_late_t5"] == 1, h
        assert utc_of(col(at5, 5, "stamp_utc")) == RF.stamp(8), h
        assert col(at5, 5, "age_s") == pytest.approx(180.0), h
        assert utc_of(col(at5, 5, "win_avail_utc")) == RF.stamp(8) + timedelta(seconds=180), h
        assert utc_of(col(at5, 5, "place_stamp_utc")) == RF.stamp(5), h
        assert col(at5, 5, "place_age_s") == pytest.approx(0.0), h
        assert utc_of(col(at5, 5, "avail_utc")) == RF.stamp(5) + timedelta(seconds=180), h
        if h == 2:
            assert bool(col(at5, 5, "scratched")), h
            for suffix in ("win_odds", "place_lo", "place_hi"):
                assert missing(col(at5, 5, suffix)), (h, suffix)
        else:
            assert not bool(col(at5, 5, "scratched")), h
            assert col(at5, 5, "win_odds") == pytest.approx(win_odds(RF, h, 8, 2)), h
            assert col(at5, 5, "place_lo") == pytest.approx(place_odds(RF, h, 5)[0]), h


def test_place_never_delays_or_moves_win(data: Path) -> None:
    """TOK:10 at k 10 and 6, where Place has a board stamped at post - k and Win's newest is older:
    the Win columns (stamp, age, prices, availability, previous board, path) are Win's own, the
    Place columns Place's own, the row's avail the later; with the Place file gone the Win columns
    are unchanged and avail is Win's."""
    ks = (10, 6)
    with_place = built(data, TN_A, ks=ks)
    tn_path(data, "FUKU", YEAR).unlink()
    without = built(data, TN_A, ks=ks)
    shift = timedelta(seconds=TN_A.lag_s)
    win_only = ("stamp_utc", "age_s", "win_odds", "prev_stamp_utc", "prev_win_odds",
                "n_snapshots_10m", "win_avail_utc", "post_close")  # fmt: skip
    for k, w in ((10, 12), (6, 8)):
        for h, horse_id in enumerate(RF.horses, start=1):
            key, label = (RF.race_id, horse_id), (k, h)
            row = with_place[k][key]
            assert utc_of(col(row, k, "stamp_utc")) == RF.stamp(w), label
            assert col(row, k, "age_s") == pytest.approx((w - k) * 60.0), label
            assert utc_of(col(row, k, "win_avail_utc")) == RF.stamp(w) + shift, label
            assert utc_of(col(row, k, "place_stamp_utc")) == RF.stamp(k), label
            assert col(row, k, "place_age_s") == pytest.approx(0.0), label
            assert utc_of(col(row, k, "place_avail_utc")) == RF.stamp(k) + shift, label
            assert utc_of(col(row, k, "avail_utc")) == RF.stamp(k) + shift, label
            alone = without[k][key]
            for suffix in win_only:
                a, b = col(row, k, suffix), col(alone, k, suffix)
                assert (missing(a) and missing(b)) or a == b, (label, suffix, a, b)
            for suffix in ("place_lo", "place_hi", "place_stamp_utc", "place_avail_utc"):
                assert missing(col(alone, k, suffix)), (label, suffix)
            assert utc_of(col(alone, k, "avail_utc")) == RF.stamp(w) + shift, label


# ---------------------------------------------------------------------------------------------
# post_close: carried as a flag, the board kept
# ---------------------------------------------------------------------------------------------


def test_post_close_flags_the_board_and_keeps_it(data: Path) -> None:
    """Rule 2 (#1147): post_close is "the named board is out (stamp + Team-Nave's lag) at or after
    the post", no JRA-VAN post_close_min; the board is kept."""
    one = (RA.race_id, RA.horses[0])
    other = (RF.race_id, RF.horses[0])
    # (lag, k) -> post_close; TOK:11's Win picks: k 1 -> 1, k 2 and 3 -> 3, k 4 -> 5, k 6 -> 6
    cases = {
        (TN_A, 1): True,  # post - 1 + 79.5 s is after the post
        (TN_A, 2): False,
        (TN_A, 3): False,
        (TN_A, 6): False,
        (TN_B, 1): True,
        (TN_B, 2): True,  # post - 3 + 180 s is the post itself: out only at the post
        (TN_B, 3): True,
        (TN_B, 4): False,  # post - 5 + 180 s is two minutes before it
        (TN_B, 6): False,
        (TN_B, 15): False,
    }
    for lag in (TN_A, TN_B):
        rows = built(data, lag)
        for (case_lag, k), flag in cases.items():
            if case_lag != lag:
                continue
            row = rows[k][one]
            assert row[f"has_tn_late_t{k}"] == 1, (lag, k)  # never dropped
            assert bool(col(row, k, "post_close")) is flag, (lag, k)
            assert not missing(col(row, k, "win_odds")), (lag, k)
        # TOK:10 at k 1 takes post - 2: after the post only under the three-minute lag
        assert bool(col(rows[1][other], 1, "post_close")) is (lag == TN_B), lag


# ---------------------------------------------------------------------------------------------
# DoD: avail_utc is stamp + lag_s; mask_at hides a k's board before its avail
# ---------------------------------------------------------------------------------------------


def test_avail_is_the_latest_stamp_plus_lag(data: Path) -> None:
    """Each pool's availability is its own stamp + Team-Nave's lag; the row's avail the later."""
    for lag in (TN_A, TN_B):
        rows = built(data, lag, ks=(15, 10, 9))
        shift = timedelta(seconds=lag.lag_s)
        one = (RA.race_id, RA.horses[0])
        # k 9: Win post - 10, Place post - 9 -> the later, post - 9, + lag
        row = rows[9][one]
        assert utc_of(col(row, 9, "avail_utc")) == fs.utc("2024-06-01T06:31:00Z") + shift
        assert utc_of(col(row, 9, "win_avail_utc")) == fs.utc("2024-06-01T06:30:00Z") + shift
        assert utc_of(col(row, 9, "place_avail_utc")) == fs.utc("2024-06-01T06:31:00Z") + shift
        assert utc_of(col(row, 9, "place_stamp_utc")) == fs.utc("2024-06-01T06:31:00Z")
        assert col(row, 9, "place_age_s") == pytest.approx(0.0)
        # k 10: Win post - 10, Place post - 11 -> post - 10 + lag
        row = rows[10][one]
        assert utc_of(col(row, 10, "avail_utc")) == fs.utc("2024-06-01T06:30:00Z") + shift
        assert utc_of(col(row, 10, "win_avail_utc")) == fs.utc("2024-06-01T06:30:00Z") + shift
        assert utc_of(col(row, 10, "place_avail_utc")) == fs.utc("2024-06-01T06:29:00Z") + shift
        assert col(row, 10, "place_age_s") == pytest.approx(60.0)
        # k 15 at TOK:12: post - 18 + lag
        row = rows[15][(RB.race_id, RB.horses[1])]
        assert utc_of(col(row, 15, "avail_utc")) == fs.utc("2024-06-01T07:02:00Z") + shift


def test_mask_at_hides_a_boards_values_before_its_avail(data: Path) -> None:
    lag = TN_B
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
        # both outcomes occur at post - k (lag 180 s): TOK:11 at k 11 (stamp post - 11) is hidden,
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
    rows = built(data, TN_A)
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
            check_row(row, expected(G_BESIDE, h, k, TN_A), k, (G_BESIDE.race_id, k))
            assert row[f"has_tn_late_t{k}"] == 1, (k, horse_id)


# ---------------------------------------------------------------------------------------------
# DoD: built for every year with data; the frame's check passes
# ---------------------------------------------------------------------------------------------


def test_files_build_for_each_year_and_pass_the_frame_check(data: Path) -> None:
    registry = frame_blocks.registry()
    blocks = {"spine": registry["spine"], **{n: registry[n] for n in NAMES}}
    first = None
    for year, races in ((2020, (R2020,)), (YEAR, RACES)):
        rows = built(data, TN_A, year)
        first = rows if first is None else first
        check_all(rows, TN_A, races)
        result = check_frame([year], blocks=blocks)
        assert result.failures == [], (year, result.failures)
        for name in NAMES:
            path = frame_dir() / block_file(registry[name], year)
            schema = pq.read_schema(path)
            declared = {c.name: c for c in registry[name].columns()}
            assert schema.names == list(declared), (year, name)
            assert schema.field(f"has_{name}").type == pa.int8(), name
            for suffix in ("avail_utc", "win_avail_utc", "place_avail_utc"):
                kind = schema.field(f"{name}_{suffix}").type
                assert pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00"), (name, suffix)
            for suffix in ("stamp_utc", "prev_stamp_utc", "place_stamp_utc"):
                assert pa.types.is_timestamp(schema.field(f"{name}_{suffix}").type), (name, suffix)
            assert pa.types.is_floating(schema.field(f"{name}_place_age_s").type), name
    # 2020's race (the first day with data) has its boards
    assert first[3][(R2020.race_id, R2020.horses[0])]["has_tn_late_t3"] == 1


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
        rows = built(data, TN_A)
        for k in KS:
            assert not any(key[0] == RH.race_id for key in rows[k]), k
        check_all(rows, TN_A, RACES)


# ---------------------------------------------------------------------------------------------
# #1258: rule 3, decided at post - k with the logger's lag per pool (the registered blocks)
# ---------------------------------------------------------------------------------------------

LOGGER_WIN = BoardLag(lag_s=240, post_close_min=3)  # the model's top level and its WIN entry
LOGGER_PLACE = BoardLag(lag_s=135, post_close_min=3)
LOGGER_LAG_FILE = "logger-board-lag.json"


def write_logger_lag(data: Path) -> None:
    def entry(lag: BoardLag) -> dict:
        return {"lag_s": lag.lag_s, "post_close_min": lag.post_close_min}

    payload = {
        **entry(LOGGER_WIN),
        "pools": {"WIN": entry(LOGGER_WIN), "PLACE": entry(LOGGER_PLACE)},
        "family_id": "japan-logger-lag-v1",
        "note": "synthetic",
    }
    path = data / "reports" / LOGGER_LAG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def out_by(offsets: tuple[int, ...], k: int, lag: BoardLag) -> int | None:
    """The latest timed snapshot out by post - k at `lag` (stamp + lag_s <= post - k): the
    smallest offset >= k + lag_s / 60."""
    eligible = [o for o in offsets if o * 60 >= k * 60 + lag.lag_s]
    return min(eligible) if eligible else None


def expected_rule_3(race: TN, h: int, k: int) -> dict | None:
    w, p = out_by(race.tan, k, LOGGER_WIN), out_by(race.fuku, k, LOGGER_PLACE)
    if w is None or p is None:
        return None  # not reached in RA and RB at any k
    scratched = race.scratched(h, w) or race.scratched(h, p)
    lo, hi = place_odds(race, h, p)
    win_out = race.stamp(w) + timedelta(seconds=LOGGER_WIN.lag_s)
    place_out = race.stamp(p) + timedelta(seconds=LOGGER_PLACE.lag_s)
    return {
        "stamp_utc": race.stamp(w),
        "age_s": float((w - k) * 60),
        "win_odds": None if scratched else win_odds(race, h, w),
        "win_avail_utc": win_out,
        "place_stamp_utc": race.stamp(p),
        "place_age_s": float((p - k) * 60),
        "place_lo": None if scratched else lo,
        "place_hi": None if scratched else hi,
        "place_avail_utc": place_out,
        "avail_utc": max(win_out, place_out),
        "scratched": scratched,
    }


def built_registered(data: Path, ks: tuple[int, ...] = KS) -> dict[int, dict[tuple, dict]]:
    """The registered tn_late blocks of `ks` built for YEAR, the logger lag file written beside
    Team-Nave's (TN_A) and the JRA-VAN one (a decoy each)."""
    assert tn_module().BLOCKS is REGISTERED
    write_logger_lag(data)
    return _built(YEAR, ks, [f"tn_late_t{k}" for k in ks])


def test_rule_3_decides_at_post_minus_k_with_the_loggers_lag_of_each_pool(
    registered_data: Path,
) -> None:
    """Win rows out at stamp + 240 s, Place rows at stamp + 135 s, both by post - k: at k 3
    TOK:11's Win board is the post - 8 snapshot and its Place board post - 6 (rule 2, at
    Team-Nave's 79.5 s and decided at post - 3 + 79.5 s, takes post - 3 and post - 4)."""
    rows = built_registered(registered_data)
    one = (RA.race_id, RA.horses[0])
    assert utc_of(col(rows[3][one], 3, "stamp_utc")) == RA.stamp(8)
    assert utc_of(col(rows[3][one], 3, "place_stamp_utc")) == RA.stamp(6)
    for k in KS:
        for race in (RA, RB):
            for h in race.nos:
                want = expected_rule_3(race, h, k)
                assert want is not None, (race.race_id, k)
                row = rows[k][(race.race_id, race.horses[h - 1])]
                label = (race.race_id, h, k)
                assert row[f"has_tn_late_t{k}"] == 1, label
                for suffix, value in want.items():
                    got = col(row, k, suffix)
                    if value is None:
                        assert missing(got), (label, suffix, got)
                    elif isinstance(value, datetime):
                        assert utc_of(got) == value, (label, suffix, got, value)
                    elif isinstance(value, bool):
                        assert bool(got) is value, (label, suffix, got)
                    else:
                        assert got == pytest.approx(value), (label, suffix, got, value)
        # every board of every race is out by post - k
        for (race_id, _horse_id), row in rows[k].items():
            if row[f"has_tn_late_t{k}"] != 1:
                continue
            post = next(r.post_utc for r in RACES if r.race_id == race_id)
            for suffix in ("avail_utc", "win_avail_utc", "place_avail_utc"):
                got = col(row, k, suffix)
                if not missing(got):
                    assert utc_of(got) <= post - timedelta(minutes=k), (race_id, k, suffix)


def test_rule_3_build_record_names_the_logger_lag_file_and_not_team_naves(
    registered_data: Path,
) -> None:
    built_registered(registered_data, ks=(6, 2))
    key = f"reports/{LOGGER_LAG_FILE}"
    digest = hashlib.sha256((registered_data / key).read_bytes()).hexdigest()
    for name in ("tn_late_t6", "tn_late_t2"):
        inputs = fs.read_json(frame_dir() / BUILD_DIR / f"{name}-{YEAR}.json")["inputs"]
        assert inputs.get(key) == {"sha256": digest, "of": "file"}, (name, sorted(inputs))
        assert f"reports/{TN_LAG_FILE}" not in inputs, (name, sorted(inputs))
