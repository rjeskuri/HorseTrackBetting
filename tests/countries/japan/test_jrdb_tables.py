"""`horsetrack japan jrdb build` (ticket #57, ported from HKTrack's `sources/jra/jrdb/tables.py`).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jrdb.tables`:
- `run()` reads every archive under `paths.raw_dir("jrdb") / <FAM>/` for the pre-race families
  KYI, CYB, JOA, TYB and the post-race families SED, SKB, parses them with `parse` (the specs are
  `<data dir>/jrdb/specs/<fam>.csv`), and writes `jrdb_pre_race.parquet` and
  `jrdb_post_race.parquet` under `paths.processed_dir("jra")`. It returns an outcome with
  `.lines` and `.error` (None when the build completed). The CLI command
  `horsetrack japan jrdb build` runs it: exit 0 when it completes, exit 1 with one `ERROR ...`
  line when it stops.
- Each table: a table's families merged on (race_key, horse_no) (an outer merge: a runner in any one
  family is a row), joined to the store's races and runners (`join.join_store`), and only rows whose
  race AND horse matched are kept. `jrdb_horse_id` is the first family's (table order) that prints
  one. Columns: the key columns the store declares for the table (`schemas.TABLES[table].columns`,
  `jurisdiction` "jra" included), then every other parsed column of family F as `<f>_<column>`
  (lower-case family). A family that was not delivered still has its columns, all null. The file
  is readable by `core.store.tables.read_table` and stored in its sort order (race_id, horse_no).
- A delivery file (`<FAM>yymmdd`) is read once: from a day file (`KYI261128.zip` or `.txt`)
  before a year pack (`KYI_2026.zip`, `KYI2026.zip`) holding a member of the same name; the pack's
  other members are still read.
- A family whose folder holds only .lzh archives stops the build before anything is written: one
  ERROR line naming the family. A .lzh beside a readable .zip is skipped, not an error.
- `paths.reports_dir() / "jrdb-build.json"`: per table its `rows` (JRDB rows after the merge),
  `table_rows` (rows kept), `race_unmatched_rate` and `horse_unmatched_rate` (as `JoinReport`).
- A `date`-kind field is a date32 column, whether its family was delivered or not (ticket #186).
- Upcoming cards (ticket #186, HKTrack's `_store` + `with_meeting_keys`): the store the JRDB rows
  join to is the history races and runners plus every upcoming meeting folder
  `paths.processed_dir("jra") / "upcoming" / <meeting_id with ':' as '_'>/` that holds both
  `races.parquet` and `racecard_runners.parquet` (a folder with only one of them is not read). A
  card race carries `meeting_id` (`jra:<YYYY-MM-DD>:<venue>`), `race_no`, `kai` and `nichi` (回, 日)
  but no `venue` or `race_date` (the columns are absent or null): both come from its `meeting_id`.
  History wins a race_id: a stale card for a race already in history changes nothing.
- The UKC horse master (ticket #209, HKTrack's `_build_horse_pedigree`; it replaces #186's skip):
  when `raw/jrdb/UKC/` holds readable deliveries (.zip, .txt), the build parses them, builds
  `pedigree.build_horse_pedigree`, merges it over the `horse_pedigree.parquet` already in
  `processed/jra` (the netkeiba one; absent or unreadable counts as none) with
  `pedigree.merge_pedigree`, and writes the merged table to its own file, the jra store table
  `pedigree.JRDB_HORSE_PEDIGREE` ("jrdb_horse_pedigree",
  `store_tables.table_path("jra", "jrdb_horse_pedigree")` = `processed/jra/
  jrdb_horse_pedigree.parquet`; #752, the owner's option (a) of 2026-12-01): exactly
  `pedigree.OUTPUT_COLUMNS`, text columns Arrow `string` and birth years `int64` whatever the data
  (the copied store's schema, so the #59 rebuild check matches). The netkeiba
  `horse_pedigree.parquet` is never written by the build (E37's v3 spec reads it, D21): it keeps its
  bytes, or stays absent, and the merge always layers that file, never the merged file of an earlier
  build. jrdb-build.json gets a pedigree entry (keyed `horse_pedigree` or `jrdb_horse_pedigree`):
  `pedigree.coverage` of the written table plus `ukc_rows`, `netkeiba_rows` (fallback rows kept)
  and `path` (the merged file), and the build prints a `horse_pedigree:` (or
  `jrdb_horse_pedigree:`) line. No UKC delivery (no folder, an empty one, or only .lzh): neither
  file is created or rewritten, the report has no such entry, and the build still completes. A
  build that stops writes nothing.
- The jravan store (ticket #909): the JRDB rows also join to the jravan store's races and runners
  (`paths.processed_dir("jravan") / "races.parquet"`, `"runners.parquet"`: the store schemas,
  race ids in the jra store's format, `source_race_key` set) for every race the jra store does not
  hold, so 1999-2009 deliveries match. A race the jra store holds (by its source race key, the
  join's) is matched to the jra store alone: its race_id, race_date and runners come from the jra
  store, and jravan's runners of that race (another horse at a number, a number the jra store
  lacks) change nothing, so the 2010-2026 rows keep their keys and values. No jravan store (no
  races.parquet there): the jra store alone, exactly as before. The tables gain no column:
  jravan's `horse_id` is 血統登録番号 in the jra store's ten-digit format, so a jravan-matched
  row's `horse_id` is `join.horse_id` of its JRDB id (or the jravan runner's, matched by number).
- Holdout (#909): both store reads drop holdout days (`core.store.tables.read_table(...,
  development="japan")` or v0's `read_store_table(..., source=...)`): no row of a holdout day of
  either store reaches the tables, and, with each store written a row group per race day, no
  byte of a holdout day's row group of either store's races or runners is read (the reads are
  watched by `test_jravan_day_groups.ByteSpy`, so they go through `pyarrow.memory_map` or
  `pyarrow.OSFile`). Every test here runs under a stand-in holdout rule (`dg.stand_in`) with no
  holdout day unless it names its own: DAY2 (2026-11-29) is a holdout day by the committed rule.
- jrdb-build.json per store and year (#909): each table's entry also has `matched_by_store`,
  `{"jra": {"<YYYY>": n, ...}, "jravan": {"<YYYY>": n, ...}}`: n is the number of the table's
  kept (written) rows whose race was matched through that store, keyed by the four-digit year of
  the row's race_date as a string. Both store keys are always present (an empty mapping when the
  store matched no row); a year with no row is absent; a row matched to an upcoming card counts
  under "jra". The counts over both stores sum to `table_rows`.
- KKA, BAC and KAB (#910). KKA, the per-runner extension of KYI, is a fifth pre-race family:
  `tables.TABLES["jrdb_pre_race"]` ends with "KKA" (after TYB), so its rows merge on (race_key,
  horse_no) like the others and its columns are `kka_<column>`; KKA prints no jrdb_horse_id, so
  a runner only KKA prints is matched by number. BAC (race-keyed: its first five fields are the
  race key's parts) and KAB (meeting-keyed: its first four are, `parse`'s `meeting_key`) are read
  from `raw/jrdb/BAC/` and `raw/jrdb/KAB/` the same way as the other families (a day file before
  a year pack) and become two more tables under `paths.processed_dir("jra")`, both declared in
  `schemas.TABLES` (so `core.store.tables.read_table("jra", ...)` reads them):
  - `jrdb_races`: one row per BAC race the store holds (the jra store, its cards and, for the
    races those lack, the jravan store, as for the runner tables; holdout days dropped), joined to
    the store's races by race_key (`join.match_races`). Columns exactly `jurisdiction` ("jra"),
    `race_id`, `race_date` (the store's), `race_key`, then every parsed BAC column as
    `bac_<column>` (BAC's own printed date is `bac_race_date`). Sorted by race_id.
  - `jrdb_meetings`: one row per KAB meeting day the store holds a race of (the meeting key's
    venue number, year, kai and hex nichi against the store races' source race keys, the same
    stores and holdout rule). Columns exactly `jurisdiction` ("jra"), `meeting_id`
    (`jra:<race_date>:<venue>`, the store's meetings format), `race_date`, `venue` (the store
    race's), `meeting_key` (as printed), then every parsed KAB column as `kab_<column>`. Sorted
    by (race_date, venue).
  A family not delivered still has its columns, all null (an empty table when it is BAC or KAB).
  Both are written by `jrdb build` one row group per race day (D14, as the runner tables), and
  the same deliveries rebuilt give the same bytes.
- OZ, OW and OU (#924), the odds families #923 backfilled, read from `raw/jrdb/<FAM>/` like the
  others. Each record is race-keyed (its first five fields are the race key's parts). Their slots
  are named by the spec, and the build derives them from the names, never from a count: a
  per-horse slot is a field `<stem>_<NN>` (NN the horse number, the stem not ending in a number),
  a pair slot `<stem>_<NN>_<MM>`; any other parsed field (the head count) is a plain field.
  - OZ joins `jrdb_pre_race` (`tables.TABLES["jrdb_pre_race"]` holds "OZ"): each record is
    exploded to one row per horse number i, slot i of each per-horse stem, for i up to the
    record's head count (the `runners` field); a slot past the head count is no row, even when it
    prints a value. Its rows merge on (race_key, horse_no) like the other families (OZ prints no
    jrdb_horse_id, so a runner only OZ prints is matched by number; a slot with no store runner
    is dropped). Columns: OZ's plain fields and its per-horse stems as `oz_<name>` (here
    `oz_runners`, `oz_win_odds`, `oz_place_odds`); a blank slot is null; a runner OZ has no row
    for has them null, and they are there, all null, when OZ is not delivered. OZ's pair slots
    are not jrdb_pre_race columns; `jrdb_post_race` has no oz column.
  - The pair slots become three race-level tables under `paths.processed_dir("jra")`, declared in
    `schemas.TABLES`: `jrdb_quinella_odds` (OZ's pair slots), `jrdb_wide_odds` (OW's),
    `jrdb_exacta_odds` (OU's). One row per race the store holds (`join.match_races` on race_key,
    the same stores and holdout rule as jrdb_races). Columns exactly `jurisdiction` ("jra"),
    `race_id`, `race_date` (the store's), `race_key`, then the family's pair slots as
    `<fam>_<stem>_<NN>_<MM>` (as printed; a blank slot is null). Sorted by race_id, one row group
    per race day, the same deliveries rebuilt giving the same bytes. A family not delivered gives
    an empty table with its columns.

The families' fields, offsets and lengths below are invented (only the family names and the
race-key part names come from the ported code); every race, horse and id is invented. Expected rows
are worked out from the rule above over the records the test writes, never by calling the code
under test.
"""

from __future__ import annotations

import json
import math
import os
import zipfile
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.store import schemas
from horsetrack.core.store import tables as store_tables

# isort: split
# (its own block: ruff ranks a module that does not exist yet as third-party)
from horsetrack.countries.japan.jrdb import catalogue, pedigree, tables

# isort: split
# (its own block: the sibling test module whose row-group helper is reused)
import test_jravan_day_groups as dg

PRE, POST = "jrdb_pre_race", "jrdb_post_race"
RACES_T, MEETINGS_T = "jrdb_races", "jrdb_meetings"  # #910: BAC's and KAB's tables
TABLE_FAMILIES = {PRE: ("KYI", "CYB", "JOA", "TYB", "KKA"), POST: ("SED", "SKB")}
ALL_FAMILIES = (*TABLE_FAMILIES[PRE], *TABLE_FAMILIES[POST])
RACE_FAMILIES = ("BAC", "KAB")  # one record per race, one per meeting day
VENUE_NO = {"KYO": "08", "TOK": "05", "HSN": "09"}
UNPREFIXED = ("race_key", "horse_no", "jrdb_horse_id")
FETCHED = "tyb_fetched_utc"  # ticket #603: a pre-race column beside the parsed families' columns

_KEY = [("venue_code", 2, "skip"), ("year", 2, "skip"), ("kai", 1, "skip")]
_KEY += [("nichi", 1, "skip"), ("race_no", 2, "skip")]
# (name, length, kind): invented layouts; starts are cumulative, the 2-byte terminator is added.
LAYOUTS: dict[str, list[tuple[str, int, str]]] = {
    "KYI": [("horse_no", 2, "num"), ("jrdb_horse_id", 8, "code"), ("idm", 5, "num")]
    + [("mark", 2, "code"), ("card_date", 8, "date")],
    "CYB": [("horse_no", 2, "num"), ("tune", 3, "num")],
    "JOA": [("horse_no", 2, "num"), ("jrdb_horse_id", 8, "code"), ("idm", 5, "num")],
    "TYB": [("horse_no", 2, "num"), ("paddock_index", 5, "num")],
    "SED": [("horse_no", 2, "num"), ("jrdb_horse_id", 8, "code"), ("finish", 2, "num")]
    + [("note", 8, "text"), ("run_date", 8, "date")],
    "SKB": [("horse_no", 2, "num"), ("jrdb_horse_id", 8, "code"), ("comment_code", 3, "code")],
    # #910: KKA per runner (no id); BAC per race and KAB per meeting day, each with its own
    # printed race_date (a column of the family, not the table's key)
    "KKA": [("horse_no", 2, "num"), ("jra_wins", 3, "num"), ("sire_code", 4, "code")],
    "BAC": [("race_date", 8, "date"), ("post_time", 4, "code"), ("distance_m", 4, "num")]
    + [("race_name", 20, "text")],
    "KAB": [("race_date", 8, "date"), ("weather_code", 1, "num"), ("turf_variant", 3, "num")]
    + [("venue_name", 4, "text")],
}
DATE_COLUMNS = {PRE: "kyi_card_date", POST: "sed_run_date"}  # the date-kind fields, prefixed
DATA_COLUMNS = {
    fam: [name for name, _, kind in layout if kind != "skip" and name not in UNPREFIXED]
    for fam, layout in LAYOUTS.items()
}
_MEETING_KEY = _KEY[:4]  # KAB: venue, year, kai, nichi; no race number


def full_layout(family: str) -> list[tuple[str, int, int, str]]:
    out, pos = [], 1
    key = _MEETING_KEY if family == "KAB" else _KEY
    for name, length, kind in [*key, *LAYOUTS[family], ("eol", 2, "skip")]:
        out.append((name, pos, length, kind))
        pos += length
    return out


# ------------------------------------------------------------------------------------------------
# The synthetic world: store races and runners, and what each family prints about them
# ------------------------------------------------------------------------------------------------

DAY1, DAY2 = date(2026, 11, 28), date(2026, 11, 29)


@dataclass(frozen=True)
class Race:
    venue: str
    day: date
    kai: int
    nichi: int
    no: int
    horses: tuple[str, ...]  # store horse_id by horse_no (1-based)
    in_store: bool  # in the history store
    card: bool = False  # on an upcoming card that has its racecard_runners

    @property
    def race_id(self) -> str:
        return f"jra:{self.day.isoformat()}:{self.venue}:{self.no:02d}"

    @property
    def jrdb_key(self) -> str:
        return (
            f"{VENUE_NO[self.venue]}{self.day.year % 100:02d}{self.kai}{self.nichi:x}{self.no:02d}"
        )

    @property
    def source_key(self) -> str:
        return f"{self.day.year}{VENUE_NO[self.venue]}{self.kai:02d}{self.nichi:02d}{self.no:02d}"


def _ids(year: int, first: int, n: int) -> tuple[str, ...]:
    return tuple(f"{year}10{first + i:04d}" for i in range(n))


R1 = Race("KYO", DAY1, 5, 7, 1, _ids(2023, 100, 6), True)
R2 = Race("KYO", DAY1, 5, 7, 2, _ids(2022, 200, 5), True)
R3 = Race("KYO", DAY1, 5, 7, 3, _ids(2021, 300, 4), False)  # JRDB prints it, the store lacks it
R11 = Race("TOK", DAY2, 4, 10, 11, _ids(2020, 400, 4), True)  # nichi 10 is printed as 'a'
RACES = (R1, R2, R3, R11)

# Upcoming meetings: not in history, on a card written under processed/jra/upcoming/.
DAY3, DAY4 = date(2026, 12, 5), date(2026, 12, 6)
U1 = Race("KYO", DAY3, 5, 9, 1, _ids(2024, 500, 5), False, card=True)
U2 = Race("KYO", DAY3, 5, 9, 2, _ids(2023, 600, 4), False, card=True)
U11 = Race("TOK", DAY4, 5, 12, 11, _ids(2022, 700, 6), False, card=True)  # nichi 12 is 'c'
U_HALF = Race("HSN", DAY4, 3, 4, 5, _ids(2021, 800, 3), False)  # its folder has no runners file
CARD_RACES = (U1, U2, U11)
UPCOMING = (*CARD_RACES, U_HALF)

# #909: races only the jravan store holds (the jra store's netkeiba history starts in 2010), in
# three years, two in 1999 (birth years 95/96 are 19xx), one with nichi 11 printed as 'b'.
O99A = Race("KYO", date(1999, 4, 25), 3, 2, 5, _ids(1995, 10, 5), False)
O99B = Race("TOK", date(1999, 11, 28), 5, 8, 11, _ids(1996, 20, 4), False)
O05 = Race("HSN", date(2005, 6, 12), 3, 4, 10, _ids(2002, 30, 6), False)  # 6 only by number
O09 = Race("TOK", date(2009, 10, 18), 4, 11, 9, _ids(2006, 40, 3), False)
OLD = (O99A, O99B, O05, O09)
M15 = Race("TOK", date(2015, 5, 31), 2, 12, 11, _ids(2012, 50, 5), True)  # in both stores
# The holdout test's races: on (stand-in) holdout days, one in both stores, one in jravan's only.
H15 = Race("KYO", date(2015, 5, 30), 3, 1, 7, _ids(2011, 60, 4), True)
H04 = Race("HSN", date(2004, 3, 7), 1, 4, 2, _ids(2000, 70, 4), False)
HELD = frozenset({H15.day, H04.day})

MISMATCH = {("KYI", R2, 3): "99999999", ("SED", R11, 2): "88888888"}  # ids naming another horse
MISMATCH[("KYI", U2, 3)] = "77777777"
MISMATCH[("KYI", O05, 2)] = "66666666"  # a jravan-matched race checks the id too
MISMATCH[("SED", O99B, 2)] = "55555555"


def selection(family: str, race: Race) -> list[int]:
    """The horse numbers a family prints for a race."""
    n = len(race.horses)
    every = list(range(1, n + 1))
    if family == "KYI":  # R1's last horse only in JOA (its id from there); R11's 4 only by number
        # U11's 6 has its id from JOA; U1's 5 is in neither, so it is matched by number
        # O05's 6 is in neither either: matched by number to the jravan runner
        skip = ((R1, 6), (R11, 4), (U11, 6), (U1, 5), (O05, 6))
        return [h for h in every if (race, h) not in skip]
    if family == "JOA":
        return [h for h in every if (race, h) not in ((R11, 4), (U1, 5), (O05, 6))]
    if family == "CYB":
        return [*every, n + 1]  # a horse number the store's race does not have
    if family == "TYB":
        return [h for h in every if (race, h) != (R2, 5)]
    if family == "SKB":
        return [1, 2]
    if family == "KKA":  # #910: R2's 4 and O09's 3 have no KKA record
        return [h for h in every if (race, h) not in ((R2, 4), (O09, 3))]
    return every  # SED


def jrdb_id(family: str, race: Race, h: int) -> str | None:
    if "jrdb_horse_id" not in [name for name, _, _ in LAYOUTS[family]]:
        return None
    if (family, race, h) in MISMATCH:
        return MISMATCH[(family, race, h)]
    if h > len(race.horses):
        return f"{19 + race.no:02d}10{900 + h:04d}"
    return race.horses[h - 1][2:]


def value(family: str, column: str, race: Race, h: int, stale: bool = False) -> tuple[str, Any]:
    """(the text as it sits in the record, the parsed value) of one data field."""
    if column == "idm":  # KYI and JOA both print an idm: the prefix keeps them apart
        v = (50.0 if family == "KYI" else 70.0) + race.no + h / 2 + (20.0 if stale else 0.0)
        return f"{v:5.1f}", v
    if column == "mark":
        text = "99" if stale else f"{(race.no + h) % 10:02d}"
        return text, text  # a code keeps its leading zero
    if column == "tune":
        v = 100 + 10 * race.no + h
        return f"{v:3d}", float(v)
    if column == "paddock_index":
        v = h * 1.5 - race.no
        return f"{v:5.1f}", v
    if column == "finish":
        v = len(race.horses) + 1 - h if h <= len(race.horses) else 99
        return f"{v:2d}", float(v)
    if column == "note":
        text = f"差し{h}" if h % 2 else f"逃げ{race.no}"
        return text, text
    if column == "comment_code":
        text = f"{(race.no * 7 + h) % 1000:03d}"
        return text, text
    if column == "jra_wins":  # KKA
        v = race.no + 2 * h + race.day.year % 7
        return f"{v:3d}", float(v)
    if column == "sire_code":  # KKA: a code keeps its leading zeros
        text = f"{(race.no * 13 + h + race.day.year % 100) % 10000:04d}"
        return text, text
    if column in ("card_date", "run_date"):  # a blank date is None
        if (column == "card_date" and h == 2) or (column == "run_date" and h % 4 == 0):
            return "", None
        back = (30 if stale else 1 + h % 3) if column == "card_date" else 0
        d = race.day - timedelta(days=back)
        return f"{d:%Y%m%d}", d
    raise AssertionError(column)


def record(family: str, race: Race, h: int, stale: bool = False) -> bytes:
    out = bytearray()
    for name, start, length, _kind in full_layout(family)[:-1]:
        assert len(out) == start - 1
        if name in ("venue_code", "year", "kai", "nichi", "race_no"):
            raw = race.jrdb_key[start - 1 : start - 1 + length].encode("ascii")
        elif name == "horse_no":
            raw = f"{h:2d}".encode("ascii")
        elif name == "jrdb_horse_id":
            raw = (jrdb_id(family, race, h) or "").encode("ascii")
        else:
            raw = value(family, name, race, h, stale)[0].encode("cp932")
        assert len(raw) <= length, (family, name, raw)
        out += raw.ljust(length, b" ")
    return bytes(out)


def day_records(
    family: str,
    day: date,
    stale: bool = False,
    extra: bool = False,
    races: tuple[Race, ...] = RACES,
) -> bytes:
    rows = []
    for race in races:
        if race.day != day:
            continue
        horses = selection(family, race)
        if extra and race is R1 and 6 not in horses:
            horses = [*horses, 6]
        rows += [record(family, race, h, stale) for h in horses]
    return b"".join(r + b"\r\n" for r in rows)


def delivery(family: str, day: date) -> str:
    return f"{family}{day:%y%m%d}"


# ------------------------------------------------------------------------------------------------
# Writing the data directory
# ------------------------------------------------------------------------------------------------


def write_specs(data: Path) -> None:
    specs = data / "jrdb" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    for family in (*ALL_FAMILIES, *RACE_FAMILIES):
        rows = ["# synthetic: an invented layout for tests, not a JRDB spec"]
        rows.append("name,start,length,kind,added,label")
        rows += [
            f"{n},{s},{ln},{k},2020-01-01,synthetic {n}" for n, s, ln, k in full_layout(family)
        ]
        (specs / f"{family.lower()}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_odds_specs(data)  # #924: OZ, OW and OU (defined with their tests below)


def write_store_table(
    name: str, rows: list[dict[str, Any]], source: str = "jra", by_day: bool = False
) -> None:
    """A store table with every declared column (None where the test has no value), typed; with
    ``by_day``, in (race_date, race_id) order, one row group per race day (as the jravan builders
    write their tables, #502)."""
    spec = schemas.TABLES[name]
    schema = pa.schema([(c, store_tables.ARROW_TYPES[k]) for c, k in spec.columns.items()])
    path = paths.processed_dir(source) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not by_day:
        columns = {c: [r.get(c) for r in rows] for c in spec.columns}
        pq.write_table(pa.table(columns, schema=schema), path)
        return
    ordered = sorted(rows, key=lambda r: (r["race_date"], r["race_id"], r.get("horse_no") or 0))
    with pq.ParquetWriter(path, schema) as writer:
        for day in sorted({r["race_date"] for r in ordered}):
            mine = [r for r in ordered if r["race_date"] == day]
            writer.write_table(
                pa.table({c: [r.get(c) for r in mine] for c in spec.columns}, schema)
            )


def store_rows(
    entries: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The races and runners rows of (race, the horse ids by horse_no) entries."""
    races, runners = [], []
    for race, horses in entries:
        keys = {
            "jurisdiction": "jra",
            "race_id": race.race_id,
            "meeting_id": f"jra:{race.day.isoformat()}:{race.venue}",
            "race_date": race.day,
            "venue": race.venue,
            "race_no": race.no,
        }
        races.append({**keys, "status": "run", "source_race_key": race.source_key})
        runners += [
            {**keys, "horse_id": hid, "horse_no": i, "is_scratched": False}
            for i, hid in enumerate(horses, 1)
        ]
    return races, runners


def write_store(races: tuple[Race, ...] = RACES, by_day: bool = False) -> None:
    """The jra (netkeiba) store: the races marked ``in_store``."""
    race_rows, runner_rows = store_rows((r, r.horses) for r in races if r.in_store)
    write_store_table("races", race_rows, by_day=by_day)
    write_store_table("runners", runner_rows, by_day=by_day)


def write_jravan_store(entries: list[tuple[Race, tuple[str, ...]]]) -> None:
    """The jravan store (#909): each (race, jravan's horse ids by horse_no), a row group per day."""
    race_rows, runner_rows = store_rows(entries)
    write_store_table("races", race_rows, source="jravan", by_day=True)
    write_store_table("runners", runner_rows, source="jravan", by_day=True)


def disagreeing(race: Race) -> tuple[str, ...]:
    """jravan's runners of a race the jra store holds, made to disagree with it: another horse
    at number 2 (the JRDB rows print the jra store's), and a number n+1 the jra store lacks
    (CYB prints it, without an id)."""
    other = f"{race.day.year - 4}10{9000 + race.no:04d}"
    extra = f"{race.day.year - 3}10{9500 + race.no:04d}"
    return (race.horses[0], other, *race.horses[2:], extra)


def zip_of(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def write_day_files(
    families: tuple[str, ...] | list[str],
    days: tuple[date, ...] = (DAY1, DAY2),
    races: tuple[Race, ...] = RACES,
) -> None:
    root = paths.raw_dir("jrdb")
    for family in families:
        for day in days:
            name = delivery(family, day)
            data = day_records(family, day, races=races)
            zip_of(root / family / f"{name}.zip", {f"{name}.txt": data})


def meeting_id(race: Race) -> str:
    return f"jra:{race.day.isoformat()}:{race.venue}"


def write_card(meeting: list[Race], keys: str = "absent", runners: bool = True) -> Path:
    """One upcoming meeting's card in the shape HKTrack's card writer leaves it: races.parquet
    without venue and race_date (``keys`` "absent": no such columns; "null": the columns, all
    null) but with the meeting's kai and nichi; and racecard_runners.parquet (unless ``runners``
    is False). Returns the meeting folder."""
    mid = meeting_id(meeting[0])
    folder = paths.processed_dir("jra") / "upcoming" / mid.replace(":", "_")
    folder.mkdir(parents=True, exist_ok=True)
    n = len(meeting)
    columns: dict[str, pa.Array] = {
        "jurisdiction": pa.array(["jra"] * n, pa.string()),
        "race_id": pa.array([r.race_id for r in meeting], pa.string()),
        "meeting_id": pa.array([mid] * n, pa.string()),
        "race_no": pa.array([r.no for r in meeting], pa.int64()),
        "race_name": pa.array([f"synthetic race {r.no}" for r in meeting], pa.string()),
        "post_time_local": pa.array(
            [f"{r.day.isoformat()}T{9 + r.no % 8:02d}:45:00+09:00" for r in meeting], pa.string()
        ),
        "status": pa.array(["declared"] * n, pa.string()),
        "kai": pa.array([r.kai for r in meeting], pa.int64()),
        "nichi": pa.array([r.nichi for r in meeting], pa.int64()),
    }
    if keys == "null":
        columns["venue"] = pa.nulls(n, pa.string())
        columns["race_date"] = pa.nulls(n, pa.date32())
    pq.write_table(pa.table(columns), folder / "races.parquet")
    if runners:
        rows = [(r, i, hid) for r in meeting for i, hid in enumerate(r.horses, 1)]
        card = {
            "jurisdiction": pa.array(["jra"] * len(rows), pa.string()),
            "race_id": pa.array([r.race_id for r, _, _ in rows], pa.string()),
            "meeting_id": pa.array([mid] * len(rows), pa.string()),
            "horse_no": pa.array([i for _, i, _ in rows], pa.int64()),
            "horse_id": pa.array([hid for _, _, hid in rows], pa.string()),
            "horse_name": pa.array([f"synthetic {hid}" for _, _, hid in rows], pa.string()),
            "is_scratched": pa.array([False] * len(rows), pa.bool_()),
        }
        pq.write_table(pa.table(card), folder / "racecard_runners.parquet")
    return folder


def world(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh data directory under ``base`` with the specs and the store (no archives yet)."""
    data = base / "data"
    data.mkdir(parents=True)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    write_specs(data)
    write_store()
    return data


@pytest.fixture(autouse=True)
def no_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No real `.env` can supply a setting."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)


@pytest.fixture(autouse=True)
def no_holdout_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in holdout rule with no holdout day (the module docstring); a test that needs
    holdout days calls `dg.stand_in` again with its own."""
    dg.stand_in(monkeypatch, frozenset())


# ------------------------------------------------------------------------------------------------
# Expected tables, from the rule in the module docstring
# ------------------------------------------------------------------------------------------------


def _horse_id(jid: str) -> str:
    return ("19" if int(jid[:2]) >= 70 else "20") + jid


def expected(
    table: str,
    delivered: set[str],
    races: tuple[Race, ...] = RACES,
    jravan: frozenset[Race] = frozenset(),
    held: frozenset[date] = frozenset(),
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """The table's rows in (race_id, horse_no) order, and its counts for jrdb-build.json. A race is
    found when it is in history, on a card with its runners, or (#909) one of ``jravan``, the
    races only the jravan store holds (its horses ``race.horses``), and its day is not one of
    ``held``, the holdout days."""
    families = [f for f in TABLE_FAMILIES[table] if f in delivered]
    keys: list[tuple[Race, int]] = []
    for race in races:
        for family in families:
            keys += [(race, h) for h in selection(family, race) if (race, h) not in keys]
    rows, race_matched = [], 0
    for race, h in keys:
        printed = [f for f in families if h in selection(f, race)]
        ids = [jrdb_id(f, race, h) for f in printed]
        jid = next((i for i in ids if i is not None), None)
        if not (race.in_store or race.card or race in jravan) or race.day in held:
            continue
        race_matched += 1
        if h > len(race.horses):
            continue
        store_id = race.horses[h - 1]
        if jid is not None and _horse_id(jid) != store_id:
            continue
        row: dict[str, Any] = {
            "jurisdiction": "jra",
            "race_id": race.race_id,
            "race_date": race.day,
            "horse_no": h,
            "horse_id": store_id,
            "race_key": race.jrdb_key,
            "jrdb_horse_id": jid,
            "matched_by": "horse_no" if jid is None else "horse_id",
        }
        for family in TABLE_FAMILIES[table]:
            for column in DATA_COLUMNS[family]:
                there = family in printed
                row[f"{family.lower()}_{column}"] = (
                    value(family, column, race, h)[1] if there else None
                )
        rows.append(row)
    rows.sort(key=lambda r: (r["race_id"], r["horse_no"]))
    counts = {
        "rows": len(keys),
        "table_rows": len(rows),
        "race_unmatched_rate": 1 - race_matched / len(keys),
        "horse_unmatched_rate": 1 - len(rows) / race_matched,
    }
    return rows, counts


def table_columns(table: str) -> set[str]:
    out = set(schemas.TABLES[table].columns)
    for family in TABLE_FAMILIES[table]:
        out |= {f"{family.lower()}_{c}" for c in DATA_COLUMNS[family]}
    if table == PRE:
        out.add(FETCHED)
        out |= set(OZ_PRE_COLUMNS)  # #924: OZ's plain fields and per-horse stems
    return out


def _plain(v: Any) -> Any:
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.date()
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # numpy scalars
        return _plain(v.item())
    return v


def built(table: str) -> pd.DataFrame:
    path = paths.processed_dir("jra") / f"{table}.parquet"
    assert path.exists(), f"{path} was not written"
    return pd.read_parquet(path)


def assert_table(
    table: str,
    delivered: set[str],
    races: tuple[Race, ...] = RACES,
    jravan: frozenset[Race] = frozenset(),
    held: frozenset[date] = frozenset(),
) -> None:
    """The written table has exactly the expected columns, rows, order and values, and the store
    reader reads its key columns."""
    want, _ = expected(table, delivered, races, jravan, held)
    frame = built(table)
    assert set(frame.columns) == table_columns(table)
    got = [{c: _plain(v) for c, v in row.items()} for row in frame.to_dict("records")]
    for row in got:
        row["horse_no"] = int(row["horse_no"])
    assert [(r["race_id"], r["horse_no"]) for r in got] == [
        (r["race_id"], r["horse_no"]) for r in want
    ]
    wrong = {
        f"{w['race_id']}#{w['horse_no']}.{c}": (g.get(c), w[c])
        for g, w in zip(got, want, strict=True)
        for c in w
        if g.get(c) != w[c]
    }
    assert wrong == {}, wrong

    keys = store_tables.read_table("jra", table)
    assert len(keys) == len(want)
    assert [int(n) for n in keys["horse_no"]] == [w["horse_no"] for w in want]
    assert list(keys["race_date"]) == [w["race_date"] for w in want]
    assert set(keys["jurisdiction"]) == {"jra"}


def invoke_build():
    return CliRunner().invoke(app, ["japan", "jrdb", "build"])


def build_ok() -> None:
    result = invoke_build()
    assert result.exit_code == 0, result.output
    assert "ERROR" not in result.output, result.output


# ------------------------------------------------------------------------------------------------
# The tests
# ------------------------------------------------------------------------------------------------


def test_the_synthetic_world_is_what_the_tests_claim() -> None:
    """Guards the fixtures: each table has kept rows, dropped rows of every kind and both
    matched_by values, so a table that kept everything or nothing could not pass."""
    for table in (PRE, POST):
        rows, counts = expected(table, set(ALL_FAMILIES))
        assert 0 < counts["race_unmatched_rate"] < 1 and 0 < counts["horse_unmatched_rate"] < 1
        assert rows and counts["table_rows"] < counts["rows"]
    pre, _ = expected(PRE, set(ALL_FAMILIES))
    assert {r["matched_by"] for r in pre} == {"horse_id", "horse_no"}
    r1_6 = next(r for r in pre if r["race_id"] == R1.race_id and r["horse_no"] == 6)
    assert r1_6["kyi_idm"] is None and r1_6["joa_idm"] is not None and r1_6["jrdb_horse_id"]


def test_synthetic_archives_build_both_tables(tmp_path: Path, monkeypatch) -> None:
    """Day-file archives of all six families -> both tables, keyed and named as the contract says,
    and jrdb-build.json with each table's row counts and join rates."""
    world(tmp_path, monkeypatch)
    write_day_files(ALL_FAMILIES)
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES))

    report = json.loads((paths.reports_dir() / "jrdb-build.json").read_text(encoding="utf-8"))
    for table in (PRE, POST):
        _, counts = expected(table, set(ALL_FAMILIES))
        got = report[table]
        assert (got["rows"], got["table_rows"]) == (counts["rows"], counts["table_rows"]), table
        for rate in ("race_unmatched_rate", "horse_unmatched_rate"):
            assert got[rate] == pytest.approx(counts[rate], abs=1e-6), (table, rate)

    # A day file held as a bare .txt reads the same as one inside a .zip.
    other = world(tmp_path / "txt", monkeypatch)
    for family in ALL_FAMILIES:
        for day in (DAY1, DAY2):
            path = other / "raw" / "jrdb" / family / f"{delivery(family, day)}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(day_records(family, day))
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES))


@pytest.mark.parametrize(
    "delivered",
    [("KYI", "SED"), ("TYB", "SKB"), ("CYB", "JOA", "SED"), ("KYI", "CYB", "JOA", "SED", "SKB")],
    ids="+".join,
)
def test_a_missing_family_still_has_its_columns(
    tmp_path: Path, monkeypatch, delivered: tuple[str, ...]
) -> None:
    """Families not delivered (no folder, or an empty one) keep their `<fam>_<column>` columns,
    all null; the rows are those of the families delivered."""
    data = world(tmp_path, monkeypatch)
    write_day_files(delivered)
    missing = [f for f in ALL_FAMILIES if f not in delivered]
    (data / "raw" / "jrdb" / missing[0]).mkdir(parents=True)  # an empty folder is no delivery
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(delivered))
        frame = built(table)
        for family in TABLE_FAMILIES[table]:
            if family in missing:
                for column in DATA_COLUMNS[family]:
                    assert frame[f"{family.lower()}_{column}"].isna().all(), (family, column)


@pytest.mark.parametrize(
    ("pack", "day_suffix", "day_file_older"),
    [
        ("KYI_2026.zip", ".zip", True),
        ("KYI2026.zip", ".zip", False),
        ("KYI2026.zip", ".txt", True),
        ("KYI_2026.zip", ".txt", False),
    ],
)
def test_a_day_file_wins_over_a_year_pack(
    tmp_path: Path, monkeypatch, pack: str, day_suffix: str, day_file_older: bool
) -> None:
    """KYI261128 is held twice: as a day file and in a year pack whose copy differs (other values,
    one more runner). The day file's copy is read, the pack's copy not at all; the pack's other
    member (KYI261129) is still read. Pack names sort before and after the day file, and the day
    file is older or newer than the pack, so neither name order nor file age decides it."""
    data = world(tmp_path, monkeypatch)
    write_day_files(["SED"])
    folder = data / "raw" / "jrdb" / "KYI"
    pack_path = folder / pack
    zip_of(
        pack_path,
        {
            f"{delivery('KYI', DAY1)}.txt": day_records("KYI", DAY1, stale=True, extra=True),
            f"{delivery('KYI', DAY2)}.txt": day_records("KYI", DAY2),
        },
    )
    day_path = folder / f"{delivery('KYI', DAY1)}{day_suffix}"
    if day_suffix == ".zip":
        zip_of(day_path, {f"{delivery('KYI', DAY1)}.txt": day_records("KYI", DAY1)})
    else:
        day_path.write_bytes(day_records("KYI", DAY1))
    stamp = 1_700_000_000
    os.utime(day_path, (stamp, stamp) if day_file_older else (stamp + 86400, stamp + 86400))
    os.utime(pack_path, (stamp + 86400, stamp + 86400) if day_file_older else (stamp, stamp))

    build_ok()
    assert_table(PRE, {"KYI", "SED"})
    assert_table(POST, {"KYI", "SED"})
    frame = built(PRE)
    assert not frame["kyi_mark"].eq("99").any()  # nothing from the pack's copy of KYI261128
    assert frame["race_id"].eq(R11.race_id).any()  # KYI261129, held only in the pack, is read


@pytest.mark.parametrize("lzh_only", [("SKB",), ("KYI",), ("TYB", "SED")], ids="+".join)
def test_an_lzh_only_family_is_one_error_line(
    tmp_path: Path, monkeypatch, lzh_only: tuple[str, ...]
) -> None:
    """A family held only as .lzh stops the build: exit 1, exactly one output line, an ERROR line
    naming each such family; no table or report is written or replaced. `run()` reports the same
    as its error. A .lzh beside a readable .zip of the same family is skipped, not an error."""
    data = world(tmp_path, monkeypatch)
    readable = [f for f in ALL_FAMILIES if f not in lzh_only]
    write_day_files(readable)
    for family in lzh_only:
        folder = data / "raw" / "jrdb" / family
        folder.mkdir(parents=True)
        (folder / f"{family}_2026.lzh").write_bytes(b"-lh5- not a zip " + family.encode())
        (folder / f"{delivery(family, DAY1)}.lzh").write_bytes(b"-lh5- day " + family.encode())
    outputs = [
        paths.processed_dir("jra") / f"{PRE}.parquet",
        paths.processed_dir("jra") / f"{POST}.parquet",
        paths.reports_dir() / "jrdb-build.json",
    ]
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"left from an earlier build " + path.name.encode())
    before = {path: path.read_bytes() for path in outputs}

    result = invoke_build()
    assert result.exit_code == 1, result.output
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 1, result.output
    assert lines[0].startswith("ERROR "), result.output
    for family in lzh_only:
        assert family in lines[0], (family, lines[0])
    assert {path: path.read_bytes() for path in outputs} == before

    outcome = tables.run()
    assert outcome.error and all(family in outcome.error for family in lzh_only)
    assert {path: path.read_bytes() for path in outputs} == before

    # The same family with a readable .zip beside its .lzh builds, the .lzh skipped.
    for path in outputs:
        path.unlink()
    write_day_files(lzh_only)
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES))


# ------------------------------------------------------------------------------------------------
# Ticket #603: the fetch time of each TYB delivery
#
# Contract (the coder follows it). The files under raw/jrdb/<FAM>/ are fetched by a downloader
# outside this repo, which writes `raw/jrdb/manifest.json`:
#   {"index": {...}, "files": [{"file": "TYB/TYB261128.zip", "url_path": ..., "size": ...,
#    "sha256": ..., "fetched_utc": "2026-11-28T00:29:45+00:00"}], "missing": []}
# with `file` relative to raw/jrdb. `jrdb_pre_race` gains `tyb_fetched_utc` (Arrow timestamp,
# UTC): each row's TYB delivery's archive's `fetched_utc` (a member of a year pack takes its
# archive's time; a day file read before a pack takes its own). Null when the manifest is absent,
# has no entry for the archive, or the entry's time is missing, null or unparseable, and for a
# runner with no TYB row. Never the file's mtime. `jrdb_post_race` has no such column.
# ------------------------------------------------------------------------------------------------

UTC = timezone.utc
T_DAY1 = datetime(2026, 11, 28, 0, 29, 45, tzinfo=UTC)
T_DAY2 = datetime(2026, 11, 29, 0, 31, 2, tzinfo=UTC)
T_PACK = datetime(2026, 12, 1, 6, 5, 9, tzinfo=UTC)
TYB_DAYS = (DAY1, DAY2)


def _tyb_members() -> dict[str, bytes]:
    return {f"{delivery('TYB', d)}.txt": day_records("TYB", d) for d in TYB_DAYS}


def write_tyb(layout: str) -> dict[date, str]:
    """TYB's deliveries in one of four layouts; returns the archive (relative to raw/jrdb) each
    day's delivery is read from."""
    folder = paths.raw_dir("jrdb") / "TYB"
    members = _tyb_members()
    n1, n2 = delivery("TYB", DAY1), delivery("TYB", DAY2)
    if layout == "day-zips":
        for name in (n1, n2):
            zip_of(folder / f"{name}.zip", {f"{name}.txt": members[f"{name}.txt"]})
        return {DAY1: f"TYB/{n1}.zip", DAY2: f"TYB/{n2}.zip"}
    if layout == "txt-and-zip":
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{n1}.txt").write_bytes(members[f"{n1}.txt"])
        zip_of(folder / f"{n2}.zip", {f"{n2}.txt": members[f"{n2}.txt"]})
        return {DAY1: f"TYB/{n1}.txt", DAY2: f"TYB/{n2}.zip"}
    if layout == "year-pack":
        zip_of(folder / "TYB_2026.zip", members)
        return {DAY1: "TYB/TYB_2026.zip", DAY2: "TYB/TYB_2026.zip"}
    if layout == "day-file-and-pack":  # DAY1 held twice: the day file is read, the pack's copy not
        zip_of(folder / f"{n1}.zip", {f"{n1}.txt": members[f"{n1}.txt"]})
        zip_of(folder / "TYB_2026.zip", members)
        return {DAY1: f"TYB/{n1}.zip", DAY2: "TYB/TYB_2026.zip"}
    raise AssertionError(layout)


def write_manifest(entries: dict[str, dict[str, Any]]) -> None:
    """raw/jrdb/manifest.json in the downloader's shape: an entry per archive with the given
    fields (``fetched_utc`` or not), plus a decoy for a KYI archive and one for a TYB archive that
    is not held."""

    def entry(file: str, extra: dict[str, Any]) -> dict[str, Any]:
        return {"file": file, "url_path": f"/m/{file}", "size": 1, "sha256": "0" * 64, **extra}

    decoys = {
        "KYI/KYI261128.zip": "2020-01-01T00:00:00+00:00",
        "TYB/TYB261101.zip": "2020-02-02T00:00:00+00:00",
    }
    files = [entry(f, extra) for f, extra in entries.items()]
    files += [entry(f, {"fetched_utc": t}) for f, t in decoys.items() if f not in entries]
    manifest = {"index": {"indexes": [], "archives": []}, "files": files, "missing": []}
    path = paths.raw_dir("jrdb") / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def want_fetched(day_time: dict[date, datetime | None]) -> dict[tuple[str, int], datetime | None]:
    """(race_id, horse_no) -> the fetch time a pre-race row must carry: its day's TYB delivery's
    time when TYB printed the runner, else None."""
    rows, _ = expected(PRE, set(ALL_FAMILIES))
    by_id = {r.race_id: r for r in RACES}
    out: dict[tuple[str, int], datetime | None] = {}
    for row in rows:
        race = by_id[row["race_id"]]
        printed = row["horse_no"] in selection("TYB", race)
        out[(row["race_id"], row["horse_no"])] = day_time[race.day] if printed else None
    return out


def assert_fetched(want: dict[tuple[str, int], datetime | None]) -> None:
    path = paths.processed_dir("jra") / f"{PRE}.parquet"
    kind = pq.read_schema(path).field(FETCHED).type
    assert pa.types.is_timestamp(kind) and kind.tz == "UTC", kind
    got: dict[tuple[str, int], pd.Timestamp | None] = {}
    for row in built(PRE).to_dict("records"):
        v = row[FETCHED]
        got[(row["race_id"], int(row["horse_no"]))] = None if pd.isna(v) else pd.Timestamp(v)
    assert set(got) == set(want)
    for key, when in want.items():
        if when is None:
            assert got[key] is None, (key, got[key])
        else:
            seen = got[key]
            assert seen is not None and seen.tz_convert("UTC") == pd.Timestamp(when), (key, seen)


def test_the_pre_race_schema_has_the_fetch_time_column(tmp_path: Path, monkeypatch) -> None:
    """`table_schema` names `tyb_fetched_utc` for the pre-race table as a UTC timestamp; the
    post-race table has no such column. The family columns come from the specs in the data dir,
    so the test runs against the synthetic world's."""
    world(tmp_path, monkeypatch)
    kind = tables.table_schema(PRE).field(FETCHED).type
    assert pa.types.is_timestamp(kind) and kind.tz == "UTC", kind
    assert set(tables.table_schema(PRE).names) == table_columns(PRE)
    assert FETCHED not in tables.table_schema(POST).names


@pytest.mark.parametrize(
    ("layout", "times"),
    [
        ("day-zips", {DAY1: T_DAY1, DAY2: T_DAY2}),
        ("txt-and-zip", {DAY1: T_DAY2, DAY2: T_DAY1}),
        ("year-pack", {DAY1: T_PACK, DAY2: T_PACK}),
        ("day-file-and-pack", {DAY1: T_DAY1, DAY2: T_PACK}),
    ],
)
def test_a_tyb_delivery_carries_its_fetch_time_to_the_table(
    tmp_path: Path, monkeypatch, layout: str, times: dict[date, datetime]
) -> None:
    """Each TYB runner's row has the `fetched_utc` of the archive its delivery was read from: a
    day file its own, a year pack's member the pack's, a day file read before a pack its own and
    not the pack's. A runner TYB does not print (R2 #5, who has a KYI row) has none; the other
    columns and the post-race table are as before. File mtimes are the same for every archive."""
    world(tmp_path, monkeypatch)
    write_day_files([f for f in ALL_FAMILIES if f != "TYB"])
    source = write_tyb(layout)
    for archive in set(source.values()):  # a file time that is nobody's fetch time
        os.utime(paths.raw_dir("jrdb") / archive, (1_500_000_000, 1_500_000_000))
    write_manifest({source[d]: {"fetched_utc": times[d].isoformat()} for d in TYB_DAYS})
    build_ok()

    assert_table(PRE, set(ALL_FAMILIES))
    assert_table(POST, set(ALL_FAMILIES))
    want = want_fetched(times)
    assert {w for w in want.values() if w is not None} == set(times.values())  # every time used
    assert any(w is None for w in want.values())  # a runner TYB did not print
    assert_fetched(want)
    assert FETCHED not in built(POST).columns


UNUSABLE: dict[str, dict[str, Any] | None] = {
    "no-manifest": None,
    "no-entry-for-the-archive": {},
    "entry-without-a-time": {"size": 1},
    "null-time": {"fetched_utc": None},
    "unparseable-time": {"fetched_utc": "the day before yesterday"},
    "empty-time": {"fetched_utc": ""},
}


@pytest.mark.parametrize("case", list(UNUSABLE))
def test_an_unrecorded_fetch_time_is_null(tmp_path: Path, monkeypatch, case: str) -> None:
    """No manifest, no entry for the archive, an entry with no time, a null, an unparseable or an
    empty one: `tyb_fetched_utc` is null on every row (a timestamp column all the same), the
    build completes, and the file's mtime is not a fallback."""
    world(tmp_path, monkeypatch)
    write_day_files([f for f in ALL_FAMILIES if f != "TYB"])
    source = write_tyb("day-zips")
    for archive in source.values():
        os.utime(paths.raw_dir("jrdb") / archive, (1_700_000_000, 1_700_000_000))
    extra = UNUSABLE[case]
    if extra is not None:
        # an empty `extra` means no entry for TYB's archives (only the decoys)
        write_manifest({archive: dict(extra) for archive in source.values()} if extra else {})
    build_ok()
    assert_table(PRE, set(ALL_FAMILIES))
    assert_fetched(want_fetched({DAY1: None, DAY2: None}))


def test_only_the_delivery_with_an_entry_has_a_fetch_time(tmp_path: Path, monkeypatch) -> None:
    """DAY1's archive has an entry, DAY2's an unparseable time: DAY1's rows carry the time, DAY2's
    are null, row by row."""
    world(tmp_path, monkeypatch)
    write_day_files([f for f in ALL_FAMILIES if f != "TYB"])
    source = write_tyb("day-zips")
    write_manifest(
        {source[DAY1]: {"fetched_utc": T_DAY1.isoformat()}, source[DAY2]: {"fetched_utc": "n/a"}}
    )
    build_ok()
    assert_fetched(want_fetched({DAY1: T_DAY1, DAY2: None}))


@pytest.mark.parametrize("manifest", [True, False], ids=["manifest", "no-manifest"])
def test_without_a_tyb_delivery_the_fetch_time_is_null(
    tmp_path: Path, monkeypatch, manifest: bool
) -> None:
    """TYB is not delivered (the manifest may still list a TYB archive that is not held): the
    column exists as a timestamp, all null; the other families' rows are as before."""
    world(tmp_path, monkeypatch)
    delivered = ["KYI", "CYB", "JOA", "SED", "SKB"]
    write_day_files(delivered)
    if manifest:
        write_manifest({"TYB/TYB261128.zip": {"fetched_utc": T_DAY1.isoformat()}})
    build_ok()
    assert_table(PRE, set(delivered))
    path = paths.processed_dir("jra") / f"{PRE}.parquet"
    assert pa.types.is_timestamp(pq.read_schema(path).field(FETCHED).type)
    assert len(built(PRE)) and built(PRE)[FETCHED].isna().all()


def test_tyb_fetched_utc_is_built(tmp_path: Path, monkeypatch) -> None:
    """Ticket #832: `horsetrack japan jrdb build` writes `tyb_fetched_utc` into the built
    `jrdb_pre_race.parquet`, a UTC timestamp column carrying each TYB runner's delivery's manifest
    time: DAY1's from a nightly fetch (23:41 JST of its race day), DAY2's from a day-of fetch
    (09:52 JST), so a constant or a per-table value cannot pass. A column-scoped read of the file
    finds it, and a runner TYB does not print has none."""
    world(tmp_path, monkeypatch)
    write_day_files([f for f in ALL_FAMILIES if f != "TYB"])
    source = write_tyb("day-zips")
    times = {
        DAY1: datetime(2026, 11, 28, 14, 41, 7, tzinfo=UTC),  # 23:41:07 JST, the nightly fetch
        DAY2: datetime(2026, 11, 29, 0, 52, 33, tzinfo=UTC),  # 09:52:33 JST, a day-of fetch
    }
    write_manifest({source[d]: {"fetched_utc": times[d].isoformat()} for d in TYB_DAYS})
    build_ok()

    path = paths.processed_dir("jra") / f"{PRE}.parquet"
    assert FETCHED in pq.read_schema(path).names
    column = pq.read_table(path, columns=["race_id", "horse_no", FETCHED])
    kind = column.schema.field(FETCHED).type
    assert pa.types.is_timestamp(kind) and kind.tz == "UTC", kind
    assert column[FETCHED].null_count < column.num_rows
    assert_fetched(want_fetched(times))


# ------------------------------------------------------------------------------------------------
# Ticket #186: date columns, upcoming cards, UKC
# ------------------------------------------------------------------------------------------------


def report_json() -> dict[str, Any]:
    return json.loads((paths.reports_dir() / "jrdb-build.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "delivered",
    [tuple(ALL_FAMILIES), ("KYI", "SED"), ("TYB", "SKB"), ("KYI", "SKB"), ("CYB", "SED")],
    ids="+".join,
)
def test_a_date_column_is_date32_delivered_or_missing(
    tmp_path: Path, monkeypatch, delivered: tuple[str, ...]
) -> None:
    """KYI's card_date and SED's run_date are date-kind fields: in the written file each is a
    date32 column, both when its family is delivered (dates, and None where the field is blank)
    and when it is not (all null)."""
    world(tmp_path, monkeypatch)
    write_day_files(delivered)
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(delivered))
        column = DATE_COLUMNS[table]
        path = paths.processed_dir("jra") / f"{table}.parquet"
        assert pq.read_schema(path).field(column).type == pa.date32(), (table, column)
        values = [_plain(v) for v in built(table)[column]]
        family = column.split("_", 1)[0].upper()
        if family in delivered:
            assert any(isinstance(v, date) for v in values) and None in values, (column, values)
        else:
            assert values and all(v is None for v in values), (column, values)


def test_the_upcoming_world_is_what_the_tests_claim() -> None:
    """Guards the fixtures: the card races keep rows matched by id and by number and drop a
    mismatched id and an unknown number; the race whose folder has no runners keeps none."""
    rows, counts = expected(PRE, set(ALL_FAMILIES), UPCOMING)
    kept = {(r["race_id"], r["horse_no"]): r for r in rows}
    assert {r["matched_by"] for r in rows} == {"horse_id", "horse_no"}
    assert {r["race_id"] for r in rows} == {u.race_id for u in CARD_RACES}
    assert (U2.race_id, 3) not in kept and (U1.race_id, len(U1.horses) + 1) not in kept
    assert kept[(U1.race_id, 5)]["matched_by"] == "horse_no"
    assert kept[(U11.race_id, 6)]["kyi_idm"] is None and kept[(U11.race_id, 6)]["jrdb_horse_id"]
    assert all(r["race_date"] in (DAY3, DAY4) for r in rows)
    assert counts["table_rows"] < counts["rows"]


def test_upcoming_card_races_get_their_pre_race_rows(tmp_path: Path, monkeypatch) -> None:
    """Evening-before KYI/CYB/JOA/TYB for two upcoming meetings whose cards carry no venue or
    race_date (absent at one meeting, null at the other) reach jrdb_pre_race, matched to the
    card's runners, with race_id from the card and race_date from its meeting_id, beside the
    history rows. A meeting folder holding races.parquet but no racecard_runners.parquet adds
    nothing and does not stop the build. jrdb_post_race is the history's alone."""
    world(tmp_path, monkeypatch)
    write_day_files(ALL_FAMILIES)
    write_day_files(TABLE_FAMILIES[PRE], days=(DAY3, DAY4), races=UPCOMING)
    write_card([U1, U2], keys="absent")
    write_card([U11], keys="null")
    write_card([U_HALF], runners=False)
    build_ok()

    races = (*RACES, *UPCOMING)
    assert_table(PRE, set(ALL_FAMILIES), races)
    assert_table(POST, set(ALL_FAMILIES))
    frame = built(PRE)
    for race in CARD_RACES:
        assert frame["race_id"].eq(race.race_id).any(), race.race_id
    assert not frame["race_id"].eq(U_HALF.race_id).any()

    report = report_json()
    _, counts = expected(PRE, set(ALL_FAMILIES), races)
    got = report[PRE]
    assert (got["rows"], got["table_rows"]) == (counts["rows"], counts["table_rows"])


def test_tables_are_written_a_row_group_per_race_day(tmp_path: Path, monkeypatch) -> None:
    """#908: jrdb_pre_race (history and two upcoming meetings: four race days, two races on
    some) and jrdb_post_race (history: two days) are written one row group per race day,
    each group's race_date statistics one day with no null, the days ascending; the rows, their
    order and values are unchanged, and the same deliveries rebuilt give the same bytes."""
    world(tmp_path, monkeypatch)
    write_day_files(ALL_FAMILIES)
    write_day_files(TABLE_FAMILIES[PRE], days=(DAY3, DAY4), races=UPCOMING)
    write_card([U1, U2], keys="absent")
    write_card([U11], keys="null")
    build_ok()

    races_of = {PRE: (*RACES, *UPCOMING), POST: RACES}
    first = {}
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES), races_of[table])
        want, _ = expected(table, set(ALL_FAMILIES), races_of[table])
        per_day = Counter(r["race_date"] for r in want)
        assert len(per_day) == (4 if table == PRE else 2), (table, per_day)
        path = paths.processed_dir("jra") / f"{table}.parquet"
        meta = pq.read_metadata(path)
        days = dg.statistics_days(meta)
        assert days == sorted(per_day), (table, days)
        assert [meta.row_group(g).num_rows for g in range(meta.num_row_groups)] == [
            per_day[d] for d in days
        ], table
        first[table] = path.read_bytes()

    # The same deliveries written again (new mtimes) and rebuilt: the same bytes.
    write_day_files(ALL_FAMILIES)
    write_day_files(TABLE_FAMILIES[PRE], days=(DAY3, DAY4), races=UPCOMING)
    build_ok()
    for table in (PRE, POST):
        assert (paths.processed_dir("jra") / f"{table}.parquet").read_bytes() == first[table]
    stray = [p.name for p in paths.processed_dir("jra").iterdir() if p.name.endswith(".tmp")]
    assert not stray, stray


def test_history_wins_over_a_stale_card(tmp_path: Path, monkeypatch) -> None:
    """A card left on disk for a meeting already in history, naming other horses at R1's 1 and
    R2's 2, changes nothing: both tables are as from history alone."""
    world(tmp_path, monkeypatch)
    write_day_files(ALL_FAMILIES)
    stale_r1 = replace(R1, horses=("2025109001", *R1.horses[1:]))
    stale_r2 = replace(R2, horses=(R2.horses[0], "2025109002", *R2.horses[2:]))
    write_card([stale_r1, stale_r2])
    build_ok()
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES))


# ------------------------------------------------------------------------------------------------
# The jravan store (ticket #909): the 1999-2009 deliveries, the 2010-2026 rows, holdout
# ------------------------------------------------------------------------------------------------

OVERLAP = (R1, R2, R11, M15)  # in both stores; jravan's runners made to disagree (`disagreeing`)


def days_of(races: tuple[Race, ...]) -> tuple[date, ...]:
    return tuple(sorted({r.day for r in races}))


def _years(frame: pd.DataFrame) -> list[int]:
    return [_plain(d).year for d in frame["race_date"]]


def by_store_and_year(rows: list[dict[str, Any]], jravan: tuple[Race, ...]) -> dict:
    """The report's `matched_by_store` for expected rows: jravan's races under "jravan", every
    other row (history, cards) under "jra", by the race_date's year."""
    ids = {r.race_id for r in jravan}
    want: dict[str, Counter] = {"jra": Counter(), "jravan": Counter()}
    for row in rows:
        want["jravan" if row["race_id"] in ids else "jra"][str(row["race_date"].year)] += 1
    return {store: dict(counts) for store, counts in want.items()}


def test_a_race_missing_from_the_jra_store_matches_the_jravan_store(
    tmp_path: Path, monkeypatch
) -> None:
    """1999, 2005 and 2009 deliveries whose races only the jravan store holds (beside them the jra
    store's 2026 races, which jravan holds too, the same) reach both tables with jravan's race_id,
    race_date and horse_id: by id where a family prints one (`join.horse_id`: 95... -> 1995...),
    by number where none does (O05's 6); a mismatched id (O05's 2 in KYI, O99B's 2 in SED) or a
    number jravan's race lacks (CYB's n+1) is dropped, as for the jra store."""
    races = (*RACES, *OLD)
    world(tmp_path, monkeypatch)
    write_jravan_store([(r, r.horses) for r in races if r.in_store or r in OLD])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    build_ok()

    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
        frame = built(table)
        assert {1999, 2005, 2009} <= set(_years(frame)), table
        for race in OLD:
            mine = frame[frame["race_id"] == race.race_id]
            assert len(mine) and set(mine["horse_id"]) <= set(race.horses), (table, race.race_id)
    pre = built(PRE)
    o05 = pre[pre["race_id"] == O05.race_id].set_index("horse_no")
    assert o05.loc[6, "matched_by"] == "horse_no" and o05.loc[6, "horse_id"] == O05.horses[5]
    assert 2 not in o05.index and len(O05.horses) + 1 not in o05.index


def test_a_race_in_both_stores_keeps_its_jra_match(tmp_path: Path, monkeypatch) -> None:
    """The 2010-2026 rows are unchanged (#909). Races in both stores (2015's M15 and the 2026
    ones), where jravan's runners disagree with the jra store's (another horse at number 2, a
    number n+1 the jra store lacks), keep the jra store's match: the rows from 2010 on are equal,
    every column, to a build of the same deliveries with no jravan store, while the 1999-2009
    races only jravan holds are added beside them (so jravan is read)."""
    jra_races = (*RACES, M15)
    races = (*jra_races, *OLD)

    world(tmp_path / "jra-only", monkeypatch)
    write_store(jra_races)
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    build_ok()
    before = {table: built(table) for table in (PRE, POST)}
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES), races)  # no jravan store: the jra store alone

    world(tmp_path / "both", monkeypatch)
    write_store(jra_races)
    write_jravan_store([(r, disagreeing(r)) for r in OVERLAP] + [(r, r.horses) for r in OLD])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    build_ok()
    jravan_only_ids = {i for r in OVERLAP for i in disagreeing(r)} - {
        i for r in OVERLAP for i in r.horses
    }
    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
        after = built(table)
        assert not set(after["horse_id"]) & jravan_only_ids, table
        for race in OVERLAP:
            numbers = set(after.loc[after["race_id"] == race.race_id, "horse_no"])
            assert numbers and len(race.horses) + 1 not in numbers, (table, race.race_id)
        recent = after[[y >= 2010 for y in _years(after)]].reset_index(drop=True)
        assert len(recent) == len(before[table]) and len(recent) < len(after), table
        pd.testing.assert_frame_equal(recent, before[table])


def test_the_join_report_counts_matches_per_store_and_year(tmp_path: Path, monkeypatch) -> None:
    """jrdb-build.json's `matched_by_store` (the shape is in the module docstring): per table,
    `{"jra": {"<YYYY>": n}, "jravan": {"<YYYY>": n}}`, n the kept rows matched through that store
    by the year of their race_date. World: two 1999 races, one each of 2005 and 2009 only in
    jravan; the jra store's 2015 and 2026 races (jravan holds them too, disagreeing: they count
    under jra); an upcoming card (under jra). The counts sum to table_rows. With no jravan store
    the "jravan" mapping is present and empty."""
    jra_races = (*RACES, M15)
    races = (*jra_races, *OLD)
    world(tmp_path, monkeypatch)
    write_store(jra_races)
    write_jravan_store([(r, disagreeing(r)) for r in OVERLAP] + [(r, r.horses) for r in OLD])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    write_day_files(TABLE_FAMILIES[PRE], days=(DAY3,), races=(U1, U2))
    write_card([U1, U2])
    build_ok()

    report = report_json()
    for table in (PRE, POST):
        table_races = (*races, U1, U2) if table == PRE else races
        rows, counts = expected(table, set(ALL_FAMILIES), table_races, jravan=frozenset(OLD))
        want = by_store_and_year(rows, OLD)
        assert set(want["jravan"]) == {"1999", "2005", "2009"}, want  # guards the fixture
        assert set(want["jra"]) == {"2015", "2026"} and want["jravan"]["1999"] > 5, want
        got = report[table]
        assert "matched_by_store" in got, f"{table}: no matched_by_store in {sorted(got)}"
        assert got["matched_by_store"] == want, table
        total = sum(n for years in want.values() for n in years.values())
        assert got["table_rows"] == counts["table_rows"] == total, table

    world(tmp_path / "no-jravan", monkeypatch)
    write_store(jra_races)
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    build_ok()
    report = report_json()
    for table in (PRE, POST):
        rows, _ = expected(table, set(ALL_FAMILIES), races)
        assert report[table].get("matched_by_store") == {
            "jra": by_store_and_year(rows, ())["jra"],
            "jravan": {},
        }, table


def test_a_holdout_day_is_read_from_neither_store(tmp_path: Path, monkeypatch) -> None:
    """Holdout days (#909): under a stand-in rule holding H15's day (a 2015 race in both stores)
    and H04's (a 2004 race only jravan holds), their deliveries reach neither table and the other
    races' rows are as without them; with both stores written a row group per race day, no byte
    of a row group of those days is read from either store's races or runners."""
    jra_races = (*RACES, M15, H15)
    jravan_only = (O99A, O05, H04)
    races = (*jra_races, *jravan_only)
    world(tmp_path, monkeypatch)
    write_store(jra_races, by_day=True)
    write_jravan_store([(r, r.horses) for r in races if r.in_store or r in jravan_only])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    dg.stand_in(monkeypatch, HELD)
    spies = {src: dg.ByteSpy(monkeypatch, paths.processed_dir(src)) for src in ("jra", "jravan")}
    build_ok()

    for table in (PRE, POST):
        assert_table(table, set(ALL_FAMILIES), races, jravan=frozenset(jravan_only), held=HELD)
        frame = built(table)
        assert not {_plain(d) for d in frame["race_date"]} & HELD, table
        assert not frame["race_id"].isin([H15.race_id, H04.race_id]).any(), table
    for spy in spies.values():
        for name in ("races", "runners"):
            spy.assert_isolated(
                f"{name}.parquet",
                held=HELD,
                start=date.min,
                end=date.max,
                columns=("race_id",),
                result_days=Counter(),
            )


# ------------------------------------------------------------------------------------------------
# The UKC horse master merged into horse_pedigree (ticket #209)
# ------------------------------------------------------------------------------------------------
# An invented UKC layout (no race key: UKC is keyed by the horse) and invented horses. The
# expected table is written out by hand from the merge rule in the module docstring.

HORSE_PEDIGREE = "horse_pedigree"
JRDB_HORSE_PEDIGREE = "jrdb_horse_pedigree"  # #752: the merged table's own file
UKC_LAYOUT: list[tuple[str, int, str]] = [
    ("jrdb_horse_id", 8, "code"),
    ("horse_name", 20, "text"),
    ("sire_name", 20, "text"),
    ("dam_name", 20, "text"),
    ("dam_sire_name", 20, "text"),
    ("sire_birth_year", 4, "num"),
    ("dam_birth_year", 4, "num"),
    ("dam_sire_birth_year", 4, "num"),
    ("sire_line_code", 4, "code"),
    ("dam_sire_line_code", 4, "code"),
    ("coat_code", 2, "code"),  # parsed, but not a horse_pedigree column
    ("data_date", 8, "date"),
]
# The copied store's horse_pedigree schema (HKTrack's build): the rebuild must match it.
_TEXT = (
    "horse_id", "sire_name", "sire_name_norm", "dam_name", "dam_name_norm",
    "dam_sire_name", "dam_sire_name_norm", "sire_line_code", "dam_sire_line_code",
)  # fmt: skip
_YEARS = ("sire_birth_year", "dam_birth_year", "dam_sire_birth_year")
_HOPS = ("paternal_grandsire_name_norm", "paternal_great_grandsire_name_norm")
COPY_SCHEMA = pa.schema(
    [(c, pa.string()) for c in _TEXT] + [(c, pa.int64()) for c in _YEARS]
    + [(c, pa.string()) for c in _HOPS]
)  # fmt: skip


def ukc(jid: str, name: str, sire: str, dam: str, dam_sire: str | None, years, lines, when):
    """One UKC record as the fields print it (None or a blank prints blanks)."""
    return {
        "jrdb_horse_id": jid, "horse_name": name, "sire_name": sire, "dam_name": dam,
        "dam_sire_name": dam_sire, "sire_birth_year": years[0], "dam_birth_year": years[1],
        "dam_sire_birth_year": years[2], "sire_line_code": lines[0],
        "dam_sire_line_code": lines[1], "coat_code": "03", "data_date": when,
    }  # fmt: skip


# A's own name is B's sire (in other letter case) and C's name is A's sire: B's grandsire is
# A's sire and its great-grandsire C's sire. D is printed twice: the newer record (by data_date)
# sits in the earlier delivery file. E is in UKC and in netkeiba (UKC wins).
U_A = ukc("15104001", "Sire Stone", "Old Stone", "Dam A", "DS A", (1998, 2001, 1990),
          ("0101", "0202"), "20240110")  # fmt: skip
U_B = ukc("20104002", "Runner B", "SIRE STONE", "Dam B", "DS B", (2015, 2016, 2000),
          ("0101", "0404"), "20240110")  # fmt: skip
U_C = ukc("99104003", "Old Stone", "Ancient Stone", "Dam C", "DS C", (1985, 1987, 1980),
          ("0101", "0303"), "20240110")  # fmt: skip
U_D_NEW = ukc("21104004", "Runner D", "ﾐﾅﾄﾉｶｾﾞ", "ハナノミチ", "DS D", (2012, None, 1999),
              ("0505", None), "20250601")  # fmt: skip
U_D_OLD = ukc("21104004", "Runner D", "Wrong Sire", "Wrong Dam", "Wrong DS", (1900, 1900, 1900),
              ("9999", "9999"), "20230101")  # fmt: skip
U_E = ukc("19104005", "Runner E", "Sire E", "Dam E", "DS E", (2008, 2010, 1995),
          (None, "0606"), "20240110")  # fmt: skip
U_BAD = ukc("ABCD1234", "No Id", "Sire X", "Dam X", "DS X", (2000, 2000, 2000),
            ("0101", "0101"), "20240110")  # fmt: skip
UKC_FILES = {  # delivery name -> records; the first as a .zip, the second as a bare .txt
    "UKC261128": [U_A, U_B, U_D_NEW, U_BAD],
    "UKC261129": [U_C, U_E, U_D_OLD],
}


def _ped(hid, sire, sire_n, dam, dam_n, ds, ds_n, lines=(None, None), years=(None,) * 3,
         hops=(None, None)) -> dict[str, Any]:  # fmt: skip
    row = dict(zip(_TEXT, (hid, sire, sire_n, dam, dam_n, ds, ds_n, *lines), strict=True))
    row.update(zip(_YEARS, years, strict=True))
    row.update(zip(_HOPS, hops, strict=True))
    return row


UKC_EXPECTED = {
    "2015104001": _ped("2015104001", "Old Stone", "old stone", "Dam A", "dam a", "DS A", "ds a",
                       ("0101", "0202"), (1998, 2001, 1990), ("ancient stone", None)),
    "2020104002": _ped("2020104002", "SIRE STONE", "sire stone", "Dam B", "dam b", "DS B",
                       "ds b", ("0101", "0404"), (2015, 2016, 2000),
                       ("old stone", "ancient stone")),
    "1999104003": _ped("1999104003", "Ancient Stone", "ancient stone", "Dam C", "dam c", "DS C",
                       "ds c", ("0101", "0303"), (1985, 1987, 1980)),
    "2021104004": _ped("2021104004", "ﾐﾅﾄﾉｶｾﾞ", "ミナトノカゼ", "ハナノミチ", "ハナノミチ", "DS D",
                       "ds d", ("0505", None), (2012, None, 1999)),
    "2019104005": _ped("2019104005", "Sire E", "sire e", "Dam E", "dam e", "DS E", "ds e",
                       (None, "0606"), (2008, 2010, 1995)),
}  # fmt: skip

# The netkeiba-built table already on disk (the store's horse_pedigree schema). Its *_norm values
# are stale on purpose: the merge re-normalises the fallback rows' names.
NETKEIBA_ROWS = [
    {"horse_id": "2019104005", "sire_name": "Netkeiba Sire E", "sire_name_norm": "netkeiba sire e",
     "dam_name": "Netkeiba Dam E", "dam_name_norm": "netkeiba dam e", "dam_sire_name": "NK DS E",
     "dam_sire_name_norm": "nk ds e", "sire_id": "nk-s-e", "source_race_id": "nk-r-1"},
    {"horse_id": "2018105001", "sire_name": "ｱｵｿﾞﾗ", "sire_name_norm": "stale",
     "dam_name": "Dam N1", "dam_name_norm": "stale dam", "dam_sire_name": "DS N1",
     "dam_sire_name_norm": "ds n1", "sire_id": "nk-s-1", "source_race_id": "nk-r-2"},
    {"horse_id": "2017105002", "sire_name": "Sire N2", "sire_name_norm": "sire n2",
     "dam_name": "Dam N2", "dam_name_norm": "dam n2", "dam_sire_name": None,
     "dam_sire_name_norm": "leftover", "sire_id": "nk-s-2", "source_race_id": "nk-r-3"},
]  # fmt: skip
NETKEIBA_EXPECTED = {
    "2018105001": _ped("2018105001", "ｱｵｿﾞﾗ", "アオゾラ", "Dam N1", "dam n1", "DS N1", "ds n1"),
    "2017105002": _ped("2017105002", "Sire N2", "sire n2", "Dam N2", "dam n2", None, None),
}
# The netkeiba table after a re-scrape (#752): E unchanged (UKC still wins), N1's sire changed, N2
# gone, N3 new. A merge that read the earlier merged file would keep N2 or N1's old sire.
NETKEIBA_ROWS_V2 = [
    NETKEIBA_ROWS[0],
    {**NETKEIBA_ROWS[1], "sire_name": "ﾊﾙｶｾﾞ", "sire_name_norm": "stale again"},
    {"horse_id": "2016105003", "sire_name": "Sire N3", "sire_name_norm": None,
     "dam_name": "Dam N3", "dam_name_norm": "dam n3", "dam_sire_name": "DS N3",
     "dam_sire_name_norm": "ds n3", "sire_id": "nk-s-3", "source_race_id": "nk-r-4"},
]  # fmt: skip
NETKEIBA_V2_EXPECTED = {
    "2018105001": _ped("2018105001", "ﾊﾙｶｾﾞ", "ハルカゼ", "Dam N1", "dam n1", "DS N1", "ds n1"),
    "2016105003": _ped("2016105003", "Sire N3", "sire n3", "Dam N3", "dam n3", "DS N3", "ds n3"),
}
# A merged file left by an earlier build, wrong on purpose: a horse in neither source and a UKC
# horse with other values. The build must neither keep these rows nor layer them under UKC.
STALE_MERGED = [
    _ped("2010199999", "Stale Sire", "stale sire", "Stale Dam", "stale dam", "Stale DS",
         "stale ds", ("0909", "0909"), (1990, 1991, 1980)),
    _ped("2015104001", "Wrong", "wrong", "Wrong Dam", "wrong dam", "Wrong DS", "wrong ds",
         ("9999", "9999"), (1900, 1900, 1900)),
]  # fmt: skip
# The columns only the UKC merge adds (D21: never in the netkeiba file E37 reads).
UKC_ONLY_COLUMNS = ("sire_line_code", "dam_sire_line_code", *_YEARS, *_HOPS)


def ukc_layout() -> list[tuple[str, int, int, str]]:
    out, pos = [], 1
    for name, length, kind in [*UKC_LAYOUT, ("eol", 2, "skip")]:
        out.append((name, pos, length, kind))
        pos += length
    return out


def write_ukc_spec(data: Path) -> None:
    rows = ["# synthetic: an invented layout for tests, not a JRDB spec"]
    rows.append("name,start,length,kind,added,label")
    rows += [f"{n},{s},{ln},{k},2020-01-01,synthetic {n}" for n, s, ln, k in ukc_layout()]
    (data / "jrdb" / "specs" / "ukc.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def ukc_record(fields: dict[str, Any]) -> bytes:
    out = bytearray()
    for name, _start, length, _kind in ukc_layout()[:-1]:
        v = fields[name]
        raw = b"" if v is None else str(v).encode("cp932")
        assert len(raw) <= length, (name, raw)
        out += raw.ljust(length, b" ")
    return bytes(out)


def write_ukc(data: Path, files: dict[str, list[dict[str, Any]]] = UKC_FILES) -> None:
    write_ukc_spec(data)
    folder = data / "raw" / "jrdb" / "UKC"
    for i, (name, records) in enumerate(files.items()):
        body = b"".join(ukc_record(r) + b"\r\n" for r in records)
        if i % 2 == 0:
            zip_of(folder / f"{name}.zip", {f"{name}.txt": body})
        else:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.txt").write_bytes(body)


def pedigree_path() -> Path:
    """The netkeiba horse_pedigree (E37 reads it): the build never writes it (#752)."""
    return paths.processed_dir("jra") / f"{HORSE_PEDIGREE}.parquet"


def merged_path() -> Path:
    """Where the build writes UKC merged over netkeiba (#752, the owner's option (a))."""
    return paths.processed_dir("jra") / f"{JRDB_HORSE_PEDIGREE}.parquet"


def write_netkeiba_pedigree(rows: list[dict[str, Any]] = NETKEIBA_ROWS) -> None:
    write_store_table(HORSE_PEDIGREE, [{"jurisdiction": "jra", **r} for r in rows])


def pedigree_entry(report: dict[str, Any]) -> dict[str, Any]:
    """jrdb-build.json's one pedigree entry, keyed by the old or the new table name."""
    keys = [k for k in (HORSE_PEDIGREE, JRDB_HORSE_PEDIGREE) if k in report]
    assert len(keys) == 1, keys
    return report[keys[0]]


def assert_pedigree(want: dict[str, dict[str, Any]]) -> None:
    """The written merged table: the copied store's schema exactly, and these rows (any order)."""
    path = merged_path()
    assert path.exists(), f"{path} was not written"
    table = pq.read_table(path)
    assert [(f.name, f.type) for f in table.schema] == [(f.name, f.type) for f in COPY_SCHEMA]
    rows = table.to_pylist()
    got = {r["horse_id"]: r for r in rows}
    assert len(got) == len(rows), "one row per horse_id"
    assert sorted(got) == sorted(want)
    wrong = {
        f"{hid}.{c}": (got[hid][c], w[c])
        for hid, w in want.items()
        for c in w
        if got[hid][c] != w[c]
    }
    assert wrong == {}, wrong


def test_the_ukc_fixture_is_what_the_tests_claim() -> None:
    """Guards the fixtures: the half-width names fold to the expected keys, D's newer record is in
    the earlier file, and the line-code / grandsire counts the report test expects vary by row."""
    import unicodedata

    assert unicodedata.normalize("NFKC", "ﾐﾅﾄﾉｶｾﾞ") == "ミナトノカゼ"
    assert unicodedata.normalize("NFKC", "ｱｵｿﾞﾗ") == "アオゾラ"
    assert U_D_NEW in UKC_FILES["UKC261128"] and U_D_OLD in UKC_FILES["UKC261129"]
    assert U_D_NEW["data_date"] > U_D_OLD["data_date"]
    with_code = [r for r in UKC_EXPECTED.values() if r["sire_line_code"]]
    assert 0 < len(with_code) < len(UKC_EXPECTED)
    assert set(NETKEIBA_EXPECTED).isdisjoint(UKC_EXPECTED)
    assert {r["horse_id"] for r in NETKEIBA_ROWS} - set(NETKEIBA_EXPECTED) <= set(UKC_EXPECTED)
    # #752: the re-scrape drops N2, changes N1 and adds N3; the stale file holds a horse in neither.
    assert unicodedata.normalize("NFKC", "ﾊﾙｶｾﾞ") == "ハルカゼ"
    assert set(NETKEIBA_V2_EXPECTED).isdisjoint(UKC_EXPECTED)
    assert set(NETKEIBA_EXPECTED) - set(NETKEIBA_V2_EXPECTED) == {"2017105002"}
    assert NETKEIBA_V2_EXPECTED["2018105001"] != NETKEIBA_EXPECTED["2018105001"]
    nk_v2 = {r["horse_id"] for r in NETKEIBA_ROWS_V2}
    assert nk_v2 - set(NETKEIBA_V2_EXPECTED) <= set(UKC_EXPECTED)
    stale = {r["horse_id"] for r in STALE_MERGED}
    assert stale - set(UKC_EXPECTED) - set(NETKEIBA_EXPECTED) - nk_v2 == {"2010199999"}
    assert set(UKC_ONLY_COLUMNS).isdisjoint(schemas.TABLES[HORSE_PEDIGREE].columns)


def test_the_merged_table_is_the_jra_store_table_jrdb_horse_pedigree(
    tmp_path: Path, monkeypatch
) -> None:
    """#752 (the ruling on the name): the merged table is the jra store table
    `pedigree.JRDB_HORSE_PEDIGREE`, at processed/jra/jrdb_horse_pedigree.parquet; the netkeiba table
    merge_pedigree layers underneath stays `pedigree.HORSE_PEDIGREE`; the JRDB catalogue says UKC is
    parsed into the merged table."""
    world(tmp_path, monkeypatch)
    assert pedigree.HORSE_PEDIGREE == HORSE_PEDIGREE
    assert pedigree.JRDB_HORSE_PEDIGREE == JRDB_HORSE_PEDIGREE
    assert store_tables.table_path("jra", pedigree.JRDB_HORSE_PEDIGREE) == merged_path()
    assert store_tables.table_path("jra", pedigree.HORSE_PEDIGREE) == pedigree_path()
    assert catalogue.PARSED[pedigree.UKC_FAMILY] == JRDB_HORSE_PEDIGREE


def test_ukc_merges_over_the_netkeiba_pedigree(tmp_path: Path, monkeypatch) -> None:
    """UKC deliveries plus a netkeiba horse_pedigree on disk -> every UKC horse (its record with the
    latest data_date, line codes, birth years, paternal grandsire and great-grandsire) plus the
    netkeiba-only horses (names re-normalised, UKC-only columns null); a horse in both is UKC's;
    netkeiba-only columns (jurisdiction, sire_id, ...) are gone; a record without a valid id is
    dropped. A second build gives the same table. (#752: in the merged file.)"""
    data = world(tmp_path, monkeypatch)
    write_day_files(["KYI", "SED"])
    write_ukc(data)
    write_netkeiba_pedigree()
    build_ok()
    want = {**UKC_EXPECTED, **NETKEIBA_EXPECTED}
    assert_pedigree(want)
    assert_table(PRE, {"KYI", "SED"})  # the race tables are built as before

    build_ok()
    assert_pedigree(want)


def test_the_netkeiba_pedigree_keeps_its_bytes_beside_the_merged_file(
    tmp_path: Path, monkeypatch
) -> None:
    """#752 (the owner's option (a)): with UKC delivered and a netkeiba horse_pedigree on disk,
    every build leaves horse_pedigree.parquet byte for byte as it was, with no UKC column (D21: E37
    reads it), and writes the merge (UKC primary, netkeiba fallback rows, the UKC columns) to
    jrdb_horse_pedigree.parquet."""
    data = world(tmp_path, monkeypatch)
    write_ukc(data)
    write_netkeiba_pedigree()
    before = pedigree_path().read_bytes()
    for _ in range(2):
        outcome = tables.run()
        assert outcome.error is None, outcome.error
        assert pedigree_path().read_bytes() == before
        assert set(UKC_ONLY_COLUMNS).isdisjoint(pq.read_schema(pedigree_path()).names)
        assert_pedigree({**UKC_EXPECTED, **NETKEIBA_EXPECTED})
        assert set(UKC_ONLY_COLUMNS) <= set(pq.read_schema(merged_path()).names)


def test_the_merge_layers_the_current_netkeiba_table(tmp_path: Path, monkeypatch) -> None:
    """#752: each build layers the netkeiba horse_pedigree as it is now, never the merged file of an
    earlier build: after a re-scrape the merge has the new netkeiba rows (N2 gone, N1's new sire, N3
    added), and with the netkeiba table removed it is UKC alone, and no horse_pedigree is made."""
    data = world(tmp_path, monkeypatch)
    write_ukc(data)
    write_netkeiba_pedigree()
    build_ok()
    assert_pedigree({**UKC_EXPECTED, **NETKEIBA_EXPECTED})

    write_netkeiba_pedigree(NETKEIBA_ROWS_V2)
    rescraped = pedigree_path().read_bytes()
    build_ok()
    assert_pedigree({**UKC_EXPECTED, **NETKEIBA_V2_EXPECTED})
    assert pedigree_path().read_bytes() == rescraped

    pedigree_path().unlink()
    build_ok()
    assert_pedigree(UKC_EXPECTED)
    assert not pedigree_path().exists()


@pytest.mark.parametrize("netkeiba", [True, False], ids=["netkeiba", "no-netkeiba"])
def test_a_stale_merged_file_is_not_fed_back(tmp_path: Path, monkeypatch, netkeiba: bool) -> None:
    """#752: a jrdb_horse_pedigree.parquet left by an earlier build (here a horse in neither source
    and a UKC horse's wrong values) is replaced by UKC over the netkeiba table, never kept or
    layered under UKC."""
    data = world(tmp_path, monkeypatch)
    write_ukc(data)
    if netkeiba:
        write_netkeiba_pedigree()
    merged_path().parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(STALE_MERGED, schema=COPY_SCHEMA), merged_path())
    outcome = tables.run()
    assert outcome.error is None, outcome.error
    assert_pedigree({**UKC_EXPECTED, **(NETKEIBA_EXPECTED if netkeiba else {})})
    assert pedigree_path().exists() == netkeiba


@pytest.mark.parametrize("existing", ["absent", "unreadable"])
def test_ukc_without_a_netkeiba_pedigree_is_ukc_only(
    tmp_path: Path, monkeypatch, existing: str
) -> None:
    """No horse_pedigree on disk, or one that is not a readable parquet: UKC's table alone, in the
    merged file; #752: no horse_pedigree is created, and an unreadable one keeps its bytes."""
    data = world(tmp_path, monkeypatch)
    write_ukc(data)
    if existing == "unreadable":
        pedigree_path().parent.mkdir(parents=True, exist_ok=True)
        pedigree_path().write_bytes(b"not a parquet file")
    outcome = tables.run()
    assert outcome.error is None, outcome.error
    assert_pedigree(UKC_EXPECTED)
    if existing == "absent":
        assert not pedigree_path().exists()
    else:
        assert pedigree_path().read_bytes() == b"not a parquet file"


def test_the_schema_holds_when_a_column_is_all_null(tmp_path: Path, monkeypatch) -> None:
    """One UKC horse with no resolvable grandsire and blank codes and years: every column keeps
    its Arrow type (string / int64), so a rebuild of a sparse delivery still matches the copy."""
    data = world(tmp_path, monkeypatch)
    sparse = ukc("21104004", "Runner D", "ﾐﾅﾄﾉｶｾﾞ", "ハナノミチ", None, (None, None, None),
                 (None, None), "20250601")  # fmt: skip
    write_ukc(data, {"UKC261128": [sparse]})
    build_ok()
    assert_pedigree(
        {
            "2021104004": _ped(
                "2021104004", "ﾐﾅﾄﾉｶｾﾞ", "ミナトノカゼ", "ハナノミチ", "ハナノミチ", None, None
            )
        }  # fmt: skip
    )


@pytest.mark.parametrize("netkeiba", [True, False], ids=["netkeiba", "no-netkeiba"])
@pytest.mark.parametrize("ukc_folder", ["absent", "empty", "lzh-only"])
def test_no_readable_ukc_delivery_leaves_horse_pedigree_alone(
    tmp_path: Path, monkeypatch, netkeiba: bool, ukc_folder: str
) -> None:
    """No UKC delivery (no folder, an empty one, or only a .lzh): the build succeeds, horse_pedigree
    keeps its bytes (or is still absent), no merged file is made, and the report has no pedigree
    entry (the #186 skip entry is gone too). Then a readable UKC arrives and the next build merges
    it into the merged file (#752), horse_pedigree still as it was."""
    data = world(tmp_path, monkeypatch)
    write_day_files(["KYI", "SED"])
    if ukc_folder != "absent":
        (data / "raw" / "jrdb" / "UKC").mkdir(parents=True)
    if ukc_folder == "lzh-only":
        (data / "raw" / "jrdb" / "UKC" / "UKC_2026.lzh").write_bytes(b"-lh5- not a zip UKC")
    if netkeiba:
        write_netkeiba_pedigree()
    before = pedigree_path().read_bytes() if netkeiba else None
    build_ok()
    assert (pedigree_path().read_bytes() if pedigree_path().exists() else None) == before
    assert not merged_path().exists()
    assert HORSE_PEDIGREE not in report_json()
    assert JRDB_HORSE_PEDIGREE not in report_json()
    assert_table(PRE, {"KYI", "SED"})

    write_ukc(data)
    build_ok()
    assert_pedigree({**UKC_EXPECTED, **(NETKEIBA_EXPECTED if netkeiba else {})})
    assert (pedigree_path().read_bytes() if pedigree_path().exists() else None) == before


@pytest.mark.parametrize("netkeiba", [True, False], ids=["netkeiba", "no-netkeiba"])
def test_the_report_gets_a_horse_pedigree_entry(
    tmp_path: Path, monkeypatch, netkeiba: bool
) -> None:
    """jrdb-build.json's pedigree entry: the coverage of the written table plus `ukc_rows`,
    `netkeiba_rows` and `path` (#752: the merged file, jrdb_horse_pedigree.parquet), and no
    `skipped`; the race tables' entries are still there; the build prints a pedigree line."""
    data = world(tmp_path, monkeypatch)
    write_day_files(["KYI", "SED"])
    write_ukc(data)
    if netkeiba:
        write_netkeiba_pedigree()
    result = invoke_build()
    assert result.exit_code == 0 and "ERROR" not in result.output, result.output
    prefixes = (f"{HORSE_PEDIGREE}:", f"{JRDB_HORSE_PEDIGREE}:")
    assert any(line.strip().startswith(prefixes) for line in result.output.splitlines())
    want = {**UKC_EXPECTED, **(NETKEIBA_EXPECTED if netkeiba else {})}
    with_code = sum(1 for r in want.values() if r["sire_line_code"] is not None)
    with_grandsire = sum(1 for r in want.values() if r["paternal_grandsire_name_norm"] is not None)
    assert (with_code, with_grandsire) == (4, 2)  # by hand: A B C D; A B

    report = report_json()
    assert {PRE, POST} <= set(report)
    entry = pedigree_entry(report)
    assert "skipped" not in entry
    assert entry["rows"] == len(want)
    assert entry["distinct_horse_ids"] == len(want)
    assert entry["ukc_rows"] == len(UKC_EXPECTED)
    assert entry["netkeiba_rows"] == (len(NETKEIBA_EXPECTED) if netkeiba else 0)
    assert entry["with_sire_line_code"] == with_code
    assert entry["sire_line_code_rate"] == pytest.approx(with_code / len(want))
    assert entry["with_paternal_grandsire"] == with_grandsire
    assert Path(entry["path"]) == merged_path()


def test_a_build_that_stops_leaves_horse_pedigree_alone(tmp_path: Path, monkeypatch) -> None:
    """A race family held only as .lzh stops the build: the netkeiba horse_pedigree keeps its bytes
    and no merged file is made though UKC is delivered. With the .zip in place the next build merges
    UKC into the merged file (#752), horse_pedigree still as it was."""
    data = world(tmp_path, monkeypatch)
    write_day_files(["SED"])
    write_ukc(data)
    write_netkeiba_pedigree()
    folder = data / "raw" / "jrdb" / "KYI"
    folder.mkdir(parents=True)
    (folder / "KYI_2026.lzh").write_bytes(b"-lh5- not a zip")
    before = pedigree_path().read_bytes()
    assert invoke_build().exit_code == 1
    assert pedigree_path().read_bytes() == before
    assert not merged_path().exists()

    write_day_files(["KYI"])
    build_ok()
    assert_pedigree({**UKC_EXPECTED, **NETKEIBA_EXPECTED})
    assert pedigree_path().read_bytes() == before


def _rebuild_script():
    """scripts/check_store_rebuild.py loaded as a module (scripts/ is not a package)."""
    import importlib.util
    import sys

    name = "check_store_rebuild"
    if name not in sys.modules:
        script = Path(__file__).resolve().parents[3] / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, script)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def test_the_rebuild_check_matches_the_copied_horse_pedigree(tmp_path: Path, monkeypatch) -> None:
    """#59's comparison: a copy written the way HKTrack's build left it (UKC merged over netkeiba,
    the copied schema) and this build's merged table compare as a match (#752: the merge is now
    jrdb_horse_pedigree.parquet; the netkeiba horse_pedigree is no longer the build's output)."""
    copied = tmp_path / "copy" / "processed" / "jra"
    copied.mkdir(parents=True)
    rows = [{**r} for r in {**UKC_EXPECTED, **NETKEIBA_EXPECTED}.values()]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=COPY_SCHEMA), copied / "horse_pedigree.parquet"
    )

    data = world(tmp_path / "work", monkeypatch)
    write_ukc(data)
    write_netkeiba_pedigree()
    build_ok()

    script = _rebuild_script()
    key = schemas.TABLES[HORSE_PEDIGREE].sort_by
    diff = script.compare_tables(copied / "horse_pedigree.parquet", merged_path(), key=key)
    assert diff.failed_checks() == [], (diff.missing_columns, diff.extra_columns, diff.dtype_diffs)


# ------------------------------------------------------------------------------------------------
# Ticket #910: KKA joins jrdb_pre_race; BAC and KAB become jrdb_races and jrdb_meetings
# ------------------------------------------------------------------------------------------------
# The BAC and KAB layouts above are invented, like every other here. The expected tables are
# worked out from the contract in the module docstring over the records the tests write.

VENUE_NAME = {"KYO": "京都", "TOK": "東京", "HSN": "阪神"}
RACE_KEYS = {"jurisdiction", "race_id", "race_date", "race_key"}
MEETING_KEYS = {"jurisdiction", "meeting_id", "race_date", "venue", "meeting_key"}


@dataclass(frozen=True)
class Meeting:
    venue: str
    day: date
    kai: int
    nichi: int

    @property
    def key(self) -> str:
        return f"{VENUE_NO[self.venue]}{self.day.year % 100:02d}{self.kai}{self.nichi:x}"

    @property
    def meeting_id(self) -> str:
        return f"jra:{self.day.isoformat()}:{self.venue}"


def meeting_of(race: Race) -> Meeting:
    return Meeting(race.venue, race.day, race.kai, race.nichi)


# A second meeting on DAY1 (in the jra store), and a meeting KAB prints that no store holds.
B1 = Race("HSN", DAY1, 3, 4, 7, _ids(2022, 950, 3), True)
NOWHERE = Meeting("TOK", DAY1, 4, 9)
NEW_JRA = (*RACES, B1)  # R3 is printed by BAC but in no store
BAC_RACES = (*NEW_JRA, *OLD)  # OLD: 1999, 2005, 2009, only in the jravan store


def bac_value(column: str, race: Race) -> tuple[str, Any]:
    if column == "race_date":
        return f"{race.day:%Y%m%d}", race.day
    if column == "post_time":  # a code: "0905" keeps its zero
        text = f"{8 + race.no % 7:02d}{(race.no * 5) % 60:02d}"
        return text, text
    if column == "distance_m":
        v = 1000 + 200 * (race.no % 6) + 10 * int(VENUE_NO[race.venue]) + race.day.year - 1990
        return f"{v:4d}", float(v)
    if column == "race_name":
        text = f"特別{race.no}{race.venue}"
        return text, text
    raise AssertionError(column)


def kab_value(column: str, meeting: Meeting) -> tuple[str, Any]:
    if column == "race_date":
        return f"{meeting.day:%Y%m%d}", meeting.day
    if column == "weather_code":
        v = (meeting.kai + meeting.nichi) % 6 + 1
        return f"{v:1d}", float(v)
    if column == "turf_variant":  # signed: ' -3' is -3
        v = meeting.nichi - 6 + meeting.day.year % 3
        return f"{v:3d}", float(v)
    if column == "venue_name":
        text = VENUE_NAME[meeting.venue]
        return text, text
    raise AssertionError(column)


def keyed_record(family: str, key: str, value_of) -> bytes:
    out = bytearray()
    for name, start, length, kind in full_layout(family)[:-1]:
        assert len(out) == start - 1
        if kind == "skip":
            raw = key[start - 1 : start - 1 + length].encode("ascii")
        else:
            raw = value_of(name)[0].encode("cp932")
        assert len(raw) <= length, (family, name, raw)
        out += raw.ljust(length, b" ")
    return bytes(out)


def bac_record(race: Race) -> bytes:
    return keyed_record("BAC", race.jrdb_key, lambda c: bac_value(c, race))


def kab_record(meeting: Meeting) -> bytes:
    return keyed_record("KAB", meeting.key, lambda c: kab_value(c, meeting))


def meetings_of(races: tuple[Race, ...]) -> tuple[Meeting, ...]:
    return tuple(dict.fromkeys(meeting_of(r) for r in races))


def write_race_files(
    races: tuple[Race, ...] = BAC_RACES, extra: tuple[Meeting, ...] = (NOWHERE,)
) -> None:
    """BAC and KAB day files: each day's races, and each day's meetings (plus `extra`)."""
    root = paths.raw_dir("jrdb")
    meetings = (*meetings_of(races), *extra)
    for day in days_of(races):
        bac = b"".join(bac_record(r) + b"\r\n" for r in races if r.day == day)
        kab = b"".join(kab_record(m) + b"\r\n" for m in meetings if m.day == day)
        for family, data in (("BAC", bac), ("KAB", kab)):
            name = delivery(family, day)
            zip_of(root / family / f"{name}.zip", {f"{name}.txt": data})


def new_world(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The jra store with NEW_JRA, the jravan store with OLD, BAC and KAB for BAC_RACES."""
    data = world(base, monkeypatch)
    write_store(NEW_JRA)
    write_jravan_store([(r, r.horses) for r in OLD])
    write_race_files()
    return data


def found(race: Race, held: frozenset[date]) -> bool:
    return (race.in_store or race in OLD) and race.day not in held


def expected_races(
    races: tuple[Race, ...] = BAC_RACES, held: frozenset[date] = frozenset()
) -> list[dict[str, Any]]:
    rows = []
    for race in races:
        if not found(race, held):
            continue
        row = {"jurisdiction": "jra", "race_id": race.race_id, "race_date": race.day}
        row["race_key"] = race.jrdb_key
        row |= {f"bac_{c}": bac_value(c, race)[1] for c in DATA_COLUMNS["BAC"]}
        rows.append(row)
    return sorted(rows, key=lambda r: r["race_id"])


def expected_meetings(
    races: tuple[Race, ...] = BAC_RACES,
    extra: tuple[Meeting, ...] = (NOWHERE,),
    held: frozenset[date] = frozenset(),
) -> list[dict[str, Any]]:
    """A meeting is kept when the store holds one of its races (`found`)."""
    held_meetings = {meeting_of(r) for r in races if found(r, held)}
    rows = []
    for meeting in (*meetings_of(races), *extra):
        if meeting not in held_meetings:
            continue
        row = {"jurisdiction": "jra", "meeting_id": meeting.meeting_id, "race_date": meeting.day}
        row |= {"venue": meeting.venue, "meeting_key": meeting.key}
        row |= {f"kab_{c}": kab_value(c, meeting)[1] for c in DATA_COLUMNS["KAB"]}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["race_date"], r["venue"]))


def assert_rows(table: str, want: list[dict[str, Any]], keys: set[str], family: str) -> None:
    """The written table has exactly the keys and the family's prefixed columns, the rows in
    order with their values, and the store reader reads it."""
    frame = built(table)
    prefixed = {f"{family.lower()}_{c}" for c in DATA_COLUMNS[family]}
    assert set(frame.columns) == keys | prefixed, sorted(frame.columns)
    got = [{c: _plain(v) for c, v in row.items()} for row in frame.to_dict("records")]
    assert got == want, table
    stored = store_tables.read_table("jra", table)
    assert len(stored) == len(want), table
    assert [_plain(d) for d in stored["race_date"]] == [w["race_date"] for w in want], table


def test_kka_columns_join_jrdb_pre_race(tmp_path: Path, monkeypatch) -> None:
    """KKA is a pre-race family: its records merge with KYI, CYB, JOA and TYB on (race_key,
    horse_no) as `kka_<column>` columns (a code keeps its leading zeros; a runner KKA does not
    print has them null), from 2005 on through the jravan store as well; jrdb_post_race has no
    kka column. Delivered alone, KKA's runners are matched by number (KKA prints no id)."""
    races = (*RACES, *OLD)
    world(tmp_path, monkeypatch)
    write_jravan_store([(r, r.horses) for r in OLD])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    build_ok()
    assert_table(PRE, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
    assert_table(POST, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
    assert set(tables.table_schema(PRE).names) == table_columns(PRE)
    assert not [c for c in built(POST).columns if c.startswith("kka_")]

    pre = built(PRE).set_index(["race_id", "horse_no"])
    kka = ["kka_jra_wins", "kka_sire_code"]
    # by hand: R1 no. 1 (2026): wins 1 + 2 + 2026 % 7 = 6, sire code 13 + 1 + 26 = "0040"
    assert [_plain(v) for v in pre.loc[(R1.race_id, 1), kka]] == [6.0, "0040"]
    assert pre.loc[(R2.race_id, 4), kka].isna().all()  # KKA did not print it
    assert pre.loc[(R2.race_id, 4), "kyi_idm"] == value("KYI", "idm", R2, 4)[1]
    years = {
        _plain(d).year for d, v in zip(pre["race_date"], pre["kka_jra_wins"], strict=True) if v == v
    }
    assert {2005, 2009, 2026} <= years, years
    assert pre.loc[(O09.race_id, 3), kka].isna().all()

    world(tmp_path / "kka-only", monkeypatch)
    write_jravan_store([(r, r.horses) for r in OLD])
    write_day_files(["KKA"], days=days_of(races), races=races)
    build_ok()
    assert_table(PRE, {"KKA"}, races, jravan=frozenset(OLD))
    alone = built(PRE)
    assert len(alone) and set(alone["matched_by"]) == {"horse_no"}
    for family in ("KYI", "CYB", "JOA", "TYB"):
        for column in DATA_COLUMNS[family]:
            assert alone[f"{family.lower()}_{column}"].isna().all(), (family, column)


def test_bac_rows_join_races_by_race_key(tmp_path: Path, monkeypatch) -> None:
    """BAC -> jrdb_races: one row per race the store holds, its race_id and race_date found by
    the race key (the jra store's 2026 races; the jravan store's 1999, 2005 and 2009 races, nichi
    11 printed 'b'), each with its own BAC values as `bac_<column>` (BAC's printed date as
    bac_race_date, a date32); R3, printed but in no store, has no row. Without a BAC delivery the
    table is written with its columns and no row."""
    new_world(tmp_path, monkeypatch)
    build_ok()
    want = expected_races()
    assert {w["race_date"].year for w in want} == {1999, 2005, 2009, 2026}  # guards the fixture
    assert R3.race_id not in {w["race_id"] for w in want} and len(want) == len(BAC_RACES) - 1
    assert_rows(RACES_T, want, RACE_KEYS, "BAC")
    schema = pq.read_schema(paths.processed_dir("jra") / f"{RACES_T}.parquet")
    assert schema.field("bac_race_date").type == pa.date32()
    assert schema.field("race_date").type == pa.date32()
    assert pa.types.is_floating(schema.field("bac_distance_m").type)
    by_id = {r["race_id"]: r for r in built(RACES_T).to_dict("records")}
    # by hand: R1, KYO 2026 race 1: 1000 + 200 + 80 + 36 = 1316, post "0905"
    assert _plain(by_id[R1.race_id]["bac_distance_m"]) == 1316.0
    assert by_id[R1.race_id]["bac_post_time"] == "0905"
    assert by_id[O09.race_id]["race_key"] == "05094b09"

    world(tmp_path / "no-bac", monkeypatch)
    write_day_files(ALL_FAMILIES)
    build_ok()
    empty = built(RACES_T)
    assert len(empty) == 0
    assert set(empty.columns) == RACE_KEYS | {f"bac_{c}" for c in DATA_COLUMNS["BAC"]}


def test_kab_rows_join_meetings_by_venue_and_race_day(tmp_path: Path, monkeypatch) -> None:
    """KAB -> jrdb_meetings: one row per meeting day the store holds a race of, its venue and
    race_date from the store and its meeting_id `jra:<date>:<venue>`: two meetings on DAY1 (KYO,
    HSN), DAY2's TOK (nichi 10 printed 'a'), and the 1999-2009 meetings of jravan's races; the TOK
    meeting KAB prints on DAY1, of which no store holds a race, has no row. Each row carries its
    own KAB values as `kab_<column>` (a signed ' -3' as -3)."""
    new_world(tmp_path, monkeypatch)
    build_ok()
    want = expected_meetings()
    assert len(want) == 7 and {w["race_date"].year for w in want} == {1999, 2005, 2009, 2026}
    assert [w["venue"] for w in want if w["race_date"] == DAY1] == ["HSN", "KYO"]
    assert any(w["kab_turf_variant"] < 0 for w in want)  # guards the fixture
    assert_rows(MEETINGS_T, want, MEETING_KEYS, "KAB")
    by_id = {r["meeting_id"]: r for r in built(MEETINGS_T).to_dict("records")}
    assert NOWHERE.meeting_id not in by_id
    # by hand: TOK on 2026-11-29, 4th kai, 10th day: key "05264a", turf 10 - 6 + 1 = 5
    tok = by_id["jra:2026-11-29:TOK"]
    assert tok["meeting_key"] == "05264a" and _plain(tok["kab_turf_variant"]) == 5.0
    assert tok["kab_venue_name"] == "東京"
    # O99A, KYO 1999-04-25, 3rd kai, 2nd day: turf 2 - 6 + 1 = -3
    assert _plain(by_id["jra:1999-04-25:KYO"]["kab_turf_variant"]) == -3.0


def test_new_tables_are_written_a_row_group_per_race_day(tmp_path: Path, monkeypatch) -> None:
    """D14: jrdb_races and jrdb_meetings are written one row group per race day (six days, two
    or three rows on DAY1), each group's race_date statistics one day, the days ascending; the
    same deliveries rebuilt give the same bytes and leave no tmp file. Under a holdout rule
    holding DAY2, neither table has a row of DAY2 and the others are unchanged."""
    new_world(tmp_path, monkeypatch)
    build_ok()
    wants = {RACES_T: expected_races(), MEETINGS_T: expected_meetings()}
    first = {}
    for table, want in wants.items():
        per_day = Counter(w["race_date"] for w in want)
        assert len(per_day) == 6 and per_day[DAY1] == (3 if table == RACES_T else 2), per_day
        path = paths.processed_dir("jra") / f"{table}.parquet"
        meta = pq.read_metadata(path)
        days = dg.statistics_days(meta)
        assert days == sorted(per_day), (table, days)
        assert [meta.row_group(g).num_rows for g in range(meta.num_row_groups)] == [
            per_day[d] for d in days
        ], table
        first[table] = path.read_bytes()

    write_race_files()  # the same deliveries again, new mtimes
    build_ok()
    for table in wants:
        assert (paths.processed_dir("jra") / f"{table}.parquet").read_bytes() == first[table]
    stray = [p.name for p in paths.processed_dir("jra").iterdir() if p.name.endswith(".tmp")]
    assert not stray, stray

    held = frozenset({DAY2})
    dg.stand_in(monkeypatch, held)
    build_ok()
    assert_rows(RACES_T, expected_races(held=held), RACE_KEYS, "BAC")
    assert_rows(MEETINGS_T, expected_meetings(held=held), MEETING_KEYS, "KAB")
    for table in wants:
        assert DAY2 not in {_plain(d) for d in built(table)["race_date"]}, table


# A meeting postponed partway through keeps its key (venue, year, kai, nichi) and runs on two race
# days; KAB prints the key in each day's delivery, with that day's date and values.
DAY_B = date(2026, 11, 30)  # the Monday the TOK meeting's later races were run
SPLIT_A = Race("TOK", DAY1, 4, 8, 1, _ids(2022, 960, 3), True)
SPLIT_A2 = Race("TOK", DAY1, 4, 8, 2, _ids(2022, 970, 3), True)
SPLIT_B = Race("TOK", DAY_B, 4, 8, 9, _ids(2022, 980, 3), True)  # same key, the later day
F1 = Race("HSN", DAY_B, 1, 2, 5, _ids(2021, 990, 3), True)  # KAB prints a date it was not run on


def printed_kab(meeting: Meeting, printed: date | None, weather: int, turf: int) -> bytes:
    """A KAB record for ``meeting``'s key with its own printed date (None: blank) and values."""

    def value_of(column: str) -> tuple[str, Any]:
        if column == "race_date":
            return ("", None) if printed is None else (f"{printed:%Y%m%d}", printed)
        if column == "weather_code":
            return f"{weather:1d}", float(weather)
        if column == "turf_variant":
            return f"{turf:3d}", float(turf)
        return kab_value(column, meeting)

    return keyed_record("KAB", meeting.key, value_of)


def test_a_split_meeting_keeps_a_kab_row_per_race_day(tmp_path: Path, monkeypatch) -> None:
    """A meeting key whose store races fall on two race days (TOK 4th kai, 8th day: races 1, 2
    on DAY1, race 9 on DAY_B), printed by KAB in both days' deliveries with different values and
    each its own date, gives two jrdb_meetings rows, each on its own race day with that day's
    values (not one row, the later day's values on the earlier day's date). A record whose
    printed date is no store race day of its key (HSN, printed a week late) or is blank (R11's
    TOK) falls back to the key alone: the store's race day, the printed date kept as
    kab_race_date."""
    world(tmp_path, monkeypatch)
    write_store((*RACES, SPLIT_A, SPLIT_A2, SPLIT_B, F1))
    kyo, tok, split, hsn = meeting_of(R1), meeting_of(R11), meeting_of(SPLIT_A), meeting_of(F1)
    assert split.key == meeting_of(SPLIT_B).key == "052648"  # guards the fixture: one key
    late = DAY_B + timedelta(days=7)
    deliveries = {
        DAY1: [kab_record(kyo), printed_kab(split, DAY1, 2, -4)],
        DAY2: [printed_kab(tok, None, 3, 6)],
        DAY_B: [printed_kab(split, DAY_B, 5, 3), printed_kab(hsn, late, 1, 0)],
    }
    root = paths.raw_dir("jrdb")
    for day, records in deliveries.items():
        name = delivery("KAB", day)
        zip_of(
            root / "KAB" / f"{name}.zip", {f"{name}.txt": b"".join(r + b"\r\n" for r in records)}
        )
    build_ok()

    def row(meeting: Meeting, day: date, printed: date | None, weather, turf) -> dict[str, Any]:
        out = {"jurisdiction": "jra", "meeting_id": f"jra:{day.isoformat()}:{meeting.venue}"}
        out |= {"race_date": day, "venue": meeting.venue, "meeting_key": meeting.key}
        out |= {"kab_race_date": printed, "kab_weather_code": weather, "kab_turf_variant": turf}
        return out | {"kab_venue_name": VENUE_NAME[meeting.venue]}

    kab = [kab_value(c, kyo)[1] for c in ("weather_code", "turf_variant")]
    want = [
        row(kyo, DAY1, DAY1, *kab),  # an ordinary meeting day, unchanged
        row(split, DAY1, DAY1, 2.0, -4.0),
        row(tok, DAY2, None, 3.0, 6.0),
        row(hsn, DAY_B, late, 1.0, 0.0),
        row(split, DAY_B, DAY_B, 5.0, 3.0),
    ]
    want.sort(key=lambda r: (r["race_date"], r["venue"]))
    assert_rows(MEETINGS_T, want, MEETING_KEYS, "KAB")
    frame = built(MEETINGS_T)
    days = sorted(
        _plain(d)
        for d, k in zip(frame["race_date"], frame["meeting_key"], strict=True)
        if k == split.key
    )
    assert days == [DAY1, DAY_B], days


# ------------------------------------------------------------------------------------------------
# Ticket #924: OZ joins jrdb_pre_race; OZ's, OW's and OU's pair slots become race-level tables
# ------------------------------------------------------------------------------------------------
# Invented layouts with fewer slots than JRDB's (the build derives the slots from the field names,
# so two slot counts are run), invented odds. Expected rows are worked out from the contract in
# the module docstring over the records the tests write.

ODDS_FAMILIES = ("OZ", "OW", "OU")
QUINELLA_T, WIDE_T, EXACTA_T = "jrdb_quinella_odds", "jrdb_wide_odds", "jrdb_exacta_odds"
ODDS_TABLES = {QUINELLA_T: ("OZ", "quinella_odds"), WIDE_T: ("OW", "wide_odds")}
ODDS_TABLES[EXACTA_T] = ("OU", "exacta_odds")
OZ_PRE_COLUMNS = ("oz_runners", "oz_win_odds", "oz_place_odds")
SLOTS = 6  # the default synthetic slot count
WIDTH = {"win_odds": 5, "place_odds": 5, "quinella_odds": 5, "wide_odds": 5, "exacta_odds": 6}
BASE = {"win_odds": 1.5, "place_odds": 1.1, "quinella_odds": 4.0, "wide_odds": 2.0}
BASE["exacta_odds"] = 8.0
# printed head counts other than the store's runners: R2's is one short (its slot 5 still prints
# a value, which is past the head count), R11's one more (slot 5 has no store runner)
HEAD = {R2: 4, R11: 5}
PAST_HEAD = 99.9  # what R2's per-horse slot 5 prints


def head_count(race: Race) -> int:
    return HEAD.get(race, len(race.horses))


def slot_pairs(stem: str, slots: int) -> list[tuple[int, int]]:
    """A pair stem's slots: unordered pairs i < j, or, for the exacta, every ordered pair."""
    every = [(i, j) for i in range(1, slots + 1) for j in range(1, slots + 1) if i != j]
    return every if stem == "exacta_odds" else [(i, j) for i, j in every if i < j]


def odds_fields(family: str, slots: int) -> list[tuple[str, int, str]]:
    out = [("runners", 2, "num")]
    if family == "OZ":
        for stem in ("win_odds", "place_odds"):
            out += [(f"{stem}_{i:02d}", WIDTH[stem], "num") for i in range(1, slots + 1)]
    stem = {"OZ": "quinella_odds", "OW": "wide_odds", "OU": "exacta_odds"}[family]
    out += [(f"{stem}_{i:02d}_{j:02d}", WIDTH[stem], "num") for i, j in slot_pairs(stem, slots)]
    out += {"OZ": [], "OW": [("reserve", 3, "skip")], "OU": [("reserve", 2, "skip")]}[family]
    return out


def odds_layout(family: str, slots: int) -> list[tuple[str, int, int, str]]:
    out, pos = [], 1
    for name, length, kind in [*_KEY, *odds_fields(family, slots), ("eol", 2, "skip")]:
        out.append((name, pos, length, kind))
        pos += length
    return out


def write_odds_specs(data: Path, slots: int = SLOTS) -> None:
    specs = data / "jrdb" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    for family in ODDS_FAMILIES:
        rows = ["# synthetic: an invented layout for tests, not a JRDB spec"]
        rows.append("name,start,length,kind,added,label")
        rows += [
            f"{n},{s},{ln},{k},2020-01-01,synthetic {n}"
            for n, s, ln, k in odds_layout(family, slots)
        ]
        (specs / f"{family.lower()}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _slot(name: str) -> tuple[str, int, int | None]:
    """(stem, i, j) of a slot field's name; j None for a per-horse slot."""
    parts = name.split("_")
    if parts[-2].isdigit():
        return "_".join(parts[:-2]), int(parts[-2]), int(parts[-1])
    return "_".join(parts[:-1]), int(parts[-1]), None


def odds_text(name: str, race: Race) -> str:
    """The text a field prints for ``race`` ("" is blank)."""
    head = head_count(race)
    if name == "runners":
        return f"{head:2d}"
    stem, i, j = _slot(name)
    if max(i, j or 0) > head:  # past the head count: blank, but R2's per-horse slot 5
        past = race is R2 and j is None and i == 5
        return f"{PAST_HEAD:{WIDTH[stem]}.1f}" if past else ""
    if (stem, race, i) == ("win_odds", R1, 2):  # a blank win slot, its place slot printed
        return ""
    v = BASE[stem] + 1.7 * i + 0.3 * (j or 0) + 0.9 * race.no + 0.4 * (race.day.year % 9)
    return f"{v:{WIDTH[stem]}.1f}"


def odds_value(name: str, race: Race) -> float | None:
    text = odds_text(name, race).strip()
    return float(text) if text else None


def odds_record(family: str, race: Race, slots: int) -> bytes:
    out = bytearray()
    for name, start, length, kind in odds_layout(family, slots)[:-1]:
        assert len(out) == start - 1
        if name in ("venue_code", "year", "kai", "nichi", "race_no"):
            raw = race.jrdb_key[start - 1 : start - 1 + length].encode("ascii")
        elif kind == "skip":
            raw = b""
        else:
            raw = odds_text(name, race).encode("ascii")
        assert len(raw) <= length, (family, name, raw)
        out += raw.ljust(length, b" ")
    return bytes(out)


def write_odds_files(
    families: tuple[str, ...], races: tuple[Race, ...], slots: int = SLOTS
) -> None:
    """Each family's day files: one record per race of the day."""
    root = paths.raw_dir("jrdb")
    for family in families:
        for day in days_of(races):
            body = b"".join(odds_record(family, r, slots) + b"\r\n" for r in races if r.day == day)
            name = delivery(family, day)
            zip_of(root / family / f"{name}.zip", {f"{name}.txt": body})


def oz_values(race: Race, h: int, slots: int) -> dict[str, Any]:
    """The oz_ columns of runner ``h``: null when OZ has no row for it (past the head count)."""
    if h > min(head_count(race), slots):
        return dict.fromkeys(OZ_PRE_COLUMNS)
    return {
        "oz_runners": float(head_count(race)),
        "oz_win_odds": odds_value(f"win_odds_{h:02d}", race),
        "oz_place_odds": odds_value(f"place_odds_{h:02d}", race),
    }


def expected_oz_only(races: tuple[Race, ...], slots: int) -> list[dict[str, Any]]:
    """jrdb_pre_race from OZ alone: each found race's horse numbers up to its head count that the
    store has, matched by number."""
    rows = []
    for race in races:
        if not (race.in_store or race in OLD):
            continue
        for h in range(1, min(head_count(race), slots, len(race.horses)) + 1):
            row: dict[str, Any] = {
                "jurisdiction": "jra",
                "race_id": race.race_id,
                "race_date": race.day,
                "horse_no": h,
                "horse_id": race.horses[h - 1],
                "race_key": race.jrdb_key,
                "jrdb_horse_id": None,
                "matched_by": "horse_no",
            }
            for family in TABLE_FAMILIES[PRE]:
                row |= {f"{family.lower()}_{c}": None for c in DATA_COLUMNS[family]}
            rows.append(row | oz_values(race, h, slots))
    return sorted(rows, key=lambda r: (r["race_id"], r["horse_no"]))


def assert_pre_rows(want: list[dict[str, Any]]) -> None:
    """jrdb_pre_race has exactly table_columns(PRE), these rows in order, these values."""
    frame = built(PRE)
    assert set(frame.columns) == table_columns(PRE), sorted(set(frame.columns) ^ table_columns(PRE))
    got = [{c: _plain(v) for c, v in row.items()} for row in frame.to_dict("records")]
    for row in got:
        row["horse_no"] = int(row["horse_no"])
    assert [(r["race_id"], r["horse_no"]) for r in got] == [
        (r["race_id"], r["horse_no"]) for r in want
    ]
    wrong = {
        f"{w['race_id']}#{w['horse_no']}.{c}": (g.get(c), w[c])
        for g, w in zip(got, want, strict=True)
        for c in w
        if g.get(c) != w[c]
    }
    assert wrong == {}, wrong


def odds_world(base: Path, monkeypatch: pytest.MonkeyPatch, slots: int = SLOTS) -> Path:
    """The specs (odds at ``slots``), the jra store with NEW_JRA and the jravan store with OLD."""
    data = world(base, monkeypatch)
    write_odds_specs(data, slots)
    write_store(NEW_JRA)
    write_jravan_store([(r, r.horses) for r in OLD])
    return data


@pytest.mark.parametrize("slots", [SLOTS, 8])
def test_a_new_pre_race_family_joins_jrdb_pre_race(tmp_path: Path, monkeypatch, slots: int) -> None:
    """OZ beside the other families: every jrdb_pre_race row carries its horse number's OZ slots
    as oz_win_odds and oz_place_odds and the race's head count as oz_runners, from 1999 on
    through the jravan store too; the rows and the other columns are as without OZ. A runner past
    the printed head count (R2's 5, whose slot 5 prints a value) has them null, and a blank win
    slot (R1's 2) is null beside its printed place slot. OZ's pair slots are no jrdb_pre_race
    column, and jrdb_post_race has no oz column. Delivered alone, OZ's rows are matched by number,
    up to each race's head count (R11's slot 5 has no store runner: no row). Not delivered, the
    oz columns are there, all null."""
    races = (*RACES, *OLD)
    data = world(tmp_path, monkeypatch)
    write_odds_specs(data, slots)
    write_jravan_store([(r, r.horses) for r in OLD])
    write_day_files(ALL_FAMILIES, days=days_of(races), races=races)
    write_odds_files(("OZ",), races, slots)
    build_ok()

    want, _ = expected(PRE, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
    by_id = {r.race_id: r for r in races}
    want = [w | oz_values(by_id[w["race_id"]], w["horse_no"], slots) for w in want]
    assert_pre_rows(want)
    assert_table(POST, set(ALL_FAMILIES), races, jravan=frozenset(OLD))
    assert not [c for c in built(POST).columns if c.startswith("oz_")]
    assert set(tables.table_schema(PRE).names) == table_columns(PRE)
    assert "OZ" in tables.TABLES[PRE]

    pre = built(PRE).set_index(["race_id", "horse_no"])
    # by hand: R1 (2026, race 1) no. 1: win 1.5 + 1.7 + 0.9 + 0.4 = 4.5, place 1.1 + 1.7 + 0.9 +
    # 0.4 = 4.1, six runners
    assert [_plain(v) for v in pre.loc[(R1.race_id, 1), list(OZ_PRE_COLUMNS)]] == [6.0, 4.5, 4.1]
    assert _plain(pre.loc[(R1.race_id, 2), "oz_win_odds"]) is None
    assert _plain(pre.loc[(R1.race_id, 2), "oz_place_odds"]) is not None
    assert pre.loc[(R2.race_id, 5), list(OZ_PRE_COLUMNS)].isna().all()  # past R2's head count
    assert _plain(pre.loc[(R2.race_id, 5), "kyi_idm"]) is not None  # the row is KYI's
    assert _plain(pre.loc[(R2.race_id, 4), "oz_runners"]) == 4.0
    assert PAST_HEAD not in set(pre["oz_win_odds"].dropna())
    years = {
        _plain(d).year for d, v in zip(pre["race_date"], pre["oz_win_odds"], strict=True) if v == v
    }
    assert {1999, 2005, 2009, 2026} <= years, years
    assert pa.types.is_floating(tables.table_schema(PRE).field("oz_win_odds").type)

    data = world(tmp_path / "oz-only", monkeypatch)
    write_odds_specs(data, slots)
    write_jravan_store([(r, r.horses) for r in OLD])
    write_odds_files(("OZ",), races, slots)
    build_ok()
    alone = expected_oz_only(races, slots)
    assert (R2.race_id, 5) not in {(w["race_id"], w["horse_no"]) for w in alone}  # guards
    assert_pre_rows(alone)

    world(tmp_path / "no-oz", monkeypatch)
    write_day_files(("KYI", "SED"))
    build_ok()
    frame = built(PRE)
    assert len(frame) and frame[list(OZ_PRE_COLUMNS)].isna().all().all()


def odds_columns(table: str, slots: int) -> set[str]:
    family, stem = ODDS_TABLES[table]
    pairs = {f"{family.lower()}_{stem}_{i:02d}_{j:02d}" for i, j in slot_pairs(stem, slots)}
    return RACE_KEYS | pairs


def expected_odds(
    table: str,
    slots: int = SLOTS,
    races: tuple[Race, ...] = BAC_RACES,
    held: frozenset[date] = frozenset(),
) -> list[dict[str, Any]]:
    family, stem = ODDS_TABLES[table]
    rows = []
    for race in races:
        if not found(race, held):
            continue
        row = {"jurisdiction": "jra", "race_id": race.race_id, "race_date": race.day}
        row["race_key"] = race.jrdb_key
        for i, j in slot_pairs(stem, slots):
            name = f"{stem}_{i:02d}_{j:02d}"
            row[f"{family.lower()}_{name}"] = odds_value(name, race)
        rows.append(row)
    return sorted(rows, key=lambda r: r["race_id"])


def assert_odds_rows(table: str, want: list[dict[str, Any]], slots: int = SLOTS) -> None:
    """The written table has exactly its keys and pair columns, these rows in order with these
    values, and the store reader reads it."""
    frame = built(table)
    assert set(frame.columns) == odds_columns(table, slots), sorted(frame.columns)
    got = [{c: _plain(v) for c, v in row.items()} for row in frame.to_dict("records")]
    assert [g["race_id"] for g in got] == [w["race_id"] for w in want], table
    wrong = {
        f"{w['race_id']}.{c}": (g.get(c), w[c])
        for g, w in zip(got, want, strict=True)
        for c in w
        if g.get(c) != w[c]
    }
    assert wrong == {}, (table, wrong)
    stored = store_tables.read_table("jra", table)
    assert len(stored) == len(want), table
    assert [_plain(d) for d in stored["race_date"]] == [w["race_date"] for w in want], table


@pytest.mark.parametrize("slots", [SLOTS, 8])
def test_a_race_level_family_gets_its_own_table(tmp_path: Path, monkeypatch, slots: int) -> None:
    """OZ's quinella slots, OW's wide slots and OU's exacta slots -> jrdb_quinella_odds,
    jrdb_wide_odds and jrdb_exacta_odds: one row per race the store holds, found by the race key
    (the jra store's 2026 races, the jravan store's 1999-2009 ones), each pair slot as printed
    (an exacta's i-j and j-i apart; a pair past the head count blank, null); R3, printed but in no
    store, has no row. The pair slots are in no runner table. With only OW delivered, the other
    two tables are written with their columns and no row."""
    odds_world(tmp_path, monkeypatch, slots)
    write_odds_files(ODDS_FAMILIES, BAC_RACES, slots)
    build_ok()
    for table in ODDS_TABLES:
        want = expected_odds(table, slots)
        assert len(want) == len(BAC_RACES) - 1 and R3.race_id not in {w["race_id"] for w in want}
        assert {w["race_date"].year for w in want} == {1999, 2005, 2009, 2026}  # guards
        assert_odds_rows(table, want, slots)
        schema = pq.read_schema(paths.processed_dir("jra") / f"{table}.parquet")
        assert schema.field("race_date").type == pa.date32(), table
        pair = sorted(odds_columns(table, slots) - RACE_KEYS)[0]
        assert pa.types.is_floating(schema.field(pair).type), (table, pair)
    assert table_columns(PRE) == set(built(PRE).columns)  # no pair slot among them

    by_id = {t: {r["race_id"]: r for r in built(t).to_dict("records")} for t in ODDS_TABLES}
    # by hand, R1 (2026, race 1): quinella 1-2 = 4.0 + 1.7 + 0.6 + 0.9 + 0.4 = 7.6; wide 1-2 =
    # 2.0 + 1.7 + 0.6 + 1.3 = 5.6; exacta 1-2 = 8.0 + 1.7 + 0.6 + 1.3 = 11.6, 2-1 = 8.0 + 3.4 +
    # 0.3 + 1.3 = 13.0
    r1 = {t: by_id[t][R1.race_id] for t in ODDS_TABLES}
    assert _plain(r1[QUINELLA_T]["oz_quinella_odds_01_02"]) == 7.6
    assert _plain(r1[WIDE_T]["ow_wide_odds_01_02"]) == 5.6
    assert _plain(r1[EXACTA_T]["ou_exacta_odds_01_02"]) == 11.6
    assert _plain(r1[EXACTA_T]["ou_exacta_odds_02_01"]) == 13.0
    assert _plain(by_id[QUINELLA_T][R2.race_id]["oz_quinella_odds_04_05"]) is None  # R2 has 4
    assert _plain(by_id[WIDE_T][O09.race_id]["ow_wide_odds_01_03"]) is not None
    assert by_id[EXACTA_T][O09.race_id]["race_key"] == "05094b09"

    odds_world(tmp_path / "ow-only", monkeypatch, slots)
    write_odds_files(("OW",), BAC_RACES, slots)
    build_ok()
    assert_odds_rows(WIDE_T, expected_odds(WIDE_T, slots), slots)
    for table in (QUINELLA_T, EXACTA_T):
        empty = built(table)
        assert len(empty) == 0, table
        assert set(empty.columns) == odds_columns(table, slots), table


def test_the_odds_tables_are_written_a_row_group_per_race_day(tmp_path: Path, monkeypatch) -> None:
    """D14: the three odds tables are written one row group per race day (six days, three races
    on DAY1), each group's race_date statistics one day, the days ascending; the same deliveries
    rebuilt give the same bytes and leave no tmp file. Under a holdout rule holding DAY2, no
    table has a row of DAY2 and the others are unchanged."""
    odds_world(tmp_path, monkeypatch)
    write_odds_files(ODDS_FAMILIES, BAC_RACES)
    build_ok()
    first = {}
    for table in ODDS_TABLES:
        want = expected_odds(table)
        per_day = Counter(w["race_date"] for w in want)
        assert len(per_day) == 6 and per_day[DAY1] == 3, per_day
        path = paths.processed_dir("jra") / f"{table}.parquet"
        meta = pq.read_metadata(path)
        days = dg.statistics_days(meta)
        assert days == sorted(per_day), (table, days)
        assert [meta.row_group(g).num_rows for g in range(meta.num_row_groups)] == [
            per_day[d] for d in days
        ], table
        first[table] = path.read_bytes()

    write_odds_files(ODDS_FAMILIES, BAC_RACES)  # the same deliveries again, new mtimes
    build_ok()
    for table in ODDS_TABLES:
        assert (paths.processed_dir("jra") / f"{table}.parquet").read_bytes() == first[table]
    stray = [p.name for p in paths.processed_dir("jra").iterdir() if p.name.endswith(".tmp")]
    assert not stray, stray

    held = frozenset({DAY2})
    dg.stand_in(monkeypatch, held)
    build_ok()
    for table in ODDS_TABLES:
        assert_odds_rows(table, expected_odds(table, held=held))
        assert DAY2 not in {_plain(d) for d in built(table)["race_date"]}, table
