"""Ticket #1187: the data coverage audit (`horsetrack.countries.japan.research.data_audit`,
`horsetrack japan data-audit`).

Contract pinned here (the coder implements what these tests call):

Sources, `da.Source(name, raw, refresh, parses)`:
- `name`: the source; `raw`: data-dir-relative folders holding what was pulled; `refresh`: the
  refresh mechanism in words; `parses`: `{raw file type: (store table, ...)}`, the store tables
  each file type is parsed into, a store table named `<store>/<table>` (see Tables).
- `da.SOURCES`, the declared inventory, names at least the ticket's sources: `jra` (the JRA pages
  of our logger and the VM), `jravan`, `jrdb`, `teamnave`, `netkeiba`, `jma` and `hktrack` (the
  HKTrack port), each with a non-empty `refresh`.
- A source's raw file types are the immediate subfolders of its raw folders holding at least one
  file (at any depth); a folder with no file is no type. Files are listed and stat'ed, never
  opened.

`da.audit(*, sources=None, blocks=None) -> DataAudit` over `$HORSETRACK_DATA_DIR`:
- `sources` None is `da.SOURCES`; `blocks` None is `da.registry()` (the frame's block registry, a
  module attribute looked up at call time); `blocks` is a `{name: frame.spec.Block}` mapping.
- Tables: every store table under `processed/<store>/` for every store folder except `japan` (the
  frame lives there): a file `<table>.parquet` is the table `<store>/<table>`; a folder of day files
  `<table>/<YYYY-MM-DD>.parquet` (`odds_timeseries`) is `<store>/<table>` (anything else in it,
  such as `_build.json`, ignored); a folder of kind folders of year files
  `<table>/<KIND>/<YYYY>.parquet` (`teamnave_odds`) is one table per kind,
  `<store>/<table>/<KIND>`.
- `DataAudit.tables`, one `TableAudit` per table, with `name`; `withheld`
  (`reports.is_withheld((store, table))`); `rows` (development rows only); `first_date`,
  `last_date` (`date`, None without a race day); `race_days_by_year` and `races_by_year`
  (`{year: n}`, distinct development race days and distinct `race_id`s); `columns` (every column
  of the schema, in order); `share_by_year` (`{column: {year: non-null share}}`); `gap_days`
  (sorted `date`s: the days of the calendar from `first_date` to `last_date` on which the table
  has no row; the calendar is the development race days of the table `jravan/races`);
  `holdout_days` (the holdout days a day-file table has a file for: counted by file name, never
  opened); `last_modified` (UTC datetime, the latest mtime of the table's files); `blocks` (the
  frame blocks that read it).
- Holdout days (`is_holdout_day("japan", d)`) are counted only: no holdout row counts in any
  figure, a holdout day's file (a day file, a raw page) is never opened, and
  `LockedHoldout.open` is never called. A table without `race_date` (a master) counts every row
  and has no dates.
- `DataAudit.blocks`, one `BlockAudit` per declared block, with `name`, `panel`, `built_years`
  (the years with a file `<frame dir>/<panel>/<name>/<YYYY>.parquet`), `rows_by_year` (from those
  files' footers) and `tables` (the store tables its columns read: a `Column.source`
  `<store>/<table>.<column>` names `<store>/<table>`; a text without that shape names none). A
  block reading `<store>/<table>` reads every kind table `<store>/<table>/<KIND>` too.
- `DataAudit.sources`, one `SourceAudit` per source, with `name`, `refresh`, `raw_types`,
  `raw_files` (files under its raw folders, holdout days' included, listed not opened),
  `last_run` (UTC datetime: the latest mtime of its raw files and its existing tables' files),
  `tables` (the existing store tables its `parses` names), `blocks` (the blocks reading one of
  them).
- Flags: `DataAudit.unread_tables` (tables no declared block reads), `unbuilt_blocks` (declared
  blocks with no year file), `unparsed` (`<source>/<type>` for a raw type with no existing table
  among its `parses`, unnamed there or not; `<source>` alone for a source with raw files and no
  existing table at all).

Rendering:
- An entity's text in a rendering is the section under the first markdown heading (a line
  starting with `#`) naming it as a whole token, up to the next heading; with no such heading,
  the lines naming it.
- `render_report(audit)`, private: every source, table and block with every figure above (dates
  ISO, shares as 0.75 or 75%, each gap day or run of gap days by its ISO days, the carrying
  blocks or `none`), the Team-Nave vendor gaps (`teamnave.gaps.vendor_gaps()`) and the flags. A
  table's year is one line holding its race days and races; a column's shares sit on a line
  naming the column; a block's built year is one line holding its rows.
- `render_summary(audit)`, public-safe (for golden.md): names every source, table and block and
  the flags; a withheld table, a withheld source (any of its tables withheld, or its name) and a
  block reading a withheld table show `withheld` and no figure (no date, year, count or share).
- `horsetrack japan data-audit` writes `render_report` to `paths.reports_dir() / "data-audit.md"`
  through `write_report` (so a withheld report inside the repository is refused, nothing left);
  with `--write-doc` it also writes `da.DOC_PATH` (`<repo>/docs/data-audit.md`), holding
  `render_summary`, inside the repository without refusal.

Review round (PR #1194), missing kinds and timestamp-dated tables:
- `da.Source(..., expected_types=(), expected_tables=())`: the raw file types its refresh should
  leave under its raw folders, and the store tables its build should write. `da.SOURCES`' jrdb
  expects every family `jrdb.backfill.FAMILIES` pulls (and nothing JRDB's fetch does not know);
  its teamnave expects one kind table `teamnave/teamnave_odds/<KIND>` per
  `teamnave.tables.BUILT_KINDS`.
- `SourceAudit.missing_types` (expected types that are no raw type: no folder, or a folder with no
  file) and `SourceAudit.missing_tables` (expected tables not found), each in declared order.
  Flags: `DataAudit.missing_types` (`<source>/<type>`) and `DataAudit.missing_tables`.
- `render_report` names each missing type or table in its source's section on a line saying
  `missing`. `render_summary` does the same for a public source; a withheld source's missing
  types and tables are withheld like its other figures: the summary never names them.
- A table with neither `race_date` nor `race_id` but a timestamp column named `*_utc` is dated by
  the first such column in schema order (`jra/weather` by `obs_utc`): its rows' days give
  `first_date`, `last_date`, `share_by_year`, holdout days' rows count nowhere, and its gap days
  are the calendar's race days in its span without a row, as for any dated table. A table with
  none of the three stays a master.
- `TableAudit.rows_by_year` (`{year: development rows}`) for every dated table; `{}` for a
  master. The private report gives a timestamp-dated table's rows per year, a line per year.

Every value is synthetic under a tmp HORSETRACK_DATA_DIR and every block is synthetic (the real
registry reads real schemas); the holdout days are real ones under the committed seed.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import builtins
import io
import os
import re
import shutil
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.reports import LicensedOutputInRepo, write_report
from horsetrack.countries.japan.frame.spec import Block, Column
from horsetrack.countries.japan.jma import weather as jma_weather
from horsetrack.countries.japan.jravan import masters
from horsetrack.countries.japan.jrdb import backfill as jrdb_backfill
from horsetrack.countries.japan.jrdb import fetch as jrdb_fetch
from horsetrack.countries.japan.logger import compact
from horsetrack.countries.japan.research import data_audit as da
from horsetrack.countries.japan.teamnave import gaps as tn_gaps
from horsetrack.countries.japan.teamnave import tables as tn_tables

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_NAME = "data-audit.md"
VENUE = "QQV"  # a made-up venue, so no race id matches a real one
HOLDOUT_A, HOLDOUT_B = date(2026, 11, 29), date(2026, 12, 1)
DEV_LATE = date(2026, 11, 28)

CAL_2020 = [date(2020, 1, 5), date(2020, 1, 12), date(2020, 1, 19), date(2020, 1, 26),
            date(2020, 2, 2), date(2020, 2, 9)]  # fmt: skip
CAL_2021 = [date(2021, 3, 6), date(2021, 3, 7)]
RUNNER_DAYS = (date(2009, 2, 14), date(2011, 10, 22))  # jravan runners: 70 + 67 rows
PRE_RACE_DAY = date(2013, 6, 15)  # jrdb: 151 rows
BOARD_DAYS = (date(2015, 4, 11), date(2015, 4, 12))  # jravan day files: 60 + 69 rows

BASE_TS = int(datetime(2020, 6, 1, tzinfo=timezone.utc).timestamp())
T_JRDB = int(datetime(2025, 8, 14, 9, 30, tzinfo=timezone.utc).timestamp())
T_JRAVAN = int(datetime(2024, 5, 3, 12, 0, tzinfo=timezone.utc).timestamp())

REFRESH = {
    "jravan": "JV-Link export on the Windows VM, pulled by hand",
    "jra": "the odds logger's LaunchAgent and the VM copy",
    "jrdb": "nightly jrdb fetch agent",
    "teamnave": "teamnave forward LaunchAgent at 17:15 and 09:00",
    "nar": "nar backfill run by hand",
}


# ------------------------------------------------------------------------------------------------
# The synthetic world


def race_id(day: date, race_no: int = 1) -> str:
    return f"jra:{day.isoformat()}:{VENUE}:{race_no:02d}"


def write_parquet(path: Path, table: pa.Table) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def store_table(store: str, name: str, schema: pa.Schema, rows: list[dict]) -> Path:
    return write_parquet(
        paths.processed_dir(store) / f"{name}.parquet", pa.Table.from_pylist(rows, schema=schema)
    )


RACES = pa.schema([("race_id", pa.string()), ("race_date", pa.date32()),
                   ("going", pa.string()), ("rail_setting", pa.string())])  # fmt: skip
SECTIONALS = pa.schema([("race_id", pa.string()), ("race_date", pa.date32()),
                        ("horse_no", pa.int64()), ("split_3f", pa.float64())])  # fmt: skip
RUNNERS = pa.schema([("race_id", pa.string()), ("race_date", pa.date32()),
                     ("horse_no", pa.int64()), ("win_odds", pa.float64())])  # fmt: skip
PRE_RACE = pa.schema([("race_id", pa.string()), ("race_date", pa.date32()),
                      ("horse_no", pa.int64()), ("idm", pa.float64())])  # fmt: skip
HORSES = pa.schema([("horse_id", pa.string()), ("name", pa.string())])

# jravan/races, the calendar: races per day, then how many have going / rail per year
RACES_PER_DAY = {**dict(zip(CAL_2020, [3, 2, 4, 1, 2, 3], strict=True)),
                 **dict(zip(CAL_2021, [5, 3], strict=True))}  # fmt: skip
GOING_NON_NULL = {2020: 12, 2021: 6}  # of 15 and 8: 0.80, 0.75
RAIL_NON_NULL = {2020: 0, 2021: 2}  # 0.00, 0.25
# jra/sectionals: one race a day on four 2020 days and one 2021 day (horses per race)
SECTIONAL_DAYS = {CAL_2020[0]: 4, CAL_2020[1]: 3, CAL_2020[4]: 5, CAL_2020[5]: 4, CAL_2021[1]: 4}
SPLIT_NON_NULL = {2020: 12, 2021: 1}  # of 16 and 4: 0.75, 0.25
SECTIONAL_GAPS = [CAL_2020[2], CAL_2020[3], CAL_2021[0]]


def races_rows() -> list[dict]:
    rows, seen = [], {2020: 0, 2021: 0}
    for day, n in RACES_PER_DAY.items():
        for k in range(1, n + 1):
            i = seen[day.year]
            seen[day.year] += 1
            rows.append({"race_id": race_id(day, k), "race_date": day,
                         "going": "good" if i < GOING_NON_NULL[day.year] else None,
                         "rail_setting": "A" if i < RAIL_NON_NULL[day.year] else None})  # fmt: skip
    # a holdout day's races: counted nowhere
    rows += [{"race_id": race_id(HOLDOUT_B, k), "race_date": HOLDOUT_B, "going": "good",
              "rail_setting": "B"} for k in range(1, 5)]  # fmt: skip
    return rows


def sectional_rows() -> list[dict]:
    rows, seen = [], {2020: 0, 2021: 0}
    for day, horses in SECTIONAL_DAYS.items():
        for h in range(1, horses + 1):
            i = seen[day.year]
            seen[day.year] += 1
            rows.append(
                {
                    "race_id": race_id(day),
                    "race_date": day,
                    "horse_no": h,
                    "split_3f": 35.0 + h if i < SPLIT_NON_NULL[day.year] else None,
                }
            )
    rows += [{"race_id": race_id(HOLDOUT_A), "race_date": HOLDOUT_A, "horse_no": h,
              "split_3f": 34.0} for h in range(1, 4)]  # fmt: skip
    return rows


def numbered(day: date, n: int, per_race: int, extra: str) -> list[dict]:
    return [{"race_id": race_id(day, i // per_race + 1), "race_date": day,
             "horse_no": i % per_race + 1, extra: 1.0 + i} for i in range(n)]  # fmt: skip


def board_rows(day: date, n: int, races: int) -> list[dict]:
    stamp = datetime(day.year, day.month, day.day, 1, 0, tzinfo=timezone.utc)
    return [{"race_id": race_id(day, i % races + 1), "venue": VENUE, "race_no": i % races + 1,
             "pool": "WIN", "combination": str(i), "snapshot_utc": stamp, "odds": 2.0 + i}
            for i in range(n)]  # fmt: skip


def board_day_path(store: str, day: date) -> Path:
    return paths.processed_dir(store) / "odds_timeseries" / f"{day.isoformat()}.parquet"


def teamnave_rows(day: date, kind: str, n: int, holdout_day: bool) -> list[dict]:
    stamp = datetime(day.year, day.month, day.day, 5, 0, tzinfo=timezone.utc)
    return [{"race_id": race_id(day, i % 3 + 1), "race_date": day, "kind": kind, "seq": i,
             "stamp_label": "final", "stamp_utc": stamp, "combination": str(i % 9 + 1),
             "odds": 3.0, "odds_hi": None, "scratched": False, "is_holdout_day": holdout_day}
            for i in range(n)]  # fmt: skip


def write_teamnave(kind: str, rows: list[dict]) -> Path:
    path = tn_tables.table_dir() / kind / "2026.parquet"
    return write_parquet(path, pa.Table.from_pylist(rows, schema=tn_tables.SCHEMA))


def col(name: str, source: str, kind: str = "feature") -> Column:
    return Column(name, kind, "string", source, "synthetic rule")


def a_block(name: str, columns: list[Column], panel: str = "runners") -> Block:
    return Block(
        name=name, panel=panel, rule="avail", sources=("synthetic",),
        build=lambda year, spine: pd.DataFrame(), columns=lambda: list(columns),
    )  # fmt: skip


KEYS = [col("race_id", "the spine's key", "key"), col("horse_id", "the spine's key", "key")]
BLOCKS = {
    "card": a_block("card", [*KEYS, col("win_odds", "jravan/runners.win_odds"),
                             col("going", "jravan/races.going"),
                             col("field_band", "derived from the field size")]),
    "board": a_block("board", [*KEYS, col("odds_t6", "jravan/odds_timeseries.odds")]),
    "jrdb_kyi": a_block("jrdb_kyi", [*KEYS, col("idm", "jra/jrdb_pre_race.idm")]),
    "tn": a_block("tn", [*KEYS, col("tn_odds", "teamnave/teamnave_odds.odds")]),
    "ghost": a_block("ghost", [*KEYS, col("jockey_name", "jravan/jockeys.name")]),
}  # fmt: skip
BUILT = {"card": {2020: 167, 2021: 4}, "board": {2020: 6}, "jrdb_kyi": {2013: 151},
         "tn": {2026: 12}}  # fmt: skip


def sources() -> list:
    return [
        da.Source(name="jravan", raw=("raw/jravan",), refresh=REFRESH["jravan"],
                  parses={"stored": ("jravan/races", "jravan/runners", "jravan/odds_timeseries",
                                     "jravan/jockeys")}),
        da.Source(name="jra", raw=("raw/jra",), refresh=REFRESH["jra"],
                  parses={"official_odds": ("jra/sectionals", "jra/horses")}),
        da.Source(name="jrdb", raw=("raw/jrdb",), refresh=REFRESH["jrdb"],
                  parses={"KYI": ("jra/jrdb_pre_race",)}),
        da.Source(name="teamnave", raw=("raw/teamnave",), refresh=REFRESH["teamnave"],
                  parses={"odds": ("teamnave/teamnave_odds/TAN", "teamnave/teamnave_odds/FUKU")}),
        da.Source(name="nar", raw=("raw/nar",), refresh=REFRESH["nar"],
                  parses={"races": ("nar/races",)}),
    ]  # fmt: skip


def touch(path: Path, text: bytes = b"synthetic") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text)
    return path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    days = [*CAL_2020, *CAL_2021, *RUNNER_DAYS, PRE_RACE_DAY, *BOARD_DAYS, DEV_LATE]
    assert not any(is_holdout_day("japan", d) for d in days)
    assert is_holdout_day("japan", HOLDOUT_A) and is_holdout_day("japan", HOLDOUT_B)

    store_table("jravan", "races", RACES, races_rows())
    store_table("jravan", "runners", RUNNERS, [
        *numbered(RUNNER_DAYS[0], 70, 14, "win_odds"),
        *numbered(RUNNER_DAYS[1], 67, 14, "win_odds"),
        *numbered(HOLDOUT_B, 9, 9, "win_odds"),
    ])  # fmt: skip
    jockeys = [{"jurisdiction": "jra", "jockey_code": f"{i:05d}", "jockey_key": f"jockey:{i:05d}",
                "name": f"Jockey {i}"} for i in range(131)]  # fmt: skip
    store_table("jravan", "jockeys", masters.JOCKEYS_SCHEMA, jockeys)
    for day, n, races in ((BOARD_DAYS[0], 60, 3), (BOARD_DAYS[1], 69, 2), (HOLDOUT_B, 9, 1)):
        write_parquet(
            board_day_path("jravan", day),
            pa.Table.from_pylist(board_rows(day, n, races), schema=compact.SCHEMA),
        )
    touch(board_day_path("jravan", HOLDOUT_A), b"PAR1 not a parquet file: never open it")
    touch(board_day_path("jravan", BOARD_DAYS[0]).parent / "_build.json", b"{}")
    store_table("jra", "sectionals", SECTIONALS, sectional_rows())
    store_table(
        "jra", "horses", HORSES, [{"horse_id": f"h{i}", "name": f"H {i}"} for i in range(5)]
    )
    store_table("jra", "jrdb_pre_race", PRE_RACE, numbered(PRE_RACE_DAY, 151, 16, "idm"))
    write_teamnave(
        "TAN",
        [*teamnave_rows(DEV_LATE, "TAN", 143, False), *teamnave_rows(HOLDOUT_A, "TAN", 7, True)],
    )
    write_teamnave(
        "FUKU",
        [*teamnave_rows(DEV_LATE, "FUKU", 11, False), *teamnave_rows(HOLDOUT_A, "FUKU", 5, True)],
    )

    frame = root / "processed" / "japan" / "frame"
    for name, years in BUILT.items():
        for year, n in years.items():
            path = frame / BLOCKS[name].panel / name / f"{year}.parquet"
            write_parquet(path, pa.table({"race_id": [f"r{i}" for i in range(n)]}))

    touch(root / "raw" / "jravan" / "stored" / "a.jvd")
    touch(root / "raw" / "jra" / "official_odds" / f"{DEV_LATE.isoformat()}.html.gz")
    touch(
        root / "raw" / "jra" / "official_odds" / f"{HOLDOUT_A.isoformat()}.html.gz",
        b"a holdout day's page: never open it",
    )
    touch(root / "raw" / "jrdb" / "KYI" / "KYI150615.txt")
    touch(root / "raw" / "jrdb" / "KYI" / "KYI150616.txt")
    touch(root / "raw" / "jrdb" / "OT" / "OT150615.txt")
    (root / "raw" / "jrdb" / "SKB").mkdir(parents=True)  # no file: no type
    touch(root / "raw" / "teamnave" / "odds" / DEV_LATE.isoformat() / "QQV-01-TAN.json.zst")
    touch(
        root / "raw" / "teamnave" / "odds" / HOLDOUT_A.isoformat() / "QQV-01-TAN.json.zst",
        b"a holdout day's reply: never open it",
    )
    touch(root / "raw" / "nar" / "races" / "2026" / "r1.html.gz")

    for folder, _, files in os.walk(root):
        for name in files:
            os.utime(Path(folder) / name, (BASE_TS, BASE_TS))
    os.utime(root / "raw" / "jrdb" / "KYI" / "KYI150616.txt", (T_JRDB, T_JRDB))
    os.utime(paths.processed_dir("jravan") / "runners.parquet", (T_JRAVAN, T_JRAVAN))
    return root


def run_audit():
    return da.audit(sources=sources(), blocks=BLOCKS)


def one(items, name: str):
    found = [x for x in items if x.name == name]
    assert len(found) == 1, f"expected one entry named {name!r}, got {[x.name for x in items]}"
    return found[0]


def at(ts: int) -> datetime:
    return datetime.fromtimestamp(ts, timezone.utc)


def same_moment(got: datetime | None, ts: int) -> bool:
    return got is not None and got.tzinfo is not None and int(got.timestamp()) == ts


# ------------------------------------------------------------------------------------------------
# Text lookups


def token(text: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w/.,-]){re.escape(text)}(?![\w/-]|[.,]\d)")


def entity_text(text: str, name: str) -> str:
    """The section under the first heading naming `name`, else the lines naming it."""
    lines, pattern = text.splitlines(), token(name)
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#") and pattern.search(line):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].lstrip().startswith("#")),
                       len(lines))  # fmt: skip
            return "\n".join(lines[i:end])
    return "\n".join(line for line in lines if pattern.search(line))


def share_forms(share: float) -> list[str]:
    return [f"{share:.2f}", f"{share:.3f}", f"{share * 100:.0f}%", f"{share * 100:.1f}%"]


def has_share(line: str, share: float) -> bool:
    return any(token(form).search(line) for form in share_forms(share))


# ------------------------------------------------------------------------------------------------
# The declared inventory


def test_the_inventory_names_every_source_of_the_ticket_with_its_refresh() -> None:
    names = {s.name for s in da.SOURCES}
    wanted = {"jra", "jravan", "jrdb", "teamnave", "netkeiba", "jma", "hktrack"}
    assert wanted <= names, f"missing sources: {sorted(wanted - names)}"
    for s in da.SOURCES:
        assert isinstance(s.refresh, str) and s.refresh.strip(), f"{s.name}: no refresh mechanism"
        assert s.raw and all(not Path(p).is_absolute() for p in s.raw), (s.name, s.raw)
        for kind, tables in dict(s.parses).items():
            assert all(re.fullmatch(r"[a-z0-9_]+/[A-Za-z0-9_/]+", t) for t in tables), (
                kind,
                tables,
            )


# ------------------------------------------------------------------------------------------------
# Tables


EXPECTED_TABLES = {
    "jravan/races", "jravan/runners", "jravan/odds_timeseries", "jravan/jockeys",
    "jra/sectionals", "jra/horses", "jra/jrdb_pre_race",
    "teamnave/teamnave_odds/TAN", "teamnave/teamnave_odds/FUKU",
}  # fmt: skip
WITHHELD_TABLES = EXPECTED_TABLES - {"jra/sectionals", "jra/horses"}


def test_every_store_table_is_audited_with_dates_days_races_rows_and_columns(world: Path) -> None:
    audit = run_audit()
    assert {t.name for t in audit.tables} == EXPECTED_TABLES
    for t in audit.tables:
        assert t.withheld == (t.name in WITHHELD_TABLES), (t.name, t.withheld)
    # name -> first, last, rows, race days by year, races by year; holdout rows count nowhere
    expected = {
        "jravan/races": (CAL_2020[0], CAL_2021[-1], 23, {2020: 6, 2021: 2}, {2020: 15, 2021: 8}),
        "jra/sectionals": (CAL_2020[0], CAL_2021[1], 20, {2020: 4, 2021: 1}, {2020: 4, 2021: 1}),
        "jravan/runners": (RUNNER_DAYS[0], RUNNER_DAYS[1], 137, {2009: 1, 2011: 1},
                           {2009: 5, 2011: 5}),
        "jra/jrdb_pre_race": (PRE_RACE_DAY, PRE_RACE_DAY, 151, {2013: 1}, {2013: 10}),
        "jravan/odds_timeseries": (BOARD_DAYS[0], BOARD_DAYS[1], 129, {2015: 2}, {2015: 5}),
        "teamnave/teamnave_odds/TAN": (DEV_LATE, DEV_LATE, 143, {2026: 1}, {2026: 3}),
        "teamnave/teamnave_odds/FUKU": (DEV_LATE, DEV_LATE, 11, {2026: 1}, {2026: 3}),
    }  # fmt: skip
    for name, (first, last, rows, days, races) in expected.items():
        t = one(audit.tables, name)
        got = (t.first_date, t.last_date, t.rows, dict(t.race_days_by_year),
               dict(t.races_by_year))  # fmt: skip
        assert got == (first, last, rows, days, races), (name, got)
    assert list(one(audit.tables, "jravan/races").columns) == RACES.names
    assert list(one(audit.tables, "jravan/odds_timeseries").columns) == compact.SCHEMA.names
    assert list(one(audit.tables, "teamnave/teamnave_odds/TAN").columns) == tn_tables.SCHEMA.names
    # masters: every row, no dates
    for name, rows, columns in (("jravan/jockeys", 131, masters.JOCKEYS_SCHEMA.names),
                                ("jra/horses", 5, HORSES.names)):  # fmt: skip
        t = one(audit.tables, name)
        assert (t.rows, t.first_date, t.last_date) == (rows, None, None), name
        assert list(t.columns) == columns, name


def test_each_column_has_its_non_null_share_by_year(world: Path) -> None:
    audit = run_audit()
    races = one(audit.tables, "jravan/races").share_by_year
    assert dict(races["going"]) == pytest.approx({2020: 0.8, 2021: 0.75})
    assert dict(races["rail_setting"]) == pytest.approx({2020: 0.0, 2021: 0.25})
    assert dict(races["race_id"]) == pytest.approx({2020: 1.0, 2021: 1.0})
    split = one(audit.tables, "jra/sectionals").share_by_year["split_3f"]
    assert dict(split) == pytest.approx({2020: 0.75, 2021: 0.25})
    jockeys = one(audit.tables, "jravan/jockeys").share_by_year
    assert set(jockeys) == set(masters.JOCKEYS_SCHEMA.names)


def test_gap_days_are_calendar_days_inside_the_span_without_a_row(world: Path) -> None:
    audit = run_audit()
    assert list(one(audit.tables, "jra/sectionals").gap_days) == SECTIONAL_GAPS
    assert list(one(audit.tables, "jravan/races").gap_days) == []  # the calendar itself
    # spans the calendar has no day in: no gap
    for name in ("jravan/runners", "jravan/odds_timeseries", "teamnave/teamnave_odds/TAN"):
        assert list(one(audit.tables, name).gap_days) == [], name


def test_holdout_day_files_are_counted_and_last_modified_is_the_latest_mtime(world: Path) -> None:
    audit = run_audit()
    assert one(audit.tables, "jravan/odds_timeseries").holdout_days == 2
    assert same_moment(one(audit.tables, "jravan/runners").last_modified, T_JRAVAN)
    assert same_moment(one(audit.tables, "jravan/races").last_modified, BASE_TS)


# ------------------------------------------------------------------------------------------------
# Blocks, sources and flags


def test_every_declared_block_is_audited_with_built_years_rows_and_tables(world: Path) -> None:
    audit = run_audit()
    assert {b.name for b in audit.blocks} == set(BLOCKS)
    tables = {
        "card": {"jravan/runners", "jravan/races"},
        "board": {"jravan/odds_timeseries"},
        "jrdb_kyi": {"jra/jrdb_pre_race"},
        "tn": {"teamnave/teamnave_odds"},
        "ghost": {"jravan/jockeys"},
    }
    for name in BLOCKS:
        b = one(audit.blocks, name)
        assert b.panel == "runners", name
        assert sorted(b.built_years) == sorted(BUILT.get(name, {})), (name, b.built_years)
        assert dict(b.rows_by_year) == BUILT.get(name, {}), (name, b.rows_by_year)
        assert set(b.tables) == tables[name], (name, b.tables)
    carried = {
        "jravan/runners": {"card"}, "jravan/races": {"card"}, "jravan/odds_timeseries": {"board"},
        "jravan/jockeys": {"ghost"}, "jra/jrdb_pre_race": {"jrdb_kyi"},
        "teamnave/teamnave_odds/TAN": {"tn"}, "teamnave/teamnave_odds/FUKU": {"tn"},
        "jra/sectionals": set(), "jra/horses": set(),
    }  # fmt: skip
    for name, blocks in carried.items():
        assert set(one(audit.tables, name).blocks) == blocks, name


def test_every_source_has_its_types_files_tables_blocks_and_last_run(world: Path) -> None:
    audit = run_audit()
    assert {s.name for s in audit.sources} == {"jravan", "jra", "jrdb", "teamnave", "nar"}
    expected = {
        # name -> raw types, raw files, tables, blocks, last run
        "jravan": ({"stored"}, 1, {"jravan/races", "jravan/runners", "jravan/odds_timeseries",
                                   "jravan/jockeys"}, {"card", "board", "ghost"}, T_JRAVAN),
        "jra": ({"official_odds"}, 2, {"jra/sectionals", "jra/horses"}, set(), BASE_TS),
        "jrdb": ({"KYI", "OT"}, 3, {"jra/jrdb_pre_race"}, {"jrdb_kyi"}, T_JRDB),
        "teamnave": ({"odds"}, 2, {"teamnave/teamnave_odds/TAN", "teamnave/teamnave_odds/FUKU"},
                     {"tn"}, BASE_TS),
        "nar": ({"races"}, 1, set(), set(), BASE_TS),
    }  # fmt: skip
    for name, (types, files, tables, blocks, last) in expected.items():
        s = one(audit.sources, name)
        got = (set(s.raw_types), s.raw_files, set(s.tables), set(s.blocks))
        assert got == (types, files, tables, blocks), (name, got)
        assert same_moment(s.last_run, last), (name, s.last_run, at(last))
        assert s.refresh == REFRESH[name]


def test_the_flags_name_unread_tables_unbuilt_blocks_and_unparsed_pulls(world: Path) -> None:
    audit = run_audit()
    assert set(audit.unread_tables) == {"jra/sectionals", "jra/horses"}
    assert set(audit.unbuilt_blocks) == {"ghost"}
    assert set(audit.unparsed) == {"jrdb/OT", "nar/races", "nar"}


def test_the_flags_follow_the_blocks(world: Path) -> None:
    """Another block set moves every flag: nothing is fixed to the first world."""
    blocks = {
        "sect": a_block("sect", [*KEYS, col("split", "jra/sectionals.split_3f")]),
        "card": BLOCKS["card"],
        "late": a_block("late", [*KEYS, col("x", "jra/horses.name")], panel="long"),
    }
    audit = da.audit(sources=sources(), blocks=blocks)
    assert set(audit.unread_tables) == {
        "jravan/odds_timeseries", "jravan/jockeys", "jra/jrdb_pre_race",
        "teamnave/teamnave_odds/TAN", "teamnave/teamnave_odds/FUKU",
    }  # fmt: skip
    assert set(audit.unbuilt_blocks) == {"sect", "late"}
    assert one(audit.blocks, "late").panel == "long"
    assert set(one(audit.sources, "jra").blocks) == {"sect", "late"}


# ------------------------------------------------------------------------------------------------
# Holdout


def record_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """From now on, every path handed to the usual file and Parquet readers."""
    seen: list[str] = []

    def note(*args, **kwargs) -> None:
        for value in (*args, *kwargs.values()):
            for item in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(item, (str, os.PathLike)):
                    seen.append(os.fspath(item))

    def wrap(owner, name: str) -> None:
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            note(*args, **kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    for owner, name in ((pq, "read_table"), (pq, "read_metadata"), (pq, "read_schema"),
                        (ds, "dataset"), (pd, "read_parquet"), (builtins, "open"), (io, "open"),
                        (Path, "open"), (Path, "read_bytes"), (Path, "read_text")):  # fmt: skip
        wrap(owner, name)
    original_file = pq.ParquetFile

    class RecordingParquetFile(original_file):
        def __init__(self, source, *args, **kwargs):
            note(source)
            super().__init__(source, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", RecordingParquetFile)
    return seen


def test_holdout_days_are_counted_never_opened_and_the_holdout_never_unlocked(
    world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []

    def refuse(self, *args, **kwargs):
        opened.append("LockedHoldout.open")
        raise AssertionError("the audit opened the locked holdout")

    monkeypatch.setattr(holdout.LockedHoldout, "open", refuse)
    seen = record_reads(monkeypatch)
    audit = run_audit()
    render = da.render_report(audit) + da.render_summary(audit)

    held = [p for p in seen if HOLDOUT_A.isoformat() in p or HOLDOUT_B.isoformat() in p]
    assert not held, f"holdout day files were opened: {held}"
    assert not opened
    # counted, not read: the holdout day files and pages are there, no holdout row is
    assert one(audit.tables, "jravan/odds_timeseries").holdout_days == 2
    assert one(audit.sources, "jra").raw_files == 2
    assert one(audit.tables, "jra/sectionals").last_date == CAL_2021[1]
    assert HOLDOUT_A.isoformat() not in render and HOLDOUT_B.isoformat() not in render


# ------------------------------------------------------------------------------------------------
# The private report


def test_the_private_report_carries_every_figure_per_source_table_and_block(world: Path) -> None:
    audit = run_audit()
    text = da.render_report(audit)

    races = entity_text(text, "jravan/races")
    for needle in (CAL_2020[0].isoformat(), CAL_2021[-1].isoformat(), *RACES.names, "card"):
        assert needle in races, f"jravan/races: {needle!r} missing"
    assert token("23").search(races), "jravan/races: rows missing"
    lines = races.splitlines()
    for year, days, n in ((2020, 6, 15), (2021, 2, 8)):
        assert any(
            token(str(year)).search(x) and token(str(days)).search(x) and token(str(n)).search(x)
            for x in lines
        ), f"race days and races of {year}"
    for column, shares in (("going", (0.8, 0.75)), ("rail_setting", (0.0, 0.25))):
        for share in shares:
            assert any(token(column).search(x) and has_share(x, share) for x in lines), (
                f"jravan/races {column}: share {share} not on a line naming the column"
            )

    sect = entity_text(text, "jra/sectionals")
    for day in SECTIONAL_GAPS:
        assert day.isoformat() in sect, f"gap day {day} missing from jra/sectionals"
    assert any(token("split_3f").search(x) and has_share(x, 0.25) for x in sect.splitlines())
    assert re.search(r"\bnone\b", sect, re.I), "jra/sectionals: no carrying block, not said"

    board = entity_text(text, "jravan/odds_timeseries")
    assert any("holdout" in x.lower() and token("2").search(x) for x in board.splitlines())
    assert token("129").search(board)

    jrdb = entity_text(text, "jrdb")
    for needle in (REFRESH["jrdb"], at(T_JRDB).date().isoformat(), "KYI", "OT",
                   "jra/jrdb_pre_race", "jrdb_kyi"):  # fmt: skip
        assert needle in jrdb, f"source jrdb: {needle!r} missing"
    assert re.search(r"\bnone\b", entity_text(text, "nar"), re.I), "nar: no carrying block"
    assert REFRESH["nar"] in entity_text(text, "nar")

    card = entity_text(text, "card")
    for needle in ("runners", "jravan/runners", "jravan/races"):
        assert needle in card, f"block card: {needle!r} missing"
    for year, rows in BUILT["card"].items():
        assert any(
            token(str(year)).search(x) and token(str(rows)).search(x) for x in card.splitlines()
        ), f"block card: {year} with {rows} rows"
    assert re.search(r"not\s+built|unbuilt", entity_text(text, "ghost"), re.I)

    for flag in ("jrdb/OT", "nar/races"):
        assert token(flag).search(text), f"unparsed {flag} not flagged"
    for gap in tn_gaps.vendor_gaps():
        assert gap.start.isoformat() in text, f"vendor gap {gap} missing"


# ------------------------------------------------------------------------------------------------
# The public summary


WITHHELD_FIGURES = [
    *(d.isoformat() for d in (*RUNNER_DAYS, PRE_RACE_DAY, *BOARD_DAYS, DEV_LATE)),
    at(T_JRDB).date().isoformat(), at(T_JRAVAN).date().isoformat(),
    "2009", "2011", "2013", "2015", "137", "151", "143", "129", "131", "167",
]  # fmt: skip


def test_the_summary_names_everything_and_holds_no_licensed_figure(world: Path) -> None:
    audit = run_audit()
    text = da.render_summary(audit)
    leaked = [f for f in WITHHELD_FIGURES if token(f).search(text)]
    assert not leaked, f"licensed figures in the public summary: {leaked}"
    for name in (*EXPECTED_TABLES, *BLOCKS, "jravan", "jra", "jrdb", "teamnave", "nar"):
        assert token(name).search(text), f"{name} missing from the summary"
    for name in (*WITHHELD_TABLES, "jravan", "jrdb", "teamnave", "card", "jrdb_kyi", "tn"):
        assert "withheld" in entity_text(text, name).lower(), f"{name}: not shown withheld"
    # public figures stay: jra's tables are JRA's own pages
    sect = entity_text(text, "jra/sectionals")
    assert CAL_2020[0].isoformat() in sect and CAL_2021[1].isoformat() in sect
    assert token("20").search(sect)
    for flag in ("jra/sectionals", "jra/horses", "ghost", "jrdb/OT", "nar/races"):
        assert token(flag).search(text), f"flag {flag} missing from the summary"


def test_the_summary_moves_with_the_public_data(world: Path) -> None:
    """A changed public table changes the summary; a changed licensed one leaves it alone."""
    before = da.render_summary(run_audit())
    extra = [{"race_id": race_id(CAL_2020[2]), "race_date": CAL_2020[2], "horse_no": 1,
              "split_3f": 36.0}]  # fmt: skip
    store_table("jra", "sectionals", SECTIONALS, [*sectional_rows(), *extra])
    store_table("jravan", "runners", RUNNERS, numbered(RUNNER_DAYS[0], 70, 14, "win_odds"))
    after = da.render_summary(run_audit())
    assert token("21").search(entity_text(after, "jra/sectionals"))
    assert entity_text(before, "jravan/runners") == entity_text(after, "jravan/runners")


# ------------------------------------------------------------------------------------------------
# The command


def use_world(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(da, "SOURCES", tuple(sources()))
    monkeypatch.setattr(da, "registry", lambda: dict(BLOCKS))


def test_the_private_report_is_refused_inside_the_repo(
    world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = run_audit()
    target = REPO_ROOT / f".test-data-audit-{uuid.uuid4().hex[:12]}" / REPORT_NAME
    try:
        with pytest.raises(LicensedOutputInRepo):
            write_report(target, da.render_report(audit), sources=("jravan", "jrdb", "teamnave"))
        assert not target.parent.exists()
    finally:
        shutil.rmtree(target.parent, ignore_errors=True)

    use_world(monkeypatch)
    reports = paths.reports_dir()
    reports.mkdir(parents=True)
    monkeypatch.setattr(env, "repo_root", lambda: reports)  # the reports folder as the repo
    result = CliRunner().invoke(app, ["japan", "data-audit"])
    assert result.exit_code != 0, result.output
    assert list(reports.iterdir()) == [], "the refused report left a file"


def test_the_command_writes_the_report_and_with_write_doc_the_summary(
    world: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert da.DOC_PATH.as_posix().endswith("docs/data-audit.md"), da.DOC_PATH
    use_world(monkeypatch)
    repo = tmp_path / "repo"
    doc = repo / "docs" / REPORT_NAME
    doc.parent.mkdir(parents=True)
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    monkeypatch.setattr(da, "DOC_PATH", doc)
    report = paths.reports_dir() / REPORT_NAME

    result = CliRunner().invoke(app, ["japan", "data-audit"])
    assert result.exit_code == 0, result.output
    assert report.is_file() and not doc.exists()
    private = report.read_text(encoding="utf-8")
    for name in EXPECTED_TABLES:
        assert token(name).search(private), name
    assert RUNNER_DAYS[0].isoformat() in private  # a licensed figure: private only

    result = CliRunner().invoke(app, ["japan", "data-audit", "--write-doc"])
    assert result.exit_code == 0, result.output
    public = doc.read_text(encoding="utf-8")
    assert CAL_2020[0].isoformat() in public and "withheld" in public.lower()
    assert RUNNER_DAYS[0].isoformat() not in public


# ------------------------------------------------------------------------------------------------
# Review round: missing raw types and kind tables


TN_KIND_TABLES = tuple(f"teamnave/teamnave_odds/{k}" for k in tn_tables.BUILT_KINDS)
TN_PRESENT = {"teamnave/teamnave_odds/TAN", "teamnave/teamnave_odds/FUKU"}


def expecting_sources() -> list:
    """`sources()` with the types and tables each refresh should leave."""
    extra = {
        "jrdb": {"expected_types": ("KYI", "OZ", "SKB", "OT")},  # SKB: a folder, no file
        "teamnave": {"expected_tables": TN_KIND_TABLES},
        "nar": {"expected_types": ("races", "results")},
        "jra": {"expected_types": ("official_odds",)},
    }
    return [
        da.Source(name=s.name, raw=s.raw, refresh=s.refresh, parses=s.parses,
                  **extra.get(s.name, {}))
        for s in sources()
    ]  # fmt: skip


def missing_names(name: str) -> list[re.Pattern[str]]:
    """A missing type or kind named bare or in full."""
    return [token(name.rsplit("/", 1)[-1]), token(name)]


def names_missing(section: str, name: str) -> bool:
    lines = [x for x in section.splitlines() if "missing" in x.lower()]
    return any(p.search(x) for x in lines for p in missing_names(name))


def test_the_inventory_expects_every_jrdb_family_and_teamnave_kind() -> None:
    jrdb = one(da.SOURCES, "jrdb")
    known = {*jrdb_fetch.ZIP_FAMILIES, *jrdb_fetch.LZH_FAMILIES, *jrdb_backfill.FAMILIES}
    assert set(jrdb_backfill.FAMILIES) <= set(jrdb.expected_types), jrdb.expected_types
    assert set(jrdb.expected_types) <= known, set(jrdb.expected_types) - known
    teamnave = one(da.SOURCES, "teamnave")
    assert tuple(teamnave.expected_tables) == TN_KIND_TABLES
    assert tuple(teamnave.expected_types) == ()
    for s in da.SOURCES:  # every declared source carries both, possibly empty
        names = (*s.expected_types, *s.expected_tables)
        assert all(isinstance(n, str) and n for n in names), (s.name, names)


def test_missing_raw_types_and_kind_tables_are_reported_per_source(world: Path) -> None:
    audit = da.audit(sources=expecting_sources(), blocks=BLOCKS)
    absent_kinds = tuple(t for t in TN_KIND_TABLES if t not in TN_PRESENT)
    expected = {
        # name -> missing types, missing tables (declared order)
        "jrdb": (("OZ", "SKB"), ()),
        "teamnave": ((), absent_kinds),
        "nar": (("results",), ()),
        "jra": ((), ()),
        "jravan": ((), ()),  # expects nothing: misses nothing
    }
    for name, (types, tables) in expected.items():
        s = one(audit.sources, name)
        assert (tuple(s.missing_types), tuple(s.missing_tables)) == (types, tables), name
    assert set(audit.missing_types) == {"jrdb/OZ", "jrdb/SKB", "nar/results"}
    assert set(audit.missing_tables) == set(absent_kinds)
    # the existing kind tables are still audited, the missing ones are no table
    assert TN_PRESENT <= {t.name for t in audit.tables}
    assert not set(absent_kinds) & {t.name for t in audit.tables}


def test_the_missing_follow_the_data(world: Path) -> None:
    """A kind table built and a family pulled leave the missing lists; nothing is fixed."""
    write_teamnave("WAKU", teamnave_rows(DEV_LATE, "WAKU", 4, False))
    touch(world / "raw" / "jrdb" / "OZ" / "OZ150615.txt")
    touch(world / "raw" / "jrdb" / "SKB" / "SKB150615.txt")
    shutil.rmtree(world / "raw" / "jrdb" / "OT")
    audit = da.audit(sources=expecting_sources(), blocks=BLOCKS)
    jrdb, teamnave = one(audit.sources, "jrdb"), one(audit.sources, "teamnave")
    assert tuple(jrdb.missing_types) == ("OT",)
    absent = tuple(
        t for t in TN_KIND_TABLES if t not in {*TN_PRESENT, "teamnave/teamnave_odds/WAKU"}
    )
    assert tuple(teamnave.missing_tables) == absent
    assert set(audit.missing_types) == {"jrdb/OT", "nar/results"}
    assert set(audit.missing_tables) == set(absent)


def test_the_real_inventory_flags_absent_teamnave_kinds_and_jrdb_families(world: Path) -> None:
    audit = da.audit(blocks=BLOCKS)
    jrdb, teamnave = one(audit.sources, "jrdb"), one(audit.sources, "teamnave")
    declared = tuple(one(da.SOURCES, "jrdb").expected_types)
    assert tuple(jrdb.missing_types) == tuple(t for t in declared if t not in {"KYI", "OT"})
    assert "OZ" in jrdb.missing_types and "SKB" in jrdb.missing_types
    assert tuple(teamnave.missing_tables) == tuple(t for t in TN_KIND_TABLES if t not in TN_PRESENT)


def test_the_report_names_the_missing_and_the_summary_withholds_licensed_ones(
    world: Path,
) -> None:
    audit = da.audit(sources=expecting_sources(), blocks=BLOCKS)
    absent_kinds = [t for t in TN_KIND_TABLES if t not in TN_PRESENT]
    report = da.render_report(audit)
    for source, names in (("teamnave", absent_kinds), ("jrdb", ["jrdb/OZ", "jrdb/SKB"]),
                          ("nar", ["nar/results"])):  # fmt: skip
        section = entity_text(report, source)
        for name in names:
            assert names_missing(section, name), f"report, source {source}: {name} not missing"
    tn = entity_text(report, "teamnave")
    for present in TN_PRESENT:
        assert not names_missing(tn, present), f"report: {present} exists, called missing"

    summary = da.render_summary(audit)
    assert names_missing(entity_text(summary, "nar"), "nar/results"), "public missing type"
    leaked = [n for n in [*absent_kinds, "jrdb/OZ", "jrdb/SKB"]
              if any(p.search(summary) for p in missing_names(n))]  # fmt: skip
    assert not leaked, f"a withheld source's missing names in the public summary: {leaked}"
    for source in ("teamnave", "jrdb"):
        assert "withheld" in entity_text(summary, source).lower(), source


# ------------------------------------------------------------------------------------------------
# Review round: tables dated by a UTC timestamp


WX_DAYS = {  # day -> rows; CAL_2020[2] has none: a gap
    date(2019, 12, 31): 3, CAL_2020[0]: 2, CAL_2020[1]: 2, CAL_2020[3]: 2, CAL_2020[4]: 2,
    CAL_2020[5]: 2, date(2020, 3, 1): 2, CAL_2021[0]: 3, CAL_2021[1]: 3,
}  # fmt: skip
WX_ROWS = {2019: 3, 2020: 12, 2021: 6}
WX_TEMP = {2019: 3, 2020: 9, 2021: 3}  # non-null: 1.00, 0.75, 0.50
WX_PRECIP = {2019: 0, 2020: 3, 2021: 6}  # non-null: 0.00, 0.25, 1.00
WX_FIRST, WX_LAST = date(2019, 12, 31), CAL_2021[1]
WX_INGESTED = datetime(2024, 7, 9, 6, 0, tzinfo=timezone.utc)  # a later *_utc: not the date
GOING_DAYS = {date(2018, 6, 2): 2, date(2018, 6, 3): 1, date(2022, 1, 10): 4}
GOING = pa.schema([("venue", pa.string()), ("issued_utc", pa.timestamp("us", tz="UTC")),
                   ("going", pa.string())])  # fmt: skip


def weather_rows() -> list[dict]:
    rows, seen = [], {y: 0 for y in WX_ROWS}
    for day, n in WX_DAYS.items():
        for h in range(n):
            i, year = seen[day.year], day.year
            seen[year] += 1
            obs = datetime(day.year, day.month, day.day, 3 + h, tzinfo=timezone.utc)
            rows.append({"jurisdiction": "jra", "station_id": "99999", "obs_utc": obs,
                         "temp_c": 10.0 + h if i < WX_TEMP[year] else None,
                         "precip_mm": 0.5 if i < WX_PRECIP[year] else None,
                         "available_utc": obs, "ingested_utc": WX_INGESTED})  # fmt: skip
    held = datetime(HOLDOUT_A.year, HOLDOUT_A.month, HOLDOUT_A.day, 4, tzinfo=timezone.utc)
    rows += [{"jurisdiction": "jra", "station_id": "99999", "obs_utc": held, "temp_c": 5.0,
              "precip_mm": 1.0, "available_utc": held, "ingested_utc": WX_INGESTED}
             for _ in range(4)]  # fmt: skip
    return rows


@pytest.fixture
def dated_world(world: Path) -> Path:
    assert not any(is_holdout_day("japan", d) for d in (*WX_DAYS, *GOING_DAYS))
    store_table("jra", "weather", jma_weather.SCHEMA, weather_rows())
    going = [{"venue": VENUE, "going": "good",
              "issued_utc": datetime(d.year, d.month, d.day, 2, k, tzinfo=timezone.utc)}
             for d, n in GOING_DAYS.items() for k in range(n)]  # fmt: skip
    store_table("jra", "going_reports", GOING, going)
    return world


def test_every_dated_table_has_its_rows_by_year(world: Path) -> None:
    audit = run_audit()
    expected = {
        "jravan/races": {2020: 15, 2021: 8},
        "jra/sectionals": {2020: 16, 2021: 4},
        "jravan/runners": {2009: 70, 2011: 67},
        "jravan/odds_timeseries": {2015: 129},
        "teamnave/teamnave_odds/TAN": {2026: 143},
        "teamnave/teamnave_odds/FUKU": {2026: 11},
        "jravan/jockeys": {},
        "jra/horses": {},
    }
    for name, rows in expected.items():
        assert dict(one(audit.tables, name).rows_by_year) == rows, name


def test_a_table_dated_by_a_utc_timestamp_has_its_span_rows_shares_and_gaps(
    dated_world: Path,
) -> None:
    audit = run_audit()
    wx = one(audit.tables, "jra/weather")
    assert not wx.withheld
    got = (wx.first_date, wx.last_date, wx.rows, dict(wx.rows_by_year))
    assert got == (WX_FIRST, WX_LAST, sum(WX_ROWS.values()), WX_ROWS), got
    shares = wx.share_by_year
    assert dict(shares["temp_c"]) == pytest.approx({y: WX_TEMP[y] / n for y, n in WX_ROWS.items()})
    assert dict(shares["precip_mm"]) == pytest.approx(
        {y: WX_PRECIP[y] / n for y, n in WX_ROWS.items()}
    )
    assert dict(shares["obs_utc"]) == pytest.approx({y: 1.0 for y in WX_ROWS})
    assert list(wx.gap_days) == [CAL_2020[2]]
    assert list(wx.columns) == jma_weather.SCHEMA.names
    # another table, another *_utc name: the rule, not the one table
    going = one(audit.tables, "jra/going_reports")
    got = (going.first_date, going.last_date, going.rows, dict(going.rows_by_year))
    assert got == (date(2018, 6, 2), date(2022, 1, 10), 7, {2018: 3, 2022: 4}), got
    assert dict(going.share_by_year["going"]) == pytest.approx({2018: 1.0, 2022: 1.0})
    # a table without race_date, race_id or a *_utc column is still a master
    horses = one(audit.tables, "jra/horses")
    assert (horses.rows, horses.first_date, horses.last_date) == (5, None, None)


def test_the_report_and_summary_show_a_timestamp_tables_span_and_years(
    dated_world: Path,
) -> None:
    audit = run_audit()
    report = entity_text(da.render_report(audit), "jra/weather")
    assert WX_FIRST.isoformat() in report and WX_LAST.isoformat() in report
    assert CAL_2020[2].isoformat() in report, "the gap day"
    lines = report.splitlines()
    for year, n in WX_ROWS.items():
        assert any(token(str(year)).search(x) and token(str(n)).search(x) for x in lines), (
            f"jra/weather: {year} with {n} rows"
        )
    for column, counts in (("temp_c", WX_TEMP), ("precip_mm", WX_PRECIP)):
        for year, k in counts.items():
            share = k / WX_ROWS[year]
            assert any(token(column).search(x) and has_share(x, share) for x in lines), (
                f"jra/weather {column}: {year} share {share}"
            )
    assert HOLDOUT_A.isoformat() not in da.render_report(audit)
    summary = entity_text(da.render_summary(audit), "jra/weather")
    assert WX_FIRST.isoformat() in summary and WX_LAST.isoformat() in summary, summary
    assert token("21").search(summary), "jra/weather: development rows"


# ------------------------------------------------------------------------------------------------
# Retired and kept tables (#1198)
#
# Contract:
# - The jra source config retires six netkeiba tables (`load_source("japan", "jra")
#   .retired_tables`, table -> reason, the store table `jra/<table>`): the five empty ones and
#   `meetings`, a full duplicate of jravan/meetings; hkjc retires none.
# - `da.KEPT_TABLES`, a mapping `<store>/<table>` -> reason (plain text), names at least the jra
#   tables kept with a live consumer: races, runners, dividends, horse_pedigree, win5. No retired
#   table is kept, so jra/meetings is not.
# - `DataAudit.unread_tables` stays every table no block reads. Each has a reason, or is
#   unexplained: an `hkjc/...` table because Hong Kong is paused, a `KEPT_TABLES` one by its
#   reason, a retired table still on disk by its retirement. `DataAudit.unexplained_tables` holds
#   the unread tables with no reason. `render_report` and `render_summary` show each reason (on a
#   line naming the table, or in the table's section), and in their flags a line naming the
#   unexplained tables and none of the explained ones.
# - Every retired table is shown as retired with its reason in both renderings, built or not; a
#   source's `expected_tables` naming a retired table never makes it missing.
# - A raw type whose `parses` tables are all retired is never in `DataAudit.unparsed`; one with a
#   kept table among them still is while none of its tables exists (Hong Kong's included).

KEPT_JRA = ("jra/races", "jra/runners", "jra/dividends", "jra/horse_pedigree", "jra/win5")
JRA_RETIRED = ("jra/horse_runs", "jra/horses", "jra/incidents", "jra/meetings",
               "jra/running_comments", "jra/sectionals")  # fmt: skip
HKJC_TABLES = ("hkjc/races", "hkjc/runners", "hkjc/sectionals")
SMALL = pa.schema([("race_id", pa.string()), ("race_date", pa.date32()), ("x", pa.string())])


def jra_retired() -> dict[str, str]:
    from horsetrack.core.config import load_source

    return {
        f"jra/{name}": reason for name, reason in load_source("japan", "jra").retired_tables.items()
    }


def small_table(name: str) -> Path:
    store, table = name.split("/", 1)
    rows = [{"race_id": race_id(d), "race_date": d, "x": "a"} for d in CAL_2020[:2]]
    return store_table(store, table, SMALL, rows)


@pytest.fixture
def bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    assert not any(is_holdout_day("japan", d) for d in CAL_2020)
    return root


def flags_section(text: str) -> list[str]:
    lines = text.splitlines()
    start = next(i for i, x in enumerate(lines) if x.strip().lower() == "## flags")
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
    return lines[start + 1 : end]


def shows_reason(text: str, name: str, reason: str) -> bool:
    """`reason` on a line naming `name`, or in `name`'s own section."""
    pattern, wanted = token(name), reason.lower()
    if any(pattern.search(x) and wanted in x.lower() for x in text.splitlines()):
        return True
    return wanted in entity_text(text, name).lower()


def test_kept_tables_name_every_jra_table_with_a_live_consumer_and_no_retired_one() -> None:
    kept = dict(da.KEPT_TABLES)
    assert set(KEPT_JRA) <= set(kept), set(KEPT_JRA) - set(kept)
    for name, reason in kept.items():
        assert re.fullmatch(r"[a-z]+/[a-z0-9_]+", name), name
        assert isinstance(reason, str) and reason.strip(), name
    assert "jra/meetings" not in kept  # a full duplicate of jravan/meetings: retired, not kept
    assert not set(kept) & set(jra_retired())
    assert set(jra_retired()) == set(JRA_RETIRED)


# store tables beyond the kept, Hong Kong and stale retired ones; blocks; the unexplained
UNREAD_CASES = {
    "nothing-read": ((), {}, {"jravan/jockeys", "jra/mystery"}),
    "a-block-reads-two": (
        (),
        {"b": a_block("b", [*KEYS, col("n", "jravan/jockeys.name"), col("g", "jra/races.x")])},
        {"jra/mystery"},
    ),
    "another-unknown": (("nar/races",), {}, {"jravan/jockeys", "jra/mystery", "nar/races"}),
}


@pytest.mark.parametrize("case", list(UNREAD_CASES))
def test_every_unread_table_has_a_reason_or_is_flagged_unexplained(bare: Path, case: str) -> None:
    extra, blocks, unexplained = UNREAD_CASES[case]
    present = (*KEPT_JRA, *HKJC_TABLES, "jra/sectionals", "jravan/jockeys", "jra/mystery", *extra)
    for name in present:
        small_table(name)
    audit = da.audit(sources=sources(), blocks=blocks)
    read = {t for b in audit.blocks for t in b.tables}
    assert set(audit.unread_tables) == {t for t in present if t not in read}
    assert set(audit.unexplained_tables) == unexplained
    assert set(audit.unexplained_tables) <= set(audit.unread_tables)


def test_only_hong_kong_kept_and_retired_tables_left_unread_is_nothing_unexplained(
    bare: Path,
) -> None:
    """The ticket's done line: tables no block reads are only Hong Kong (paused) and kept ones."""
    for name in (*KEPT_JRA, *HKJC_TABLES, "jra/sectionals", "jra/horses"):
        small_table(name)
    audit = da.audit(sources=sources(), blocks={})
    assert len(audit.unread_tables) == len(KEPT_JRA) + len(HKJC_TABLES) + 2
    assert tuple(audit.unexplained_tables) == ()


def test_the_report_and_summary_give_each_unread_tables_reason_and_flag_the_rest_apart(
    bare: Path,
) -> None:
    unexplained = ("jravan/jockeys", "jra/mystery")
    for name in (*KEPT_JRA, *HKJC_TABLES, "jra/sectionals", *unexplained):
        small_table(name)
    audit = da.audit(sources=sources(), blocks={})
    retired = jra_retired()
    explained = (*KEPT_JRA, *HKJC_TABLES, "jra/sectionals")
    for text in (da.render_report(audit), da.render_summary(audit)):
        for name in KEPT_JRA:
            assert shows_reason(text, name, da.KEPT_TABLES[name]), name
        for name in HKJC_TABLES:
            assert shows_reason(text, name, "paused"), name
        assert shows_reason(text, "jra/sectionals", "retired")
        assert shows_reason(text, "jra/sectionals", retired["jra/sectionals"])
        flags = flags_section(text)
        apart = [
            x for x in flags
            if all(token(u).search(x) for u in unexplained)
            and not any(token(e).search(x) for e in explained)
        ]  # fmt: skip
        assert apart, f"no flag line lists the unexplained tables alone: {flags}"


def test_every_retired_table_is_shown_retired_with_its_reason_built_or_not(bare: Path) -> None:
    small_table("jra/races")
    small_table("jra/horses")  # one retired table's old file still on disk
    audit = da.audit(sources=sources(), blocks={})
    retired = jra_retired()
    assert set(retired) == set(JRA_RETIRED)
    for text in (da.render_report(audit), da.render_summary(audit)):
        for name, reason in retired.items():
            assert shows_reason(text, name, "retired"), name
            assert shows_reason(text, name, reason), name


def test_a_retired_table_is_never_expected_so_never_missing(bare: Path) -> None:
    small_table("jra/runners")  # a kept table on disk: not missing either
    expecting = da.Source(
        name="netkeiba", raw=("raw/jra",), refresh="synthetic",
        parses={"results": ("jra/races", "jra/runners", "jra/meetings"),
                "sectional": ("jra/sectionals",)},
        expected_tables=("jra/sectionals", "jra/races", "jra/horses", "jra/meetings",
                         "jra/runners", "jra/win5", "jra/running_comments"),
    )  # fmt: skip
    audit = da.audit(sources=[expecting], blocks={})
    s = one(audit.sources, "netkeiba")
    assert tuple(s.missing_tables) == ("jra/races", "jra/win5")
    assert tuple(audit.missing_tables) == ("jra/races", "jra/win5")


def test_a_raw_type_parsed_only_into_retired_tables_is_not_unparsed(bare: Path) -> None:
    for kind in ("sectional", "corunning", "horse", "results", "fixture", "pedigree_card"):
        touch(bare / "raw" / "jra" / kind / "2020" / f"{kind}-1.html.gz")
    for kind in ("sectional", "results"):
        touch(bare / "raw" / "hkjc" / kind / "2019" / f"{kind}-1.html")
    audit = da.audit(blocks={})
    unparsed = set(audit.unparsed)
    # fixture feeds only jra/meetings, retired with the other netkeiba tables
    retired = {"netkeiba/sectional", "netkeiba/corunning", "netkeiba/horse", "netkeiba/fixture"}
    assert not retired & unparsed
    # kept tables not built yet: still flagged; Hong Kong is paused, not retired
    assert {"netkeiba/results", "netkeiba/pedigree_card"} <= unparsed
    assert {"hktrack/sectional", "hktrack/results"} <= unparsed


def test_a_raw_type_with_one_kept_table_among_retired_ones_is_still_unparsed(bare: Path) -> None:
    for kind in ("gone", "mixed", "only_sectionals"):
        touch(bare / "raw" / "nk" / kind / "a.html")
    nk = da.Source(
        name="nk", raw=("raw/nk",), refresh="synthetic",
        parses={"gone": ("jra/horses", "jra/horse_runs"), "mixed": ("jra/horses", "jra/races"),
                "only_sectionals": ("jra/sectionals",)},
    )  # fmt: skip
    unparsed = set(da.audit(sources=[nk], blocks={}).unparsed)
    assert "nk/mixed" in unparsed
    assert not {"nk/gone", "nk/only_sectionals"} & unparsed
    small_table("jra/races")  # the kept table built: nothing of nk's is unparsed
    assert not {"nk/gone", "nk/mixed", "nk/only_sectionals"} & set(
        da.audit(sources=[nk], blocks={}).unparsed
    )
