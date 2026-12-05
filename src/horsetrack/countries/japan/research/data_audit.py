"""`horsetrack japan data-audit [--write-doc]`: what data we hold, source by source, table by table
and frame block by frame block, and where it stops (ticket #1187).

- Sources (`SOURCES`, each a `Source`): the folders under `$HORSETRACK_DATA_DIR` holding what was
  pulled, the refresh mechanism in words and `parses`, the store tables each raw file type is
  parsed into. A raw file type is an immediate subfolder of a raw folder holding at least one file
  (at any depth; `types` narrows the subfolders when two sources share a folder). Raw files are
  listed and stat'ed, never opened.
- Tables: every store table under `processed/<store>/` except the frame's `japan` folder: a file
  `<table>.parquet`, a folder of day files `<table>/<YYYY-MM-DD>.parquet` or a folder of kind
  folders of year files `<table>/<KIND>/<YYYY>.parquet` (one table per kind). Each is read
  column-scoped a row group (or a day file) at a time: the day keys (`race_date`, else the day of
  `race_id`, else the local day of the first timestamp column named `*_utc`, else none: a master)
  and `race_id` are read, and the non-null counts come from the footer statistics when a row group
  holds development rows of one year only, else from one column at a time.
- Holdout days (`is_holdout_day(country, d)`, `hongkong` for the hkjc store) are counted only: a
  day file of a holdout day is never opened (its name decides), a row group whose `race_date` (or
  `*_utc`) statistics name one holdout day is skipped unread, a mixed row group's holdout rows are
  dropped by their day key before anything is counted, and `LockedHoldout.open` is never called.
- Frame blocks: `registry()` (looked up at call time), each block's built year files and their
  footers' rows, and the store tables its columns name (`<store>/<table>` in a `Column.source`;
  `jrdb/...` and `jma/...` name the jra store's tables, where those sources are kept).
- Flags: tables no block reads, blocks declared but not built, raw types (and sources) with no
  store table parsed from them, and the raw types and store tables a source's refresh should
  leave (`expected_types`, `expected_tables`) that are not there.
- Retired and kept tables (#1198): the jra store tables the jra source retired
  (`load_source("japan", "jra").retired_tables`, shown as `jra/<table>`) are listed as retired
  with their reason, built or not; they are never expected (so never missing), and a raw type
  parsed only into retired tables is not "pulled but not parsed". Every table no block reads gets
  its reason: retired, kept (`KEPT_TABLES`, `<store>/<table>` -> why it stays), or Hong Kong
  paused (the hkjc store); the rest are `DataAudit.unexplained_tables`, flagged on a line of
  their own.

`render_report` is the private view with every figure (JRA-VAN, JRDB and Team-Nave ones too),
written to `reports_dir() / REPORT_NAME` through `write_report`; `render_summary` is the public
view (`DOC_PATH`), every licensed table, source and block shown as withheld with no figure (D21).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, NoReturn

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.config import load_source
from horsetrack.core.eval.holdout import HoldoutConfigError, is_holdout_day
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_withheld, write_report
from horsetrack.countries.japan.frame import spec
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.jravan.races import FORM_RACES
from horsetrack.countries.japan.jravan.runners import FORM_RUNNERS
from horsetrack.countries.japan.jrdb.backfill import FAMILIES as JRDB_FAMILIES
from horsetrack.countries.japan.teamnave import gaps as tn_gaps
from horsetrack.countries.japan.teamnave.tables import BUILT_KINDS as TEAMNAVE_KINDS

DOC_PATH = env.repo_root() / "docs" / "data-audit.md"
REPORT_NAME = "data-audit.md"
FRAME_STORE = "japan"  # processed/japan holds the frame, not store tables
CALENDAR_TABLE = "jravan/races"
DATE_COLUMN, RACE_ID = "race_date", "race_id"
COUNTRY = "japan"
COUNTRY_OF_STORE = {"hkjc": "hongkong"}
# a `*_utc` timestamp's day is its local day (race days are local dates; neither keeps DST)
UTC_OFFSET_H = {"japan": 9, "hongkong": 8}
# a block's `<source>/<table>` naming a source kept in another store: the jra store holds the JRDB
# tables and the JMA weather
STORE_OF = {"jrdb": "jra", "jma": "jra"}
WITHHELD = "withheld (D21)"

_DAY_FILE = re.compile(r"(\d{4}-\d{2}-\d{2})\.parquet")
_YEAR_FILE = re.compile(r"(\d{4})\.parquet")
_RACE_ID_DAY = r"^[^:]*:(?P<day>\d{4}-\d{2}-\d{2}):"
_TABLE_REF = re.compile(r"(?<![\w/.])([a-z][a-z0-9_]*)/([A-Za-z][A-Za-z0-9_]*)(?![\w/])")


@dataclass(frozen=True)
class Source:
    """A source: `raw`, data-dir-relative folders of what was pulled; `refresh`, how it is
    refreshed; `parses`, `{raw file type: (store table, ...)}`; `types`, the only subfolders of
    `raw` that are this source's (empty: every one); `expected_types` and `expected_tables`, the
    raw file types and store tables its refresh should leave (flagged when absent)."""

    name: str
    raw: tuple[str, ...]
    refresh: str
    parses: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    types: tuple[str, ...] = ()
    expected_types: tuple[str, ...] = ()
    expected_tables: tuple[str, ...] = ()


_JRAVAN_TABLES = tuple(
    f"jravan/{t}"
    for t in (
        "breeders", "breeding_horses", "career_counts", "course_notes", "dividends",
        "exclusions", "final_odds", FORM_RACES, FORM_RUNNERS, "horse_extras",
        "horse_pedigree", "horse_runs", "horses", "jockeys", "lineages", "meetings",
        "mining_prediction_versions", "mining_predictions", "owners", "pool_votes", "produce",
        "race_extras", "races", "runner_extras", "runners", "sales", "schedule",
        "special_registrations", "trainers", "workouts",
    )
)  # fmt: skip
_RESULTS = ("races", "runners", "dividends", "incidents", "meetings")
_JRDB_PRE = ("jra/jrdb_pre_race",)

SOURCES: tuple[Source, ...] = (
    Source(
        name="jra",
        raw=("raw/jra", "vm/htb-vm/raw/jra", "odds_snapshots", "vm/htb-vm/odds_snapshots"),
        refresh=(
            "the odds logger on race days (LaunchAgent horsetrack.japan.logger, `horsetrack japan "
            "launchd`; `log-day`), the VM's copy pulled by `horsetrack japan pull-vm` (LaunchAgent "
            "horsetrack.pull-vm.<host>), the day files built by `horsetrack japan compact`"
        ),
        parses={"jra": ("jra/odds_timeseries",), "official_odds": ("jra/odds_timeseries",)},
        types=(
            "jra",
            "official_odds",
            "official_menu",
            "official_racelist",
            "official_card_racelist",
            "official_results_racelist",
            "probe_228",
        ),
    ),
    Source(
        name="jravan",
        raw=("raw/jravan", "interim/jravan"),
        refresh=(
            "JV-Link stored and time-series exports on the Windows VM, shipped by hand over SSH "
            "into raw/jravan/_incoming; `horsetrack japan jravan dump` into interim records, then "
            "the per-table commands (`jravan races`, `runners`, `timeseries`, ...)"
        ),
        parses={
            "stored": _JRAVAN_TABLES,
            "stored_shift": _JRAVAN_TABLES,
            "records": _JRAVAN_TABLES,
            "timeseries": ("jravan/odds_timeseries",),
        },
    ),
    Source(
        name="jrdb",
        raw=("raw/jrdb",),
        refresh=(
            "nightly LaunchAgent horsetrack.japan.jrdb-fetch (`horsetrack japan jrdb fetch`), "
            "`jrdb backfill` by hand, the tables by `jrdb build`"
        ),
        parses={
            **{family: _JRDB_PRE for family in ("KYI", "CYB", "JOA", "TYB", "KKA")},
            "OZ": (*_JRDB_PRE, "jra/jrdb_quinella_odds"),
            "OW": ("jra/jrdb_wide_odds",),
            "OU": ("jra/jrdb_exacta_odds",),
            "SED": ("jra/jrdb_post_race",),
            "SKB": ("jra/jrdb_post_race",),
            "BAC": ("jra/jrdb_races",),
            "KAB": ("jra/jrdb_meetings",),
            "CHA": ("jra/jrdb_workouts",),
            "UKC": ("jra/jrdb_horse_pedigree",),
        },
        expected_types=JRDB_FAMILIES,  # every family `jrdb backfill` pulls
    ),
    Source(
        name="teamnave",
        raw=("raw/teamnave",),
        refresh=(
            "LaunchAgent horsetrack.japan.teamnave-fetch (`horsetrack japan teamnave "
            "install-agent`): `teamnave fetch --days new` and `teamnave build` twice a day"
        ),
        parses={"odds": ("teamnave/teamnave_odds",)},
        expected_tables=tuple(f"teamnave/teamnave_odds/{kind}" for kind in TEAMNAVE_KINDS),
    ),
    Source(
        name="netkeiba",
        raw=("raw/jra",),
        refresh=(
            "netkeiba pages through `horsetrack scrape` (core.ingest), the store by `horsetrack "
            "store build`; the pages before 2026-11-24 came with the HKTrack port"
        ),
        parses={
            "fixture": ("jra/meetings",),
            "results": tuple(f"jra/{t}" for t in _RESULTS),
            "sectional": ("jra/sectionals",),
            "corunning": ("jra/running_comments",),
            "horse": ("jra/horses", "jra/horse_runs"),
            "pedigree_card": ("jra/horse_pedigree",),
            "win5_year": ("jra/win5",),
            "win5_day": ("jra/win5",),
        },
        types=(
            "fixture",
            "racelist",
            "results",
            "result_live",
            "racecard",
            "pedigree_card",
            "sectional",
            "corunning",
            "horse",
            "win5_year",
            "win5_day",
            "win5_probe",
        ),
    ),
    Source(
        name="nar",
        raw=("raw/nar",),
        refresh="the NAR capture from nar.netkeiba.com (`countries/japan/nar`), run by hand",
        parses={},
    ),
    Source(
        name="jma",
        raw=("raw/jma",),
        refresh="`horsetrack japan weather fetch` by hand, then `horsetrack japan weather build`",
        parses={"amedas_hourly": ("jra/weather",)},
    ),
    Source(
        name="hktrack",
        raw=("raw/hkjc", "odds_snapshots"),
        refresh=(
            "none: the one-off port of HKTrack's data dir on 2026-11-24 (PORTED.json); Hong Kong "
            "is paused, its store rebuilt by `horsetrack store build`"
        ),
        parses={
            "fixture": ("hkjc/meetings",),
            "results": tuple(f"hkjc/{t}" for t in _RESULTS),
            "sectional": ("hkjc/sectionals",),
            "corunning": ("hkjc/running_comments",),
            "horse": ("hkjc/horses", "hkjc/horse_runs"),
        },
        types=(
            "corunning",
            "entries",
            "fixture",
            "horse",
            "racecard",
            "results",
            "sectional",
            "hkjc",
        ),
    ),
)

# Store tables no frame block reads that stay, and why (#1198): plain text, no figure (the public
# summary shows them). Retired tables come from the jra source config (`retired_tables`).
KEPT_TABLES: dict[str, str] = {
    "jra/races": (
        "read by bets/settle.py, the jrdb build join (jrdb/join.py, jrdb/tables.py) and many "
        "studies; under D21 the only results source whose figures may be public"
    ),
    "jra/runners": (
        "read by bets/settle.py, the jrdb build join (jrdb/join.py, jrdb/tables.py) and many "
        "studies; under D21 the only results source whose figures may be public"
    ),
    "jra/dividends": (
        "read by bets/settle.py, logger/compact.py and the studies; under D21 the only "
        "dividends whose figures may be public"
    ),
    "jra/meetings": (
        "built with races from the same results and fixture pages by the same store build; no "
        "module reads it today, it is the races' meeting calendar and costs nothing to keep"
    ),
    "jra/horse_pedigree": (
        "the jrdb build merges JRDB UKC over it into jrdb_horse_pedigree, and the lineage study "
        "reads it"
    ),
    "jra/win5": "the WIN5 history; JRA-VAN dividends carry no WIN5",
    "jravan/horse_runs": (
        "built by `jravan horse-runs` from the jravan races and runners; the frame's runs block "
        "reads those tables and the form tables directly, so no module reads it today"
    ),
    "jravan/meetings": "the race days `jrdb backfill` fetches (jrdb/backfill.py)",
    "jravan/mining_prediction_versions": (
        "every version of the JRA-VAN mining predictions, read by the debut mining study (the "
        "owner's rule C, jravan.mining.mining_at)"
    ),
    "jravan/workouts": (
        "read by the debut and layoff mining studies and the debut members; its frame block is "
        "being built in #1197"
    ),
}
HONG_KONG_STORE = "hkjc"
PAUSED = "Hong Kong is paused: kept as ported, read by no block until it resumes"


def retired_tables() -> dict[str, str]:
    """The store tables the jra source retired (`retired_tables` in config/jra.yaml), as
    `jra/<table>` -> why."""
    return {f"jra/{name}": why for name, why in load_source(COUNTRY, "jra").retired_tables.items()}


# ------------------------------------------------------------------------------------------------
# The audit's records


@dataclass(frozen=True)
class TableAudit:
    name: str
    withheld: bool
    layout: str  # "file", "day files" or "kind year files"
    files: int
    rows: int
    first_date: date | None
    last_date: date | None
    race_days_by_year: dict[int, int]
    races_by_year: dict[int, int]
    columns: tuple[str, ...]
    share_by_year: dict[str, dict[int | None, float]]  # None: every row of a table without days
    gap_days: tuple[date, ...]
    holdout_days: int
    last_modified: datetime | None
    blocks: tuple[str, ...]
    rows_by_year: dict[int, int] = field(default_factory=dict)  # {} for a master
    dated_by: str | None = None  # race_date, race_id, the file name, a `*_utc` column; None


@dataclass(frozen=True)
class BlockAudit:
    name: str
    panel: str
    rule: str
    sources: tuple[str, ...]
    built_years: tuple[int, ...]
    rows_by_year: dict[int, int]
    tables: tuple[str, ...]
    withheld: bool


@dataclass(frozen=True)
class SourceAudit:
    name: str
    refresh: str
    raw: tuple[str, ...]
    raw_types: tuple[str, ...]
    files_by_type: dict[str, int]
    raw_files: int
    last_run: datetime | None
    tables: tuple[str, ...]
    blocks: tuple[str, ...]
    parses: dict[str, tuple[str, ...]]
    withheld: bool
    missing_types: tuple[str, ...] = ()  # expected raw types with no file, in declared order
    missing_tables: tuple[str, ...] = ()  # expected store tables not found, in declared order


@dataclass(frozen=True)
class DataAudit:
    tables: tuple[TableAudit, ...]
    blocks: tuple[BlockAudit, ...]
    sources: tuple[SourceAudit, ...]
    unread_tables: tuple[str, ...]
    unbuilt_blocks: tuple[str, ...]
    unparsed: tuple[str, ...]
    calendar: tuple[date, ...] = ()
    missing_types: tuple[str, ...] = ()  # `<source>/<type>`
    missing_tables: tuple[str, ...] = ()
    unexplained_tables: tuple[str, ...] = ()  # unread, and neither retired, kept nor Hong Kong
    retired_tables: Mapping[str, str] = field(default_factory=dict)  # `jra/<table>` -> why


# ------------------------------------------------------------------------------------------------
# Tables


@dataclass
class _Found:
    name: str
    store: str
    layout: str
    files: list[Path]
    days: dict[Path, date] = field(default_factory=dict)  # a day file's day


@dataclass
class _Tally:
    country: str
    columns: list[str] = field(default_factory=list)
    rows: int = 0
    totals: dict[int | None, int] = field(default_factory=lambda: defaultdict(int))
    nonnull: dict[str, dict[int | None, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    days: set[date] = field(default_factory=set)
    races: dict[int, set[str]] = field(default_factory=lambda: defaultdict(set))
    holdout: set[date] = field(default_factory=set)
    dated_by: str | None = None
    _held: dict[date, bool] = field(default_factory=dict)

    @property
    def offset_h(self) -> int:
        return UTC_OFFSET_H.get(self.country, 0)

    def add_columns(self, names: Iterable[str]) -> None:
        self.columns += [n for n in names if n not in self.columns]

    def held(self, day: date) -> bool:
        if day not in self._held:
            try:
                self._held[day] = is_holdout_day(self.country, day)
            except HoldoutConfigError:
                if self.country == COUNTRY:  # Japan's holdout must be readable: refuse
                    raise
                self._held[day] = False  # a paused country with no holdout start yet (hongkong)
        return self._held[day]


def _discover() -> list[_Found]:
    root = paths.data_dir() / "processed"
    found: list[_Found] = []
    if not root.is_dir():
        return found
    for store_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != FRAME_STORE):
        store = store_dir.name
        for entry in sorted(store_dir.iterdir()):
            if entry.is_file() and entry.suffix == ".parquet":
                found.append(_Found(f"{store}/{entry.stem}", store, "file", [entry]))
            elif entry.is_dir():
                days = {}
                for f in sorted(entry.iterdir()):
                    m = _DAY_FILE.fullmatch(f.name)
                    if m and f.is_file():
                        try:
                            days[f] = date.fromisoformat(m.group(1))
                        except ValueError:
                            continue
                if days:
                    name = f"{store}/{entry.name}"
                    found.append(_Found(name, store, "day files", list(days), days))
                    continue
                for kind in sorted(p for p in entry.iterdir() if p.is_dir()):
                    years = sorted(
                        f for f in kind.iterdir() if f.is_file() and _YEAR_FILE.fullmatch(f.name)
                    )
                    if years:
                        name = f"{store}/{entry.name}/{kind.name}"
                        found.append(_Found(name, store, "kind year files", years))
    return found


def _flat_leaves(pf: pq.ParquetFile) -> dict[str, int]:
    """Top-level column name -> its leaf's index, for the columns that are not nested."""
    schema = pf.schema_arrow
    flat = {f.name for f in schema if not pa.types.is_nested(f.type)}
    md = pf.metadata
    return {
        md.schema.column(i).path: i
        for i in range(md.num_columns)
        if md.schema.column(i).path in flat
    }


def _stat_nonnull(md: pq.FileMetaData, rg: int, leaves: Mapping[str, int]) -> dict[str, int]:
    """Column -> non-null count of row group `rg` from its footer statistics, where they hold
    a null count."""
    group = md.row_group(rg)
    out = {}
    for name, i in leaves.items():
        stats = group.column(i).statistics
        if stats is not None and stats.has_null_count:
            out[name] = group.num_rows - stats.null_count
    return out


def _utc_key(schema: pa.Schema) -> str | None:
    """The first timestamp column named `*_utc`, in schema order."""
    return next(
        (f.name for f in schema if f.name.endswith("_utc") and pa.types.is_timestamp(f.type)), None
    )


def _local_day(value: datetime, offset_h: int) -> date:
    stamp = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone(timedelta(hours=offset_h))).date()


def _day_stats(
    md: pq.FileMetaData, rg: int, leaf: int | None, offset_h: int | None = None
) -> tuple[date | None, date | None]:
    """A row group's first and last day from its footer; `offset_h` given: a UTC timestamp's."""
    if leaf is None:
        return None, None
    stats = md.row_group(rg).column(leaf).statistics
    if stats is None or not stats.has_min_max:
        return None, None
    lo, hi = stats.min, stats.max
    if offset_h is not None:
        if not isinstance(lo, datetime) or not isinstance(hi, datetime):
            return None, None
        return _local_day(lo, offset_h), _local_day(hi, offset_h)
    lo = lo.date() if isinstance(lo, datetime) else lo
    hi = hi.date() if isinstance(hi, datetime) else hi
    if not isinstance(lo, date) or not isinstance(hi, date):
        return None, None
    return lo, hi


_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def _utc_days(column: pa.ChunkedArray, offset_h: int) -> pa.Array:
    """A UTC timestamp column's local days (a fixed offset: no DST in either country)."""
    per_second = _PER_SECOND[column.type.unit]
    ticks = pc.add(pc.cast(column, pa.int64()), offset_h * 3600 * per_second)
    days = pc.floor(pc.divide(pc.cast(ticks, pa.float64()), 86400.0 * per_second))
    return pc.cast(pc.cast(days, pa.int32()), pa.date32()).combine_chunks()


def _days_of(
    keys: pa.Table, by_date: bool, stamp: str | None = None, offset_h: int = 0
) -> pa.Array:
    if stamp is not None:
        return _utc_days(keys.column(stamp), offset_h)
    if by_date:
        column = keys.column(DATE_COLUMN)
        if pa.types.is_timestamp(column.type):
            column = pc.cast(column, pa.date32())
        return column.combine_chunks()
    days = pc.struct_field(pc.extract_regex(keys.column(RACE_ID), _RACE_ID_DAY), [0])
    stamps = pc.strptime(days, format="%Y-%m-%d", unit="s", error_is_null=True)
    return pc.cast(stamps, pa.date32()).combine_chunks()


def _count(values: pa.Array | pa.ChunkedArray) -> int:
    return int(pc.sum(values).as_py() or 0)


def _scan_file(path: Path, tally: _Tally) -> None:
    """One Parquet file of a table, a row group at a time, holdout rows dropped by their day."""
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    tally.add_columns(names)
    md, leaves = pf.metadata, _flat_leaves(pf)
    by_date, has_id = DATE_COLUMN in names, RACE_ID in names
    stamp = None if by_date or has_id else _utc_key(pf.schema_arrow)
    day_key = DATE_COLUMN if by_date else stamp
    if tally.dated_by is None:
        tally.dated_by = DATE_COLUMN if by_date else RACE_ID if has_id else stamp
    for rg in range(md.num_row_groups):
        n = md.row_group(rg).num_rows
        if n == 0:
            continue
        if not by_date and not has_id and stamp is None:  # a master: every row
            tally.rows += n
            tally.totals[None] += n
            stats = _stat_nonnull(md, rg, leaves)
            for name in names:
                if name not in stats:
                    column = pf.read_row_group(rg, columns=[name]).column(0)
                    stats[name] = _count(pc.is_valid(column))
                tally.nonnull[name][None] += stats[name]
            continue
        offset = tally.offset_h if stamp else None
        lo, hi = _day_stats(md, rg, leaves.get(day_key) if day_key else None, offset)
        if lo is not None and lo == hi and tally.held(lo):
            tally.holdout.add(lo)  # one holdout day: skipped unread
            continue
        wanted = [c for c in (DATE_COLUMN, RACE_ID) if c in names] + ([stamp] if stamp else [])
        keys = pf.read_row_group(rg, columns=wanted)
        days = _days_of(keys, by_date, stamp, tally.offset_h)
        unique = [d for d in pc.unique(days).to_pylist() if d is not None]
        held = sorted(d for d in unique if tally.held(d))
        tally.holdout.update(held)
        if held:
            dev = pc.invert(pc.is_in(days, value_set=pa.array(held, pa.date32())))
        else:
            dev = pa.array([True] * len(days))
        kept = _count(dev)
        if kept == 0:
            continue
        tally.rows += kept
        years = pc.year(days)
        masks = {}
        for year in sorted({d.year for d in unique if d not in held}):
            mask = pc.fill_null(pc.and_(dev, pc.equal(years, year)), False)
            masks[year] = mask
            tally.totals[year] += _count(mask)
            tally.days.update(pc.unique(pc.filter(days, mask)).to_pylist())
            if has_id:
                race_ids = pc.unique(pc.filter(keys.column(RACE_ID), mask)).to_pylist()
                tally.races[year].update(r for r in race_ids if r is not None)
        pure = not held and days.null_count == 0 and len(masks) == 1
        stats = _stat_nonnull(md, rg, leaves) if pure else {}
        for name in names:
            if name in stats:
                tally.nonnull[name][next(iter(masks))] += stats[name]
                continue
            if name in keys.column_names:
                column = keys.column(name)
            else:
                column = pf.read_row_group(rg, columns=[name]).column(0)
            valid = pc.is_valid(column)
            for year, mask in masks.items():
                tally.nonnull[name][year] += _count(pc.and_(valid, mask))


def _scan_day_file(path: Path, day: date, tally: _Tally) -> None:
    """One development day file: rows and non-null counts from its footer, races from race_id."""
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    tally.add_columns(names)
    md, leaves = pf.metadata, _flat_leaves(pf)
    if md.num_rows == 0:
        return
    year = day.year
    tally.rows += md.num_rows
    tally.totals[year] += md.num_rows
    tally.days.add(day)
    for rg in range(md.num_row_groups):
        stats = _stat_nonnull(md, rg, leaves)
        for name in names:
            if name not in stats:
                stats[name] = _count(pc.is_valid(pf.read_row_group(rg, columns=[name]).column(0)))
            tally.nonnull[name][year] += stats[name]
    if RACE_ID in names:
        race_ids = pc.unique(pf.read(columns=[RACE_ID]).column(0)).to_pylist()
        tally.races[year].update(r for r in race_ids if r is not None)


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)


def _audit_table(found: _Found) -> tuple[TableAudit, set[date]]:
    tally = _Tally(COUNTRY_OF_STORE.get(found.store, COUNTRY))
    if found.layout == "day files":
        tally.dated_by = "the file name"
        for path, day in found.days.items():
            if tally.held(day):
                tally.holdout.add(day)  # counted by its name, never opened
                continue
            _scan_day_file(path, day, tally)
    else:
        for path in found.files:
            _scan_file(path, tally)
    store, _, rest = found.name.partition("/")
    shares = {
        name: {
            year: tally.nonnull[name][year] / total
            for year, total in sorted(tally.totals.items(), key=lambda kv: (kv[0] is None, kv[0]))
            if total
        }
        for name in tally.columns
    }
    days = tally.days
    table = TableAudit(
        name=found.name,
        withheld=is_withheld((store, rest.split("/")[0])),
        layout=found.layout,
        files=len(found.files),
        rows=tally.rows,
        first_date=min(days) if days else None,
        last_date=max(days) if days else None,
        race_days_by_year=_by_year(days),
        races_by_year={y: len(r) for y, r in sorted(tally.races.items()) if r},
        columns=tuple(tally.columns),
        share_by_year=shares,
        gap_days=(),
        holdout_days=len(tally.holdout),
        last_modified=max((_mtime(p) for p in found.files), default=None),
        blocks=(),
        rows_by_year=dict(sorted((y, n) for y, n in tally.totals.items() if y is not None and n)),
        dated_by=tally.dated_by,
    )
    return table, days


def _by_year(days: Iterable[date]) -> dict[int, int]:
    out: dict[int, int] = defaultdict(int)
    for d in days:
        out[d.year] += 1
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------
# Blocks


def _block_refs(block: spec.Block, stores: set[str]) -> tuple[str, ...]:
    refs: list[str] = []
    for column in block.columns():
        for store, table in _TABLE_REF.findall(column.source or ""):
            ref = f"{store}/{table}"
            if (store in stores or store in STORE_OF) and ref not in refs:
                refs.append(ref)
    return tuple(refs)


def _reads(ref: str, table: str) -> bool:
    """Whether a block naming `ref` reads the store table `table` (a kind table of it too)."""
    store, _, rest = ref.partition("/")
    names = {ref} | ({f"{STORE_OF[store]}/{rest}"} if store in STORE_OF else set())
    return any(table == n or table.startswith(n + "/") for n in names)


def _audit_block(block: spec.Block, stores: set[str], frame: Path) -> BlockAudit:
    folder = frame / block.panel / block.name
    rows: dict[int, int] = {}
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            m = _YEAR_FILE.fullmatch(f.name)
            if m and f.is_file():
                rows[int(m.group(1))] = pq.ParquetFile(f).metadata.num_rows
    refs = _block_refs(block, stores)
    return BlockAudit(
        name=block.name,
        panel=block.panel,
        rule=block.rule,
        sources=tuple(block.sources),
        built_years=tuple(rows),
        rows_by_year=rows,
        tables=refs,
        withheld=is_withheld(refs) or is_withheld(tuple(block.sources)),
    )


# ------------------------------------------------------------------------------------------------
# Sources


def _walk(folder: Path) -> tuple[int, float | None]:
    """Files under `folder` (any depth) and their latest mtime: listed and stat'ed, never opened."""
    n, latest, stack = 0, None, [folder]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for e in entries:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    elif e.is_file(follow_symlinks=False):
                        n += 1
                        m = e.stat(follow_symlinks=False).st_mtime
                        latest = m if latest is None else max(latest, m)
        except OSError:
            continue
    return n, latest


def _audit_source(
    source: Source,
    tables: list[TableAudit],
    blocks_of: Callable[[str], tuple[str, ...]],
    retired: Mapping[str, str],
) -> SourceAudit:
    root = paths.data_dir()
    files_by_type: dict[str, int] = defaultdict(int)
    total, latest = 0, None
    for rel in source.raw:
        folder = root / rel
        if not folder.is_dir():
            continue
        with os.scandir(folder) as entries:
            items = sorted(entries, key=lambda e: e.name)
        for e in items:
            if e.is_dir(follow_symlinks=False):
                if source.types and e.name not in source.types:
                    continue
                n, m = _walk(Path(e.path))
                if n:
                    files_by_type[e.name] += n
            elif e.is_file(follow_symlinks=False) and not source.types:
                n, m = 1, e.stat(follow_symlinks=False).st_mtime
            else:
                continue
            total += n
            if m is not None:
                latest = m if latest is None else max(latest, m)
    named = {t for ts in source.parses.values() for t in ts}
    own = [t for t in tables if any(t.name == n or t.name.startswith(n + "/") for n in named)]
    stamps = [t.last_modified for t in own if t.last_modified is not None]
    if latest is not None:
        stamps.append(datetime.fromtimestamp(latest, timezone.utc))
    blocks = tuple(dict.fromkeys(b for t in own for b in blocks_of(t.name)))
    found = {t.name for t in tables}
    return SourceAudit(
        name=source.name,
        refresh=source.refresh,
        raw=tuple(source.raw),
        raw_types=tuple(sorted(files_by_type)),
        files_by_type=dict(sorted(files_by_type.items())),
        raw_files=total,
        last_run=max(stamps, default=None),
        tables=tuple(t.name for t in own),
        blocks=blocks,
        parses={k: tuple(v) for k, v in source.parses.items()},
        withheld=is_withheld((source.name,)) or any(t.withheld for t in own),
        missing_types=tuple(k for k in source.expected_types if k not in files_by_type),
        missing_tables=tuple(
            t for t in source.expected_tables if t not in found and t not in retired
        ),
    )


def _retired_only(source: SourceAudit, kind: str, retired: Mapping[str, str]) -> bool:
    """`kind` is parsed only into retired tables."""
    named = source.parses.get(kind, ())
    return bool(named) and all(n in retired for n in named)


def _reason(name: str, retired: Mapping[str, str]) -> str | None:
    """Why a table no block reads stays, or None (unexplained)."""
    if name in retired:
        return f"retired: {retired[name]}"
    if name in KEPT_TABLES:
        return f"kept: {KEPT_TABLES[name]}"
    if name.split("/")[0] == HONG_KONG_STORE:
        return PAUSED
    return None


def _parsed_into(source: SourceAudit, kind: str, tables: Iterable[str]) -> list[str]:
    named = source.parses.get(kind, ())
    return [t for t in tables if any(t == n or t.startswith(n + "/") for n in named)]


# ------------------------------------------------------------------------------------------------
# The audit


def audit(
    *, sources: Iterable[Source] | None = None, blocks: Mapping[str, spec.Block] | None = None
) -> DataAudit:
    """Every store table, frame block and source under `$HORSETRACK_DATA_DIR`, with the flags."""
    sources = tuple(SOURCES if sources is None else sources)
    blocks = dict(registry() if blocks is None else blocks)
    found = _discover()
    stores = {f.store for f in found}
    frame = spec.frame_dir()
    block_audits = tuple(_audit_block(b, stores, frame) for b in blocks.values())

    def blocks_of(table: str) -> tuple[str, ...]:
        return tuple(b.name for b in block_audits if any(_reads(r, table) for r in b.tables))

    audited = [_audit_table(f) for f in found]
    calendar = sorted(next((days for t, days in audited if t.name == CALENDAR_TABLE), set()))
    tables = []
    for t, days in audited:
        gaps: tuple[date, ...] = ()
        country = COUNTRY_OF_STORE.get(t.name.split("/")[0], COUNTRY)
        if t.first_date is not None and t.last_date is not None and country == COUNTRY:
            gaps = tuple(d for d in calendar if t.first_date <= d <= t.last_date and d not in days)
        tables.append(replace(t, gap_days=gaps, blocks=blocks_of(t.name)))
    retired = retired_tables()
    source_audits = tuple(_audit_source(s, tables, blocks_of, retired) for s in sources)
    names = [t.name for t in tables]
    unparsed: list[str] = []
    for s in source_audits:
        for kind in s.raw_types:
            if not _retired_only(s, kind, retired) and not _parsed_into(s, kind, names):
                unparsed.append(f"{s.name}/{kind}")
        if s.raw_files and not s.tables:
            unparsed.append(s.name)
    unread = tuple(t.name for t in tables if not t.blocks)
    return DataAudit(
        tables=tuple(tables),
        blocks=block_audits,
        sources=source_audits,
        unread_tables=unread,
        unexplained_tables=tuple(t for t in unread if _reason(t, retired) is None),
        retired_tables=retired,
        unbuilt_blocks=tuple(b.name for b in block_audits if not b.built_years),
        unparsed=tuple(unparsed),
        calendar=tuple(calendar),
        missing_types=tuple(f"{s.name}/{k}" for s in source_audits for k in s.missing_types),
        missing_tables=tuple(t for s in source_audits for t in s.missing_tables),
    )


# ------------------------------------------------------------------------------------------------
# Rendering


def _iso(d: date | None) -> str:
    return d.isoformat() if d is not None else "none"


def _when(t: datetime | None) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if t else "never"


def _names(items: Iterable[str]) -> str:
    items = list(items)
    return ", ".join(items) if items else "none"


def _runs(days: Iterable[date], calendar: tuple[date, ...]) -> list[str]:
    """Gap days as runs of consecutive calendar race days."""
    index = {d: i for i, d in enumerate(calendar)}
    runs: list[list[date]] = []
    for d in days:
        if runs and d in index and index.get(runs[-1][-1], -2) + 1 == index[d]:
            runs[-1].append(d)
        else:
            runs.append([d])
    return [
        r[0].isoformat()
        if len(r) == 1
        else f"{r[0].isoformat()} to {r[-1].isoformat()} ({len(r)} race days)"
        for r in runs
    ]


def _share(value: float) -> str:
    return f"{value:.2f}"


def _flags(a: DataAudit, public: bool = False) -> list[str]:
    """The flags; `public`: a withheld source's missing types and tables left out (D21)."""
    shown = [s for s in a.sources if not (public and s.withheld)]
    types = [f"{s.name}/{k}" for s in shown for k in s.missing_types]
    tables = [t for s in shown for t in s.missing_tables]
    note = " (licensed sources' withheld)" if len(shown) < len(a.sources) else ""
    return [
        "## Flags",
        "",
        f"- Store tables no frame block reads ({len(a.unread_tables)} of {len(a.tables)}): "
        f"{_names(a.unread_tables)}",
        f"- Tables no block reads with no reason (not retired, kept or Hong Kong) "
        f"({len(a.unexplained_tables)}): {_names(a.unexplained_tables)}",
        f"- Frame blocks declared but not built ({len(a.unbuilt_blocks)} of {len(a.blocks)}): "
        f"{_names(a.unbuilt_blocks)}",
        f"- Sources pulled but not parsed ({len(a.unparsed)}): {_names(a.unparsed)}",
        f"- Raw types expected but missing{note} ({len(types)}): {_names(types)}",
        f"- Store tables expected but missing{note} ({len(tables)}): {_names(tables)}",
        "",
    ]


def _reasons(a: DataAudit) -> list[str]:
    """Why each table no block reads stays (retired, kept, Hong Kong paused, or no reason), then
    the retired tables not on disk. Plain text, no figure: both views show it."""
    built = {t.name for t in a.tables}
    lines = ["## Tables no block reads, and why", ""]
    for name in a.unread_tables:
        why = _reason(name, a.retired_tables)
        if name in a.retired_tables:
            why = f"retired, old file still on disk (not rebuilt): {a.retired_tables[name]}"
        lines.append(f"- {name}: {why or 'no reason given (flagged)'}")
    for name, why in a.retired_tables.items():
        if name not in a.unread_tables:
            state = "old file still on disk (not rebuilt)" if name in built else "not built"
            lines.append(f"- {name}: retired, {state}: {why}")
    return [*lines, ""]


def _missing_lines(s: SourceAudit) -> list[str]:
    return [
        f"- missing raw types (expected, no file): {_names(s.missing_types)}",
        f"- missing store tables (expected, not built): {_names(s.missing_tables)}",
    ]


def _source_report(s: SourceAudit, tables: list[str]) -> list[str]:
    types = []
    for kind in s.raw_types:
        into = _parsed_into(s, kind, tables)
        n, parsed = s.files_by_type[kind], _names(into) if into else "not parsed"
        types.append(f"{kind} ({n:,} file{'s' if n != 1 else ''}) -> {parsed}")
    return [
        f"### Source {s.name}",
        "",
        f"- {'licensed (withheld from public outputs)' if s.withheld else 'public'}",
        f"- refresh: {s.refresh}",
        f"- raw folders: {_names(s.raw)}",
        f"- raw files (listed, never opened): {s.raw_files:,}",
        f"- last run (latest raw file or table write): {_when(s.last_run)}",
        f"- raw types: {'; '.join(types) if types else 'none'}",
        f"- store tables: {_names(s.tables)}",
        f"- frame blocks: {_names(s.blocks)}",
        *_missing_lines(s),
        "",
    ]


def _stamped(t: TableAudit) -> bool:
    """Dated by a `*_utc` timestamp (no race day key)."""
    return t.dated_by is not None and t.dated_by.endswith("_utc")


def _table_report(t: TableAudit, calendar: tuple[date, ...]) -> list[str]:
    lines = [
        f"### Table {t.name}",
        "",
        f"- {'licensed (withheld from public outputs)' if t.withheld else 'public'}; "
        f"{t.files:,} {'file' if t.layout == 'file' else t.layout}",
        f"- span: {_iso(t.first_date)} to {_iso(t.last_date)} (dated by {t.dated_by})"
        if t.first_date
        else "- span: none (no race day: every row counted)",
        f"- rows (development only): {t.rows:,}",
        f"- holdout days counted, never read: {t.holdout_days}",
        f"- last modified: {_when(t.last_modified)}",
        f"- read by frame blocks: {_names(t.blocks)}",
        f"- gap days (calendar race days without a row): {_names(_runs(t.gap_days, calendar))}",
    ]
    if _stamped(t):
        lines.append(f"- rows and days by year ({t.dated_by}'s local day):")
        lines += [
            f"  - {y}: {n:,} rows on {t.race_days_by_year.get(y, 0):,} days"
            for y, n in t.rows_by_year.items()
        ]
    elif t.race_days_by_year:
        lines.append("- race days and races by year:")
        lines += [
            f"  - {y}: {n:,} race days, {t.races_by_year.get(y, 0):,} races, "
            f"{t.rows_by_year.get(y, 0):,} rows"
            for y, n in t.race_days_by_year.items()
        ]
    lines.append("- columns, non-null share by year:")
    for name in t.columns:
        shares = t.share_by_year.get(name, {})
        text = ", ".join(f"{'all rows' if y is None else y} {_share(v)}" for y, v in shares.items())
        lines.append(f"  - {name}: {text or 'no rows'}")
    return [*lines, ""]


def _block_report(b: BlockAudit) -> list[str]:
    lines = [
        f"### Block {b.name}",
        "",
        f"- panel {b.panel}, rule {b.rule}, sources {_names(b.sources)}",
        f"- reads store tables: {_names(b.tables)}",
    ]
    if b.built_years:
        lines.append(f"- built years ({len(b.built_years)}):")
        lines += [f"  - {y}: {n:,} rows" for y, n in b.rows_by_year.items()]
    else:
        lines.append("- not built: no year file")
    return [*lines, ""]


def _vendor_gaps() -> list[str]:
    lines = ["## Team-Nave vendor gaps", ""]
    found = tn_gaps.vendor_gaps()
    for g in found:
        where = f"venue {g.venue or 'every'}, race {g.race_no or 'every'}"
        span = g.start.isoformat() if g.start == g.end else f"{g.start} to {g.end}"
        lines.append(f"- {g.gap}: {span} ({where})")
    if not found:
        lines.append("- none documented")
    return [*lines, ""]


def render_report(a: DataAudit) -> str:
    """The private view: every figure, the licensed ones included. Never inside the repository."""
    names = [t.name for t in a.tables]
    lines = [
        "# Data audit: private report",
        "",
        "Built by `horsetrack japan data-audit` (#1187). It holds JRA-VAN, JRDB and Team-Nave "
        "figures (D21): keep it under $HORSETRACK_DATA_DIR, never in git, a ticket or a PR. "
        "Holdout days are counted, never read.",
        "",
        *_flags(a),
        *_reasons(a),
        "## Sources",
        "",
    ]
    for s in a.sources:
        lines += _source_report(s, names)
    lines += ["## Store tables", ""]
    for t in a.tables:
        lines += _table_report(t, a.calendar)
    lines += ["## Frame blocks", ""]
    for b in a.blocks:
        lines += _block_report(b)
    lines += _vendor_gaps()
    return "\n".join(lines).rstrip() + "\n"


def render_summary(a: DataAudit) -> str:
    """The public view: names everything and the flags; no figure of a licensed table, source or
    block."""
    lines = [
        "# Data audit: public summary",
        "",
        "Built by `horsetrack japan data-audit --write-doc` (#1187). A table, source or frame "
        "block built on JRA-VAN, JRDB or Team-Nave shows withheld and no figure (D21); the full "
        "figures are in the private report. Holdout days are counted, never read.",
        "",
        *_flags(a, public=True),
        *_reasons(a),
        "## Sources",
        "",
    ]
    for s in a.sources:
        lines += [f"### {s.name}", ""]
        if s.withheld:
            lines.append(f"- {WITHHELD}")
        lines += [f"- refresh: {s.refresh}", f"- raw types: {_names(s.raw_types)}"]
        if not s.withheld:
            last = s.last_run.date() if s.last_run else None
            lines.append(f"- raw files: {s.raw_files:,}; last run {_iso(last)}")
        lines += [f"- store tables: {_names(s.tables)}", f"- frame blocks: {_names(s.blocks)}"]
        if not s.withheld:
            lines += _missing_lines(s)
        lines.append("")
    lines += ["## Store tables", ""]
    for t in a.tables:
        lines += [f"### {t.name}", ""]
        if t.withheld:
            lines += [f"- {WITHHELD}", ""]
            continue
        if t.first_date and _stamped(t):
            days = sum(t.race_days_by_year.values())
            lines.append(
                f"- {_iso(t.first_date)} to {_iso(t.last_date)} (by {t.dated_by}); {t.rows:,} "
                f"rows on {days:,} days; {len(t.gap_days):,} gap days"
            )
        elif t.first_date:
            days = sum(t.race_days_by_year.values())
            races = sum(t.races_by_year.values())
            lines.append(
                f"- {_iso(t.first_date)} to {_iso(t.last_date)}; {t.rows:,} rows; {days:,} race "
                f"days; {races:,} races; {len(t.gap_days):,} gap days"
            )
        else:
            lines.append(f"- no race day; {t.rows:,} rows")
        lines += [f"- {len(t.columns)} columns; read by: {_names(t.blocks)}", ""]
    lines += ["## Frame blocks", ""]
    for b in a.blocks:
        lines += [f"### {b.name}", ""]
        if b.withheld:
            lines += [f"- {WITHHELD}: reads a licensed table", ""]
            continue
        lines.append(f"- panel {b.panel}; reads {_names(b.tables)}")
        if b.built_years:
            rows = sum(b.rows_by_year.values())
            lines.append(
                f"- built {b.built_years[0]} to {b.built_years[-1]} "
                f"({len(b.built_years)} years), {rows:,} rows"
            )
        else:
            lines.append("- not built")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------------------------------
# The command


def data_audit_command(
    write_doc: Annotated[
        bool,
        typer.Option(
            "--write-doc",
            help="Also write the public summary to docs/data-audit.md (no licensed figure).",
        ),
    ] = False,
) -> None:
    """Audit every source, store table and frame block: the private report goes to
    <reports dir>/data-audit.md; with --write-doc the public summary to docs/data-audit.md."""
    try:
        result = audit()
        built_on = (*(s.name for s in result.sources), *(t.name for t in result.tables))
        write_report(paths.reports_dir() / REPORT_NAME, render_report(result), sources=built_on)
    except (paths.DataDirNotSet, LicensedOutputInRepo, ValueError, KeyError, OSError) as exc:
        _die(f"data-audit failed: {type(exc).__name__}: {exc}")
    typer.echo(
        f"{len(result.tables)} tables ({len(result.unread_tables)} no block reads, "
        f"{len(result.unexplained_tables)} of them with no reason), "
        f"{len(result.blocks)} blocks ({len(result.unbuilt_blocks)} not built), "
        f"{len(result.unparsed)} pulls not parsed, {len(result.missing_types)} raw types and "
        f"{len(result.missing_tables)} tables expected but missing"
    )
    typer.echo(f"report: $HORSETRACK_DATA_DIR/reports/{REPORT_NAME}")
    if write_doc:
        public = tuple(s.name for s in result.sources if not s.withheld)
        try:
            # the summary withholds every licensed figure, so it is built on the public sources
            write_report(DOC_PATH, render_summary(result), sources=public)
        except (LicensedOutputInRepo, OSError) as exc:
            _die(f"data-audit doc failed: {type(exc).__name__}: {exc}")
        typer.echo(f"doc: {DOC_PATH.name}")


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)
