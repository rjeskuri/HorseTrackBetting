"""Synthetic jravan stores, a byte-range spy and test block modules for the frame tests (#893).

Nothing here imports `horsetrack.countries.japan.frame`: the block modules are written as source
text that imports it when the frame's registry loads them.

- `write_store(root, races, runners)` writes `root/processed/jravan/{races,runners}.parquet` in
  the store's schemas (`core.store.build.arrow_schema`), one row group per race day with race_date
  statistics, as the jravan builders write them (#502). Within a day the rows keep the order given,
  so a test can hand the build runners out of the spine's order. `pad_day` adds a day of rows with
  long strings at the end of both files, so the tail pyarrow reads for the footer does not reach
  the days before it.
- `expected_spine` is the spine worked out from the synthetic rows by the ticket's rules, never
  by the code under test: post_utc from zoneinfo, the era from 2014-06-07, the sort by race_id,
  horse_no (nulls last), horse_id.
- `ByteSpy` serves every `pyarrow.memory_map`/`pyarrow.OSFile` open of a file in a folder from a
  copy that records each read's byte range (the pattern of tests/countries/japan/
  test_jravan_day_groups.py).
- `BlockModules` points the frame's blocks package `__path__` at a folder of the test's own,
  holding the real spine module (a symlink) and the block modules `add` writes.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core.store.build import arrow_schema

SOURCE = "jravan"
COUNTRY = "japan"
TOKYO = ZoneInfo("Asia/Tokyo")
# The ticket's dates, restated here rather than imported from the code under test.
FRAME_START = date(2003, 10, 4)
PRICE_ERA_START = date(2014, 6, 7)
SPINE_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "venue",
    "race_no",
    "horse_no",
    "post_utc",
    "era_pre_reform",
)
PAD_CHARS = 3000  # per padded row and string column: uncompressed, no dictionary
PAD_ROWS = 40
PAD_VENUES = ("SAP", "HAK", "FKS", "NII")


@dataclass(frozen=True)
class Race:
    race_id: str  # jra:<YYYY-MM-DD>:<VENUE>:<NN>
    post: str | None  # post_time_local, "H:MM" or "HH:MM"
    surface: str | None = None  # races.surface: "turf" or "dirt" (#921's blocks read it)

    @property
    def day(self) -> date:
        return day_of(self.race_id)


@dataclass(frozen=True)
class Runner:
    race_id: str
    horse_id: str | None
    horse_no: int | None


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def venue_of(race_id: str) -> str:
    return race_id.split(":")[2]


def race_no_of(race_id: str) -> int:
    return int(race_id.split(":")[3])


def meeting_of(race_id: str) -> str:
    return race_id.rsplit(":", 1)[0]


def post_utc_of(day: date, post: str | None) -> datetime | None:
    """The UTC instant of `post` ("H:MM") on the Asia/Tokyo wall clock of `day`."""
    if post is None:
        return None
    hour, minute = (int(part) for part in post.split(":"))
    local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=TOKYO)
    return local.astimezone(timezone.utc)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


# ---------------------------------------------------------------------------------------------
# The synthetic jravan store
# ---------------------------------------------------------------------------------------------


def race_row(race: Race, *, name: str | None = None) -> dict:
    return {
        "jurisdiction": "jra",
        "race_id": race.race_id,
        "meeting_id": meeting_of(race.race_id),
        "race_date": race.day,
        "venue": venue_of(race.race_id),
        "race_no": race_no_of(race.race_id),
        "season": str(race.day.year),
        "race_name": name,
        "distance_m": 1200 + 200 * (race_no_of(race.race_id) % 5),
        "surface": race.surface,
        "post_time_local": race.post,
    }


def runner_row(runner: Runner, *, name: str | None = None) -> dict:
    return {
        "jurisdiction": "jra",
        "race_id": runner.race_id,
        "meeting_id": meeting_of(runner.race_id),
        "race_date": day_of(runner.race_id),
        "venue": venue_of(runner.race_id),
        "race_no": race_no_of(runner.race_id),
        "season": str(day_of(runner.race_id).year),
        "horse_id": runner.horse_id,
        "horse_no": runner.horse_no,
        "horse_name": name,
        "is_scratched": False,
        "bracket": None if runner.horse_no is None else (runner.horse_no + 1) // 2,
    }


def _write_days(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    """`rows` with one row group per race day (days ascending, each day's rows in the order
    given), uncompressed and without dictionaries, with race_date statistics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    days = sorted({r["race_date"] for r in rows})
    with pq.ParquetWriter(path, schema, compression="none", use_dictionary=False) as writer:
        for day in days:
            part = table.filter(ds.field("race_date") == pa.scalar(day, pa.date32()))
            writer.write_table(part, row_group_size=part.num_rows)


def pad_rows(pad_day: date) -> tuple[list[Race], list[Runner]]:
    """A padding day: PAD_ROWS races over four venues, one runner each."""
    per_venue = PAD_ROWS // len(PAD_VENUES)
    races = [
        Race(f"jra:{pad_day.isoformat()}:{venue}:{k:02d}", "12:00")
        for venue in PAD_VENUES
        for k in range(1, per_venue + 1)
    ]
    runners = [Runner(r.race_id, f"PAD{i:07d}", 1) for i, r in enumerate(races)]
    return races, runners


def write_store(
    root: Path,
    races: Sequence[Race],
    runners: Sequence[Runner],
    *,
    pad_day: date | None = None,
) -> Path:
    """The jravan `races` and `runners` of the data dir `root`; returns their folder."""
    folder = root / "processed" / SOURCE
    race_rows = [race_row(r) for r in races]
    runner_rows = [runner_row(r) for r in runners]
    if pad_day is not None:
        pad_races, pad_runners = pad_rows(pad_day)
        race_rows += [
            race_row(r, name=f"{k:04d}" + "R" * PAD_CHARS) for k, r in enumerate(pad_races)
        ]
        runner_rows += [
            runner_row(r, name=f"{k:04d}" + "H" * PAD_CHARS) for k, r in enumerate(pad_runners)
        ]
    _write_days(folder / "races.parquet", race_rows, arrow_schema("races"))
    _write_days(folder / "runners.parquet", runner_rows, arrow_schema("runners"))
    return folder


def expected_spine(
    races: Iterable[Race],
    runners: Iterable[Runner],
    year: int,
    *,
    held: frozenset[date] = frozenset(),
) -> list[dict]:
    """The spine rows of `year` by the ticket's rules, from the synthetic rows alone."""
    posts = {r.race_id: r.post for r in races}
    rows = []
    for runner in runners:
        day = day_of(runner.race_id)
        if day.year != year or day < FRAME_START or day in held or runner.horse_id is None:
            continue
        rows.append(
            {
                "race_id": runner.race_id,
                "horse_id": runner.horse_id,
                "race_date": day,
                "venue": venue_of(runner.race_id),
                "race_no": race_no_of(runner.race_id),
                "horse_no": runner.horse_no,
                "post_utc": post_utc_of(day, posts[runner.race_id]),
                "era_pre_reform": 1 if day < PRICE_ERA_START else 0,
            }
        )
    rows.sort(
        key=lambda r: (
            r["race_id"],
            r["horse_no"] is None,
            r["horse_no"] if r["horse_no"] is not None else 0,
            r["horse_id"],
        )
    )
    return rows


def plain_rows(table: pa.Table) -> list[dict]:
    """A file's rows as dicts, a timestamp as an aware UTC datetime."""
    rows = table.to_pylist()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, datetime) and value.tzinfo is not None:
                row[key] = value.astimezone(timezone.utc)
    return rows


def files_under(root: Path) -> dict[str, bytes]:
    """Every file under `root` (relative path -> bytes); a missing root holds none."""
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def tree(root: Path) -> list[str]:
    """Every path under `root`, directories included, symlinks not followed."""
    out = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            out.append(str((Path(folder) / name).relative_to(root)))
    return sorted(out)


def json_leaves(value: object) -> list[object]:
    """Every leaf value of a parsed JSON document (dict keys excluded)."""
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in json_leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in json_leaves(v)]
    return [value]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# The holdout stand-in and the byte-range spy
# ---------------------------------------------------------------------------------------------


def stand_in(monkeypatch: pytest.MonkeyPatch, held: frozenset[date]) -> list[date]:
    """Make exactly `held` the holdout days (the development filter looks `is_holdout_day` up at
    call time); the days asked about are recorded."""
    asked: list[date] = []

    def is_holdout_day(country: str, day: date) -> bool:
        asked.append(day)
        return country == COUNTRY and day in held

    monkeypatch.setattr(holdout_module, "is_holdout_day", is_holdout_day)
    return asked


class CountingFile(io.BytesIO):
    """A file in memory that records the byte range of every read made of it."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.data = data
        self.reads: list[tuple[int, int]] = []

    def read(self, size=-1):
        at = self.tell()
        out = super().read(size)
        self.reads.append((at, at + len(out)))
        return out

    def readinto(self, buffer):
        at = self.tell()
        n = super().readinto(buffer)
        self.reads.append((at, at + n))
        return n


def footer_reads(data: bytes) -> frozenset[tuple[int, int]]:
    """The reads pyarrow makes to open the file's footer, by the two routes a reader opens
    metadata through; they read no row group of a file larger than the tail read."""
    seen: set[tuple[int, int]] = set()
    openers = (
        lambda f: pq.ParquetFile(f).metadata,
        lambda f: ds.ParquetFileFormat().make_fragment(f).metadata,
    )
    for metadata_of in openers:
        probe = CountingFile(data)
        metadata_of(pa.PythonFile(probe, mode="r"))
        seen.update(probe.reads)
    return frozenset(seen)


@dataclass(frozen=True)
class Layout:
    """Each row group's byte extent and race days, and the footer reads of the file."""

    extents: tuple[tuple[int, int], ...]
    days: tuple[frozenset[date], ...]
    footer: frozenset[tuple[int, int]]

    def touched(self, reads: Iterable[tuple[int, int]]) -> set[int]:
        reads = list(reads)
        return {
            g for g, (lo, hi) in enumerate(self.extents) if any(a < hi and b > lo for a, b in reads)
        }


def layout_of(data: bytes) -> Layout:
    file = pq.ParquetFile(io.BytesIO(data))
    meta = file.metadata
    extents, days = [], []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        spans = []
        for c in range(group.num_columns):
            chunk = group.column(c)
            first = chunk.data_page_offset
            if chunk.has_dictionary_page and chunk.dictionary_page_offset is not None:
                first = min(first, chunk.dictionary_page_offset)
            spans.append((first, first + chunk.total_compressed_size))
        extents.append((min(lo for lo, _ in spans), max(hi for _, hi in spans)))
        dates = file.read_row_group(g, columns=["race_date"]).column("race_date").to_pylist()
        days.append(frozenset(d for d in dates if d is not None))
    return Layout(tuple(extents), tuple(days), footer_reads(data))


class ByteSpy:
    """Serves every read-only open of a file in `folder` by `pyarrow.memory_map` or
    `pyarrow.OSFile` from a copy that records each read's byte range."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
        self.folder = folder.resolve()
        self.opened: dict[str, list[CountingFile]] = {}
        for name in ("memory_map", "OSFile"):
            monkeypatch.setattr(pa, name, self._serve(getattr(pa, name)))

    def _serve(self, real):
        def open_(path, mode="r", *args, **kwargs):
            if not isinstance(path, (str, os.PathLike)) or mode not in ("r", "rb"):
                return real(path, mode, *args, **kwargs)
            target = Path(path).resolve()
            if target.parent != self.folder:
                return real(path, mode, *args, **kwargs)
            counting = CountingFile(target.read_bytes())
            self.opened.setdefault(target.name, []).append(counting)
            return pa.PythonFile(counting, mode="r")

        return open_

    def groups_read(self, filename: str) -> tuple[Layout, set[int]]:
        """The file's layout and the row groups any read of it (beyond the footer) overlapped."""
        copies = self.opened.get(filename)
        assert copies, (
            f"{filename} was not opened through pyarrow.memory_map or pyarrow.OSFile (the store "
            "reader's route): its reads cannot be seen"
        )
        layout = layout_of(copies[0].data)
        reads = [r for f in copies for r in f.reads if r[1] > r[0] and r not in layout.footer]
        return layout, layout.touched(reads)


# ---------------------------------------------------------------------------------------------
# Block modules of the test's own
# ---------------------------------------------------------------------------------------------

MODULE_SOURCE = '''\
"""A block module written by the frame tests (#893): synthetic, built from the spine alone."""

from __future__ import annotations

import numpy as np
import pandas as pd

from horsetrack.countries.japan.frame.spec import Block, Column

SPECS = {specs!r}


def _columns(spec):
    def columns():
        return [
            Column(name="race_id", kind="key", dtype="string", source="spine", rule="static"),
            Column(name="horse_id", kind="key", dtype="string", source="spine", rule="static"),
            Column(
                name=spec["value_column"], kind="feature", dtype="int64", source="spine",
                rule="static",
            ),
            Column(
                name="has_" + spec["name"], kind="has", dtype="int8", source="spine",
                rule="static",
            ),
        ]

    return columns


def _build(spec):
    def build(year, spine):
        race_ids = [str(v) for v in spine["race_id"]]
        horse_ids = [str(v) for v in spine["horse_id"]]
        mode = spec["mode"]
        if mode == "reversed":
            race_ids, horse_ids = race_ids[::-1], horse_ids[::-1]
        elif mode == "missing":
            race_ids, horse_ids = race_ids[:-1], horse_ids[:-1]
        elif mode == "extra":
            race_ids, horse_ids = race_ids + [race_ids[0]], horse_ids + ["X_EXTRA"]
        elif mode == "renamed":
            horse_ids = horse_ids[:-1] + ["X_RENAMED"]
        n = len(race_ids)
        return pd.DataFrame(
            {{
                "race_id": race_ids,
                "horse_id": horse_ids,
                spec["value_column"]: np.array(
                    [(i + 1) * 10 + year - 2000 for i in range(n)], dtype="int64"
                ),
                "has_" + spec["name"]: np.ones(n, dtype="int8"),
            }}
        )

    return build


BLOCKS = tuple(
    Block(
        name=spec["name"],
        panel="runners",
        rule="static",
        sources=("jravan",),
        build=_build(spec),
        columns=_columns(spec),
        first_year=spec["first_year"],
    )
    for spec in SPECS
)
'''


def block_spec(
    name: str, *, first_year: int = 2003, mode: str = "aligned", value_column: str | None = None
) -> dict:
    """One block of a test module: `mode` 'aligned' returns the spine's keys in its order with
    `value_column` ((position + 1) * 10 + year - 2000) and `has_<name>` (1); 'reversed',
    'missing', 'extra' and 'renamed' break the alignment."""
    return {
        "name": name,
        "first_year": first_year,
        "mode": mode,
        "value_column": value_column or f"{name}_value",
    }


def probe_rows(spine_rows: list[dict], spec: dict, year: int) -> list[dict]:
    """The rows an aligned test block writes over `spine_rows`, worked out here."""
    return [
        {
            "race_id": r["race_id"],
            "horse_id": r["horse_id"],
            spec["value_column"]: (i + 1) * 10 + year - 2000,
            f"has_{spec['name']}": 1,
        }
        for i, r in enumerate(spine_rows)
    ]


class BlockModules:
    """The frame's blocks package, discovering from `folder` only: the real spine module (a
    symlink) and the modules `add` writes. Modules added are removed from `sys.modules` (and the
    package) by `cleanup`."""

    def __init__(
        self, folder: Path, monkeypatch: pytest.MonkeyPatch, package: ModuleType, spine: ModuleType
    ) -> None:
        folder.mkdir(parents=True)
        (folder / "spine.py").symlink_to(Path(spine.__file__).resolve())
        self.folder = folder
        self.package = package
        self.added: list[str] = []
        monkeypatch.setattr(package, "__path__", [str(folder)])

    def add(self, module: str, *specs: dict) -> None:
        (self.folder / f"{module}.py").write_text(
            MODULE_SOURCE.format(specs=list(specs)), encoding="utf-8"
        )
        self.added.append(module)
        importlib.invalidate_caches()

    def cleanup(self) -> None:
        for module in self.added:
            sys.modules.pop(f"{self.package.__name__}.{module}", None)
            if module in vars(self.package):
                delattr(self.package, module)


# ---------------------------------------------------------------------------------------------
# The synthetic jravan career_counts table (#904)
# ---------------------------------------------------------------------------------------------

CK_PLACES = ("first", "second", "third", "fourth", "fifth", "unplaced")
# The table's schema, restated from docs/specs/jravan.md "CK: career counts (#407)".
CAREER_COUNTS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("horse_id", pa.string()),
        ("subject", pa.string()),
        ("subject_id", pa.string()),
        ("period", pa.string()),
        ("condition", pa.string()),
        *((place, pa.int64()) for place in CK_PLACES),
    ]
)


@dataclass(frozen=True)
class CK:
    """One long career_counts row: a runner's counts for one subject, period and condition."""

    race_id: str
    horse_id: str
    subject: str  # horse, jockey, trainer
    subject_id: str
    period: str  # career, this_year
    condition: str
    counts: tuple[int | None, ...]  # first, second, third, fourth, fifth, unplaced


def ck_row(row: CK) -> dict:
    assert len(row.counts) == len(CK_PLACES), row
    return {
        "race_id": row.race_id,
        "race_date": day_of(row.race_id),
        "horse_id": row.horse_id,
        "subject": row.subject,
        "subject_id": row.subject_id,
        "period": row.period,
        "condition": row.condition,
        **dict(zip(CK_PLACES, row.counts, strict=True)),
    }


def write_career_counts(root: Path, rows: Sequence[CK]) -> Path:
    """`root/processed/jravan/career_counts.parquet`, one row group per race day with race_date
    statistics, each day's rows sorted as the builder sorts them (race_id, horse_id, subject,
    period, condition)."""
    path = root / "processed" / SOURCE / "career_counts.parquet"
    ordered = sorted(rows, key=lambda r: (r.race_id, r.horse_id, r.subject, r.period, r.condition))
    _write_days(path, [ck_row(r) for r in ordered], CAREER_COUNTS_SCHEMA)
    return path
