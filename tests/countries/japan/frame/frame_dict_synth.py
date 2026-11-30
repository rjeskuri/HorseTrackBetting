"""Synthetic builds for the frame dictionary and check tests (#895).

Nothing here imports the modules #895 creates (`frame.dictionary`, `frame.check`): an import
error of those is the tests' red state, never this helper's.

- `RICH_SOURCE` is a test block module (written into a `frame_synth.BlockModules` folder by
  `add_rich`) declaring one block, `rich`, over the spine with a column of every kind: keys, an
  avail time, two features (one with an approximation), a `y_` label and `has_rich`. Every third
  row (position % 3 == 2) is a has_rich = 0 row, null in every other non-key column. Its
  declarations hold no digit, so a figure in a doc cannot come from them.
- `RACES` and `RUNNERS` are the synthetic store: 13 spine rows in 2003 (two null horse_nos, one
  race without a post time) and 7 in 2004, over two days each.
- `build(data, block_modules, ...)` writes the store, adds `rich` and the probe block of
  `frame_synth`, and builds 2003 and 2004; `rewrite(path, table)` replaces a built file.
- `ReportSpy` wraps `core.eval.reports.write_report` (in the reports module and in every loaded
  `horsetrack.countries.japan.frame` module that bound it by name), recording each call's path and
  sources and writing through the real function.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.reports as reports_module
from horsetrack.core.store.build import arrow_schema

# isort: split
import frame_synth as fs
from frame_synth import Race, Runner

RICH = "rich"
PROBE = "probe"
PROBE_SPEC = fs.block_spec(PROBE)
YEARS = (2003, 2004)
LOOK_AHEAD = "accepted-look-ahead"

# (name, kind, dtype, source, rule, approximations, note): the rich block's declarations
RICH_COLUMNS = (
    ("race_id", "key", "string", "spine", "the spine", (), ""),
    ("horse_id", "key", "string", "spine", "the spine", (), ""),
    (
        "rich_avail_utc",
        "avail",
        "timestamp[us, UTC]",
        "synthetic/rich.avail",
        "synthetic: the post time less a day",
        (),
        "null on a has_rich zero row",
    ),
    (
        "rich_weight",
        "feature",
        "double",
        "synthetic/rich.weight",
        "synthetic: known at rich_avail_utc",
        (),
        "synthetic kilograms",
    ),
    (
        "rich_grade",
        "feature",
        "string",
        "synthetic/rich.grade",
        "synthetic: a current value in view",
        (LOOK_AHEAD,),
        "a letter",
    ),
    (
        "y_rich_finish",
        "label",
        "int64",
        "synthetic/rich.finish",
        "synthetic: a label, never known at t",
        (),
        "",
    ),
    (
        "has_rich",
        "has",
        "int8",
        "synthetic/rich",
        "synthetic: one where rich holds the runner",
        (),
        "",
    ),
)

RICH_SOURCE = '''\
"""A block module written by the frame dictionary tests (#895): synthetic, from the spine."""

from __future__ import annotations

import pandas as pd

from horsetrack.countries.japan.frame.spec import Block, Column

COLUMNS = {columns!r}


def columns():
    return [
        Column(
            name=name, kind=kind, dtype=dtype, source=source, rule=rule,
            approximations=tuple(approx), note=note,
        )
        for name, kind, dtype, source, rule, approx, note in COLUMNS
    ]


def build(year, spine):
    n = len(spine)
    has = [0 if i % 3 == 2 else 1 for i in range(n)]
    post = pd.to_datetime(spine["post_utc"], utc=True).astype("datetime64[us, UTC]")
    avail = (post - pd.Timedelta(days=1)).reset_index(drop=True)
    avail = avail.where(pd.Series(has, dtype="int64") == 1)
    return pd.DataFrame(
        {{
            "race_id": spine["race_id"].astype("string").reset_index(drop=True),
            "horse_id": spine["horse_id"].astype("string").reset_index(drop=True),
            "rich_avail_utc": avail,
            "rich_weight": pd.array(
                [{weight} if h else None for i, h in enumerate(has)], dtype="Float64"
            ),
            "rich_grade": pd.array(
                ["ABCD"[i % 4] if h else None for i, h in enumerate(has)], dtype="string"
            ),
            "y_rich_finish": pd.array(
                [{finish} if h else None for i, h in enumerate(has)], dtype="Int64"
            ),
            "has_rich": pd.array(has, dtype="int8"),
        }}
    )


BLOCKS = (
    Block(
        name="rich",
        panel="runners",
        rule="static",
        sources=("jravan",),
        build=build,
        columns=columns,
    ),
)
'''

# the data values the rich block writes, as expressions of the position i and the year
WEIGHT = "417.375 + 3.25 * i + 100 * (year - 2003)"
FINISH = "731 + 13 * i + 1000 * (year - 2003)"


def rich_weight(i: int, year: int) -> float:
    return 417.375 + 3.25 * i + 100 * (year - 2003)


def rich_finish(i: int, year: int) -> int:
    return 731 + 13 * i + 1000 * (year - 2003)


def rich_has(i: int) -> int:
    return 0 if i % 3 == 2 else 1


# 2003: 13 runners (TOK:01 4, TOK:02 3 with a null horse_no, KYO:03 3 without a post time,
# KYO:04 3 with a null horse_no); 2004: 7 runners on 01-10 and 01-11.
RACES = (
    Race("jra:2003-10-04:TOK:01", "10:05"),
    Race("jra:2003-10-04:TOK:02", "10:35"),
    Race("jra:2003-11-15:KYO:03", None),
    Race("jra:2003-11-15:KYO:04", "12:10"),
    Race("jra:2004-01-10:TOK:01", "10:15"),
    Race("jra:2004-01-11:NAK:05", "12:40"),
)
RUNNERS = (
    Runner("jra:2003-10-04:TOK:01", "2000700101", 1),
    Runner("jra:2003-10-04:TOK:01", "2000700102", 2),
    Runner("jra:2003-10-04:TOK:01", "2000700103", 3),
    Runner("jra:2003-10-04:TOK:01", "2000700104", 4),
    Runner("jra:2003-10-04:TOK:02", "2000700201", 1),
    Runner("jra:2003-10-04:TOK:02", "2000700202", 2),
    Runner("jra:2003-10-04:TOK:02", "2000700299", None),
    Runner("jra:2003-11-15:KYO:03", "2000700301", 1),
    Runner("jra:2003-11-15:KYO:03", "2000700302", 2),
    Runner("jra:2003-11-15:KYO:03", "2000700303", 3),
    Runner("jra:2003-11-15:KYO:04", "2000700401", 1),
    Runner("jra:2003-11-15:KYO:04", "2000700402", 2),
    Runner("jra:2003-11-15:KYO:04", "2000700498", None),
    Runner("jra:2004-01-10:TOK:01", "2000800101", 1),
    Runner("jra:2004-01-10:TOK:01", "2000800102", 2),
    Runner("jra:2004-01-10:TOK:01", "2000800103", 3),
    Runner("jra:2004-01-10:TOK:01", "2000800104", 4),
    Runner("jra:2004-01-11:NAK:05", "2000800501", 1),
    Runner("jra:2004-01-11:NAK:05", "2000800502", 2),
    Runner("jra:2004-01-11:NAK:05", "2000800503", 3),
)
ROWS = {2003: 13, 2004: 7}
DAYS = {2003: (date(2003, 10, 4), date(2003, 11, 15)), 2004: (date(2004, 1, 10), date(2004, 1, 11))}


def frame_root(data: Path) -> Path:
    return data / "processed" / "japan" / "frame"


def built_file(data: Path, block: str, year: int) -> Path:
    return frame_root(data) / "runners" / block / f"{year}.parquet"


def relative(block: str, year: int) -> str:
    """A built file's path relative to the frame dir, as a failure names it."""
    return f"runners/{block}/{year}.parquet"


def add_rich(block_modules: fs.BlockModules) -> None:
    (block_modules.folder / "zr_rich.py").write_text(
        RICH_SOURCE.format(columns=list(RICH_COLUMNS), weight=WEIGHT, finish=FINISH),
        encoding="utf-8",
    )
    block_modules.added.append("zr_rich")
    import importlib

    importlib.invalidate_caches()


def build(
    data: Path,
    block_modules: fs.BlockModules,
    *,
    years: Sequence[int] = YEARS,
    races: Sequence[Race] = RACES,
    runners: Sequence[Runner] = RUNNERS,
    store: bool = True,
) -> None:
    """The synthetic store and a frame of the spine, `rich` and `probe` for `years`."""
    from horsetrack.countries.japan.frame.build import build_year

    if store:
        fs.write_store(data, races, runners)
    add_rich(block_modules)
    block_modules.add("zz_probe", PROBE_SPEC)
    for year in years:
        build_year(year)


def rewrite(path: Path, table: pa.Table) -> None:
    pq.write_table(table, path, compression="zstd")


def read(path: Path) -> pa.Table:
    return pq.read_table(path)


def merge_days_in_one_group(folder: Path, table: str, days: Iterable[date]) -> None:
    """Rewrite `folder/<table>.parquet` with `days` in one row group and every other day in its
    own, in the store's schema, with race_date statistics."""
    path = folder / f"{table}.parquet"
    data = pq.read_table(path)
    merged = sorted(set(days))
    groups: list[list[date]] = []
    for day in sorted(set(data.column("race_date").to_pylist())):
        if day in merged:
            if day == merged[0]:
                groups.append(merged)
        else:
            groups.append([day])
    schema = arrow_schema(table)
    with pq.ParquetWriter(path, schema, compression="none", use_dictionary=False) as writer:
        for group in groups:
            mask = pa.array([d in group for d in data.column("race_date").to_pylist()])
            part = data.filter(mask).cast(schema)
            writer.write_table(part, row_group_size=part.num_rows)


# ---------------------------------------------------------------------------------------------
# The write_report spy
# ---------------------------------------------------------------------------------------------


class ReportSpy:
    """Every `write_report` call made while installed: (path, sources)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[Path, tuple[str, ...]]] = []
        real = reports_module.write_report

        def spy(path, text, *, sources, repo_root=None):
            self.calls.append((Path(path), tuple(sources)))
            return real(path, text, sources=sources, repo_root=repo_root)

        monkeypatch.setattr(reports_module, "write_report", spy)
        for name, module in list(sys.modules.items()):
            if name.startswith("horsetrack.countries.japan.frame") and (
                getattr(module, "write_report", None) is real
            ):
                monkeypatch.setattr(module, "write_report", spy)

    def paths(self) -> list[Path]:
        return [path.resolve() for path, _ in self.calls]

    def sources_of(self, path: Path) -> list[tuple[str, ...]]:
        return [sources for p, sources in self.calls if p.resolve() == path.resolve()]
