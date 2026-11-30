"""The checks of the built frame files (#895, docs/specs/frame.md).

`check_frame(years=None, *, blocks=None)` reads the built files `<panel>/<block>/<YYYY>.parquet`
under `spec.frame_dir()` of `years` (None: every year with a built file) for each block of `blocks`
(None: `blocks.registry()`), one file and a few columns at a time. Each failure starts with the
file's frame-relative path and names the columns, or the race days, at fault:

- a file holds exactly its block's declared columns, in order (each missing and each extra one
  named; a column another block declares is still extra here);
- a `runners` file holds the spine file's keys of the same year in the spine's order, with no key
  null or repeated (the spine file included);
- no `race_date` of any file is a holdout day (`core.eval.holdout.is_holdout_day`, looked up at
  call time);
- a `has` column holds only 0 and 1, and a row whose `has_<block>` is 0 holds nulls in every
  feature column of the block (`y_has_<block>`: in every label column).

With `blocks` None, a built file of a block no module declares is a failure too, and with `years`
given, a year without a spine file.

Warnings, never failures: each block's source files (its build records' inputs) whose Parquet row
groups mix a holdout day with development days, by the footers' race_date statistics. With only a
row group's min and max, a group whose span holds both kinds of day is reported, as is one without
statistics.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval import holdout
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.blocks.spine import SPINE
from horsetrack.countries.japan.frame.build import BUILD_DIR
from horsetrack.countries.japan.frame.dictionary import built_years
from horsetrack.countries.japan.frame.spec import (
    FRAME_SUBDIR,
    KEYS,
    LABEL_PREFIX,
    PANELS,
    Block,
    block_file,
    frame_dir,
)

COUNTRY = "japan"
DATE_COLUMN = "race_date"
_ARROW_ERRORS = (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError)


@dataclass
class CheckResult:
    """The failures (the frame fails when there is any) and warnings of a check, in order."""

    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)  # the frame-relative files checked

    @property
    def ok(self) -> bool:
        return not self.failures


def check_frame(
    years: Sequence[int] | None = None, *, blocks: Mapping[str, Block] | None = None
) -> CheckResult:
    """Check the built files of `years` (None: all) of `blocks` (None: the registry)."""
    found = dict(registry() if blocks is None else blocks)
    root = frame_dir()
    result = CheckResult()
    wanted = None if years is None else sorted(set(years))
    if blocks is None:
        _undeclared_blocks(root, found, result.failures)
    spine_keys: dict[int, pa.Table | None] = {}
    footers: dict[str, list[str]] = {}  # each source file's row-group problems, read once

    def spine_of(year: int) -> pa.Table | None:
        if year not in spine_keys:
            spine = found.get(SPINE)
            path = None if spine is None else root / block_file(spine, year)
            ok = path is not None and path.is_file() and set(KEYS) <= set(_names(path))
            spine_keys[year] = pq.read_table(path, columns=list(KEYS)) if ok else None
        return spine_keys[year]

    if wanted is not None and SPINE in found:
        for year in wanted:
            rel = block_file(found[SPINE], year)
            if not (root / rel).is_file():
                result.failures.append(f"{rel.as_posix()}: no built spine file of {year}")
    for name, block in found.items():
        for year in built_years(block):
            if wanted is not None and year not in wanted:
                continue
            rel = block_file(block, year).as_posix()
            result.files.append(rel)
            _check_file(root / rel, rel, block, year, spine_of, result.failures)
            _source_warnings(root, name, year, footers, result.warnings)
    result.warnings[:] = list(dict.fromkeys(result.warnings))
    return result


def _names(path: Path) -> list[str]:
    return pq.read_schema(path).names


def _column(path: Path, name: str) -> pa.ChunkedArray:
    return pq.read_table(path, columns=[name]).column(0)


def _undeclared_blocks(root: Path, found: Mapping[str, Block], failures: list[str]) -> None:
    """A built file under a panel folder of a block no module declares there."""
    for panel in PANELS:
        folder = root / panel
        if not folder.is_dir():
            continue
        for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
            block = found.get(sub.name)
            if block is not None and block.panel == panel:
                continue
            for path in sorted(sub.glob("*.parquet")):
                rel = path.relative_to(root).as_posix()
                failures.append(f"{rel}: no block {sub.name!r} of panel {panel} is declared")


def _check_file(
    path: Path,
    rel: str,
    block: Block,
    year: int,
    spine_of: Callable[[int], pa.Table | None],
    failures: list[str],
) -> None:
    names = _names(path)
    declared = [c.name for c in block.columns()]
    missing = [c for c in declared if c not in names]
    extra = [c for c in names if c not in declared]
    if missing:
        failures.append(f"{rel}: missing the declared column(s) {missing} of block {block.name!r}")
    if extra:
        failures.append(f"{rel}: column(s) {extra} not declared by block {block.name!r}")
    if not missing and not extra and names != declared:
        failures.append(f"{rel}: the columns {names} are not in the declared order {declared}")
    if block.panel == "runners" and set(KEYS) <= set(names):
        _check_keys(path, rel, block, year, spine_of, failures)
    if DATE_COLUMN in names:
        _check_days(path, rel, failures)
    _check_flags(path, rel, block, names, failures)


def _check_keys(
    path: Path,
    rel: str,
    block: Block,
    year: int,
    spine_of: Callable[[int], pa.Table | None],
    failures: list[str],
) -> None:
    keys = pq.read_table(path, columns=list(KEYS))
    nulls = {k: keys.column(k).null_count for k in KEYS if keys.column(k).null_count}
    if nulls:
        failures.append(f"{rel}: null keys {nulls}")
    counted = keys.group_by(list(KEYS)).aggregate([([], "count_all")])
    repeated = counted.filter(pc.greater(counted.column("count_all"), 1))
    if repeated.num_rows:
        some = repeated.select(list(KEYS)).slice(0, 3).to_pylist()
        failures.append(f"{rel}: {repeated.num_rows} key(s) {KEYS} repeat, such as {some}")
    if block.name == SPINE:
        return
    spine = spine_of(year)
    if spine is None:
        failures.append(f"{rel}: no spine file of {year} with the keys {KEYS} to align with")
    elif not _same_keys(keys, spine):
        failures.append(
            f"{rel}: its {keys.num_rows} rows are not the spine's {spine.num_rows} keys {KEYS} "
            f"of {year} in the spine's order"
        )


def _same_keys(keys: pa.Table, spine: pa.Table) -> bool:
    if keys.num_rows != spine.num_rows:
        return False
    for k in KEYS:
        a, b = keys.column(k), spine.column(k)
        try:
            same = a.cast(pa.large_string()).equals(b.cast(pa.large_string()))
        except _ARROW_ERRORS:
            same = a.to_pylist() == b.to_pylist()
        if not same:
            return False
    return True


def _check_days(path: Path, rel: str, failures: list[str]) -> None:
    days = pc.unique(_column(path, DATE_COLUMN)).to_pylist()
    held = sorted(d for d in days if d is not None and holdout.is_holdout_day(COUNTRY, d))
    if held:
        failures.append(f"{rel}: race_date holds holdout day(s) {[d.isoformat() for d in held]}")


def _check_flags(path: Path, rel: str, block: Block, names: list[str], failures: list[str]) -> None:
    declared = block.columns()
    for flag in (c for c in declared if c.kind == "has" and c.name in names):
        values = _column(path, flag.name)
        if not pa.types.is_integer(values.type):
            failures.append(f"{rel}: {flag.name} is {values.type}, not an integer 0 or 1 flag")
            continue
        outside = pc.invert(pc.is_in(values, pa.array([0, 1], values.type)))
        bad = values.null_count + (pc.sum(outside).as_py() or 0)
        if bad:
            failures.append(f"{rel}: {flag.name} is not 0 or 1 on {bad} row(s)")
        if flag.name == f"has_{block.name}":
            gated = "feature"
        elif flag.name == f"{LABEL_PREFIX}has_{block.name}":
            gated = "label"
        else:
            continue
        zero = pc.fill_null(pc.equal(values, 0), False)
        if not pc.any(zero).as_py():
            continue
        for column in (c for c in declared if c.kind == gated and c.name in names):
            valued = pc.sum(pc.and_(zero, pc.is_valid(_column(path, column.name)))).as_py()
            if valued:
                failures.append(
                    f"{rel}: {column.name} holds a value on {valued} row(s) of {flag.name} 0"
                )


def _source_warnings(
    root: Path, name: str, year: int, footers: dict[str, list[str]], warnings: list[str]
) -> None:
    """The block's build-record inputs of `year` whose row groups may mix holdout days."""
    record = root / BUILD_DIR / f"{name}-{year}.json"
    if not record.is_file():
        return
    inputs = json.loads(record.read_text(encoding="utf-8")).get("inputs", {})
    frame_prefix = FRAME_SUBDIR.as_posix() + "/"
    for relative in sorted(inputs):
        if relative.startswith(frame_prefix):
            continue  # the spine file a block was aligned to: checked as a frame file
        if not relative.endswith(".parquet"):
            continue  # not a table, such as the board lag file (captures, board_<cp>, pairs)
        if relative not in footers:
            source = paths.data_dir() / relative
            footers[relative] = _mixed_groups(source) if source.is_file() else []
        for problem in footers[relative]:
            warnings.append(f"block {name!r}: source {relative} {problem}")


def _day_bounds(path: Path) -> list[tuple[int, date | None, date | None]]:
    """Each non-empty row group's (index, min, max) race_date from the footer (None: no
    statistics); no group when the file has no race_date."""
    meta = pq.read_metadata(path)
    out = []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        chunk = next(
            (
                group.column(c)
                for c in range(group.num_columns)
                if group.column(c).path_in_schema == DATE_COLUMN
            ),
            None,
        )
        if chunk is None:
            return []
        if group.num_rows == 0:
            continue
        stats = chunk.statistics
        if stats is None or not stats.has_min_max:
            out.append((g, None, None))
        else:
            out.append((g, stats.min, stats.max))
    return out


def _mixed_groups(path: Path) -> list[str]:
    """Why each row group of `path` may mix a holdout day with development days."""
    problems = []
    for g, low, high in _day_bounds(path):
        if low is None or high is None:
            problems.append(f"row group {g} has no race_date statistics: a mix is not ruled out")
            continue
        if low == high:
            continue
        span = (low + timedelta(days=k) for k in range((high - low).days + 1))
        if {holdout.is_holdout_day(COUNTRY, d) for d in span} == {True, False}:
            problems.append(
                f"row group {g} ({low.isoformat()} to {high.isoformat()}) mixes holdout days "
                "with development days"
            )
    return problems
