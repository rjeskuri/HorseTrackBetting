"""Private bet ledgers: every option's settled tickets per race in one format (#1023, epic #1022).

A ledger is one parquet file per frozen family, `LEDGER_COLUMNS`, one settled ticket a row: stake
and paid in yen (a refund pays the stake back), `option_id` the option's leaderboard id, `placebo`
whether the ticket is a placebo twin's. `write_ledger` writes
`<out_dir>/<family_id>-<spec_hash[:12]>.parquet`, `out_dir` by default
`$HORSETRACK_DATA_DIR/reports/ledgers`; before it writes anything (no file, no folder) it refuses a
path inside the repository (`LicensedOutputInRepo`, D21: the ledgers are built on JRA-VAN boards and
dividends), a row on a holdout day (D14) and a bets frame without a ledger column. `read_ledgers`
reads only the ledger columns, kept to the given options.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horsetrack.core import env
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside
from horsetrack.core.paths import reports_dir

COUNTRY = "japan"
LEDGER_COLUMNS = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("option_id", pa.string()),
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("meeting_id", pa.string()),
        ("checkpoint", pa.int64()),
        ("pool", pa.string()),
        ("combination", pa.string()),
        ("stake", pa.float64()),
        ("paid", pa.float64()),
        ("placebo", pa.bool_()),
    ]
)


class HoldoutDayInLedger(ValueError):
    """A ledger row is on a holdout day: nothing was written."""


def ledger_path(family_id: str, spec_hash: str, out_dir: Path | str | None = None) -> Path:
    """Where `write_ledger` writes the family's ledger."""
    if not family_id or "/" in family_id or os.sep in family_id or family_id.startswith("."):
        raise ValueError(f"{family_id!r} is not a family id a file can be named after")
    if len(spec_hash) < 12:
        raise ValueError(f"spec hash {spec_hash!r} is shorter than 12 characters")
    folder = reports_dir() / "ledgers" if out_dir is None else Path(out_dir)
    return folder / f"{family_id}-{spec_hash[:12]}.parquet"


def _table(bets: pd.DataFrame, family_id: str) -> pa.Table:
    """The ledger's rows as an Arrow table of `SCHEMA`; KeyError for a missing column, ValueError
    for a row of another family or a row without a race date, stake or paid."""
    frame = bets if "family_id" in bets.columns else bets.assign(family_id=family_id)
    missing = [c for c in LEDGER_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"the bets lack the ledger column(s) {missing}: nothing was written")
    frame = frame.loc[:, list(LEDGER_COLUMNS)]
    other = sorted(set(frame["family_id"].astype(str)) - {family_id})
    if other:
        raise ValueError(f"the bets hold rows of other families {other[:3]}, not {family_id}")
    days = pd.to_datetime(frame["race_date"])
    if days.isna().any():
        raise ValueError("a ledger row has no race_date: nothing was written")
    for column in ("stake", "paid", "checkpoint"):
        if frame[column].isna().any():
            raise ValueError(f"a ledger row has no {column}: nothing was written")
    data = {
        "family_id": frame["family_id"].astype(str).tolist(),
        "option_id": frame["option_id"].astype(str).tolist(),
        "race_id": frame["race_id"].astype(str).tolist(),
        "race_date": [d.date() for d in days],
        "meeting_id": frame["meeting_id"].astype(str).tolist(),
        "checkpoint": frame["checkpoint"].astype("int64").tolist(),
        "pool": frame["pool"].astype(str).tolist(),
        "combination": frame["combination"].astype(str).tolist(),
        "stake": frame["stake"].astype("float64").tolist(),
        "paid": frame["paid"].astype("float64").tolist(),
        "placebo": frame["placebo"].astype(bool).tolist(),
    }
    return pa.table(data, schema=SCHEMA)


class LedgerWriter:
    """One ledger written chunk by chunk (`open_ledger`): each chunk is checked as `write_ledger`
    checks its bets before any of it is written; the file appears at `path` only on `close`."""

    BUFFER_ROWS = 250_000

    def __init__(self, path: Path, family_id: str) -> None:
        self.path, self.family_id = path, family_id
        self.rows = 0
        self._tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
        self._writer: pq.ParquetWriter | None = None
        self._buffer: list[pa.Table] = []
        self._buffered = 0

    def add(self, bets: pd.DataFrame) -> None:
        """Check one chunk of settled tickets (module docstring) and queue it for the file."""
        table = _table(bets, self.family_id)
        days = set(table.column("race_date").to_pylist())
        held = sorted(d for d in days if is_holdout_day(COUNTRY, d))
        if held:
            raise HoldoutDayInLedger(
                f"{len(held)} holdout day(s) in the ledger (first {held[0]}): nothing was written"
            )
        self._buffer.append(table)
        self._buffered += table.num_rows
        self.rows += table.num_rows
        if self._buffered >= self.BUFFER_ROWS:
            self._flush()

    def _flush(self) -> None:
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self._tmp, SCHEMA)
        if self._buffer:
            self._writer.write_table(pa.concat_tables(self._buffer))
        self._buffer, self._buffered = [], 0

    def close(self) -> Path:
        """Write what is queued and move the file to `path`."""
        self._flush()
        assert self._writer is not None
        self._writer.close()
        os.replace(self._tmp, self.path)
        return self.path

    def abort(self) -> None:
        """Drop the ledger: no file at `path`, no temporary file."""
        if self._writer is not None:
            self._writer.close()
        self._tmp.unlink(missing_ok=True)


@contextmanager
def open_ledger(
    *, family_id: str, spec_hash: str, out_dir: Path | str | None = None
) -> Iterator[LedgerWriter]:
    """A `LedgerWriter` for the family's ledger, refused (`LicensedOutputInRepo`) inside the
    repository before anything is written; on an error in the block no ledger is written."""
    path = ledger_path(family_id, spec_hash, out_dir)
    root = env.repo_root()
    if is_inside(path, root):
        raise LicensedOutputInRepo(
            f"{path} is inside the repository at {root}; a ledger is built on JRA-VAN (D21): "
            "write it under $HORSETRACK_DATA_DIR"
        )
    writer = LedgerWriter(path, family_id)
    try:
        yield writer
        writer.close()
    except BaseException:
        writer.abort()
        raise


def write_ledger(
    bets: pd.DataFrame, *, family_id: str, spec_hash: str, out_dir: Path | str | None = None
) -> Path:
    """Write the family's ledger atomically and return its path (module docstring). A bets frame
    without family_id takes the keyword's."""
    with open_ledger(family_id=family_id, spec_hash=spec_hash, out_dir=out_dir) as writer:
        writer.add(bets)
    return writer.path


def read_ledgers(
    paths: Iterable[Path | str], *, options: Iterable[str] | None = None
) -> pd.DataFrame:
    """The ledgers' rows concatenated, only `LEDGER_COLUMNS` in that order, and only the rows
    whose option_id is in `options` when given."""
    wanted = None if options is None else sorted({str(o) for o in options})
    filters = None if wanted is None else [("option_id", "in", wanted)]
    tables = []
    for path in paths:
        if wanted == []:
            break
        tables.append(pq.read_table(path, columns=list(LEDGER_COLUMNS), filters=filters))
    if not tables:
        return SCHEMA.empty_table().to_pandas()
    return pa.concat_tables([t.cast(SCHEMA) for t in tables]).to_pandas()
