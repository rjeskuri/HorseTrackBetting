"""Synthetic frame blocks, their files and their expected rows for the load and mask tests (#894).

Nothing here calls `frame.load` or `frame.mask`: every expected row is worked out from the
synthetic declarations below.

- `BLOCKS` maps block name to `spec.Block`, in this order: the real spine block, the runners blocks
  `card` (avail), `odds` (avail), `horse` (static), `result` (label), `extra` (pending), then the
  pairs blocks `pairs_board` and `log_pairs` (avail, key `PAIRS_KEY`). Their `build` is never
  called: the tests write the files themselves (`write_frame`, `write_pairs`), uncompressed and
  without dictionaries so a test can poison one column chunk (`poison_column`).
- `frame_rows(years, names)` is the joined frame by the ticket's rules: the spine rows of each year
  in the spine's order (`frame_synth.expected_spine`), each with the non-key columns of the named
  blocks. `frame_of(rows, names)` is a DataFrame of such rows in the stored dtypes.
- `plain(df)` turns a frame into dicts of plain values (null as None, a UTC time as an aware
  datetime, race_date as a date), the form `frame_rows` gives.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
# (its own block: the frame package of #893)
from horsetrack.countries.japan.frame.blocks.spine import BLOCKS as SPINE_BLOCKS
from horsetrack.countries.japan.frame.spec import Block, Column

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

YEARS = (2003, 2004)
SPINE = "spine"
SPINE_COLUMNS = fs.SPINE_COLUMNS
KEYS = ("race_id", "horse_id")
PAIRS_KEY = ("race_id", "pool", "checkpoint", "combo")
POOLS = ("QUINELLA", "BRACKET_QUINELLA")

# NAK:02 posts at 8:50 JST (23:50 UTC the day before); NII:12 has no post time; 2004 is the next
# year. Horse ids end in distinct five-digit numbers, so every derived value differs per runner.
RACES = (
    Race("jra:2003-10-04:TOK:11", "15:40"),
    Race("jra:2003-10-04:NAK:02", "8:50"),
    Race("jra:2003-10-05:KYO:01", "10:01"),
    Race("jra:2003-10-05:NII:12", None),
    Race("jra:2004-01-05:KYO:01", "10:01"),
    Race("jra:2004-01-06:TOK:03", "12:15"),
)
RUNNERS = (
    Runner("jra:2003-10-04:TOK:11", "2003011103", 3),
    Runner("jra:2003-10-04:TOK:11", "2003011101", 1),
    Runner("jra:2003-10-04:TOK:11", "2003011102", 2),
    Runner("jra:2003-10-04:NAK:02", "2003000202", 2),
    Runner("jra:2003-10-04:NAK:02", "2003000201", 1),
    Runner("jra:2003-10-05:KYO:01", "2003050101", 1),
    Runner("jra:2003-10-05:KYO:01", "2003050102", 2),
    Runner("jra:2003-10-05:NII:12", "2003051201", 1),
    Runner("jra:2004-01-05:KYO:01", "2004060102", 2),
    Runner("jra:2004-01-05:KYO:01", "2004060101", 1),
    Runner("jra:2004-01-06:TOK:03", "2004070301", 1),
)
CARD_GAP = frozenset({"2003011103", "2004060102"})  # has_card 0: card features and avail null
SEX_NULL = frozenset({"2003050102"})  # supplied, but card_sex null
ODDS_NULL = frozenset({"2003000202"})  # supplied, but odds_win null
LABEL_NULL = frozenset({"2003011102"})  # y_finish and y_has_result null
HAS_HORSE_NULL = frozenset({"2003000201"})  # has_horse null (a has_ null for the fill test)
EXTRA_NULL = frozenset({"2003050101"})  # extra_x null, has_extra 0

ARROW = {
    "string": pa.string(),
    "float64": pa.float64(),
    "int64": pa.int64(),
    "int8": pa.int8(),
    "date32": pa.date32(),
    "timestamp[us, UTC]": pa.timestamp("us", tz="UTC"),
}
NUMERIC = ("float64", "int64", "int8")


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def jst_midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=fs.TOKYO).astimezone(timezone.utc)


def number(row: dict) -> int:
    return int(row["horse_id"]) % 100000


@dataclass(frozen=True)
class Fixture:
    """A synthetic block: its declaration and each non-key column's value for a spine row."""

    block: Block
    values: dict[str, Callable[[dict], object]]


def _never(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    raise AssertionError("load and mask never build a block")


def _col(name: str, kind: str, dtype: str) -> Column:
    return Column(name, kind, dtype, "synthetic", "synthetic (#894 tests)")


def _block(
    name: str,
    rule: str,
    columns: list[tuple[str, str, str, Callable[[dict], object]]],
    *,
    panel: str = "runners",
    key: tuple[str, ...] = KEYS,
) -> Fixture:
    declared = [_col(k, "key", "string") for k in key]
    declared += [_col(n, kind, dtype) for n, kind, dtype, _ in columns]
    block = Block(
        name=name,
        panel=panel,
        rule=rule,
        sources=("synthetic",),
        build=_never,
        columns=lambda: list(declared),
        key=key,
    )
    return Fixture(block, {n: value for n, _, _, value in columns})


def _gap(row: dict) -> bool:
    return row["horse_id"] in CARD_GAP


def _priced(row: dict) -> bool:
    return row["post_utc"] is not None


CARD = _block(
    "card",
    "avail",
    [
        ("card_weight", "feature", "float64", lambda r: None if _gap(r) else number(r) / 4),
        (
            "card_sex",
            "feature",
            "string",
            lambda r: (
                None if _gap(r) or r["horse_id"] in SEX_NULL else ("F" if number(r) % 2 else "M")
            ),
        ),
        (
            "card_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            lambda r: None if _gap(r) else jst_midnight(r["race_date"]),
        ),
        ("has_card", "has", "int8", lambda r: 0 if _gap(r) else 1),
    ],
)
ODDS = _block(
    "odds",
    "avail",
    [
        (
            "odds_win",
            "feature",
            "float64",
            lambda r: number(r) / 10 + 1 if _priced(r) and r["horse_id"] not in ODDS_NULL else None,
        ),
        (
            "odds_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            lambda r: r["post_utc"] - timedelta(minutes=10) if _priced(r) else None,
        ),
        ("has_odds", "has", "int8", lambda r: 1 if _priced(r) else 0),
    ],
)
HORSE = _block(
    "horse",
    "static",
    [
        ("horse_sire", "feature", "string", lambda r: f"S{number(r) % 7}"),
        ("horse_birth_year", "feature", "int64", lambda r: int(r["horse_id"][:4]) - 3),
        ("has_horse", "has", "int8", lambda r: None if r["horse_id"] in HAS_HORSE_NULL else 1),
    ],
)
RESULT = _block(
    "result",
    "label",
    [
        (
            "y_finish",
            "label",
            "float64",
            lambda r: None if r["horse_id"] in LABEL_NULL else float(r["horse_no"]),
        ),
        ("y_has_result", "has", "int8", lambda r: None if r["horse_id"] in LABEL_NULL else 1),
    ],
)
EXTRA = _block(
    "extra",
    "pending",
    [
        (
            "extra_x",
            "feature",
            "float64",
            lambda r: None if r["horse_id"] in EXTRA_NULL else (number(r) % 1000) * 0.25,
        ),
        ("extra_avail_utc", "avail", "timestamp[us, UTC]", lambda r: None),
        ("has_extra", "has", "int8", lambda r: 0 if r["horse_id"] in EXTRA_NULL else 1),
    ],
)
RUNNER_FIXTURES = {f.block.name: f for f in (CARD, ODDS, HORSE, RESULT, EXTRA)}
RUNNER_BLOCKS = tuple(RUNNER_FIXTURES)

PAIRS_BOARD = _block(
    "pairs_board",
    "avail",
    [
        ("pair_odds", "feature", "float64", lambda r: r["pair_odds"]),
        ("y_pair_dividend", "label", "float64", lambda r: r["y_pair_dividend"]),
        ("pairs_board_avail_utc", "avail", "timestamp[us, UTC]", lambda r: r["avail"]),
        ("has_pairs_board", "has", "int8", lambda r: 1),
    ],
    panel="pairs",
    key=PAIRS_KEY,
)
LOG_PAIRS = _block(
    "log_pairs",
    "avail",
    [
        ("log_pair_odds", "feature", "float64", lambda r: r["log_pair_odds"]),
        ("log_pairs_avail_utc", "avail", "timestamp[us, UTC]", lambda r: r["avail"]),
        ("has_log_pairs", "has", "int8", lambda r: 1),
    ],
    panel="pairs",
    key=PAIRS_KEY,
)
PAIR_FIXTURES = {f.block.name: f for f in (PAIRS_BOARD, LOG_PAIRS)}
PAIRS_CHECKPOINTS = {"pairs_board": ("eve", "morning", "t6"), "log_pairs": ("t3", "t2")}
PAIR_RACES = {2003: "jra:2003-10-04:TOK:11", 2004: "jra:2004-01-05:KYO:01"}
COMBOS = ("1-2", "1-3", "2-3")

BLOCKS: dict[str, Block] = {
    SPINE: SPINE_BLOCKS[0],
    **{n: f.block for n, f in RUNNER_FIXTURES.items()},
    **{n: f.block for n, f in PAIR_FIXTURES.items()},
}


def declared(name: str) -> list[Column]:
    return list(BLOCKS[name].columns())


def non_key_columns(name: str) -> list[str]:
    if name == SPINE:
        return list(SPINE_COLUMNS)
    key = BLOCKS[name].key
    return [c.name for c in declared(name) if c.name not in key]


def column_kinds() -> dict[str, tuple[str, str]]:
    """Every non-key column of a runners block: name -> (kind, dtype)."""
    out = {}
    for name in RUNNER_BLOCKS:
        for c in declared(name):
            if c.kind != "key":
                out[c.name] = (c.kind, c.dtype)
    return out


def columns_of(names: Iterable[str]) -> list[str]:
    """The spine's columns, then each named block's non-key columns, in declaration order."""
    out = list(SPINE_COLUMNS)
    for name in names:
        if name != SPINE:
            out += non_key_columns(name)
    return out


# ---------------------------------------------------------------------------------------------
# Rows and files
# ---------------------------------------------------------------------------------------------


def spine_rows(year: int) -> list[dict]:
    return fs.expected_spine(RACES, RUNNERS, year)


def block_rows(name: str, year: int) -> list[dict]:
    fixture = RUNNER_FIXTURES[name]
    return [
        {**{k: r[k] for k in KEYS}, **{c: value(r) for c, value in fixture.values.items()}}
        for r in spine_rows(year)
    ]


def frame_rows(years: Iterable[int], names: Sequence[str]) -> list[dict]:
    """The joined frame of `years` with the named runners blocks, by the ticket's rules."""
    out = []
    for year in years:
        for r in spine_rows(year):
            row = dict(r)
            for name in names:
                for column, value in RUNNER_FIXTURES[name].values.items():
                    row[column] = value(r)
            out.append(row)
    return out


def schema_of(columns: Sequence[str]) -> pa.Schema:
    dtypes = {c.name: c.dtype for name in BLOCKS for c in declared(name)}
    return pa.schema([(c, ARROW[dtypes[c]]) for c in columns])


def frame_of(rows: list[dict], names: Sequence[str]) -> pd.DataFrame:
    """`rows` as a DataFrame in the stored dtypes (a pyarrow table's `to_pandas`)."""
    columns = columns_of(names)
    table = pa.Table.from_pylist([{c: r[c] for c in columns} for r in rows], schema_of(columns))
    return table.to_pandas()


def frame_root(data: Path) -> Path:
    return data / "processed" / "japan" / "frame"


def block_path(data: Path, name: str, year: int) -> Path:
    return frame_root(data) / BLOCKS[name].panel / name / f"{year}.parquet"


def write_rows(path: Path, rows: list[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([{c: r[c] for c in columns} for r in rows], schema_of(columns))
    pq.write_table(table, path, compression="none", use_dictionary=False)


def write_frame(data: Path, years: Iterable[int] = YEARS) -> None:
    """The spine and every runners block of `years`, as the build lays them out."""
    for year in years:
        write_rows(block_path(data, SPINE, year), spine_rows(year), SPINE_COLUMNS)
        for name in RUNNER_BLOCKS:
            write_rows(
                block_path(data, name, year),
                block_rows(name, year),
                [c.name for c in declared(name)],
            )


def pair_rows(name: str, year: int) -> list[dict]:
    """A pairs block's rows of `year`, in key order; values distinct per row."""
    rows = []
    race = PAIR_RACES[year]
    post = fs.post_utc_of(fs.day_of(race), next(r.post for r in RACES if r.race_id == race))
    for i, (pool, checkpoint, combo) in enumerate(
        (p, cp, c) for p in POOLS for cp in PAIRS_CHECKPOINTS[name] for c in COMBOS
    ):
        value = (year - 2000) * 100 + i + (0.5 if name == "log_pairs" else 0.25)
        rows.append(
            {
                "race_id": race,
                "pool": pool,
                "checkpoint": checkpoint,
                "combo": combo,
                "pair_odds": value,
                "y_pair_dividend": value * 100,
                "log_pair_odds": value,
                "avail": post - timedelta(minutes=i + 1),
            }
        )
    return sorted(rows, key=lambda r: tuple(r[k] for k in PAIRS_KEY))


def write_pairs(data: Path, years: Iterable[int] = YEARS) -> None:
    """Every pairs block's file of `years`, its rows written out of key order."""
    for year in years:
        for name, fixture in PAIR_FIXTURES.items():
            rows = [
                {**{k: r[k] for k in PAIRS_KEY}, **{c: v(r) for c, v in fixture.values.items()}}
                for r in pair_rows(name, year)
            ]
            rows = rows[1::2] + rows[::2][::-1]
            write_rows(block_path(data, name, year), rows, [c.name for c in declared(name)])


def poison_column(path: Path, column: str) -> None:
    """Overwrite every chunk of `column` in `path` with 0xFF bytes: a read of that column fails,
    a read of any other column still works (the file is uncompressed, without dictionaries)."""
    meta = pq.read_metadata(path)
    data = bytearray(path.read_bytes())
    hit = 0
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        for c in range(group.num_columns):
            chunk = group.column(c)
            if chunk.path_in_schema == column:
                lo = chunk.data_page_offset
                data[lo : lo + chunk.total_compressed_size] = b"\xff" * chunk.total_compressed_size
                hit += 1
    assert hit, f"{path} has no column {column}"
    path.write_bytes(bytes(data))


def garble(path: Path) -> None:
    """`path` becomes bytes no Parquet reader can open."""
    path.write_bytes(b"not a parquet file " * 64)


# ---------------------------------------------------------------------------------------------
# Plain values
# ---------------------------------------------------------------------------------------------


def plain_value(column: str, value: object) -> object:
    if value is None or (not isinstance(value, (str, bytes)) and _isna(value)):
        return None
    if column == "race_date":
        return pd.Timestamp(value).date()
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        assert value.tzinfo is not None, f"{column}: a naive time {value!r}"
        return value.astimezone(timezone.utc)
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value


def _isna(value: object) -> bool:
    try:
        out = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(out) if isinstance(out, bool) or not hasattr(out, "__len__") else False


def plain(frame: pd.DataFrame) -> list[dict]:
    return [
        {c: plain_value(c, v) for c, v in zip(frame.columns, values, strict=True)}
        for values in frame.itertuples(index=False, name=None)
    ]


def plain_rows(rows: list[dict], columns: Sequence[str]) -> list[dict]:
    return [{c: plain_value(c, r[c]) for c in columns} for r in rows]


def is_null(value: object) -> bool:
    return plain_value("", value) is None
