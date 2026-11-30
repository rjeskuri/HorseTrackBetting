"""JV-Data DM (time-type) and TM (match-type) data-mining predictions into the jravan
`mining_predictions` table (ticket #406).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.mining`:
- `MINING_PREDICTIONS_SCHEMA: pyarrow.Schema`: `jurisdiction` string, `race_id` string,
  `race_date` date32, `venue` string, `race_no` int64, `horse_no` int64, `kind` string, `value`
  float64, `error_plus_s` float64, `error_minus_s` float64, `rank` int64, `data_kubun` string,
  `created_utc` timestamp[us, UTC], in that order.
- `mining_rows(record_type: str, cols: Mapping[str, numpy.ndarray]) -> pyarrow.Table`:
  `record_type` is `DM` or `TM` (anything else a ValueError), `cols` is `records.decode` of
  records of that type; the rows of those records (no version is dropped here), schema
  `MINING_PREDICTIONS_SCHEMA`, ranks included (row order not pinned).
- `build_mining_predictions(*, years=None, raw=None, out=None, chunk_records: int = 500)
  -> records.BuildReport`: reads `<raw>/stored/MING/DM/<YYYY>.jvd` and
  `<raw>/stored/MING/TM/<YYYY>.jvd` (`raw` the export root, default `paths.raw_dir('jravan')`;
  `years` None reads every year file of either folder; a year with only one of the two files reads
  that one alone) with `spec.record_spec('DM')` and `spec.record_spec('TM')`; keeps one version per
  race and record type, JRA venues only, no holdout day; writes `<out>/mining_predictions.parquet`
  (`out` a folder, default `paths.processed_dir('jravan')`): schema `MINING_PREDICTIONS_SCHEMA`,
  rows sorted by `race_id`, `kind`, `horse_no` (numeric), byte-stable, the same bytes whatever
  `chunk_records`. The report's name is `mining`; `counts['rows']` is the rows written and
  `counts['holdout_skipped']` the records on a holdout day; counts only, every one an int.
- Refusals, each before anything is written (a table already there is left as it was): `years`
  None and no `<YYYY>.jvd` in either folder (or no folder) raises FileNotFoundError, and the
  command exits non-zero; an `out` that resolves inside the repository (a relative `out` from the
  cwd) raises `paths.DataDirInsideRepo`, as `paths.outside_repo` does.
- `horsetrack japan jravan mining`: the same build, then `records.write_build_report`
  (`<reports dir>/jravan-mining.json`).
- Every version (#826): the same build also writes `<out>/mining_prediction_versions.parquet`,
  schema `MINING_PREDICTIONS_SCHEMA`, every version of every race and kind (JRA venues only, no
  holdout day), one version per (race_id, kind, created_utc) (a tie to the later record), each
  version's rows as `mining_rows` gives them (its own ranks, `data_kubun`, `created_utc`); a version
  with a null `created_utc` is kept too; a deletion version (`データ区分` 0) is kept as at least one
  row with `data_kubun` '0' and a null `value` and `rank`. Rows sorted by `race_id`, `kind`,
  `created_utc`, `horse_no`; byte-stable, the same bytes whatever `chunk_records`; written through
  a tmp file like the table, refused (and left as it was) with it. `mining_predictions.parquet`
  is unchanged: the latest version only, the same bytes as a build given the latest records alone.
  `counts['versions']` is the number of versions written.
- `mining_at(race_id: str, kind: str, t: datetime, *, folder: Path | None = None)
  -> pandas.DataFrame`: from `<folder>/mining_prediction_versions.parquet` (`folder` default
  `paths.processed_dir('jravan')`), the rows of the latest version of (race_id, kind) whose
  `created_utc <= t` (rule C, #406; a null `created_utc` never qualifies), columns
  `MINING_PREDICTIONS_SCHEMA.names`, sorted by `horse_no`; an empty frame with those columns when
  no version qualifies or the latest one that does is a deletion. `t` must be timezone-aware (a
  naive `t` raises ValueError) and is compared as an instant; a `kind` other than DM or TM raises
  ValueError; no versions file in `folder` raises FileNotFoundError.
- `dump.MAPPED` gains `("MING", "DM")` and `("MING", "TM")` (test_jravan_dump.py), and
  `model_inputs.yaml`'s `mining_predictions` names this table (test_data_coverage.py accepts it
  as a jravan-only table).
- `mining_predictions` is not in `schemas.TABLES`. Its rule in `config/availability.yaml` is the
  owner's (rule C, his answer on #406, 2026-11-28): `kind: column` on `created_utc`, no fallback
  and no label columns, so a DM or TM row is in `read_asof` and `asof_join` at t once its kept
  record's `created_utc <= t`, never before; a record created after the post is never in a view
  before that race.

The workbook items each column comes from (`records.decode` keys; names as `spec.record_spec`
returns them):
- `race_id`: `keys.race_id(開催年, 開催月日, 競馬場コード, レース番号)`; `race_date`, `venue`,
  `race_no` as in the race id. Only JRA venues (01-10) are kept; `jurisdiction` is `jra`.
- `kind`: the record type, `DM` or `TM`.
- One row per slot of `マイニング予想` whose `馬番` is a positive integer: `horse_no` that number.
  A blank, zero or non-numeric `馬番` writes no row.
- DM: `value` is `予想走破タイム` in seconds (minutes, then seconds to the hundredth: the last
  four digits are SSff, the digits before them the minutes); `error_plus_s` and `error_minus_s`
  are `予想誤差(信頼度)＋` and `予想誤差(信頼度)－` in seconds (hundredths). TM: `value` is
  `予測スコア` (tenths); both errors null. A value or an error that is blank or not a number is
  null (the runner's row stays: null where unset). An all-zero DM time is unset too (null value,
  null rank, its errors as printed); a zero TM score is a value (0.0, ranked as any other score).
- `rank`, per race and kind over the rows with a value: DM ascending time (the fastest is 1), TM
  descending score (the highest is 1); ties share the lowest rank (1, 1, 3); a null value has a
  null rank.
- `data_kubun`: `データ区分` of the record kept. `created_utc`: `データ作成年月日` +
  `データ作成時分` (HHMM) on the JST clock, as UTC; null when either is blank or invalid.
- One version per race and record type, on `開催年`, `開催月日`, `競馬場コード`, `開催回[第N回]`,
  `開催日目[N日目]`, `レース番号`: the latest by (`データ作成年月日`, `データ作成時分`), a tie to
  the later record; a race whose latest record of a type is a deletion (`データ区分` 0) has no
  rows of that kind (the other kind's rows stay).
- A record whose race date is a holdout day (`is_holdout_day('japan', race_date)`) writes no row
  and counts in `holdout_skipped`.

Every layout here is made up in the workbook's shape (`jravan_workbook.write_workbook`): the item
names are the workbook's, the widths of the time, the errors and the score, the repeat counts and
so every position are invented, so nothing may be sliced by hand. Every record and value is
invented too (D21), and expected rows are written out by hand.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store import schemas, tables
from horsetrack.core.store.asof import (
    asof_join,
    load_availability,
    read_asof,
)
from horsetrack.countries.japan.research import coverage as cv

# isort: split
# (its own block: the sibling helper module, then the module this ticket creates)
import jravan_workbook as wb

from horsetrack.countries.japan.jravan import mining, records, spec

SOURCE = "jravan"
NAME = "mining_predictions"
FILENAME = "mining_predictions.parquet"
VERSIONS = "mining_prediction_versions.parquet"  # every version (#826)
REPO_ROOT = Path(__file__).resolve().parents[3]
UTC = timezone.utc
EXPECTED_SCHEMA = [
    ("jurisdiction", pa.string()),
    ("race_id", pa.string()),
    ("race_date", pa.date32()),
    ("venue", pa.string()),
    ("race_no", pa.int64()),
    ("horse_no", pa.int64()),
    ("kind", pa.string()),
    ("value", pa.float64()),
    ("error_plus_s", pa.float64()),
    ("error_minus_s", pa.float64()),
    ("rank", pa.int64()),
    ("data_kubun", pa.string()),
    ("created_utc", pa.timestamp("us", tz="UTC")),
]
COLUMNS = [name for name, _ in EXPECTED_SCHEMA]
VENUES = {  # number -> short code, as config/jra.yaml lists them
    "01": "SAP", "02": "HAK", "03": "FKS", "04": "NII", "05": "TOK",
    "06": "NAK", "07": "CKY", "08": "KYO", "09": "HSN", "10": "KOK",
}  # fmt: skip

# ------------------------------------------------------------------------------------------------
# Made-up DM and TM layouts: the workbook's item names, invented widths and repeats

TIME = 6  # bytes of 予想走破タイム (invented): MMSSff
ERR = 5  # bytes of each 予想誤差 (invented): hundredths of a second
SCORE = 5  # bytes of 予測スコア (invented): tenths
SLOTS = {"DM": 8, "TM": 7}  # repeats of マイニング予想 (invented)
GROUP = "マイニング予想"
HORSE = "馬番"
DM_SUBS = ((HORSE, 2), ("予想走破タイム", TIME), ("予想誤差(信頼度)＋", ERR),
           ("予想誤差(信頼度)－", ERR))  # fmt: skip
TM_SUBS = ((HORSE, 2), ("予測スコア", SCORE))
SUBS = {"DM": DM_SUBS, "TM": TM_SUBS}

HEAD = (
    ("レコード種別ID", 2),
    ("データ区分", 1),
    ("データ作成年月日", 8),
    ("開催年", 4),
    ("開催月日", 4),
    ("競馬場コード", 2),
    ("開催回[第N回]", 2),
    ("開催日目[N日目]", 2),
    ("レース番号", 2),
    ("データ作成時分", 4),
)


@cache
def section(rt: str) -> wb.Section:
    number = {"DM": 28, "TM": 29}[rt]
    rows: list[wb.Row] = []
    pos = 1
    for no, (name, length) in enumerate(HEAD, start=1):
        if no == 1:
            rows.append(wb.item(1, name, 1, length, key="●", initial=rt, desc=wb.id_desc(rt)))
        else:
            rows.append(wb.item(no, name, pos, length, desc="（架空）"))
        pos += length
    subs = SUBS[rt]
    width = sum(n for _, n in subs)
    no = len(HEAD) + 1
    rows.append(wb.group(no, f"<{GROUP}>", pos, width, SLOTS[rt], desc="予想（架空）"))
    rel = 1
    for i, (name, length) in enumerate(subs):
        rows.append(wb.sub(wb.letter_code(i), name, rel, length, desc="値（架空）"))
        rel += length
    pos += width * SLOTS[rt]
    rows.append(wb.item(no + 1, "レコード区切", pos, 2, desc="区切（架空）"))
    return wb.Section(number, f"予想{rt}（架空）", pos + 1, tuple(rows))


def write_mining_workbook(path: Path) -> Path:
    decoy = wb.simple_section(1, "XQ", "架空その他", [("架空項目", 6)])
    return wb.write_workbook(path, [decoy, section("DM"), section("TM")], [])


def fit(value: str, length: int) -> str:
    """A field as printed: `value` at the field's exact width, or blank."""
    if value and len(value) != length:
        raise ValueError(f"{value!r} is not {length} wide")
    return value or " " * length


# A slot as printed: DM (馬番, 予想走破タイム, 予想誤差＋, 予想誤差－), TM (馬番, 予測スコア);
# each a string at its width or "" for blank.
Slot = tuple[str, ...]


@dataclass
class Rec:
    """One made-up DM or TM record; slots past `slots` are blank."""

    rt: str = "DM"
    year: str = "2024"
    mmdd: str = "0601"
    venue: str = "05"
    race: str = "11"
    kai: str = "03"
    nichi: str = "02"
    kubun: str = "7"
    created: str = "20240603"
    hhmm: str = "1350"
    slots: Sequence[Slot] = field(default_factory=list)

    def record(self) -> bytes:
        head = (self.rt, self.kubun, self.created, self.year, self.mmdd, self.venue, self.kai,
                self.nichi, self.race, self.hhmm)  # fmt: skip
        out = [fit(v, n) for v, (_, n) in zip(head, HEAD, strict=True)]
        subs = SUBS[self.rt]
        assert len(self.slots) <= SLOTS[self.rt], self.slots
        for r in range(SLOTS[self.rt]):
            slot = self.slots[r] if r < len(self.slots) else ("",) * len(subs)
            assert len(slot) == len(subs), slot
            out += [fit(v, n) for v, (_, n) in zip(slot, subs, strict=True)]
        body = "".join(out).encode("cp932")
        assert len(body) == section(self.rt).length - 2
        return body + b"\r\n"


def tm(**kwargs) -> Rec:
    return Rec(rt="TM", **kwargs)


# ------------------------------------------------------------------------------------------------
# Helpers

# (race_id, kind, horse_no, value, error_plus_s, error_minus_s, rank)
Row = tuple[str, str, int, "float | None", "float | None", "float | None", "int | None"]


def r2(v: float | None) -> float | None:
    return None if v is None else round(v, 2)


def check_schema(schema: pa.Schema) -> None:
    assert [(f.name, f.type) for f in schema] == EXPECTED_SCHEMA


def rows_of(table: pa.Table) -> list[Row]:
    """(race_id, kind, horse_no, value, error_plus_s, error_minus_s, rank) per row, in table
    order, after checking the columns derived from the race id."""
    assert table.schema.names == COLUMNS
    out = []
    for r in table.to_pylist():
        jurisdiction, day, venue, race_no = r["race_id"].split(":")
        assert r["jurisdiction"] == "jra" == jurisdiction, r
        assert r["race_date"] == date.fromisoformat(day), r
        assert r["venue"] == venue, r
        assert r["race_no"] == int(race_no), r
        out.append(
            (r["race_id"], r["kind"], r["horse_no"], r2(r["value"]), r2(r["error_plus_s"]),
             r2(r["error_minus_s"]), r["rank"])
        )  # fmt: skip
    return out


def stamps_of(table: pa.Table) -> dict[tuple[str, str], set]:
    """(data_kubun, created_utc) per (race_id, kind)."""
    out: dict[tuple[str, str], set] = {}
    for r in table.to_pylist():
        out.setdefault((r["race_id"], r["kind"]), set()).add((r["data_kubun"], r["created_utc"]))
    return out


def by_key(rows: list[Row]) -> list[Row]:
    return sorted(rows, key=lambda r: (r[0], r[1], r[2]))


@pytest.fixture(scope="module")
def layouts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, spec.RecordSpec]:
    path = write_mining_workbook(tmp_path_factory.mktemp("workbook") / wb.WORKBOOK_NAME)
    return {rt: spec.record_spec(rt, path) for rt in ("DM", "TM")}


def from_records(layouts: Mapping[str, spec.RecordSpec], rt: str, recs: Sequence[Rec]) -> pa.Table:
    assert {r.rt for r in recs} <= {rt}
    cols = records.decode(b"".join(r.record() for r in recs), layouts[rt])
    table = mining.mining_rows(rt, cols)
    assert isinstance(table, pa.Table)
    check_schema(table.schema)
    assert table.schema == mining.MINING_PREDICTIONS_SCHEMA
    return table


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data dir with the made-up workbook and an empty export."""
    root = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_mining_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME)
    for rt in ("DM", "TM"):
        (root / "raw" / SOURCE / "stored" / "MING" / rt).mkdir(parents=True)
    return root


def write_year(data: Path, rt: str, year: int, recs: Sequence[Rec]) -> Path:
    assert {r.rt for r in recs} <= {rt}
    path = data / "raw" / SOURCE / "stored" / "MING" / rt / f"{year}.jvd"
    return wb.write_jvd(path, [r.record() for r in recs])


def store_path(data: Path) -> Path:
    return data.resolve() / "processed" / SOURCE / FILENAME


def store_rows(data: Path) -> list[Row]:
    return rows_of(pq.read_table(store_path(data)))


def jst(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
    """A JST wall-clock minute as an aware UTC datetime (JST is UTC+9, no DST)."""
    return datetime(y, m, d, hh, mm, tzinfo=UTC) - timedelta(hours=9)


# ------------------------------------------------------------------------------------------------
# mining_rows


def test_dm_records_give_one_row_per_runner_with_time_errors_and_rank(
    layouts: Mapping[str, spec.RecordSpec],
) -> None:
    tok11, kyo02 = "jra:2024-06-01:TOK:11", "jra:2024-06-02:KYO:02"
    recs = [
        Rec(slots=[
            ("01", "012345", "00150", "00210"),  # 1:23.45 -> 83.45 s
            ("02", "012290", "00095", "00305"),  # 82.90
            ("10", "013001", "01200", "00007"),  # two-digit horse: numeric order after 2
            ("03", "012345", "00080", "00080"),  # ties with horse 1
            ("04", "", "", ""),  # a runner with nothing set: a row, all null
            ("05", "011958", "  x  ", ""),  # 79.58, a non-numeric and a blank error
        ]),
        Rec(mmdd="0602", venue="08", race="02", kai="02", nichi="04", created="20240602",
            hhmm="0915", kubun="1",
            slots=[
                ("07", "020012", "00001", "00002"),  # 2:00.12 -> 120.12 s
                ("00", "019999", "00001", "00001"),  # horse 00: no row
                ("", "019500", "00001", "00001"),  # blank horse: no row
                ("12", "015900", "00250", "00125"),  # 1:59.00 -> 119.0 s
                ("ab", "019000", "00001", "00001"),  # non-numeric horse: no row
                ("03", "*****" + "*", "00001", "00001"),  # a time that is not a number
            ]),
    ]  # fmt: skip
    table = from_records(layouts, "DM", recs)
    assert by_key(rows_of(table)) == [
        (tok11, "DM", 1, 83.45, 1.5, 2.1, 3),
        (tok11, "DM", 2, 82.9, 0.95, 3.05, 2),
        (tok11, "DM", 3, 83.45, 0.8, 0.8, 3),
        (tok11, "DM", 4, None, None, None, None),
        (tok11, "DM", 5, 79.58, None, None, 1),
        (tok11, "DM", 10, 90.01, 12.0, 0.07, 5),
        (kyo02, "DM", 3, None, 0.01, 0.01, None),
        (kyo02, "DM", 7, 120.12, 0.01, 0.02, 2),
        (kyo02, "DM", 12, 119.0, 2.5, 1.25, 1),
    ]
    assert stamps_of(table) == {
        (tok11, "DM"): {("7", jst(2024, 6, 3, 13, 50))},
        (kyo02, "DM"): {("1", jst(2024, 6, 2, 9, 15))},
    }


def test_tm_records_give_one_row_per_runner_with_score_and_rank(
    layouts: Mapping[str, spec.RecordSpec],
) -> None:
    nak05, hsn12 = "jra:2023-12-24:NAK:05", "jra:2023-12-28:HSN:12"
    recs = [
        tm(year="2023", mmdd="1224", venue="06", race="05", created="20231225", hhmm="2359",
           kubun="7",
           slots=[
               ("01", "00755"),  # 75.5
               ("02", "00800"),  # 80.0, ties with horse 9
               ("09", "00800"),
               ("11", "01000"),  # 100.0, the top score
               ("04", ""),  # a runner without a score: null value, null rank
               ("06", "00003"),  # 0.3
           ]),
        tm(year="2023", mmdd="1228", venue="09", race="12", created="20231227", hhmm="0000",
           kubun="2",
           slots=[("16", "00421"), ("08", "  -  "), ("13", "00999")]),
    ]  # fmt: skip
    table = from_records(layouts, "TM", recs)
    assert by_key(rows_of(table)) == [
        (nak05, "TM", 1, 75.5, None, None, 4),
        (nak05, "TM", 2, 80.0, None, None, 2),
        (nak05, "TM", 4, None, None, None, None),
        (nak05, "TM", 6, 0.3, None, None, 5),
        (nak05, "TM", 9, 80.0, None, None, 2),
        (nak05, "TM", 11, 100.0, None, None, 1),
        (hsn12, "TM", 8, None, None, None, None),
        (hsn12, "TM", 13, 99.9, None, None, 1),
        (hsn12, "TM", 16, 42.1, None, None, 2),
    ]
    assert stamps_of(table) == {
        # 23:59 JST on the 25th is 14:59 UTC the same day; 00:00 JST the 27th is the 26th in UTC
        (nak05, "TM"): {("7", jst(2023, 12, 25, 23, 59))},
        (hsn12, "TM"): {("2", jst(2023, 12, 27, 0, 0))},
    }
    assert stamps_of(table)[(hsn12, "TM")] == {("2", datetime(2023, 12, 26, 15, 0, tzinfo=UTC))}


def test_an_all_zero_dm_time_is_unset_and_a_zero_tm_score_is_a_value(
    layouts: Mapping[str, spec.RecordSpec],
) -> None:
    tok11, tok12 = "jra:2024-06-01:TOK:11", "jra:2024-06-01:TOK:12"
    dm = from_records(layouts, "DM", [
        Rec(slots=[
            ("01", "000000", "00010", "00020"),  # unset time: the row stays, errors as printed
            ("02", "011000", "00030", "00040"),  # 70.0
            ("03", "010500", "00000", "00000"),  # 65.0, the fastest; zero errors are values
            ("04", "000000", "", ""),  # unset time, no errors
        ]),
        Rec(race="12", slots=[("05", "000000", "00010", "00010"), ("06", "000000", "", "")]),
    ])  # fmt: skip
    assert by_key(rows_of(dm)) == [
        (tok11, "DM", 1, None, 0.1, 0.2, None),
        (tok11, "DM", 2, 70.0, 0.3, 0.4, 2),
        (tok11, "DM", 3, 65.0, 0.0, 0.0, 1),
        (tok11, "DM", 4, None, None, None, None),
        (tok12, "DM", 5, None, 0.1, 0.1, None),
        (tok12, "DM", 6, None, None, None, None),
    ]
    # A TM score of zero is the lowest score, not an unset one.
    scores = from_records(layouts, "TM", [
        tm(slots=[("01", "00000"), ("02", "00250"), ("03", "00000"), ("04", "")]),
    ])  # fmt: skip
    assert by_key(rows_of(scores)) == [
        (tok11, "TM", 1, 0.0, None, None, 2),
        (tok11, "TM", 2, 25.0, None, None, 1),
        (tok11, "TM", 3, 0.0, None, None, 2),
        (tok11, "TM", 4, None, None, None, None),
    ]


@pytest.mark.parametrize("rt", ["DM", "TM"])
def test_every_jra_venue_maps_and_other_venues_write_nothing(
    layouts: Mapping[str, spec.RecordSpec], rt: str
) -> None:
    slot = {"DM": ("06", "010000", "00100", "00100"), "TM": ("06", "00500")}[rt]
    value = {"DM": 60.0, "TM": 50.0}[rt]
    jra = [Rec(rt=rt, venue=v, race=f"{i + 1:02d}", slots=[slot]) for i, v in enumerate(VENUES)]
    other = [Rec(rt=rt, venue=v, slots=[slot]) for v in ("30", "44", "55", "A4", "00", "")]
    table = from_records(layouts, rt, [*other[:3], *jra, *other[3:]])
    got = by_key(rows_of(table))
    want = by_key([
        (f"jra:2024-06-01:{code}:{i + 1:02d}", rt, 6, value,
         *((1.0, 1.0) if rt == "DM" else (None, None)), 1)
        for i, code in enumerate(VENUES.values())
    ])  # fmt: skip
    assert got == want


def test_a_blank_or_invalid_creation_stamp_is_null(layouts: Mapping[str, spec.RecordSpec]) -> None:
    def rec(race: str, created: str, hhmm: str) -> Rec:
        return tm(race=race, created=created, hhmm=hhmm, slots=[("01", "00500")])

    table = from_records(layouts, "TM", [
        rec("01", "20240531", "0800"),
        rec("02", "20240531", ""),
        rec("03", "", "0800"),
        rec("04", "20240531", "2561"),
        rec("05", "20241341", "0800"),
    ])  # fmt: skip
    got = {r["race_id"]: r["created_utc"] for r in table.to_pylist()}
    assert got == {
        "jra:2024-06-01:TOK:01": jst(2024, 5, 31, 8, 0),
        "jra:2024-06-01:TOK:02": None,
        "jra:2024-06-01:TOK:03": None,
        "jra:2024-06-01:TOK:04": None,
        "jra:2024-06-01:TOK:05": None,
    }


def test_another_record_type_is_refused(layouts: Mapping[str, spec.RecordSpec]) -> None:
    cols = records.decode(Rec().record(), layouts["DM"])
    with pytest.raises(ValueError):
        mining.mining_rows("H1", cols)


# ------------------------------------------------------------------------------------------------
# build_mining_predictions

T09 = "jra:2009-01-05:NAK:01"
K24A, K24B = "jra:2024-06-01:TOK:10", "jra:2024-06-01:TOK:02"
K24C = "jra:2024-10-13:KYO:11"


def build_races() -> dict[tuple[str, int], list[Rec]]:
    return {
        # 2009: DM only (no TM file that year)
        ("DM", 2009): [
            Rec(year="2009", mmdd="0105", venue="06", race="01", created="20090105",
                slots=[("03", "011000", "00010", "00020"), ("01", "011100", "00030", "00040")]),
            Rec(year="2009", mmdd="0105", venue="44", race="01", created="20090105",
                slots=[("02", "011000", "00010", "00020")]),  # NAR: dropped
        ],
        ("DM", 2024): [
            Rec(mmdd="1013", venue="08", race="11", created="20241014",
                slots=[("14", "015833", "00100", "00100"), ("02", "015800", "00100", "00100")]),
            Rec(race="10", created="20240603",
                slots=[("05", "012000", "00050", "00050")]),
            Rec(race="02", created="20240603",
                slots=[("11", "010950", "00050", "00060"), ("09", "010990", "", "")]),
        ],
        ("TM", 2024): [
            tm(race="02", created="20240603", slots=[("09", "00640"), ("11", "00360")]),
            tm(mmdd="1013", venue="08", race="11", created="20241014",
               slots=[("02", "00505"), ("14", "00495")]),
            tm(mmdd="1013", venue="30", race="11", created="20241014",
               slots=[("01", "00900")]),  # NAR: dropped
            tm(race="10", created="20240603", slots=[("05", "00777")]),
        ],
    }  # fmt: skip


ROWS_2009 = [
    (T09, "DM", 1, 71.0, 0.3, 0.4, 2),
    (T09, "DM", 3, 70.0, 0.1, 0.2, 1),
]
ROWS_2024 = [
    (K24B, "DM", 9, 69.9, None, None, 2),
    (K24B, "DM", 11, 69.5, 0.5, 0.6, 1),
    (K24B, "TM", 9, 64.0, None, None, 1),
    (K24B, "TM", 11, 36.0, None, None, 2),
    (K24A, "DM", 5, 80.0, 0.5, 0.5, 1),
    (K24A, "TM", 5, 77.7, None, None, 1),
    (K24C, "DM", 2, 118.0, 1.0, 1.0, 1),
    (K24C, "DM", 14, 118.33, 1.0, 1.0, 2),
    (K24C, "TM", 2, 50.5, None, None, 1),
    (K24C, "TM", 14, 49.5, None, None, 2),
]


def write_build_races(data: Path) -> None:
    for (rt, year), recs in build_races().items():
        write_year(data, rt, year, recs)


def test_build_writes_mining_predictions_sorted_by_race_kind_and_horse(
    data: Path, tmp_path: Path
) -> None:
    write_build_races(data)
    report = mining.build_mining_predictions()
    assert isinstance(report, records.BuildReport)
    assert report.name == "mining"
    path = store_path(data)
    assert path.is_file()
    assert pq.read_schema(path) == mining.MINING_PREDICTIONS_SCHEMA
    check_schema(pq.read_schema(path))
    # Every JRA race's predictions in race_id, kind, horse_no (numeric) order; no NAR row.
    assert store_rows(data) == ROWS_2009 + ROWS_2024
    assert report.counts["rows"] == len(ROWS_2009) + len(ROWS_2024)
    assert all(isinstance(v, int) for v in report.counts.values())

    # One year only, a year with no TM file.
    mining.build_mining_predictions(years=[2009])
    assert store_rows(data) == ROWS_2009

    # Another export and another output folder; the store's file is left alone.
    other = tmp_path / "elsewhere" / "jravan"
    shutil.copytree(data / "raw" / SOURCE, other)
    out = tmp_path / "out"
    report = mining.build_mining_predictions(years=[2024], raw=other, out=out)
    assert report.counts["rows"] == len(ROWS_2024)
    assert rows_of(pq.read_table(out / FILENAME)) == ROWS_2024
    assert store_rows(data) == ROWS_2009

    # The command builds every year and writes the report, counts only.
    result = CliRunner().invoke(app, ["japan", "jravan", "mining"])
    assert result.exit_code == 0, result.output
    assert store_rows(data) == ROWS_2009 + ROWS_2024
    written = paths.reports_dir() / "jravan-mining.json"
    assert written.is_file()
    parsed = json.loads(written.read_text(encoding="utf-8"))
    assert parsed["name"] == "mining"
    assert parsed["counts"]["rows"] == len(ROWS_2009) + len(ROWS_2024)


def test_the_latest_version_per_race_and_kind_is_kept(data: Path) -> None:
    def kyo(rt: str, race: str, kubun: str, created: str, hhmm: str, slots: list[Slot]) -> Rec:
        return Rec(rt=rt, mmdd="0608", venue="08", race=race, kubun=kubun, created=created,
                   hhmm=hhmm, slots=slots)  # fmt: skip

    write_year(data, "DM", 2024, [
        # race 10: three versions; the latest date wins whatever the file order
        kyo("DM", "10", "1", "20240607", "1800", [("01", "010000", "", ""),
                                                  ("02", "010100", "", "")]),
        kyo("DM", "10", "7", "20240610", "1000", [("01", "010300", "", ""),
                                                  ("02", "010200", "", "")]),
        kyo("DM", "10", "2", "20240608", "0830", [("01", "010500", "", "")]),
        # race 11: two versions on the same day; the later time wins though it comes first
        kyo("DM", "11", "3", "20240608", "1420", [("04", "010000", "", ""),
                                                  ("05", "010001", "", "")]),
        kyo("DM", "11", "2", "20240608", "0900", [("04", "010009", "", ""),
                                                  ("05", "010001", "", "")]),
        # race 12: the same stamp twice; the later record wins
        kyo("DM", "12", "1", "20240607", "1700", [("07", "010000", "", "")]),
        kyo("DM", "12", "1", "20240607", "1700", [("08", "010000", "", "")]),
        # race 09: deleted last, so no DM rows (its TM rows stay)
        kyo("DM", "09", "1", "20240607", "1700", [("03", "010000", "", "")]),
        kyo("DM", "09", "0", "20240609", "1200", []),
        # Same day and race number at another venue: another race.
        Rec(mmdd="0608", venue="05", race="10", kubun="1", created="20240607", hhmm="1800",
            slots=[("06", "010000", "", "")]),
    ])  # fmt: skip
    write_year(data, "TM", 2024, [
        kyo("TM", "09", "3", "20240608", "1400", [("03", "00800")]),
        kyo("TM", "09", "1", "20240607", "1700", [("03", "00100")]),
        kyo("TM", "10", "7", "20240610", "1000", [("01", "00300"), ("02", "00600")]),
    ])  # fmt: skip
    mining.build_mining_predictions()
    k09, k10, k11, k12 = (f"jra:2024-06-08:KYO:{n}" for n in ("09", "10", "11", "12"))
    t10 = "jra:2024-06-08:TOK:10"
    assert store_rows(data) == [
        (k09, "TM", 3, 80.0, None, None, 1),
        (k10, "DM", 1, 63.0, None, None, 2),
        (k10, "DM", 2, 62.0, None, None, 1),
        (k10, "TM", 1, 30.0, None, None, 2),
        (k10, "TM", 2, 60.0, None, None, 1),
        (k11, "DM", 4, 60.0, None, None, 1),
        (k11, "DM", 5, 60.01, None, None, 2),
        (k12, "DM", 8, 60.0, None, None, 1),
        (t10, "DM", 6, 60.0, None, None, 1),
    ]
    assert stamps_of(pq.read_table(store_path(data))) == {
        (k09, "TM"): {("3", jst(2024, 6, 8, 14, 0))},
        (k10, "DM"): {("7", jst(2024, 6, 10, 10, 0))},
        (k10, "TM"): {("7", jst(2024, 6, 10, 10, 0))},
        (k11, "DM"): {("3", jst(2024, 6, 8, 14, 20))},
        (k12, "DM"): {("1", jst(2024, 6, 7, 17, 0))},
        (t10, "DM"): {("1", jst(2024, 6, 7, 18, 0))},
    }


def first_day(holdout: bool) -> date:
    """The first day from 2026-11-28 (the holdout's start) that is, or is not, a holdout day."""
    day = date(2026, 11, 28)
    while is_holdout_day("japan", day) is not holdout:
        day += timedelta(days=1)
    return day


def test_holdout_days_are_never_written(data: Path) -> None:
    held, dev = first_day(True), first_day(False)
    early = date(2026, 11, 22)
    assert is_holdout_day("japan", held)
    assert not is_holdout_day("japan", dev) and not is_holdout_day("japan", early)

    def on(rt: str, day: date, race: str, slots: list[Slot]) -> Rec:
        return Rec(rt=rt, year="2026", mmdd=day.strftime("%m%d"), race=race,
                   created=early.strftime("%Y%m%d"), slots=slots)  # fmt: skip

    dm_slot, tm_slot = ("01", "010000", "00010", "00010"), ("01", "00500")
    write_year(data, "DM", 2026, [
        on("DM", early, "01", [dm_slot]),
        on("DM", held, "01", [dm_slot]),
        on("DM", held, "02", [dm_slot]),
        on("DM", dev, "01", [dm_slot]),
    ])  # fmt: skip
    write_year(data, "TM", 2026, [
        on("TM", held, "01", [tm_slot]),
        on("TM", dev, "01", [tm_slot]),
    ])  # fmt: skip
    report = mining.build_mining_predictions()
    e, d = (f"jra:{x.isoformat()}:TOK:01" for x in (early, dev))
    assert store_rows(data) == [
        (e, "DM", 1, 60.0, 0.1, 0.1, 1),
        *by_key([(d, "DM", 1, 60.0, 0.1, 0.1, 1), (d, "TM", 1, 50.0, None, None, 1)]),
    ]
    days = set(pq.read_table(store_path(data), columns=["race_date"]).column(0).to_pylist())
    assert held not in days
    assert report.counts["holdout_skipped"] == 3
    assert report.counts["rows"] == 3


def test_two_builds_write_identical_bytes(data: Path) -> None:
    write_build_races(data)
    first_report = mining.build_mining_predictions()
    path = store_path(data)
    first = path.read_bytes()
    assert pq.read_metadata(path).num_rows == len(ROWS_2009) + len(ROWS_2024)

    # The same inputs rewritten (new mtimes): the same bytes and the same report.
    versions = (path.parent / VERSIONS).read_bytes()
    write_build_races(data)
    second_report = mining.build_mining_predictions()
    assert path.read_bytes() == first
    assert (path.parent / VERSIONS).read_bytes() == versions
    assert second_report.to_json() == first_report.to_json()
    assert sorted(q.name for q in path.parent.iterdir()) == sorted([FILENAME, VERSIONS])


def test_the_chunk_size_does_not_change_the_output(data: Path, tmp_path: Path) -> None:
    held, dev = first_day(True), first_day(False)

    def on(rt: str, day: date, race: str, created: str, slots: list[Slot]) -> Rec:
        return Rec(rt=rt, year="2026", mmdd=day.strftime("%m%d"), race=race, created=created,
                   slots=slots)  # fmt: skip

    write_build_races(data)
    # Holdout records between the versions of one race, so a chunk of 1 or 2 splits them.
    write_year(data, "DM", 2026, [
        on("DM", dev, "01", "20261120", [("01", "010000", "", ""), ("02", "010100", "", "")]),
        on("DM", held, "01", "20261120", [("01", "010000", "", "")]),
        on("DM", dev, "01", "20261122", [("01", "010300", "", ""), ("02", "010200", "", "")]),
        on("DM", held, "02", "20261120", [("03", "010000", "", "")]),
        on("DM", dev, "02", "20261120", [("04", "010000", "", "")]),
    ])  # fmt: skip
    write_year(data, "TM", 2026, [
        on("TM", held, "01", "20261120", [("01", "00500")]),
        on("TM", dev, "01", "20261121", [("01", "00500"), ("02", "00400")]),
        on("TM", held, "03", "20261120", [("01", "00500")]),
    ])  # fmt: skip
    first = mining.build_mining_predictions(out=tmp_path / "default")
    want = (tmp_path / "default" / FILENAME).read_bytes()
    d1, d2 = (f"jra:{dev.isoformat()}:TOK:{n}" for n in ("01", "02"))
    assert rows_of(pq.read_table(tmp_path / "default" / FILENAME)) == ROWS_2009 + ROWS_2024 + [
        (d1, "DM", 1, 63.0, None, None, 2),
        (d1, "DM", 2, 62.0, None, None, 1),
        (d1, "TM", 1, 50.0, None, None, 1),
        (d1, "TM", 2, 40.0, None, None, 2),
        (d2, "DM", 4, 60.0, None, None, 1),
    ]
    assert first.counts["holdout_skipped"] == 4
    for chunk in (1, 2, 3):
        out = tmp_path / f"chunk{chunk}"
        report = mining.build_mining_predictions(out=out, chunk_records=chunk)
        assert (out / FILENAME).read_bytes() == want, chunk
        assert report.to_json() == first.to_json(), chunk


def ming_without_year_files(data: Path, case: str) -> None:
    """Take every year file out of the export's MING folders, as `case` says."""
    ming = data / "raw" / SOURCE / "stored" / "MING"
    if case == "no MING folder":
        shutil.rmtree(ming)
        return
    for p in ming.glob("*/*.jvd"):
        p.unlink()
    if case == "files that are not year files":
        rec = Rec(slots=[("01", "010000", "00010", "00010")])
        wb.write_jvd(ming / "DM" / "notes.jvd", [rec.record()])
        wb.write_jvd(ming / "TM" / "24.jvd", [tm(slots=[("01", "00500")]).record()])
        (ming / "DM" / "2024.txt").write_bytes(rec.record())


NO_YEAR_FILES = ["empty folders", "no MING folder", "files that are not year files"]


@pytest.mark.parametrize("case", NO_YEAR_FILES)
def test_no_year_file_at_all_is_refused_and_the_table_is_kept(
    data: Path, tmp_path: Path, case: str
) -> None:
    write_build_races(data)
    mining.build_mining_predictions()
    path = store_path(data)
    before = path.read_bytes()
    versions_before = (path.parent / VERSIONS).read_bytes()
    ming_without_year_files(data, case)

    with pytest.raises(FileNotFoundError):
        mining.build_mining_predictions()
    assert path.read_bytes() == before
    assert (path.parent / VERSIONS).read_bytes() == versions_before
    assert sorted(q.name for q in path.parent.iterdir()) == sorted([FILENAME, VERSIONS])

    # Another empty export into a fresh folder writes nothing there either.
    fresh = tmp_path / "fresh"
    with pytest.raises(FileNotFoundError):
        mining.build_mining_predictions(raw=tmp_path / "no-export", out=fresh)
    assert not (fresh / FILENAME).exists()
    assert not fresh.exists() or not any(fresh.iterdir())

    # The command fails and leaves the table as it was.
    result = CliRunner().invoke(app, ["japan", "jravan", "mining"])
    assert result.exit_code != 0, result.output
    assert path.read_bytes() == before
    assert (path.parent / VERSIONS).read_bytes() == versions_before
    assert sorted(q.name for q in path.parent.iterdir()) == sorted([FILENAME, VERSIONS])


def test_an_out_folder_inside_the_repository_is_refused(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real path guard against a stand-in checkout under tmp_path, so nothing here can write
    to, or clean up in, the real one."""
    write_build_races(data)
    repo = (tmp_path / "repo").resolve()
    (repo / "docs").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'stand-in'\n")
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    inside = repo / "out"

    def tree() -> set[Path]:
        return set(repo.rglob("*"))

    before = tree()
    monkeypatch.chdir(repo)
    # A folder in the checkout, the checkout itself as a relative path, and one through "..".
    for out in (inside, Path("."), Path("docs") / ".."):
        with pytest.raises(paths.DataDirInsideRepo):
            mining.build_mining_predictions(out=out)
        assert not inside.exists(), out
        assert tree() == before, out
    assert not store_path(data).exists()


# ------------------------------------------------------------------------------------------------
# Availability, the model inputs and the coverage doc


def test_the_owner_rule_keys_the_table_on_its_creation_stamp() -> None:
    """The owner's rule C (#406, 2026-11-28): a row is known once its created_utc has passed; no
    other stamp stands in for it and no column is held back as a label."""
    assert NAME not in schemas.TABLES
    with pytest.raises(ValueError, match="not a store table"):
        tables.read_table(SOURCE, NAME)
    rules = load_availability("japan")
    assert NAME in rules, "config/availability.yaml has no rule for mining_predictions"
    rule = rules[NAME]
    assert (rule.kind, rule.column, rule.fallback) == ("column", "created_utc", None)
    assert rule.enters_view
    assert rule.label_columns == () and rule.label_prefixes == ()
    assert rule.gates == () and rule.derived == () and rule.via is None
    assert not rule.label_readable


# Races for the views, all on 2024-06-08 (so a race-date rule would show them all from 00:00 JST
# of that day, 2024-06-07 15:00 UTC). KYO 11: DM made the evening before, TM the morning of the
# race. KYO 12, post 16:20 JST (as the card would print it): both kinds made after the post.
A11, A12 = "jra:2024-06-08:KYO:11", "jra:2024-06-08:KYO:12"
POST_A12 = jst(2024, 6, 8, 16, 20)
DM_A11, TM_A11 = jst(2024, 6, 7, 18, 0), jst(2024, 6, 8, 9, 30)
DM_A12, TM_A12 = jst(2024, 6, 8, 16, 45), jst(2024, 6, 9, 10, 0)
STAMPS = {"DM": (DM_A11, DM_A12), "TM": (TM_A11, TM_A12)}


def asof_races() -> dict[str, list[Rec]]:
    def kyo(rt: str, race: str, kubun: str, created: str, hhmm: str, slots: list[Slot]) -> Rec:
        return Rec(rt=rt, mmdd="0608", venue="08", race=race, kubun=kubun, created=created,
                   hhmm=hhmm, slots=slots)  # fmt: skip

    return {
        "DM": [
            kyo("DM", "11", "1", "20240607", "1800", [
                ("01", "010000", "00010", "00020"),  # 60.0
                ("02", "", "", ""),  # nothing set: a row of nulls
                ("03", "010530", "", "00030"),  # 65.3, one error unset
            ]),
            kyo("DM", "12", "7", "20240608", "1645", [("04", "011500", "00050", "00050")]),
        ],
        "TM": [
            kyo("TM", "11", "2", "20240608", "0930", [("01", "00800"), ("02", ""),
                                                      ("03", "00000")]),
            kyo("TM", "12", "7", "20240609", "1000", [("04", "00610"), ("05", "00620")]),
        ],
    }  # fmt: skip


# (race_id, kind, horse_no) -> (value, error_plus_s, error_minus_s, rank, data_kubun, created_utc)
Shown = tuple["float | None", "float | None", "float | None", "int | None", "str | None",
              "datetime | None"]  # fmt: skip
ASOF_ROWS: dict[tuple[str, str, int], Shown] = {
    (A11, "DM", 1): (60.0, 0.1, 0.2, 1, "1", DM_A11),
    (A11, "DM", 2): (None, None, None, None, "1", DM_A11),
    (A11, "DM", 3): (65.3, None, 0.3, 2, "1", DM_A11),
    (A11, "TM", 1): (80.0, None, None, 1, "2", TM_A11),
    (A11, "TM", 2): (None, None, None, None, "2", TM_A11),
    (A11, "TM", 3): (0.0, None, None, 2, "2", TM_A11),
    (A12, "DM", 4): (75.0, 0.5, 0.5, 1, "7", DM_A12),
    (A12, "TM", 4): (61.0, None, None, 2, "7", TM_A12),
    (A12, "TM", 5): (62.0, None, None, 1, "7", TM_A12),
}
WITHHELD: Shown = (None, None, None, None, None, None)


def known_at(t: datetime) -> dict[tuple[str, str, int], Shown]:
    """The rows rule C shows at t, from the hand-written stamps above."""
    return {k: v for k, v in ASOF_ROWS.items() if v[5] <= t}


def plain(v: object) -> object:
    """A frame value as plain Python: None for any null."""
    if v is None or isinstance(v, str):
        return v
    return None if pd.isna(v) else v


def shown_of(r: Mapping[str, object]) -> Shown:
    def num(v: object) -> float | None:
        v = plain(v)
        return None if v is None else round(float(v), 2)

    rank, kubun, created = (plain(r[c]) for c in ("rank", "data_kubun", "created_utc"))
    return (
        num(r["value"]), num(r["error_plus_s"]), num(r["error_minus_s"]),
        None if rank is None else int(rank),
        None if kubun is None else str(kubun),
        None if created is None else pd.Timestamp(created).tz_convert("UTC").to_pydatetime(),
    )  # fmt: skip


def view_rows(frame: pd.DataFrame) -> dict[tuple[str, str, int], Shown]:
    """read_asof's rows by (race_id, kind, horse_no), after checking every column is there."""
    assert list(frame.columns) == COLUMNS
    out: dict[tuple[str, str, int], Shown] = {}
    for r in frame.to_dict("records"):
        key = (str(r["race_id"]), str(r["kind"]), int(r["horse_no"]))
        assert key not in out, key
        out[key] = shown_of(r)
    return out


@pytest.fixture
def mining_con(data: Path):
    """The built table from asof_races, as a view on a jravan connection."""
    for rt, recs in asof_races().items():
        write_year(data, rt, 2024, recs)
    mining.build_mining_predictions()
    con = tables.connect(SOURCE)
    con.execute(f"CREATE VIEW {NAME} AS SELECT * FROM read_parquet('{store_path(data)}')")
    assert con.execute(f"SELECT count(*) FROM {NAME}").fetchone()[0] == len(ASOF_ROWS)
    return con


def joined(con, keys: list[tuple[str, str, int]], times: list[datetime]) -> list[Shown]:
    """asof_join of one key row per (key, t), the rows' shown values in the keys' order."""
    frame = pd.DataFrame({
        "race_id": [k[0] for k in keys],
        "kind": [k[1] for k in keys],
        "horse_no": np.array([k[2] for k in keys], dtype=np.int64),
        "t_utc": pd.to_datetime(times, utc=True),
    })  # fmt: skip
    got = asof_join(frame, NAME, on=["race_id", "kind", "horse_no"],
                    rules=load_availability("japan"), con=con)  # fmt: skip
    assert len(got) == len(keys)
    assert [str(v) for v in got["race_id"]] == [k[0] for k in keys]
    assert [int(v) for v in got["horse_no"]] == [k[2] for k in keys]
    return [shown_of(r) for r in got.to_dict("records")]


TICK = timedelta(microseconds=1)


@pytest.mark.parametrize("kind", ["DM", "TM"])
def test_each_kind_is_withheld_before_its_creation_stamp_and_shown_from_it(
    mining_con, kind: str
) -> None:
    rules = load_availability("japan")
    probes = [t for s in STAMPS[kind] for t in (s - TICK, s, s + timedelta(minutes=1))]
    for stamp in STAMPS[kind]:
        mine = {k for k, v in ASOF_ROWS.items() if k[1] == kind and v[5] == stamp}
        assert mine
        before = view_rows(read_asof(mining_con, NAME, stamp - TICK, rules=rules))
        assert not mine & set(before), (kind, stamp)
        at = view_rows(read_asof(mining_con, NAME, stamp, rules=rules))
        assert {k: at.get(k) for k in mine} == {k: ASOF_ROWS[k] for k in mine}, (kind, stamp)
    for t in probes:
        assert view_rows(read_asof(mining_con, NAME, t, rules=rules)) == known_at(t), t

    # asof_join: each runner of this kind at every probe, withheld (all null) before its stamp
    keys = [k for k in ASOF_ROWS if k[1] == kind]
    pairs = [(k, t) for t in probes for k in keys]
    got = joined(mining_con, [k for k, _ in pairs], [t for _, t in pairs])
    want = [ASOF_ROWS[k] if ASOF_ROWS[k][5] <= t else WITHHELD for k, t in pairs]
    assert got == want
    assert WITHHELD in want and any(w != WITHHELD for w in want)


def test_a_record_made_after_the_post_is_never_shown_before_that_race(mining_con) -> None:
    rules = load_availability("japan")
    late = {k for k in ASOF_ROWS if k[0] == A12}
    assert all(ASOF_ROWS[k][5] > POST_A12 for k in late)
    before_post = [jst(2024, 6, 8, 0, 0), POST_A12 - timedelta(hours=1), POST_A12 - TICK]
    for t in [*before_post, POST_A12]:
        rows = view_rows(read_asof(mining_con, NAME, t, rules=rules))
        assert not late & set(rows), t
        assert rows == known_at(t), t  # the other race's rows made before t are there
    keys = sorted(late)
    got = joined(mining_con, keys * len(before_post), [t for t in before_post for _ in keys])
    assert got == [WITHHELD] * (len(keys) * len(before_post))
    # From the last stamp on, every row, values intact.
    for t in (TM_A12, datetime(2030, 1, 1, tzinfo=UTC)):
        assert view_rows(read_asof(mining_con, NAME, t, rules=rules)) == ASOF_ROWS, t
    early = datetime(2000, 1, 1, tzinfo=UTC)
    assert view_rows(read_asof(mining_con, NAME, early, rules=rules)) == {}


def test_model_inputs_name_the_mining_predictions_table() -> None:
    inputs = {inp.name: inp for inp in cv.load_inputs()}
    inp = inputs["mining_predictions"]
    assert "C4" in inp.layers
    assert inp.supplies, "mining_predictions has no supply"
    names = mining.MINING_PREDICTIONS_SCHEMA.names
    for s in inp.supplies:
        assert (s.source, s.table) == (SOURCE, NAME), s
        assert s.column in names, s
        assert set(dict(s.filter or {})) <= set(names), s
    # No input reads the dumped DM or TM records any more.
    dumped = [(i.name, s.table) for i in inputs.values() for s in i.supplies
              if s.table in ("records/MING/DM", "records/MING/TM")]  # fmt: skip
    assert not dumped, dumped


def test_the_committed_coverage_doc_lists_the_table() -> None:
    text = (REPO_ROOT / "docs" / "data-coverage.md").read_text(encoding="utf-8")
    body = text.split("\n## mining_predictions\n", 1)[1].split("\n## ", 1)[0]
    lines = [ln for ln in body.splitlines() if ln.startswith("- ")]
    assert lines, "docs/data-coverage.md lists no supply of mining_predictions"
    assert all(f"`{NAME}." in ln and "withheld (D21)" in ln for ln in lines), lines
    assert "records/MING" not in body


# ------------------------------------------------------------------------------------------------
# Every version (#826): the versions file beside the table, and mining_at


V10, V11, V12 = (f"jra:2024-06-08:KYO:{n}" for n in ("10", "11", "12"))


def j(day: int, hh: int, mm: int) -> datetime:
    """A JST minute of June 2024 as UTC."""
    return jst(2024, 6, day, hh, mm)


# (horse_no, value, error_plus_s, error_minus_s, rank)
Slot5 = tuple[int, "float | None", "float | None", "float | None", "int | None"]
# (created_utc, data_kubun, rows) per version, written out by hand from the records below
Version = tuple["datetime | None", str, list[Slot5]]
VERSIONS_WANT: dict[tuple[str, str], list[Version]] = {
    (V10, "DM"): [
        (j(6, 12, 0), "1", [(1, 60.0, None, None, 1), (2, 61.0, None, None, 2)]),
        (j(7, 18, 0), "2", [(1, 63.0, None, None, 3), (2, 62.0, None, None, 1),
                            (3, 62.5, None, None, 2)]),
        (j(8, 9, 30), "7", [(2, 64.0, 0.1, 0.2, 2), (3, 63.5, None, None, 1)]),
    ],
    (V10, "TM"): [
        (j(7, 9, 0), "1", [(1, 50.0, None, None, 2), (2, 70.0, None, None, 1)]),
        (j(8, 10, 0), "7", [(1, 90.0, None, None, 1), (2, 10.0, None, None, 2)]),
    ],
    (V11, "DM"): [  # published, deleted, published again
        (j(6, 10, 0), "1", [(5, 70.0, None, None, 1)]),
        (j(7, 10, 0), "0", []),
        (j(8, 8, 0), "2", [(5, 71.0, None, None, 2), (6, 70.5, None, None, 1)]),
    ],
    (V11, "TM"): [  # published, then deleted
        (j(7, 12, 0), "1", [(5, 30.0, None, None, 1)]),
        (j(7, 20, 0), "0", []),
    ],
    (V12, "DM"): [  # a version with no valid stamp, and two records on one stamp (the later)
        (None, "2", [(9, 60.0, None, None, 1)]),
        (j(7, 17, 0), "1", [(8, 60.0, None, None, 1)]),
    ],
}  # fmt: skip
N_VERSIONS = sum(len(v) for v in VERSIONS_WANT.values())  # 12
# The table as before #826: the latest version per race and kind, none after a deletion.
LATEST_ROWS = [
    (V10, "DM", 2, 64.0, 0.1, 0.2, 2),
    (V10, "DM", 3, 63.5, None, None, 1),
    (V10, "TM", 1, 90.0, None, None, 1),
    (V10, "TM", 2, 10.0, None, None, 2),
    (V11, "DM", 5, 71.0, None, None, 2),
    (V11, "DM", 6, 70.5, None, None, 1),
    (V12, "DM", 8, 60.0, None, None, 1),
]


def kyo(rt: str, race: str, kubun: str, created: str, hhmm: str, slots: list[Slot]) -> Rec:
    return Rec(rt=rt, mmdd="0608", venue="08", race=race, kubun=kubun, created=created,
               hhmm=hhmm, slots=slots)  # fmt: skip


def version_records(latest_only: bool = False) -> dict[str, list[Rec]]:
    """The records of VERSIONS_WANT in a shuffled file order; `latest_only` keeps the records
    the table keeps (the latest of each race and kind, deletions' races left out)."""
    d10 = [
        kyo("DM", "10", "2", "20240607", "1800", [("01", "010300", "", ""),
                                                  ("02", "010200", "", ""),
                                                  ("03", "010250", "", "")]),
        kyo("DM", "10", "7", "20240608", "0930", [("02", "010400", "00010", "00020"),
                                                  ("03", "010350", "", "")]),
        kyo("DM", "10", "1", "20240606", "1200", [("01", "010000", "", ""),
                                                  ("02", "010100", "", "")]),
    ]  # fmt: skip
    d11 = [
        kyo("DM", "11", "0", "20240607", "1000", []),
        kyo("DM", "11", "2", "20240608", "0800", [("05", "011100", "", ""),
                                                  ("06", "011050", "", "")]),
        kyo("DM", "11", "1", "20240606", "1000", [("05", "011000", "", "")]),
    ]  # fmt: skip
    d12 = [
        kyo("DM", "12", "2", "", "0800", [("09", "010000", "", "")]),  # no valid stamp
        kyo("DM", "12", "1", "20240607", "1700", [("07", "010000", "", "")]),
        kyo("DM", "12", "1", "20240607", "1700", [("08", "010000", "", "")]),  # the later: kept
    ]
    t10 = [
        kyo("TM", "10", "7", "20240608", "1000", [("01", "00900"), ("02", "00100")]),
        kyo("TM", "10", "1", "20240607", "0900", [("01", "00500"), ("02", "00700")]),
    ]
    t11 = [
        kyo("TM", "11", "1", "20240607", "1200", [("05", "00300")]),
        kyo("TM", "11", "0", "20240607", "2000", []),
    ]
    nar = Rec(rt="TM", mmdd="0608", venue="30", race="10", kubun="1", created="20240607",
              hhmm="0900", slots=[("01", "00500")])  # fmt: skip
    if latest_only:
        return {"DM": [d10[1], d11[1], d12[2]], "TM": [t10[0]]}
    return {
        "DM": [d10[0], d11[0], d10[1], d12[0], d10[2], d11[1], d12[1], d11[2], d12[2]],
        "TM": [t10[0], t11[0], nar, t10[1], t11[1]],
    }


def write_versions(data: Path, latest_only: bool = False) -> None:
    for rt, recs in version_records(latest_only).items():
        write_year(data, rt, 2024, recs)


def versions_path(folder: Path) -> Path:
    return folder / VERSIONS


# (race_id, kind, created_utc, horse_no, value, error_plus_s, error_minus_s, rank, data_kubun)
def version_rows(table: pa.Table) -> tuple[list[tuple], set[tuple]]:
    """The versions file's rows, after its schema: the non-deletion rows in file order, and the
    (race_id, kind, created_utc) of the deletion rows."""
    check_schema(table.schema)
    assert table.schema == mining.MINING_PREDICTIONS_SCHEMA
    rows, deletions = [], set()
    for r in table.to_pylist():
        if r["data_kubun"] == "0":
            assert r["value"] is None and r["rank"] is None, r
            deletions.add((r["race_id"], r["kind"], r["created_utc"]))
            continue
        jurisdiction, day, venue, race_no = r["race_id"].split(":")
        assert r["jurisdiction"] == "jra" == jurisdiction, r
        assert r["race_date"] == date.fromisoformat(day), r
        assert (r["venue"], r["race_no"]) == (venue, int(race_no)), r
        rows.append(
            (r["race_id"], r["kind"], r["created_utc"], r["horse_no"], r2(r["value"]),
             r2(r["error_plus_s"]), r2(r["error_minus_s"]), r["rank"], r["data_kubun"])
        )  # fmt: skip
    return rows, deletions


def want_version_rows() -> tuple[list[tuple], set[tuple]]:
    rows, deletions = [], set()
    for (race, kind), versions in VERSIONS_WANT.items():
        for stamp, kubun, slots in versions:
            if kubun == "0":
                deletions.add((race, kind, stamp))
            rows += [(race, kind, stamp, *slot, kubun) for slot in slots]
    return rows, deletions


def expected_at(race: str, kind: str, t: datetime) -> list[tuple]:
    """Rule C by hand: the latest version created by t, its rows; none after a deletion."""
    stamped = [v for v in VERSIONS_WANT.get((race, kind), []) if v[0] is not None and v[0] <= t]
    if not stamped:
        return []
    stamp, kubun, slots = max(stamped, key=lambda v: v[0])
    return [] if kubun == "0" else [(*slot, kubun, stamp) for slot in slots]


def at_rows(frame: pd.DataFrame, race: str, kind: str) -> list[tuple]:
    """mining_at's rows as (horse_no, value, plus, minus, rank, data_kubun, created_utc), in
    frame order, after checking its columns and that every row is of (race, kind)."""
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == COLUMNS
    out = []
    for r in frame.to_dict("records"):
        assert (str(r["race_id"]), str(r["kind"])) == (race, kind), r
        value, plus, minus, rank, kubun, created = shown_of(r)
        out.append((int(r["horse_no"]), value, plus, minus, rank, kubun, created))
    return out


def test_every_version_is_kept(data: Path, tmp_path: Path) -> None:
    write_versions(data)
    report = mining.build_mining_predictions()
    folder = store_path(data).parent
    rows, deletions = version_rows(pq.read_table(versions_path(folder)))
    want_rows, want_deletions = want_version_rows()

    # Every version with its own values, ranks, kubun and stamp; no NAR version.
    def order(r: tuple) -> tuple:
        return (r[0], r[1], r[2] is not None, r[2] or datetime.min.replace(tzinfo=UTC), r[3])

    assert sorted(rows, key=order) == sorted(want_rows, key=order)
    assert deletions == want_deletions
    # Sorted by race_id, kind, created_utc, horse_no (over the stamped rows).
    stamped = [r for r in rows if r[2] is not None]
    assert stamped == sorted(stamped, key=lambda r: (r[0], r[1], r[2], r[3]))
    assert report.counts["versions"] == N_VERSIONS
    assert isinstance(report.counts["versions"], int)

    # The table is as before: the latest version only, the same bytes as a build given only the
    # latest records.
    assert store_rows(data) == LATEST_ROWS
    assert report.counts["rows"] == len(LATEST_ROWS)
    latest = tmp_path / "latest"
    shutil.copytree(data, latest)
    for p in (latest / "raw" / SOURCE / "stored" / "MING").glob("*/*.jvd"):
        p.unlink()
    write_versions(latest, latest_only=True)
    mining.build_mining_predictions(raw=latest / "raw" / SOURCE, out=tmp_path / "latest-out")
    assert store_path(data).read_bytes() == (tmp_path / "latest-out" / FILENAME).read_bytes()

    # The command writes the versions too, and their count in the report.
    versions_path(folder).unlink()
    result = CliRunner().invoke(app, ["japan", "jravan", "mining"])
    assert result.exit_code == 0, result.output
    assert version_rows(pq.read_table(versions_path(folder)))[0] == rows
    parsed = json.loads((paths.reports_dir() / "jravan-mining.json").read_text(encoding="utf-8"))
    assert parsed["counts"]["versions"] == N_VERSIONS


def test_with_one_version_per_race_the_versions_are_the_table(data: Path) -> None:
    write_build_races(data)
    report = mining.build_mining_predictions()
    folder = store_path(data).parent
    assert pq.read_table(versions_path(folder)).equals(pq.read_table(store_path(data)))
    # one version per JRA race and kind: 2009 DM 1, 2024 DM 3 and TM 3
    assert report.counts["versions"] == 7


# (race, kind, t) probes; the expected rows come from expected_at, written by hand above
AT_PROBES = [
    (V10, "DM", j(6, 11, 59)),  # before the first version: nothing
    (V10, "DM", j(6, 12, 0) - TICK),
    (V10, "DM", j(6, 12, 0)),  # exactly at a stamp: that version
    (V10, "DM", j(7, 17, 59)),
    (V10, "DM", j(7, 18, 0)),
    (V10, "DM", j(8, 9, 30) - TICK),
    (V10, "DM", j(8, 9, 30)),
    (V10, "DM", datetime(2030, 1, 1, tzinfo=UTC)),
    (V10, "TM", j(7, 9, 0) - TICK),
    (V10, "TM", j(7, 9, 0)),
    (V10, "TM", j(8, 9, 30)),  # DM's newer version does not move TM's
    (V10, "TM", j(8, 10, 0)),
    (V11, "DM", j(6, 10, 0)),
    (V11, "DM", j(7, 10, 0) - TICK),
    (V11, "DM", j(7, 10, 0)),  # deleted: nothing
    (V11, "DM", j(8, 8, 0) - TICK),
    (V11, "DM", j(8, 8, 0)),  # published again
    (V11, "TM", j(7, 12, 0)),
    (V11, "TM", j(7, 20, 0) - TICK),
    (V11, "TM", j(7, 20, 0)),
    (V11, "TM", datetime(2030, 1, 1, tzinfo=UTC)),
    (V12, "DM", j(7, 17, 0) - TICK),  # the unstamped version is never shown
    (V12, "DM", j(7, 17, 0)),
    (V12, "DM", datetime(2030, 1, 1, tzinfo=UTC)),
    (V12, "TM", datetime(2030, 1, 1, tzinfo=UTC)),  # no TM version at all
    ("jra:2024-06-08:KYO:01", "DM", datetime(2030, 1, 1, tzinfo=UTC)),  # an unknown race
]


def test_mining_at_returns_the_latest_version_created_by_t(data: Path, tmp_path: Path) -> None:
    write_versions(data)
    mining.build_mining_predictions()
    seen = set()
    for race, kind, t in AT_PROBES:
        want = expected_at(race, kind, t)
        got = at_rows(mining.mining_at(race, kind, t), race, kind)
        assert got == want, (race, kind, t)
        seen.add(tuple(want))
    assert len(seen) >= 9  # the probes see empty and many distinct versions

    # A t on another clock is the same instant.
    tokyo = ZoneInfo("Asia/Tokyo")
    at_jst = mining.mining_at(V10, "DM", datetime(2024, 6, 7, 18, 0, tzinfo=tokyo))
    assert at_rows(at_jst, V10, "DM") == expected_at(V10, "DM", j(7, 18, 0))
    before = mining.mining_at(V10, "DM", datetime(2024, 6, 7, 17, 59, tzinfo=tokyo))
    assert at_rows(before, V10, "DM") == expected_at(V10, "DM", j(6, 12, 0))

    # After the last version, mining_at gives the table's rows.
    late = datetime(2030, 1, 1, tzinfo=UTC)
    for race, kind in VERSIONS_WANT:
        table = [r[2:] for r in LATEST_ROWS if r[:2] == (race, kind)]
        got = [g[:5] for g in at_rows(mining.mining_at(race, kind, late), race, kind)]
        assert got == table, (race, kind)

    # Another folder: another build's versions, the default's untouched.
    out = tmp_path / "out"
    mining.build_mining_predictions(years=[2024], out=out)
    got = at_rows(mining.mining_at(V10, "TM", j(7, 9, 0), folder=out), V10, "TM")
    assert got == expected_at(V10, "TM", j(7, 9, 0))
    with pytest.raises(FileNotFoundError):
        mining.mining_at(V10, "TM", late, folder=tmp_path / "nothing-built")


def test_a_version_created_after_t_is_never_returned(data: Path) -> None:
    write_versions(data)
    mining.build_mining_predictions()
    stamps = {v[0] for vs in VERSIONS_WANT.values() for v in vs if v[0] is not None}
    grid = [j(5, 15, 0) + timedelta(hours=h) for h in range(0, 4 * 24, 3)]
    probes = sorted({*grid, *stamps, *(s - TICK for s in stamps), *(s + TICK for s in stamps)})
    nonempty = 0
    for race, kind in [*VERSIONS_WANT, (V12, "TM")]:
        for t in probes:
            got = at_rows(mining.mining_at(race, kind, t), race, kind)
            assert all(g[6] is not None and g[6] <= t for g in got), (race, kind, t)
            assert len({g[6] for g in got}) <= 1, (race, kind, t)  # one version
            assert got == expected_at(race, kind, t), (race, kind, t)
            nonempty += bool(got)
    assert nonempty > 0

    # The owner's rule C on the table itself is unchanged, and the table still holds no
    # version but the latest: at a t between V10's DM versions the view has none of its rows.
    rule = load_availability("japan")[NAME]
    assert (rule.kind, rule.column, rule.fallback) == ("column", "created_utc", None)
    con = tables.connect(SOURCE)
    con.execute(f"CREATE VIEW {NAME} AS SELECT * FROM read_parquet('{store_path(data)}')")
    rules = load_availability("japan")
    between = view_rows(read_asof(con, NAME, j(7, 18, 0), rules=rules))
    assert not {k for k in between if k[:2] == (V10, "DM")}
    final = view_rows(read_asof(con, NAME, datetime(2030, 1, 1, tzinfo=UTC), rules=rules))
    assert sorted((k[0], k[1], k[2], *v[:4]) for k, v in final.items()) == LATEST_ROWS


def test_mining_at_refuses_a_naive_time_or_another_kind(data: Path) -> None:
    write_versions(data)
    mining.build_mining_predictions()
    with pytest.raises(ValueError):
        mining.mining_at(V10, "DM", datetime(2024, 6, 8, 12, 0))
    for kind in ("H1", "dm", ""):
        with pytest.raises(ValueError):
            mining.mining_at(V10, kind, datetime(2030, 1, 1, tzinfo=UTC))


def test_holdout_days_are_never_kept_as_versions(data: Path) -> None:
    held, dev = first_day(True), first_day(False)

    def on(rt: str, day: date, created: str, slots: list[Slot]) -> Rec:
        return Rec(rt=rt, year="2026", mmdd=day.strftime("%m%d"), race="01", created=created,
                   slots=slots)  # fmt: skip

    write_year(data, "DM", 2026, [
        on("DM", held, "20261120", [("01", "010000", "", "")]),
        on("DM", dev, "20261120", [("01", "010000", "", "")]),
        on("DM", held, "20261121", [("01", "010100", "", "")]),
        on("DM", dev, "20261122", [("01", "010300", "", "")]),
    ])  # fmt: skip
    write_year(data, "TM", 2026, [on("TM", held, "20261120", [("01", "00500")])])
    report = mining.build_mining_predictions()
    d = f"jra:{dev.isoformat()}:TOK:01"
    rows, deletions = version_rows(pq.read_table(versions_path(store_path(data).parent)))
    assert rows == [
        (d, "DM", jst(2026, 11, 20, 13, 50), 1, 60.0, None, None, 1, "7"),
        (d, "DM", jst(2026, 11, 22, 13, 50), 1, 63.0, None, None, 1, "7"),
    ]
    assert not deletions
    assert report.counts["versions"] == 2
    assert report.counts["holdout_skipped"] == 3
    days = pq.read_table(versions_path(store_path(data).parent), columns=["race_date"])
    assert held not in set(days.column(0).to_pylist())


def test_the_versions_file_is_byte_stable_whatever_the_chunk_size(
    data: Path, tmp_path: Path
) -> None:
    write_versions(data)
    write_year(data, "DM", 2009, build_races()[("DM", 2009)])  # a second year: one JRA race
    first = mining.build_mining_predictions(out=tmp_path / "default")
    want = versions_path(tmp_path / "default").read_bytes()
    assert first.counts["versions"] == N_VERSIONS + 1
    for chunk in (1, 2, 4):
        out = tmp_path / f"chunk{chunk}"
        report = mining.build_mining_predictions(out=out, chunk_records=chunk)
        assert versions_path(out).read_bytes() == want, chunk
        assert report.to_json() == first.to_json(), chunk
    write_versions(data)
    mining.build_mining_predictions(out=tmp_path / "default")
    assert versions_path(tmp_path / "default").read_bytes() == want
    names = sorted(q.name for q in (tmp_path / "default").iterdir())
    assert names == sorted([FILENAME, VERSIONS])


# ------------------------------------------------------------------------------------------------
# The real export (local: needs $HORSETRACK_DATA_DIR with the export and the workbook)

REAL_YEAR = 2024  # a year before the holdout; the test skips unless both files are there


@pytest.mark.local
def test_a_real_year_maps(tmp_path: Path) -> None:
    export, workbook = wb.real_export_or_skip()
    sources = {rt: export / "stored" / "MING" / rt / f"{REAL_YEAR}.jvd" for rt in ("DM", "TM")}
    if not all(s.is_file() for s in sources.values()):
        pytest.skip(f"no DM or TM file for {REAL_YEAR}")
    out = tmp_path / "out"
    report = mining.build_mining_predictions(years=[REAL_YEAR], raw=export, out=out)
    got = pq.read_table(out / FILENAME)
    check_schema(got.schema)
    df = got.to_pandas()
    n = len(df)
    assert n > 0 and report.counts["rows"] == n
    assert set(df["kind"]) == {"DM", "TM"}
    assert (df["jurisdiction"] == "jra").all()
    venues = "|".join(VENUES.values())
    assert df["race_id"].str.fullmatch(rf"jra:{REAL_YEAR}-\d\d-\d\d:(?:{venues}):\d\d").all()
    assert df["horse_no"].between(1, 18).all()
    triples = list(zip(df["race_id"], df["kind"], df["horse_no"], strict=True))
    assert triples == sorted(triples)
    assert len(set(triples)) == n
    tm_rows = df[df["kind"] == "TM"]
    assert tm_rows["error_plus_s"].isna().all() and tm_rows["error_minus_s"].isna().all()
    assert tm_rows["value"].dropna().between(0, 100).all()
    dm_rows = df[df["kind"] == "DM"]
    assert dm_rows["value"].dropna().between(30, 600).all()  # seconds, any JRA distance
    # Every race and kind with a value has rank 1, and the ranks follow the values.
    valued = df[df["value"].notna()]
    assert (valued.groupby(["race_id", "kind"])["rank"].min() == 1).all()
    for kind, ascending in (("DM", True), ("TM", False)):
        mine = valued[valued["kind"] == kind]
        want = mine.groupby("race_id")["value"].rank(method="min", ascending=ascending)
        assert (want.astype(int).to_numpy() == mine["rank"].to_numpy()).all(), kind

    # The rows, independently of the module: the kept records' slots with a positive 馬番.
    del df, got
    expected = 0
    for rt, path in sources.items():
        cols = records.decode(path.read_bytes(), spec.record_spec(rt, workbook))
        horse = records.integer(cols[f"{GROUP}/{HORSE}"])
        jra = np.isin(cols["競馬場コード"], [v.encode() for v in VENUES])
        keep = jra & (cols["データ区分"] != b"0")
        expected += int(((horse > 0) & keep[:, None]).sum())
        del cols
    # only kept versions write rows, so n is at most the slots counted over every version
    assert n <= expected
