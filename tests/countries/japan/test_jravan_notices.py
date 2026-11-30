"""JV-Data TK (特別登録馬), YS (開催スケジュール) and CS (コース情報) records into three jravan-only
tables, `special_registrations`, `schedule` and `course_notes` (ticket #915).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.notices`:

- `SPECIAL_REGISTRATIONS_SCHEMA`, `SCHEDULE_SCHEMA`, `COURSE_NOTES_SCHEMA: pyarrow.Schema`. Each
  holds at least the columns listed below with those types; further raw items of the same record
  may follow as columns of the coder's naming (a TK race-level item, a YS slot's
  `graded_<k>_<item>`). None of the three is in `schemas.TABLES`, and availability.yaml is not
  changed (#916 gives them rules).
- `build_special_registrations(*, raw=None, out=None)`, `build_schedule(*, raw=None, out=None)`,
  `build_course_notes(*, raw=None, out=None)`, each `-> records.BuildReport` (counts only, every
  one an int; `counts['rows']` the rows written). `raw` is the export root (default
  `paths.raw_dir('jravan')`), `out` a folder (default `paths.processed_dir('jravan')`). They read
  every `*.jvd` directly in `<raw>/stored/TOKU/TK`, `<raw>/stored/YSCH/YS` and
  `<raw>/stored/COMM/CS` with `spec.record_spec('TK' | 'YS' | 'CS')`, and write
  `<out>/special_registrations.parquet`, `<out>/schedule.parquet` and `<out>/course_notes.parquet`
  (the schemas above), byte-stable: the same inputs give the same bytes, and nothing else is left
  in `out`. The command name is the coder's and is not tested here.
- Versions (`records.latest_versions`: the latest データ作成年月日, a tie to the later record; a key
  whose latest record has データ区分 `0` is a deletion and writes nothing):
  - TK: one version per race, on 開催年, 開催月日, 競馬場コード, 開催回[第N回], 開催日目[N日目],
    レース番号.
  - YS: one version per meeting day, on 開催年, 開催月日, 競馬場コード, 開催回[第N回],
    開催日目[N日目]. データ区分 `9` (a cancelled day) is an ordinary version and is kept.
  - CS: one version per course version, on 競馬場コード, 距離, トラックコード, コース改修年月日:
    every renovation date of a course is its own row; a reissue of the same version replaces it.
- Only JRA venues (01-10) are kept; `jurisdiction` is `jra`, `venue` the short code ('TOK').
- A TK or YS record whose race date (開催年 + 開催月日) is a holdout day
  (`is_holdout_day('japan', day)`, D14) writes nothing and counts in `counts['holdout_skipped']`.
- `created_utc`: データ作成年月日 at 00:00 JST, as UTC (the three layouts carry no
  データ作成時分); null when blank or not a valid date.

Columns (the `records.decode` keys; text is `records.text`: cp932, trimmed, blank null):
- special_registrations, one row per slot of 登録馬毎情報 whose 血統登録番号 is not blank, sorted by
  `race_id, horse_id`: `jurisdiction`, `race_id` (`keys.race_id(開催年, 開催月日, 競馬場コード,
  レース番号)`), `race_date` date32, `venue`, `race_no` int64, `horse_id` (血統登録番号), `seq_no`
  int64 (連番), `horse_name` (馬名), `horse_mark_code` (馬記号コード), `sex_code` (性別コード),
  `trainer_region_code` (調教師東西所属コード), `trainer_code` (調教師コード), `trainer_name`
  (調教師名略称), `weight_carried_kg` float64 (負担重量, tenths of a kg; null when blank),
  `exchange_code` (交流区分); the race's `special_race_no` (特別競走番号, as printed), `race_name`
  (競走名本題), `grade_code` (グレードコード), `distance_m` int64 (距離), `track_code`
  (トラックコード), `handicap_date` date32 (ハンデ発表日; null when `00000000` or blank),
  `registered_count` int64 (登録頭数); `data_kubun` (データ区分), `created_utc`
  timestamp[us, UTC].
- schedule, one row per meeting day, sorted by `meeting_id`: `jurisdiction`, `meeting_id`
  (`keys.meeting_id(開催年, 開催月日, 競馬場コード)`), `race_date` date32 (the meeting day),
  `venue`; for each slot k = 1..3 of 重賞案内 (the layout's repeat count; the k-th slot of the
  record): `graded_<k>_special_race_no` (特別競走番号 as printed), `graded_<k>_race_name`
  (競走名本題), `graded_<k>_grade_code` (グレードコード), `graded_<k>_distance_m` int64 (距離),
  `graded_<k>_track_code` (トラックコード). A slot whose 特別競走番号 is blank or all zeros is no
  graded race: every `graded_<k>_` column of it is null. Then `data_kubun`, `created_utc`.
- course_notes, one row per course version, sorted by `venue, track_code, distance_m,
  renovated_on`: `jurisdiction`, `venue`, `distance_m` int64 (距離), `track_code` (トラックコード),
  `renovated_on` date32 (コース改修年月日), `text` (コース説明), `data_kubun`, `created_utc`.

Every layout here is made up in the workbook's shape (`jravan_workbook.write_workbook`): the item
names are JV-Data's, the widths of the text items and the repeat count of 登録馬毎情報 are
invented, so nothing may be sliced by hand. Every record and value is invented too (D21), and the
expected rows are written out by hand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.store import schemas

# isort: split
# (its own block: the sibling helper module, then the module this ticket creates)
import jravan_workbook as wb

from horsetrack.countries.japan.jravan import notices, records

SOURCE = "jravan"
UTC = timezone.utc
FILES = {"TK": "special_registrations.parquet", "YS": "schedule.parquet",
         "CS": "course_notes.parquet"}  # fmt: skip
FOLDERS = {"TK": ("TOKU", "TK"), "YS": ("YSCH", "YS"), "CS": ("COMM", "CS")}

# ------------------------------------------------------------------------------------------------
# Made-up layouts: JV-Data's item names, invented widths for text and an invented TK repeat

Field = tuple[str, int]
MEETING: tuple[Field, ...] = (
    ("データ区分", 1),
    ("データ作成年月日", 8),
    ("開催年", 4),
    ("開催月日", 4),
    ("競馬場コード", 2),
    ("開催回[第N回]", 2),
    ("開催日目[N日目]", 2),
)
TK_HEAD: tuple[Field, ...] = (
    *MEETING,
    ("レース番号", 2),
    ("曜日コード", 1),
    ("特別競走番号", 4),
    ("競走名本題", 20),
    ("競走名副題", 10),
    ("競走名カッコ内", 10),
    ("競走名本題欧字", 20),
    ("競走名副題欧字", 10),
    ("競走名カッコ内欧字", 10),
    ("競走名略称10文字", 20),
    ("競走名略称6文字", 12),
    ("競走名略称3文字", 6),
    ("競走名区分", 1),
    ("重賞回次[第N回]", 3),
    ("グレードコード", 1),
    ("競走種別コード", 2),
    ("競走記号コード", 3),
    ("重量種別コード", 1),
    ("競走条件コード2歳条件", 3),
    ("競走条件コード3歳条件", 3),
    ("競走条件コード4歳条件", 3),
    ("競走条件コード5歳以上条件", 3),
    ("競走条件コード最若年条件", 3),
    ("距離", 4),
    ("トラックコード", 2),
    ("コース区分", 2),
    ("ハンデ発表日", 8),
    ("登録頭数", 3),
)
TK_GROUP = "登録馬毎情報"
TK_SLOT: tuple[Field, ...] = (
    ("連番", 3),
    ("血統登録番号", 10),
    ("馬名", 18),
    ("馬記号コード", 2),
    ("性別コード", 1),
    ("調教師東西所属コード", 1),
    ("調教師コード", 5),
    ("調教師名略称", 8),
    ("負担重量", 3),
    ("交流区分", 1),
)
TK_SLOTS = 5  # invented (JV-Data's is far larger)
YS_HEAD: tuple[Field, ...] = (*MEETING, ("曜日コード", 1))
YS_GROUP = "重賞案内"
YS_SLOT: tuple[Field, ...] = (
    ("特別競走番号", 4),
    ("競走名本題", 20),
    ("競走名略称10文字", 20),
    ("競走名略称6文字", 12),
    ("競走名略称3文字", 6),
    ("重賞回次[第N回]", 3),
    ("グレードコード", 1),
    ("競走種別コード", 2),
    ("競走記号コード", 3),
    ("重量種別コード", 1),
    ("距離", 4),
    ("トラックコード", 2),
)
YS_SLOTS = 3
CS_HEAD: tuple[Field, ...] = (
    ("データ区分", 1),
    ("データ作成年月日", 8),
    ("競馬場コード", 2),
    ("距離", 4),
    ("トラックコード", 2),
    ("コース改修年月日", 8),
    ("コース説明", 120),
)
LAYOUTS: dict[str, tuple[tuple[Field, ...], str | None, tuple[Field, ...], int]] = {
    "TK": (TK_HEAD, TK_GROUP, TK_SLOT, TK_SLOTS),
    "YS": (YS_HEAD, YS_GROUP, YS_SLOT, YS_SLOTS),
    "CS": (CS_HEAD, None, (), 0),
}


def section(number: int, rt: str) -> wb.Section:
    head, group, slot, repeat = LAYOUTS[rt]
    rows: list[wb.Row] = [
        wb.item(1, "レコード種別ID", 1, 2, key="●", initial=rt, desc=wb.id_desc(rt))
    ]
    pos, no = 3, 2
    for name, length in head:
        rows.append(wb.item(no, name, pos, length, desc="（架空）"))
        pos, no = pos + length, no + 1
    if group is not None:
        width = sum(n for _, n in slot)
        rows.append(wb.group(no, f"<{group}>", pos, width, repeat, desc="（架空）"))
        no += 1
        rel = 1
        for i, (name, length) in enumerate(slot):
            rows.append(wb.sub(wb.letter_code(i), name, rel, length, desc="値（架空）"))
            rel += length
        pos += width * repeat
    rows.append(wb.item(no, "レコード区切", pos, 2, desc="区切（架空）"))
    return wb.Section(number, f"{rt}（架空）", pos + 1, tuple(rows))


SECTIONS = {"TK": section(31, "TK"), "YS": section(32, "YS"), "CS": section(33, "CS")}


def write_notices_workbook(path: Path) -> Path:
    decoy = wb.simple_section(1, "XQ", "架空その他", [("架空項目", 6)])
    return wb.write_workbook(path, [decoy, *SECTIONS.values()], [])


def field(value: str, length: int) -> bytes:
    """A field as printed: `value` in cp932, space-padded to the field's width."""
    raw = value.encode("cp932")
    if len(raw) > length:
        raise ValueError(f"{value!r} does not fit {length} bytes")
    return raw + b" " * (length - len(raw))


def record(rt: str, values: Mapping[str, str], slots: Sequence[Mapping[str, str]] = ()) -> bytes:
    """One made-up record: `values` by item name (absent items blank), `slots` per repeat."""
    head, _, slot_layout, repeat = LAYOUTS[rt]
    assert len(slots) <= repeat, slots
    out = [rt.encode("ascii")]
    out += [field(values.get(name, ""), n) for name, n in head]
    for k in range(repeat):
        slot = slots[k] if k < len(slots) else {}
        unknown = set(slot) - {name for name, _ in slot_layout}
        assert not unknown, unknown
        out += [field(slot.get(name, ""), n) for name, n in slot_layout]
    body = b"".join(out)
    assert len(body) == SECTIONS[rt].length - 2
    return body + b"\r\n"


def meeting(day: str, venue: str, kubun: str, created: str, kai: str, nichi: str) -> dict:
    return {
        "データ区分": kubun,
        "データ作成年月日": created,
        "開催年": day[:4],
        "開催月日": day[4:],
        "競馬場コード": venue,
        "開催回[第N回]": kai,
        "開催日目[N日目]": nichi,
    }


# ------------------------------------------------------------------------------------------------
# Helpers


def jst_midnight(y: int, m: int, d: int) -> datetime:
    """00:00 JST of a day as an aware UTC datetime (JST is UTC+9, no DST)."""
    return datetime(y, m, d, tzinfo=UTC) - timedelta(hours=9)


def ymd(day: date) -> str:
    return day.strftime("%Y%m%d")


def first_day(holdout: bool) -> date:
    """The first day from 2026-11-28 (the holdout's start) that is, or is not, a holdout day."""
    day = date(2026, 11, 28)
    while is_holdout_day("japan", day) is not holdout:
        day += timedelta(days=1)
    return day


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data dir with the made-up workbook and an empty export."""
    root = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_notices_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME)
    for dataspec, rt in FOLDERS.values():
        (root / "raw" / SOURCE / "stored" / dataspec / rt).mkdir(parents=True)
    return root


def write_file(data: Path, rt: str, stem: str, recs: Sequence[bytes]) -> Path:
    dataspec, folder = FOLDERS[rt]
    path = data / "raw" / SOURCE / "stored" / dataspec / folder / f"{stem}.jvd"
    return wb.write_jvd(path, list(recs))


def table_path(data: Path, rt: str) -> Path:
    return data.resolve() / "processed" / SOURCE / FILES[rt]


def plain(rows: list[dict]) -> list[dict]:
    for row in rows:
        for key, value in row.items():
            if isinstance(value, datetime) and value.tzinfo is not None:
                row[key] = value.astimezone(UTC)
    return rows


def check_schema(schema: pa.Schema, required: Mapping[str, pa.DataType]) -> None:
    for name, kind in required.items():
        assert name in schema.names, (name, schema.names)
        assert schema.field(name).type == kind, (name, schema.field(name).type, kind)


def read_rows(data: Path, rt: str, columns: Sequence[str]) -> list[dict]:
    table = pq.read_table(table_path(data, rt))
    return [{c: r[c] for c in columns} for r in plain(table.to_pylist())]


def check_report(report: object, rows: int) -> None:
    assert isinstance(report, records.BuildReport)
    assert report.counts["rows"] == rows
    assert all(isinstance(v, int) for v in report.counts.values()), report.counts


def check_race_columns(data: Path, rt: str) -> None:
    """`race_date`, `venue` and (TK) `race_no` agree with the id they were derived with."""
    for r in pq.read_table(table_path(data, rt)).to_pylist():
        key = r["race_id"] if rt == "TK" else r["meeting_id"]
        parts = key.split(":")
        assert r["jurisdiction"] == "jra" == parts[0], r
        assert r["race_date"] == date.fromisoformat(parts[1]), r
        assert r["venue"] == parts[2], r
        if rt == "TK":
            assert r["race_no"] == int(parts[3]), r


# ------------------------------------------------------------------------------------------------
# TK: special registrations


def tk(
    day: str,
    venue: str,
    race: str,
    kubun: str,
    created: str,
    slots: Sequence[Mapping[str, str]],
    *,
    sp: str = "0000",
    name: str = "",
    grade: str = "",
    distance: str = "1600",
    track: str = "11",
    handicap: str = "00000000",
    count: str | None = None,
) -> bytes:
    values = meeting(day, venue, kubun, created, "03", "01") | {
        "レース番号": race,
        "曜日コード": "6",
        "特別競走番号": sp,
        "競走名本題": name,
        "競走名副題": "架空副題",
        "グレードコード": grade,
        "競走種別コード": "13",
        "距離": distance,
        "トラックコード": track,
        "ハンデ発表日": handicap,
        "登録頭数": count if count is not None else f"{len(slots):03d}",
    }
    return record("TK", values, slots)


def nominee(
    seq: str,
    horse: str,
    name: str,
    sex: str,
    region: str,
    trainer: str,
    trainer_name: str,
    weight: str,
    exchange: str,
    mark: str = "00",
) -> dict[str, str]:
    return {
        "連番": seq,
        "血統登録番号": horse,
        "馬名": name,
        "馬記号コード": mark,
        "性別コード": sex,
        "調教師東西所属コード": region,
        "調教師コード": trainer,
        "調教師名略称": trainer_name,
        "負担重量": weight,
        "交流区分": exchange,
    }


TK_REQUIRED = {
    "jurisdiction": pa.string(),
    "race_id": pa.string(),
    "race_date": pa.date32(),
    "venue": pa.string(),
    "race_no": pa.int64(),
    "horse_id": pa.string(),
    "seq_no": pa.int64(),
    "horse_name": pa.string(),
    "horse_mark_code": pa.string(),
    "sex_code": pa.string(),
    "trainer_region_code": pa.string(),
    "trainer_code": pa.string(),
    "trainer_name": pa.string(),
    "weight_carried_kg": pa.float64(),
    "exchange_code": pa.string(),
    "special_race_no": pa.string(),
    "race_name": pa.string(),
    "grade_code": pa.string(),
    "distance_m": pa.int64(),
    "track_code": pa.string(),
    "handicap_date": pa.date32(),
    "registered_count": pa.int64(),
    "data_kubun": pa.string(),
    "created_utc": pa.timestamp("us", tz="UTC"),
}
TK_SHOWN = (
    "race_id", "horse_id", "seq_no", "horse_name", "horse_mark_code", "sex_code",
    "trainer_region_code", "trainer_code", "trainer_name", "weight_carried_kg", "exchange_code",
    "special_race_no", "race_name", "grade_code", "distance_m", "track_code", "handicap_date",
    "registered_count", "data_kubun", "created_utc",
)  # fmt: skip


def tk_row(*values: object) -> dict:
    assert len(values) == len(TK_SHOWN)
    return dict(zip(TK_SHOWN, values, strict=True))


def test_tk_rows_carry_race_horse_and_created_utc(data: Path) -> None:
    held, dev = first_day(True), first_day(False)
    a1 = nominee("001", "2019100001", "架空馬一", "1", "1", "01234", "架空師一", "570", "0")
    a2 = nominee("002", "2019100002", "架空馬二", "2", "2", "05678", "架空師二", "550", "0")
    a1_late = nominee("001", "2019100001", "架空馬一", "1", "1", "01234", "架空師一", "575", "0")
    a3 = nominee("002", "2019100003", "架空馬三", "1", "2", "05678", "架空師二", "540", "2",
                 mark="03")  # fmt: skip
    kyo = nominee("001", "2020100010", "架空馬四", "3", "1", "00999", "架空師三", "580", "1")
    unnamed = nominee("003", "", "架空馬五", "1", "1", "00999", "架空師三", "560", "0")
    write_file(data, "TK", "2024", [
        # TOK 06-08 R11: nominated, then handicapped; the later version is kept (horse 2 out)
        tk("20240608", "05", "11", "1", "20240527", [a1, a2], sp="0061", name="架空特別",
           grade="C", distance="1600", track="11"),
        tk("20240608", "05", "11", "2", "20240603", [a1_late, a3], sp="0061", name="架空特別",
           grade="C", distance="1600", track="11", handicap="20240603"),
        # KYO 06-09 R11: a blank slot and a slot without a 血統登録番号 write no row
        tk("20240609", "08", "11", "1", "20240527", [kyo, {}, unnamed], sp="0070",
           name="架空杯", grade="B", distance="2000", track="17"),
        # TOK 06-09 R10: deleted last, so no row
        tk("20240609", "05", "10", "1", "20240527",
           [nominee("001", "2019100004", "架空馬六", "1", "1", "01234", "架空師一", "560", "0")]),
        tk("20240609", "05", "10", "0", "20240601", []),
        # KYO 06-08 R10: the same stamp twice; the later record wins
        tk("20240608", "08", "10", "1", "20240527",
           [nominee("001", "2021100001", "架空馬七", "2", "1", "01111", "架空師四", "560", "0")],
           distance="1200", track="24"),
        tk("20240608", "08", "10", "1", "20240527",
           [nominee("001", "2021100002", "架空馬八", "2", "1", "01111", "架空師四", "565", "0")],
           distance="1200", track="24"),
        # A NAR venue: nothing
        tk("20240608", "44", "11", "1", "20240527",
           [nominee("001", "2019109999", "架空馬九", "1", "1", "01234", "架空師一", "570", "0")]),
    ])  # fmt: skip
    write_file(data, "TK", "2023", [
        # an invalid creation date: a null created_utc; a blank weight: a null weight
        tk("20231224", "06", "11", "1", "20231399",
           [nominee("001", "2018100001", "架空馬十", "1", "2", "02222", "架空師五", "", "0")],
           sp="0050", name="架空賞", grade="A", distance="2500", track="17", count="001"),
    ])  # fmt: skip
    write_file(data, "TK", "2026", [
        tk(ymd(held), "05", "11", "1", "20261120",
           [nominee("001", "2022100001", "架空馬十一", "1", "1", "01234", "架空師一", "570", "0")]),
        tk(ymd(dev), "05", "11", "1", "20261120",
           [nominee("001", "2022100002", "架空馬十二", "2", "2", "05678", "架空師二", "550", "0")]),
    ])  # fmt: skip

    report = notices.build_special_registrations()

    path = table_path(data, "TK")
    assert path.is_file()
    assert pq.read_schema(path) == notices.SPECIAL_REGISTRATIONS_SCHEMA
    check_schema(notices.SPECIAL_REGISTRATIONS_SCHEMA, TK_REQUIRED)
    assert "special_registrations" not in schemas.TABLES
    c24, c27 = jst_midnight(2024, 6, 3), jst_midnight(2024, 5, 27)
    c26 = jst_midnight(2026, 11, 20)
    want = [
        tk_row("jra:2023-12-24:NAK:11", "2018100001", 1, "架空馬十", "00", "1", "2", "02222",
               "架空師五", None, "0", "0050", "架空賞", "A", 2500, "17", None, 1, "1", None),
        tk_row("jra:2024-06-08:KYO:10", "2021100002", 1, "架空馬八", "00", "2", "1", "01111",
               "架空師四", 56.5, "0", "0000", None, None, 1200, "24", None, 1, "1", c27),
        tk_row("jra:2024-06-08:TOK:11", "2019100001", 1, "架空馬一", "00", "1", "1", "01234",
               "架空師一", 57.5, "0", "0061", "架空特別", "C", 1600, "11", date(2024, 6, 3), 2,
               "2", c24),
        tk_row("jra:2024-06-08:TOK:11", "2019100003", 2, "架空馬三", "03", "1", "2", "05678",
               "架空師二", 54.0, "2", "0061", "架空特別", "C", 1600, "11", date(2024, 6, 3), 2,
               "2", c24),
        tk_row("jra:2024-06-09:KYO:11", "2020100010", 1, "架空馬四", "00", "3", "1", "00999",
               "架空師三", 58.0, "1", "0070", "架空杯", "B", 2000, "17", None, 3, "1", c27),
        tk_row(f"jra:{dev.isoformat()}:TOK:11", "2022100002", 1, "架空馬十二", "00", "2", "2",
               "05678", "架空師二", 55.0, "0", "0000", None, None, 1600, "11", None, 1, "1", c26),
    ]  # fmt: skip
    assert read_rows(data, "TK", TK_SHOWN) == want
    check_race_columns(data, "TK")
    days = set(pq.read_table(path, columns=["race_date"]).column(0).to_pylist())
    assert held not in days
    check_report(report, len(want))
    assert report.counts["holdout_skipped"] == 1


# ------------------------------------------------------------------------------------------------
# YS: the meeting days and their graded races


def ys(
    day: str,
    venue: str,
    kubun: str,
    created: str,
    slots: Sequence[Mapping[str, str]],
    *,
    kai: str = "03",
    nichi: str = "01",
) -> bytes:
    return record(
        "YS", meeting(day, venue, kubun, created, kai, nichi) | {"曜日コード": "6"}, slots
    )


def graded(sp: str, name: str, grade: str, distance: str, track: str) -> dict[str, str]:
    return {
        "特別競走番号": sp,
        "競走名本題": name,
        "競走名略称10文字": name,
        "重賞回次[第N回]": "012",
        "グレードコード": grade,
        "競走種別コード": "13",
        "競走記号コード": "000",
        "重量種別コード": "3",
        "距離": distance,
        "トラックコード": track,
    }


NO_RACE = {"特別競走番号": "0000", "距離": "0000"}  # an unused slot as the export prints it
GRADED_ITEMS = {
    "special_race_no": pa.string(),
    "race_name": pa.string(),
    "grade_code": pa.string(),
    "distance_m": pa.int64(),
    "track_code": pa.string(),
}
YS_REQUIRED = {
    "jurisdiction": pa.string(),
    "meeting_id": pa.string(),
    "race_date": pa.date32(),
    "venue": pa.string(),
    **{f"graded_{k}_{item}": kind for k in (1, 2, 3) for item, kind in GRADED_ITEMS.items()},
    "data_kubun": pa.string(),
    "created_utc": pa.timestamp("us", tz="UTC"),
}


def slot(sp: str, name: str, grade: str, distance: int, track: str) -> tuple:
    return (sp, name, grade, distance, track)


EMPTY = (None, None, None, None, None)


def ys_rows(data: Path) -> list[tuple]:
    """(meeting_id, slot 1, slot 2, slot 3, data_kubun, created_utc) per row, every graded_<k>_
    column of an empty slot checked null."""
    table = pq.read_table(table_path(data, "YS"))
    out = []
    for r in plain(table.to_pylist()):
        slots = []
        for k in (1, 2, 3):
            pinned = tuple(r[f"graded_{k}_{item}"] for item in GRADED_ITEMS)
            if pinned == EMPTY:
                extra = {c: v for c, v in r.items() if c.startswith(f"graded_{k}_")}
                assert all(v is None for v in extra.values()), (r["meeting_id"], k, extra)
            slots.append(pinned)
        out.append((r["meeting_id"], *slots, r["data_kubun"], r["created_utc"]))
    return out


def test_ys_rows_carry_the_days_graded_races(data: Path) -> None:
    held, dev = first_day(True), first_day(False)
    write_file(data, "YS", "2024", [
        # TOK 06-08: the year-end plan, then the eve's; the eve's (two graded races) is kept
        ys("20240608", "05", "1", "20231220", [graded("0061", "架空仮名", "C", "1600", "11")]),
        ys("20240608", "05", "2", "20240603", [
            graded("0061", "架空ステークス", "C", "1600", "11"),
            graded("0062", "架空記念", "B", "2000", "11"),
            NO_RACE,
        ]),
        # KYO 06-08: a day without a graded race is still a row
        ys("20240608", "08", "3", "20240610", [NO_RACE, NO_RACE, {}]),
        # HSN 06-09: a cancelled day (データ区分 9) is kept
        ys("20240609", "09", "9", "20240609", [graded("0070", "架空杯", "A", "2200", "17")],
           kai="02", nichi="04"),
        # TOK 06-09: deleted last, so no row
        ys("20240609", "05", "1", "20231220", [graded("0063", "架空賞", "C", "1400", "23")],
           nichi="02"),
        ys("20240609", "05", "0", "20240605", [], nichi="02"),
        # CKY 06-08: the same stamp twice; the later record wins
        ys("20240608", "07", "1", "20231220", [graded("0064", "一番目", "C", "1200", "24")]),
        ys("20240608", "07", "1", "20231220", [graded("0065", "二番目", "B", "1400", "24")]),
        # A NAR venue: nothing
        ys("20240608", "44", "1", "20231220", [graded("0066", "地方架空", "C", "1600", "24")]),
    ])  # fmt: skip
    write_file(data, "YS", "2026", [
        ys(ymd(held), "05", "1", "20251222", [graded("0080", "保留架空", "A", "2400", "11")]),
        ys(ymd(dev), "05", "1", "20251222", [graded("0081", "開発架空", "B", "1800", "11")]),
    ])  # fmt: skip

    report = notices.build_schedule()

    path = table_path(data, "YS")
    assert path.is_file()
    assert pq.read_schema(path) == notices.SCHEDULE_SCHEMA
    check_schema(notices.SCHEDULE_SCHEMA, YS_REQUIRED)
    assert "schedule" not in schemas.TABLES
    want = [
        ("jra:2024-06-08:CKY", slot("0065", "二番目", "B", 1400, "24"), EMPTY, EMPTY, "1",
         jst_midnight(2023, 12, 20)),
        ("jra:2024-06-08:KYO", EMPTY, EMPTY, EMPTY, "3", jst_midnight(2024, 6, 10)),
        ("jra:2024-06-08:TOK", slot("0061", "架空ステークス", "C", 1600, "11"),
         slot("0062", "架空記念", "B", 2000, "11"), EMPTY, "2", jst_midnight(2024, 6, 3)),
        ("jra:2024-06-09:HSN", slot("0070", "架空杯", "A", 2200, "17"), EMPTY, EMPTY, "9",
         jst_midnight(2024, 6, 9)),
        (f"jra:{dev.isoformat()}:TOK", slot("0081", "開発架空", "B", 1800, "11"), EMPTY, EMPTY,
         "1", jst_midnight(2025, 12, 22)),
    ]  # fmt: skip
    assert ys_rows(data) == want
    check_race_columns(data, "YS")
    check_report(report, len(want))
    assert report.counts["holdout_skipped"] == 1


# ------------------------------------------------------------------------------------------------
# CS: course notes, every version


def cs(venue: str, distance: str, track: str, renovated: str, kubun: str, created: str,
       text: str) -> bytes:  # fmt: skip
    return record("CS", {
        "データ区分": kubun,
        "データ作成年月日": created,
        "競馬場コード": venue,
        "距離": distance,
        "トラックコード": track,
        "コース改修年月日": renovated,
        "コース説明": text,
    })  # fmt: skip


CS_REQUIRED = {
    "jurisdiction": pa.string(),
    "venue": pa.string(),
    "distance_m": pa.int64(),
    "track_code": pa.string(),
    "renovated_on": pa.date32(),
    "text": pa.string(),
    "data_kubun": pa.string(),
    "created_utc": pa.timestamp("us", tz="UTC"),
}
CS_SHOWN = ("venue", "track_code", "distance_m", "renovated_on", "text", "data_kubun",
            "created_utc")  # fmt: skip


def test_cs_rows_keep_every_course_version(data: Path) -> None:
    write_file(data, "CS", "all", [
        # KYO turf 1600 (track 17): two renovations, two versions, written out of order
        cs("08", "1600", "17", "20240608", "1", "20120228", "京都芝千六新　　"),
        cs("08", "2000", "17", "19990717", "1", "20080815", "京都芝二千"),
        cs("08", "1600", "17", "19990717", "1", "20080815", "京都芝千六旧"),
        # the same distance on the outer course (track 18) is another course
        cs("08", "1600", "18", "19990717", "1", "20080815", "京都芝千六外"),
        cs("08", "1800", "24", "20240609", "1", "20120228", "京都ダ千八"),
        # TOK turf 2000: a reissue of the same version replaces it
        cs("05", "2000", "11", "20030426", "1", "20080815", "東京旧文"),
        cs("05", "2000", "11", "20030426", "2", "20120228", "東京改訂文"),
        # CKY dirt 1200: deleted last, so no row
        cs("07", "1200", "24", "19900609", "1", "20080815", "中京削除"),
        cs("07", "1200", "24", "19900609", "0", "20120228", ""),
        # A NAR venue: nothing
        cs("44", "1600", "24", "20010714", "1", "20080815", "地方架空"),
    ])  # fmt: skip

    report = notices.build_course_notes()

    path = table_path(data, "CS")
    assert path.is_file()
    assert pq.read_schema(path) == notices.COURSE_NOTES_SCHEMA
    check_schema(notices.COURSE_NOTES_SCHEMA, CS_REQUIRED)
    assert "course_notes" not in schemas.TABLES
    old, new = jst_midnight(2008, 8, 15), jst_midnight(2012, 2, 28)
    want = [
        ("KYO", "17", 1600, date(1999, 7, 17), "京都芝千六旧", "1", old),
        ("KYO", "17", 1600, date(2024, 6, 8), "京都芝千六新", "1", new),
        ("KYO", "17", 2000, date(1999, 7, 17), "京都芝二千", "1", old),
        ("KYO", "18", 1600, date(1999, 7, 17), "京都芝千六外", "1", old),
        ("KYO", "24", 1800, date(2024, 6, 9), "京都ダ千八", "1", new),
        ("TOK", "11", 2000, date(2003, 4, 26), "東京改訂文", "2", new),
    ]
    got = [tuple(r.values()) for r in read_rows(data, "CS", CS_SHOWN)]
    assert got == want
    assert {r["jurisdiction"] for r in pq.read_table(path).to_pylist()} == {"jra"}
    check_report(report, len(want))


# ------------------------------------------------------------------------------------------------
# Byte stability


def write_all(data: Path) -> None:
    a = nominee("001", "2019100001", "架空馬一", "1", "1", "01234", "架空師一", "570", "0")
    b = nominee("002", "2019100002", "架空馬二", "2", "2", "05678", "架空師二", "550", "0")
    write_file(data, "TK", "2024", [
        tk("20240608", "05", "11", "1", "20240527", [b, a], sp="0061", name="架空特別"),
        tk("20240601", "08", "09", "1", "20240520", [a]),
        tk("20240608", "05", "11", "2", "20240603", [a, b], sp="0061", name="架空特別",
           handicap="20240603"),
    ])  # fmt: skip
    write_file(data, "TK", "2023", [tk("20231224", "06", "11", "1", "20231218", [b])])
    write_file(data, "YS", "2024", [
        ys("20240608", "05", "2", "20240603", [graded("0061", "架空S", "C", "1600", "11")]),
        ys("20240601", "08", "3", "20240603", [NO_RACE, NO_RACE, NO_RACE]),
    ])  # fmt: skip
    write_file(data, "YS", "2023", [
        ys("20231224", "06", "3", "20231225", [graded("0050", "架空賞", "A", "2500", "17")]),
    ])  # fmt: skip
    write_file(data, "CS", "all", [
        cs("08", "1600", "17", "20240608", "1", "20120228", "京都芝千六新"),
        cs("08", "1600", "17", "19990717", "1", "20080815", "京都芝千六旧"),
        cs("05", "2000", "11", "20030426", "2", "20120228", "東京改訂文"),
    ])  # fmt: skip


BUILDERS = {
    "TK": lambda **kw: notices.build_special_registrations(**kw),
    "YS": lambda **kw: notices.build_schedule(**kw),
    "CS": lambda **kw: notices.build_course_notes(**kw),
}
ROWS = {"TK": 4, "YS": 3, "CS": 3}


def test_same_inputs_same_bytes(data: Path, tmp_path: Path) -> None:
    write_all(data)
    first = {}
    for rt, build in BUILDERS.items():
        report = build()
        check_report(report, ROWS[rt])
        first[rt] = (table_path(data, rt).read_bytes(), report.to_json())
        assert pq.read_metadata(table_path(data, rt)).num_rows == ROWS[rt]

    # The same inputs rewritten (new mtimes): the same bytes and the same reports.
    write_all(data)
    for rt, build in BUILDERS.items():
        report = build()
        assert table_path(data, rt).read_bytes() == first[rt][0], rt
        assert report.to_json() == first[rt][1], rt
    folder = table_path(data, "TK").parent
    assert sorted(p.name for p in folder.iterdir()) == sorted(FILES.values())

    # Another export folder and another output folder: the same bytes again.
    other = tmp_path / "elsewhere" / "jravan"
    other.parent.mkdir(parents=True)
    (data / "raw" / SOURCE).rename(other)
    out = tmp_path / "out"
    for rt, build in BUILDERS.items():
        build(raw=other, out=out)
        assert (out / FILES[rt]).read_bytes() == first[rt][0], rt
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES.values())
