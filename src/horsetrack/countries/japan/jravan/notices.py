"""JV-Data TK (特別登録馬), YS (開催スケジュール) and CS (コース情報) records -> the jravan tables
`special_registrations`, `schedule` and `course_notes` (`horsetrack japan jravan notices`, #915).

Each builder reads every `*.jvd` directly in its export folder (`<raw>/stored/TOKU/TK`,
`YSCH/YS`, `COMM/CS`), files in name order, with `spec.record_spec`, keeps one version per key
(`records.latest_versions` on データ作成年月日, a tie to the later record; a key whose latest
record is a deletion, データ区分 `0`, writes nothing) and the JRA venues (01-10) only, and writes
`<out>/<table>.parquet` through `records.write_parquet`, sorted, so the same inputs give the same
bytes. A TK or YS record is checked for its type and its race date read from its 開催年 and
開催月日 bytes alone: a record on a holdout day (`is_holdout_day('japan', day)`, D14) is read no
further and counted only in `holdout_skipped` (as `mining` does).

- `special_registrations`: one version per race (開催年, 開催月日, 競馬場コード, 開催回, 開催日目,
  レース番号); one row per slot of 登録馬毎情報 with a 血統登録番号, sorted by race_id, horse_id.
- `schedule`: one version per meeting day (the race key without レース番号), データ区分 `9` (a
  cancelled day) kept; one row per day with the GRADED_SLOTS slots of 重賞案内 as
  `graded_<k>_<item>` (all null for a slot whose 特別競走番号 is blank or all zeros), sorted by
  meeting_id.
- `course_notes`: one version per course version (競馬場コード, 距離, トラックコード,
  コース改修年月日), so every renovation date of a course is its own row; sorted by venue,
  track_code, distance_m, renovated_on.

`created_utc` is データ作成年月日 at 00:00 JST, as UTC (these layouts carry no データ作成時分);
null when blank or not a valid date. None of the tables is in `schemas.TABLES` and none has an
availability rule yet (#916). The reports, `reports/jravan-<table>.json`, hold counts only.
See docs/specs/jravan.md.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pyarrow as pa
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.jravan import keys, records, spec
from horsetrack.countries.japan.jravan.mining import _chunks

SOURCE = records.SOURCE
COUNTRY = "japan"
JURISDICTION = "jra"
CREATED, KUBUN, VENUE = "データ作成年月日", "データ区分", "競馬場コード"
YEAR, MMDD, RACE_NO = "開催年", "開催月日", "レース番号"
MEETING_KEY = [YEAR, MMDD, VENUE, "開催回[第N回]", "開催日目[N日目]"]
RACE_KEY = [*MEETING_KEY, RACE_NO]
COURSE_KEY = [VENUE, "距離", "トラックコード", "コース改修年月日"]
TK_GROUP, YS_GROUP = "登録馬毎情報", "重賞案内"
GRADED_SLOTS = 3  # 重賞案内's repeat in the JV-Data layout
GRADED_ITEMS = (
    ("special_race_no", "特別競走番号", pa.string()),
    ("race_name", "競走名本題", pa.string()),
    ("grade_code", "グレードコード", pa.string()),
    ("distance_m", "距離", pa.int64()),
    ("track_code", "トラックコード", pa.string()),
)
_UTC = pa.timestamp("us", tz="UTC")

SPECIAL_REGISTRATIONS_SCHEMA = pa.schema(
    [
        ("jurisdiction", pa.string()),
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("venue", pa.string()),
        ("race_no", pa.int64()),
        ("horse_id", pa.string()),
        ("seq_no", pa.int64()),
        ("horse_name", pa.string()),
        ("horse_mark_code", pa.string()),
        ("sex_code", pa.string()),
        ("trainer_region_code", pa.string()),
        ("trainer_code", pa.string()),
        ("trainer_name", pa.string()),
        ("weight_carried_kg", pa.float64()),
        ("exchange_code", pa.string()),
        ("special_race_no", pa.string()),
        ("race_name", pa.string()),
        ("grade_code", pa.string()),
        ("distance_m", pa.int64()),
        ("track_code", pa.string()),
        ("handicap_date", pa.date32()),
        ("registered_count", pa.int64()),
        ("data_kubun", pa.string()),
        ("created_utc", _UTC),
    ]
)
SCHEDULE_SCHEMA = pa.schema(
    [
        ("jurisdiction", pa.string()),
        ("meeting_id", pa.string()),
        ("race_date", pa.date32()),
        ("venue", pa.string()),
        *(
            (f"graded_{k}_{name}", kind)
            for k in range(1, GRADED_SLOTS + 1)
            for name, _, kind in GRADED_ITEMS
        ),
        ("data_kubun", pa.string()),
        ("created_utc", _UTC),
    ]
)
COURSE_NOTES_SCHEMA = pa.schema(
    [
        ("jurisdiction", pa.string()),
        ("venue", pa.string()),
        ("distance_m", pa.int64()),
        ("track_code", pa.string()),
        ("renovated_on", pa.date32()),
        ("text", pa.string()),
        ("data_kubun", pa.string()),
        ("created_utc", _UTC),
    ]
)
# the slot items of 登録馬毎情報 (column, item, how to read it)
_TK_SLOT = (
    ("seq_no", "連番", "int"),
    ("horse_name", "馬名", "text"),
    ("horse_mark_code", "馬記号コード", "text"),
    ("sex_code", "性別コード", "text"),
    ("trainer_region_code", "調教師東西所属コード", "text"),
    ("trainer_code", "調教師コード", "text"),
    ("trainer_name", "調教師名略称", "text"),
    ("weight_carried_kg", "負担重量", "tenths"),
    ("exchange_code", "交流区分", "text"),
)
# the race items of a TK record
_TK_RACE = (
    ("special_race_no", "特別競走番号", "text"),
    ("race_name", "競走名本題", "text"),
    ("grade_code", "グレードコード", "text"),
    ("distance_m", "距離", "int"),
    ("track_code", "トラックコード", "text"),
    ("handicap_date", "ハンデ発表日", "date"),
    ("registered_count", "登録頭数", "int"),
)


@dataclass(frozen=True)
class _Family:
    name: str  # the table and the report's name
    record_type: str
    dataspec: str
    schema: pa.Schema
    version_key: list[str]
    dated: bool  # a race date to check against the holdout
    rows: Callable[[Mapping[str, np.ndarray]], tuple[pa.Table, int]]
    sort: list[str]


# ------------------------------------------------------------------------------------------------
# Converters


def _day(text: str | None) -> date | None:
    """YYYYMMDD text as a date; None when blank, 00000000 or not a valid date."""
    if text is None or len(text) != 8 or not text.isascii() or not text.isdigit():
        return None
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        return None


def _created_utc(text: str | None) -> datetime | None:
    """データ作成年月日 at 00:00 JST, as an aware UTC datetime; None when not a valid date."""
    day = _day(text)
    if day is None:
        return None
    return datetime(day.year, day.month, day.day, tzinfo=keys.JST).astimezone(timezone.utc)


def _values(raw: np.ndarray, how: str) -> list:
    """`raw` read as `how` (text, int, tenths or date), flattened, nulls as None."""
    if how == "text":
        return list(records.text(raw).reshape(-1))
    if how == "date":
        return [_day(t) for t in records.text(raw).reshape(-1)]
    number = records.scaled(raw, 1) if how == "tenths" else records.integer(raw)
    flat = number.reshape(-1)
    if how == "int":
        return [None if np.isnan(v) or v != np.floor(v) else int(v) for v in flat]
    return [None if np.isnan(v) else float(v) for v in flat]


def _array(values: list, kind: pa.DataType) -> pa.Array:
    return pa.array(values, type=kind)


# ------------------------------------------------------------------------------------------------
# Records -> rows


def _special_registration_rows(cols: Mapping[str, np.ndarray]) -> tuple[pa.Table, int]:
    """The kept TK records -> one row per slot with a 血統登録番号; and the records of an invalid
    race key dropped."""
    n = len(cols[KUBUN])
    text = {k: records.text(cols[k]) for k in (YEAR, MMDD, VENUE, RACE_NO, KUBUN, CREATED)}
    race_ids = [
        keys.race_id(*p)
        for p in zip(text[YEAR], text[MMDD], text[VENUE], text[RACE_NO], strict=True)
    ]
    valid = np.array([r is not None for r in race_ids], dtype=bool)
    horses = records.text(cols[f"{TK_GROUP}/血統登録番号"].reshape(n, -1))
    named = np.vectorize(lambda h: h is not None, otypes=[bool])(horses)
    rec, slot = np.nonzero(valid[:, None] & named)
    ids = [race_ids[i] for i in rec]
    split = [r.split(":") for r in ids]  # jra:YYYY-MM-DD:VENUE:NN
    race = {name: _values(cols[item], how) for name, item, how in _TK_RACE}  # per record
    created = [_created_utc(t) for t in text[CREATED]]
    columns: dict[str, list] = {
        "jurisdiction": [JURISDICTION] * len(rec),
        "race_id": ids,
        "race_date": [date.fromisoformat(s[1]) for s in split],
        "venue": [s[2] for s in split],
        "race_no": [int(s[3]) for s in split],
        "horse_id": list(horses[rec, slot]),
    }
    for name, item, how in _TK_SLOT:
        picked = cols[f"{TK_GROUP}/{item}"].reshape(n, -1)[rec, slot]
        columns[name] = _values(picked, how)
    for name, _, _ in _TK_RACE:
        columns[name] = [race[name][i] for i in rec]
    columns["data_kubun"] = [text[KUBUN][i] for i in rec]
    columns["created_utc"] = [created[i] for i in rec]
    schema = SPECIAL_REGISTRATIONS_SCHEMA
    table = pa.Table.from_arrays([_array(columns[f.name], f.type) for f in schema], schema=schema)
    return table, int((~valid).sum())


def _schedule_rows(cols: Mapping[str, np.ndarray]) -> tuple[pa.Table, int]:
    """The kept YS records -> one row per meeting day; and the records of an invalid key."""
    n = len(cols[KUBUN])
    text = {k: records.text(cols[k]) for k in (YEAR, MMDD, VENUE, KUBUN, CREATED)}
    meetings = [keys.meeting_id(*p) for p in zip(text[YEAR], text[MMDD], text[VENUE], strict=True)]
    keep = [i for i, m in enumerate(meetings) if m is not None]
    split = [meetings[i].split(":") for i in keep]  # jra:YYYY-MM-DD:VENUE
    columns: dict[str, list] = {
        "jurisdiction": [JURISDICTION] * len(keep),
        "meeting_id": [meetings[i] for i in keep],
        "race_date": [date.fromisoformat(s[1]) for s in split],
        "venue": [s[2] for s in split],
    }
    numbers = records.text(cols[f"{YS_GROUP}/特別競走番号"].reshape(n, -1))
    if numbers.shape[1] != GRADED_SLOTS:
        raise ValueError(
            f"YS {YS_GROUP} repeats {numbers.shape[1]} times, the table holds {GRADED_SLOTS}"
        )
    for name, item, kind in GRADED_ITEMS:
        how = "int" if kind == pa.int64() else "text"
        values = np.array(
            _values(cols[f"{YS_GROUP}/{item}"].reshape(n, -1), how), dtype=object
        ).reshape(n, GRADED_SLOTS)
        for k in range(GRADED_SLOTS):
            columns[f"graded_{k + 1}_{name}"] = [
                None if _no_race(numbers[i, k]) else values[i, k] for i in keep
            ]
    columns["data_kubun"] = [text[KUBUN][i] for i in keep]
    columns["created_utc"] = [_created_utc(text[CREATED][i]) for i in keep]
    schema = SCHEDULE_SCHEMA
    table = pa.Table.from_arrays([_array(columns[f.name], f.type) for f in schema], schema=schema)
    return table, n - len(keep)


def _no_race(number: str | None) -> bool:
    """A 重賞案内 slot holds no graded race: its 特別競走番号 is blank or all zeros."""
    return number is None or set(number) == {"0"}


def _course_note_rows(cols: Mapping[str, np.ndarray]) -> tuple[pa.Table, int]:
    """The kept CS records -> one row per course version; and the records of a venue without a
    short code."""
    text = {k: records.text(cols[k]) for k in (VENUE, "トラックコード", KUBUN, CREATED)}
    short = keys._venues()  # JRA venue number -> short code (config/jra.yaml)
    venues = [short.get(v) if v is not None else None for v in text[VENUE]]
    keep = [i for i, v in enumerate(venues) if v is not None]
    distance = _values(cols["距離"], "int")
    renovated = _values(cols["コース改修年月日"], "date")
    notes = records.text(cols["コース説明"])
    columns: dict[str, list] = {
        "jurisdiction": [JURISDICTION] * len(keep),
        "venue": [venues[i] for i in keep],
        "distance_m": [distance[i] for i in keep],
        "track_code": [text["トラックコード"][i] for i in keep],
        "renovated_on": [renovated[i] for i in keep],
        "text": [notes[i] for i in keep],
        "data_kubun": [text[KUBUN][i] for i in keep],
        "created_utc": [_created_utc(text[CREATED][i]) for i in keep],
    }
    schema = COURSE_NOTES_SCHEMA
    table = pa.Table.from_arrays([_array(columns[f.name], f.type) for f in schema], schema=schema)
    return table, len(venues) - len(keep)


FAMILIES = {
    "TK": _Family(
        "special_registrations", "TK", "TOKU", SPECIAL_REGISTRATIONS_SCHEMA, RACE_KEY, True,
        _special_registration_rows, ["race_id", "horse_id"],
    ),
    "YS": _Family(
        "schedule", "YS", "YSCH", SCHEDULE_SCHEMA, MEETING_KEY, True, _schedule_rows,
        ["meeting_id"],
    ),
    "CS": _Family(
        "course_notes", "CS", "COMM", COURSE_NOTES_SCHEMA, COURSE_KEY, False,
        _course_note_rows, ["venue", "track_code", "distance_m", "renovated_on"],
    ),
}  # fmt: skip


# ------------------------------------------------------------------------------------------------
# Reading and building


def _decoded(
    family: _Family, files: list[Path], layout: spec.RecordSpec, holdout: Callable[[date], bool]
) -> Iterator[tuple[dict[str, np.ndarray] | None, int]]:
    """Per chunk of every file in order: its decoded records outside the holdout (None when none)
    and the records skipped as on a holdout day (TK and YS; CS records have no race date)."""
    for path in files:
        if family.dated:
            yield from _chunks(path, layout, 2_000, holdout)
        else:
            for chunk in records.iter_file(path, layout, chunk_records=2_000):
                yield chunk, 0


def _concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def _build(family: _Family, raw: Path | None, out: Path | None) -> records.BuildReport:
    root = Path(raw) if raw is not None else paths.raw_dir(SOURCE)
    folder = (
        paths.processed_dir(SOURCE) if out is None else paths.outside_repo(Path(out), what="out")
    )
    where = root / "stored" / family.dataspec / family.record_type
    files = sorted(where.glob("*.jvd"))
    if not files:
        raise FileNotFoundError(f"no {family.record_type} file (*.jvd) in {where}")
    layout = spec.record_spec(family.record_type)
    cache: dict[date, bool] = {}

    def holdout(day: date) -> bool:
        if day not in cache:
            cache[day] = is_holdout_day(COUNTRY, day)
        return cache[day]

    chunks, skipped = [], 0
    for chunk, held in _decoded(family, files, layout, holdout):
        skipped += held
        if chunk is not None:
            chunks.append(chunk)
    counts = dict.fromkeys(
        ("records", "holdout_skipped", "versions_dropped", "deletions", "non_jra", "kept"), 0
    )
    counts["holdout_skipped"] = skipped
    table = family.schema.empty_table()
    if chunks:
        cols = _concat(chunks)
        del chunks
        frame = pd.DataFrame({k: records.text(cols[k]) for k in (*family.version_key, KUBUN)})
        frame[CREATED] = records.text(cols[CREATED])
        versions = len(frame.drop_duplicates(family.version_key))
        latest = records.latest_versions(frame, family.version_key)
        jra = np.array([keys.jurisdiction(v) == JURISDICTION for v in latest[VENUE]], dtype=bool)
        use = latest.index.to_numpy()[jra]
        table, invalid = family.rows({k: v[use] for k, v in cols.items()})
        table = table.sort_by([(c, "ascending") for c in family.sort])
        counts |= {
            "records": len(frame),
            "versions_dropped": len(frame) - versions,
            "deletions": versions - len(latest),
            "non_jra": int((~jra).sum()),
            "kept": int(jra.sum()) - invalid,
        }
    counts["rows"] = table.num_rows
    if not family.dated:
        del counts["holdout_skipped"]
    records.write_parquet(table, folder / f"{family.name}.parquet")
    return records.BuildReport(
        name=family.name.replace("_", "-"), counts=counts, by_year={}, unmapped={}, failures=[]
    )


def build_special_registrations(
    *, raw: Path | None = None, out: Path | None = None
) -> records.BuildReport:
    """The export's TK records (`raw` the export root, default `paths.raw_dir('jravan')`) ->
    `<out>/special_registrations.parquet` (default `paths.processed_dir('jravan')`); counts
    only. No TK file is a FileNotFoundError and an `out` inside the repository
    `paths.DataDirInsideRepo`, both before anything is written."""
    return _build(FAMILIES["TK"], raw, out)


def build_schedule(*, raw: Path | None = None, out: Path | None = None) -> records.BuildReport:
    """The export's YS records -> `<out>/schedule.parquet`, as `build_special_registrations`."""
    return _build(FAMILIES["YS"], raw, out)


def build_course_notes(*, raw: Path | None = None, out: Path | None = None) -> records.BuildReport:
    """The export's CS records -> `<out>/course_notes.parquet`, as
    `build_special_registrations`."""
    return _build(FAMILIES["CS"], raw, out)


BUILDERS = {
    "special_registrations": build_special_registrations,
    "schedule": build_schedule,
    "course_notes": build_course_notes,
}


def notices_command() -> None:
    """Parse the JRA-VAN export's TK, YS and CS records into processed/jravan/
    special_registrations, schedule and course_notes.parquet; the counts in
    reports/jravan-<table>.json."""
    for name, build in BUILDERS.items():
        try:
            report = build()
            written = records.write_build_report(report)
        except (paths.DataDirNotSet, ValueError, LookupError, OSError) as exc:
            _die(f"jravan notices failed on {name}: {type(exc).__name__}: {exc}")
        c = report.counts
        typer.echo(
            f"{name}: {c['rows']} rows; {c['records']} records, {c['versions_dropped']} versions "
            f"dropped, {c['deletions']} deletions, {c['non_jra']} non-JRA, "
            f"{c.get('holdout_skipped', 0)} on holdout days"
        )
        typer.echo(f"report: {written}")


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)
