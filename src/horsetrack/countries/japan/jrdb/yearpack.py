"""The JRDB year-pack check (#1213, docs/feature-spec.md 2.7, "Before trusting history").

JRDB's year packs (`<FAM>/<FAM>_<YYYY>.zip`, members `<FAM><yymmdd>.txt`) are the history the frame
reads; the frame takes them for the pre-race files as first published. `check()` tests that on every
race day held both as a year-pack member and as a day file (`<FAM>/<FAM><yymmdd>.zip`) fetched in
real time: the latest `fetched_utc` of the day file's entry in `raw/jrdb/manifest.json` strictly
before 00:00 Asia/Tokyo of the race day. Both are parsed with `jrdb.parse` from their archives (a
loose `<FAM><yymmdd>.txt` is whichever archive was unpacked last, never trusted as the day file's
version) and compared field by field on the key columns (race_key, horse_no). A holdout day
(`core.eval.holdout.is_holdout_day`, looked up at call time) is never opened, and `raw/jrdb` is only
read.

Outputs, both private JSON through `core.eval.reports.write_report` (refused inside the repo):
- the report (`report_path`, default `<data dir>/reports/jrdb/yearpack_check.json`): per family of
  FAMILIES its `days_compared`, `rows_compared`, `rows_differing` (per field, the compared rows
  whose values differ), `days_without_overlap` (real-time day files without a pack member),
  `days_not_real_time` (day files fetched on or after the race day), and a plain `summary`;
- the excluded-field list (`excluded_path()`): `{"fields": [{"family", "field"}]}`, every field
  with a revised value on a compared day. The `jrdb` and `jrdb_joa` feature concepts never build
  those fields.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import horsetrack.core.eval.holdout as holdout
from horsetrack.core import paths
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.jrdb import parse

COUNTRY = "japan"
FAMILIES = ("KYI", "CYB", "KKA", "TYB", "CHA", "JOA")
SOURCES = ("jrdb",)
TOKYO = ZoneInfo("Asia/Tokyo")
MANIFEST = "manifest.json"
KEY_COLUMNS = ("race_key", "meeting_key", "horse_no")  # those a family has, in this order
REPORT_NAME = Path("jrdb") / "yearpack_check.json"  # under the reports dir
EXCLUDED_NAME = Path("jrdb") / "yearpack_excluded_fields.json"  # under the data dir


@dataclass(frozen=True)
class CheckResult:
    """The two files `check()` wrote."""

    report: Path
    excluded: Path


def default_report_path() -> Path:
    return paths.reports_dir() / REPORT_NAME


def excluded_path() -> Path:
    """`<data dir>/jrdb/yearpack_excluded_fields.json`, the list the `jrdb` concept reads."""
    return paths.data_dir() / EXCLUDED_NAME


def read_excluded() -> set[tuple[str, str]]:
    """The (family, field) pairs of the excluded-field list; FileNotFoundError without one."""
    path = excluded_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run the JRDB year-pack check "
            "(`horsetrack.countries.japan.jrdb.yearpack.check()`) before building the jrdb concept"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(str(e["family"]).upper(), str(e["field"])) for e in data["fields"]}


def _day_of(stamp: str) -> date:
    """`yymmdd` -> the race day (JRDB files start in 1999)."""
    yy, mm, dd = int(stamp[:2]), int(stamp[2:4]), int(stamp[4:])
    return date(1900 + yy if yy >= 90 else 2000 + yy, mm, dd)


def _utc(text: object) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def _day_files(entries: list[dict], family: str) -> dict[date, datetime | None]:
    """Each day file of `family` in the manifest: race day -> its latest fetch time."""
    name = re.compile(rf"{family}/{family}([0-9]{{6}})\.zip", re.IGNORECASE)
    out: dict[date, datetime | None] = {}
    for entry in entries:
        m = name.fullmatch(str(entry.get("file", "")))
        if not m:
            continue
        day, fetched = _day_of(m.group(1)), _utc(entry.get("fetched_utc"))
        prior = out.get(day)
        out[day] = fetched if prior is None or (fetched is not None and fetched > prior) else prior
    return out


def _member(archive: Path, family: str, day: date) -> bytes | None:
    """The `<FAM><yymmdd>.txt` member of a zip (any letter case), or None."""
    if not archive.is_file():
        return None
    wanted = f"{family}{day:%y%m%d}.txt".lower()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if Path(name).name.lower() == wanted:
                return z.read(name)
    return None


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in KEY_COLUMNS if k in frame.columns]
    if not keys:
        return frame
    frame = frame.astype({k: str for k in keys})
    return frame.drop_duplicates(keys, keep="first").set_index(keys)


def _compare(family: str, pack: bytes, live: bytes) -> tuple[int, dict[str, int]]:
    """(rows compared, per field the rows whose values differ) of one race day."""
    old, new = _keyed(parse.parse_bytes(family, pack)), _keyed(parse.parse_bytes(family, live))
    common = old.index.intersection(new.index)
    old, new = old.loc[common], new.loc[common]
    differing = {}
    for field in old.columns:
        a, b = old[field], new[field]
        both_missing = a.isna() & b.isna()
        same = both_missing | (a.notna() & b.notna() & (a.astype(object) == b.astype(object)))
        differing[field] = int((~same).sum())
    return len(common), differing


def _family(raw: Path, entries: list[dict], family: str) -> dict:
    compared: list[str] = []
    without: list[str] = []
    late: list[str] = []
    rows = 0
    differing: dict[str, int] = {}
    for day, fetched in sorted(_day_files(entries, family).items()):
        midnight = datetime.combine(day, time(0, 0), TOKYO).astimezone(timezone.utc)
        if fetched is None or fetched >= midnight:
            late.append(day.isoformat())
            continue
        if holdout.is_holdout_day(COUNTRY, day):  # never opened
            continue
        pack = _member(raw / family / f"{family}_{day.year}.zip", family, day)
        live = _member(raw / family / f"{family}{day:%y%m%d}.zip", family, day)
        if pack is None or live is None:
            without.append(day.isoformat())
            continue
        n, diff = _compare(family, pack, live)
        compared.append(day.isoformat())
        rows += n
        for field, count in diff.items():
            differing[field] = differing.get(field, 0) + count
    return {
        "days_compared": compared,
        "rows_compared": rows,
        "rows_differing": dict(sorted(differing.items())),
        "days_without_overlap": without,
        "days_not_real_time": late,
    }


def _summary(families: dict[str, dict]) -> str:
    days = sum(len(f["days_compared"]) for f in families.values())
    if days == 0:
        return (
            "No race day is held both as a year-pack member and as a day file fetched in real time "
            "(before 00:00 JST of the race day): nothing was compared, so the year packs are not "
            "verified against the pre-race files, and nothing is excluded."
        )
    revised = sorted(
        f"{fam}.{field}"
        for fam, f in families.items()
        for field, n in f["rows_differing"].items()
        if n
    )
    return (
        f"{days} family-days compared; fields revised after publication: "
        f"{', '.join(revised) if revised else 'none'}."
    )


def check(*, report_path: Path | str | None = None) -> CheckResult:
    """Compare the year packs with the real-time day files; write the report and the
    excluded-field list (see the module docstring) and return their paths."""
    raw = paths.raw_dir("jrdb")
    manifest = raw / MANIFEST
    entries: list[dict] = []
    if manifest.is_file():
        entries = list(json.loads(manifest.read_text(encoding="utf-8")).get("files", []))
    families = {family: _family(raw, entries, family) for family in FAMILIES}
    report = {"summary": _summary(families), "families": families}
    excluded = {
        "fields": [
            {"family": fam, "field": field}
            for fam, f in families.items()
            for field, n in f["rows_differing"].items()
            if n
        ]
    }
    target = default_report_path() if report_path is None else Path(report_path)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    written = write_report(target, text, sources=SOURCES)  # refused in the repo: nothing written
    out = write_report(excluded_path(), json.dumps(excluded, indent=2) + "\n", sources=SOURCES)
    return CheckResult(report=written, excluded=out)
