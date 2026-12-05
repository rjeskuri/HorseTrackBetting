"""Ticket #1213: the JRDB year-pack check (docs/feature-spec.md 2.7, "Before trusting history").

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jrdb.yearpack`:

- `FAMILIES` holds the six families checked: KYI, CYB, KKA, TYB, CHA, JOA.
- `check(*, report_path=None)` is read-only on `raw/jrdb` (`paths.raw_dir("jrdb")`). Per family it
  takes the race days that have both a year-pack member (`<FAM>/<FAM>_<YYYY>.zip`, member
  `<FAM><yymmdd>.txt`) and a day file (`<FAM>/<FAM><yymmdd>.zip`) fetched in real time: the
  `fetched_utc` of the day file's entry in `raw/jrdb/manifest.json` (`{"files": [{"file":
  "<FAM>/<FAM><yymmdd>.zip", "fetched_utc": ...}]}`) strictly before 00:00 Asia/Tokyo of that race
  day. Both are parsed with `jrdb.parse` (the spec `<data dir>/jrdb/specs/<fam>.csv`), read from
  the archives (a loose `<FAM><yymmdd>.txt` beside them is whichever archive was unpacked last, so
  it is never the day file's version), and compared field by field on (race_key, horse_no). A
  holdout day (`core.eval.holdout.is_holdout_day`, looked up at call time) is never opened.
- It writes a private JSON report through `core.eval.reports.write_report` (sources naming jrdb),
  by default under the data dir, or at `report_path`; a path inside the repository raises
  `LicensedOutputInRepo` and creates nothing there. The report:
  `{"families": {"<FAM>": {"days_compared": [<ISO day>, ...], "rows_compared": <int>,
  "rows_differing": {"<field>": <int>, ...}, "days_without_overlap": [<ISO day>, ...]}}}`, every
  family of FAMILIES present (a family with no files: nothing compared). `rows_differing` counts,
  per field, the compared rows whose values differ (a field missing from the mapping counts 0);
  `days_without_overlap` lists at least the days of real-time day files without a pack member.
- It writes the excluded-field list, a JSON file under the data dir (never the repository):
  `{"fields": [{"family": "<FAM>", "field": "<parsed field name>"}, ...]}`, every field with a
  revised value on a compared day, nothing else. The JRDB concept reads it.
- `check()` returns an object whose `report` and `excluded` are the two paths written.

The layouts below are invented (only the race-key part names come from `jrdb.parse`); every
race, horse and value is invented. Expected results are worked out by hand from the records
written here, never by calling the code under test.
"""

from __future__ import annotations

import json
import zipfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import env, paths
from horsetrack.core.eval.reports import LicensedOutputInRepo

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.jrdb import yearpack

TOKYO = ZoneInfo("Asia/Tokyo")
SIX = {"KYI", "CYB", "KKA", "TYB", "CHA", "JOA"}
_KEY = [("venue_code", 2), ("year", 2), ("kai", 1), ("nichi", 1), ("race_no", 2)]
# (name, length, kind): invented layouts; the 2-byte terminator is added.
LAYOUTS = {
    "KYI": [("horse_no", 2, "num"), ("idm", 5, "num"), ("running_style", 1, "num")]
    + [("mark", 2, "code"), ("note", 6, "text")],
    "KKA": [("horse_no", 2, "num"), ("jra_1st", 3, "num"), ("jra_out", 3, "num")],
}


# ------------------------------------------------------------------------------------------------
# Synthetic specs, records, archives and the manifest
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    stand_in(monkeypatch, set())
    for family in LAYOUTS:
        write_spec(root, family)
    return root


def stand_in(monkeypatch: pytest.MonkeyPatch, held: set[date]) -> None:
    days = frozenset(held)
    monkeypatch.setattr(
        holdout_module, "is_holdout_day", lambda country, day: country == "japan" and day in days
    )


def write_spec(data: Path, family: str) -> None:
    lines = ["name,start,length,kind,added,label"]
    pos = 1
    fields = [(n, w, "skip") for n, w in _KEY] + LAYOUTS[family] + [("eol", 2, "skip")]
    for name, length, kind in fields:
        lines.append(f"{name},{pos},{length},{kind},2000-01-01,{name}")
        pos += length
    path = data / "jrdb" / "specs" / f"{family.lower()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def race_key(day: date, race_no: int) -> str:
    """Venue 05, the two-digit year, kai 1, the hex nichi from the day of month, the race."""
    return f"05{day.year % 100:02d}1{day.day % 16:x}{race_no:02d}"


def base_rows(family: str, day: date) -> list[dict]:
    """Two races of three runners each."""
    rows = []
    for race_no in (1, 2):
        for horse in (1, 2, 3):
            row: dict = {"race_key": race_key(day, race_no), "horse_no": horse}
            if family == "KYI":
                row |= {
                    "idm": 40.0 + 3 * horse + race_no,
                    "running_style": (horse % 3) + 1,
                    "mark": "A1",
                    "note": "ok",
                }
            else:
                row |= {"jra_1st": horse + race_no, "jra_out": 10 * horse}
            rows.append(row)
    return rows


def encode(family: str, rows: list[dict]) -> bytes:
    out = []
    for row in rows:
        text = row["race_key"]
        for name, length, kind in LAYOUTS[family]:
            value = row.get(name)
            if value is None:
                cell = " " * length
            elif kind == "num":
                shown = f"{value:g}" if isinstance(value, float) else str(value)
                cell = f"{shown:>{length}}"
            else:
                cell = f"{value:<{length}}"
            assert len(cell) == length, (name, value)
            text += cell
        out.append(text.encode("ascii") + b"\r\n")
    return b"".join(out)


def member(family: str, day: date) -> str:
    return f"{family}{day:%y%m%d}.txt"


def write_zip(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(members):
            archive.writestr(name, members[name])


def jst_midnight(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), TOKYO).astimezone(timezone.utc)


def iso(when: datetime) -> str:
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


class Raw:
    """What raw/jrdb holds: year packs, day files and the manifest's entries."""

    def __init__(self, data: Path) -> None:
        self.root = data / "raw" / "jrdb"
        self.entries: list[dict] = []

    def pack(self, family: str, year: int, days: dict[date, list[dict]]) -> None:
        name = f"{family}/{family}_{year}.zip"
        members = {member(family, d): encode(family, rows) for d, rows in days.items()}
        write_zip(self.root / name, members)
        for m, body in members.items():  # the backfill unpacks a pack's members beside it
            (self.root / family / m).write_bytes(body)
        self.entries.append({"file": name, "fetched_utc": "2026-11-20T03:00:00+00:00"})

    def day_file(
        self, family: str, day: date, rows: list[dict], fetched: datetime, unpack: bool = True
    ) -> None:
        name = f"{family}/{family}{day:%y%m%d}.zip"
        body = encode(family, rows)
        write_zip(self.root / name, {member(family, day): body})
        loose = self.root / family / member(family, day)
        if unpack and not loose.exists():
            loose.write_bytes(body)
        self.entries.append({"file": name, "fetched_utc": iso(fetched)})

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        files = [
            {"url_path": "/member/" + e["file"], "size": 1, "sha256": "0" * 64, **e}
            for e in self.entries
        ]
        text = json.dumps({"files": files, "missing": []}, indent=1)
        (self.root / "manifest.json").write_text(text, encoding="utf-8")


def changed(rows: list[dict], field: str, picks: list[tuple[int, int]], value: object) -> list:
    """A copy of `rows` with `field` set to `value` (or shifted by it, for a float) on the
    (race_no, horse_no) picks."""
    out = []
    for row in rows:
        row = dict(row)
        if (int(row["race_key"][-2:]), row["horse_no"]) in picks:
            row[field] = row[field] + value if isinstance(value, float) else value
        out.append(row)
    return out


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def excluded_pairs(path: Path) -> set[tuple[str, str]]:
    return {(e["family"], e["field"]) for e in read_json(path)["fields"]}


def files_under(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ------------------------------------------------------------------------------------------------
# The tests
# ------------------------------------------------------------------------------------------------

A = date(2025, 1, 5)  # real-time day file: KYI idm revised on two rows; KKA identical
B = date(2025, 1, 12)  # day file fetched on the race day itself: not real time
C = date(2025, 1, 19)  # day file fetched exactly at 00:00 JST of the race day: not real time
D = date(2025, 1, 26)  # real-time day file, but a holdout day: never opened
E = date(2025, 2, 2)  # real-time day file with no pack member


def test_the_check_compares_only_real_time_development_days_and_lists_revised_fields(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in(monkeypatch, {D})
    raw = Raw(data)
    raw.pack("KYI", 2025, {d: base_rows("KYI", d) for d in (A, B, C, D)})
    raw.pack("KKA", 2025, {A: base_rows("KKA", A)})
    eve = timedelta(hours=-4)  # 20:00 JST of the day before
    raw.day_file("KYI", A, changed(base_rows("KYI", A), "idm", [(1, 1), (2, 3)], 1.5),
                 jst_midnight(A) + eve)  # fmt: skip
    raw.day_file("KYI", B, changed(base_rows("KYI", B), "running_style", [(1, 2)], 9),
                 jst_midnight(B) + timedelta(hours=10))  # fmt: skip
    raw.day_file("KYI", C, changed(base_rows("KYI", C), "mark", [(2, 2)], "B2"),
                 jst_midnight(C))  # fmt: skip
    raw.day_file("KYI", D, changed(base_rows("KYI", D), "note", [(1, 3)], "late"),
                 jst_midnight(D) + eve)  # fmt: skip
    raw.day_file("KYI", E, base_rows("KYI", E), jst_midnight(E) + eve)
    raw.day_file("KKA", A, base_rows("KKA", A), jst_midnight(A) + eve)
    raw.save()
    before = files_under(raw.root)

    result = yearpack.check()

    assert files_under(raw.root) == before  # read-only on raw/jrdb
    assert Path(result.report).resolve().is_relative_to(data)
    assert Path(result.excluded).resolve().is_relative_to(data)
    report = read_json(result.report)
    assert SIX <= set(report["families"])
    kyi, kka = report["families"]["KYI"], report["families"]["KKA"]

    assert kyi["days_compared"] == [A.isoformat()]  # B, C late; D held; E has no pack member
    assert kyi["rows_compared"] == 6
    differing = {f: kyi["rows_differing"].get(f, 0) for f in ("idm", "running_style", "mark")}
    assert differing == {"idm": 2, "running_style": 0, "mark": 0}
    assert kyi["rows_differing"].get("note", 0) == 0  # the holdout day's revision is unseen
    assert E.isoformat() in kyi["days_without_overlap"]
    assert kka["days_compared"] == [A.isoformat()]
    assert kka["rows_compared"] == 6
    assert sum(kka["rows_differing"].values()) == 0
    for family in SIX - {"KYI", "KKA"}:
        assert report["families"][family]["rows_compared"] == 0, family

    assert excluded_pairs(result.excluded) == {("KYI", "idm")}


def test_identical_year_pack_and_day_file_rows_exclude_nothing(data: Path) -> None:
    raw = Raw(data)
    days = (A, B)
    raw.pack("KYI", 2025, {d: base_rows("KYI", d) for d in days})
    for d in days:
        raw.day_file("KYI", d, base_rows("KYI", d), jst_midnight(d) - timedelta(hours=5))
    raw.save()

    result = yearpack.check()

    kyi = read_json(result.report)["families"]["KYI"]
    assert kyi["days_compared"] == [A.isoformat(), B.isoformat()]
    assert kyi["rows_compared"] == 12
    assert sum(kyi["rows_differing"].values()) == 0
    assert excluded_pairs(result.excluded) == set()


def test_the_day_files_version_is_read_from_its_archive_not_the_loose_text(data: Path) -> None:
    """The pack is unpacked last, so the loose KYI250105.txt is the pack's: only the day file's
    zip shows the revision."""
    raw = Raw(data)
    raw.pack("KYI", 2025, {A: base_rows("KYI", A)})
    revised = changed(base_rows("KYI", A), "running_style", [(2, 1)], 7)
    raw.day_file("KYI", A, revised, jst_midnight(A) - timedelta(hours=3), unpack=False)
    raw.save()

    result = yearpack.check()

    kyi = read_json(result.report)["families"]["KYI"]
    assert kyi["rows_differing"].get("running_style", 0) == 1
    assert excluded_pairs(result.excluded) == {("KYI", "running_style")}


def test_zero_overlap_still_writes_a_report_naming_the_gap_and_an_empty_list(data: Path) -> None:
    """Today's state: year packs to 2025, day files only in 2026."""
    raw = Raw(data)
    raw.pack("KYI", 2025, {A: base_rows("KYI", A)})
    live = (date(2026, 1, 5), date(2026, 1, 12))
    for d in live:
        raw.day_file("KYI", d, base_rows("KYI", d), jst_midnight(d) - timedelta(hours=4))
    raw.save()

    result = yearpack.check()

    report = read_json(result.report)
    assert SIX <= set(report["families"])
    kyi = report["families"]["KYI"]
    assert kyi["days_compared"] == []
    assert kyi["rows_compared"] == 0
    assert {d.isoformat() for d in live} <= set(kyi["days_without_overlap"])
    for family in SIX:
        assert report["families"][family]["rows_compared"] == 0, family
    assert read_json(result.excluded) == {"fields": []}


def test_a_report_path_inside_the_repository_is_refused(data: Path) -> None:
    raw = Raw(data)
    raw.pack("KYI", 2025, {A: base_rows("KYI", A)})
    raw.day_file("KYI", A, base_rows("KYI", A), jst_midnight(A) - timedelta(hours=4))
    raw.save()
    target = env.repo_root() / "jrdb-yearpack-check-must-not-exist.json"
    assert not target.exists()

    with pytest.raises(LicensedOutputInRepo):
        yearpack.check(report_path=target)

    assert not target.exists()
