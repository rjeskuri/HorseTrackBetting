"""JRDB's data catalogue (ticket #922): every member file type JRDB lists publicly, set against what
``raw/jrdb`` and the store hold, and the fetch list the history backfill should follow.

The sources are the public data index (``https://jrdb.com/program/data.html``) and the spec pages
it links, read with no login through ``core.ingest.fetcher.Fetcher`` (cache-first under
``raw/jrdb-docs/``, never ``raw/jrdb/``, which the build reads folder by folder; one request at a
time, >= 2 s apart, no retry). No member data file is requested. A page is untrusted text: it is
parsed (links, table cells, a few labelled lines) and nothing in it is followed beyond the
``/program/`` pages of jrdb.com that the index links.

What is held comes from the local ``raw/jrdb`` folders (file names and the member names inside the
zips, no record read except the byte length of one line) and its ``manifest.json``, whose ``index``
entry lists the archives the member index offered when the downloader last read it. The report is
licensed-source output (D21): ``core.eval.reports.write_report`` puts it under
``$HORSETRACK_DATA_DIR/reports/jrdb-catalogue.md`` and refuses the repository. It holds codes,
file names, years and day counts, no JRDB value.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated
from urllib.parse import urljoin

import httpx
import typer
from bs4 import BeautifulSoup

from horsetrack.core import paths
from horsetrack.core.eval.reports import write_report
from horsetrack.core.ingest.fetcher import CircuitOpen, Fetcher, FetchError
from horsetrack.core.ingest.types import FetchTask
from horsetrack.countries.japan.jrdb import pedigree, tables

SOURCE = "jrdb-docs"  # the cache folder raw/<SOURCE>/, apart from raw/jrdb/
HOST = "jrdb.com"
INDEX_URL = "https://jrdb.com/program/data.html"
PROGRAM_PREFIX = "/program/"
MIN_GAP_S = 2.0
REPORT_NAME = "jrdb-catalogue.md"
FIRST_YEAR = 1999  # the owner's floor for a backfill
ENCODING = "cp932"
EXIT_ERROR = 1

_CODE = re.compile(r"[（(]([A-Z]{2,4})[）)]")
_TXT = re.compile(r"\.txt$", re.IGNORECASE)
_SAMPLE = re.compile(r"^[A-Za-z]+[0-9]{6}\.txt$")  # a sample data file: never requested
_MEMBER = re.compile(r"^([A-Za-z]+)([0-9]{6})\.(txt|csv)$", re.IGNORECASE)
_DAY_FILE = re.compile(r"^([A-Za-z]+)([0-9]{6})\.(zip|lzh|txt)$", re.IGNORECASE)
_PACK_FILE = re.compile(r"^([A-Za-z]+)_([0-9]{4})\.(zip|lzh)$", re.IGNORECASE)
_URL_DAY = re.compile(r"/(data|datazip)/([A-Za-z]+)/(?:[0-9]{4}/)?[A-Za-z]+([0-9]{6})\.(zip|lzh)$")
_URL_PACK = re.compile(r"/(data|datazip)/([A-Za-z]+)/[A-Za-z]+_([0-9]{4})\.(zip|lzh)$")
_HISTORY_DATE = re.compile(r"(?<![0-9])((?:19|20)[0-9]{2})\.([0-9]{2})\.([0-9]{2})")
_KEY_PARTS = {"レースキー", "場コード", "年", "回", "日", "Ｒ"}

# What each code is, in English (the index's own words are Japanese).
GLOSS = {
    "KTA": "registered horses per race (entries; Monday specials, Thursday all)",
    "SED": "results per runner (final, Thursday)",
    "SEC": "results per runner, older layout (lzh only, bundles SRA)",
    "SKB": "results extension per runner",
    "SRB": "race-level results (furlong times, race comment); ships inside SED",
    "SRA": "race-level results, older layout; ships inside SEC",
    "CZA": "trainer master, all trainers",
    "CSA": "trainer master, weekly difference",
    "KZA": "jockey master, all jockeys",
    "KSA": "jockey master, weekly difference",
    "MZA": "delisted horses, all",
    "MSA": "delisted horses, weekly difference",
    "JRDB": "bundle of the eve data (lzh)",
    "KYI": "runner data: IDM and JRDB indices, pasture (current layout)",
    "KYH": "runner data, superseded layout",
    "KYG": "runner data, superseded layout",
    "KKA": "runner extension to KYI",
    "UKC": "horse master: sire, dam, dam sire, birth",
    "JOA": "runner info: base odds, CID/LS/EM indices, BB marks",
    "OZ": "reference odds, win, place and quinella",
    "OW": "reference odds, wide",
    "OU": "reference odds, exacta",
    "OT": "reference odds, trio",
    "OV": "reference odds, trifecta",
    "ZED": "each runner's last five starts (SED layout)",
    "ZEC": "each runner's last five starts (SEC layout)",
    "ZKB": "each runner's last five starts (SKB layout)",
    "KAB": "meeting data: going and weather forecast (current layout)",
    "KAA": "meeting data, older layout",
    "BAC": "race programme (current layout)",
    "BAB": "race programme, older layout",
    "CYB": "training analysis per runner (current layout)",
    "CYA": "training analysis per runner, older layout",
    "CHA": "main pre-race workout per runner",
    "TYB": "last-minute data per runner (paddock, odds), final version",
    "HJC": "paid dividends per race (current layout)",
    "HJA": "paid dividends per race, older layout",
    "SED-soku": "race-day preliminary results (SED layout)",
    "SEC-soku": "race-day preliminary results (SEC layout)",
    "PACI": "zip bundle of the eve data (member-only; not on the public index)",
    "PACH": "lzh bundle (member-only; not on the public index)",
    "RCA": "csv inside SED packs (not on the public index)",
}

# Where our own code reads a family: the build's tables, the horse master, the workouts (#137).
PARSED = {fam: table for table, fams in tables.TABLES.items() for fam in fams}
PARSED[pedigree.UKC_FAMILY] = "horse_pedigree"
PARSED["CHA"] = "jrdb_workouts"

# code -> (action, why). Actions: fetch1 (first wave), fetch2 (second wave), fetch3 (optional),
# parse (held, needs a reader), skip. A held and parsed code needs no entry.
PLAN = {
    "JOA": (
        "fetch1",
        "runner grain, the eve: JRDB's own base odds, CID/LS/EM indices and BB marks "
        "per runner; the build already merges JOA into jrdb_pre_race and its spec is on disk, "
        "but no history is held",
    ),  # fmt: skip
    "OZ": (
        "fetch1",
        "race grain, the eve: JRDB's reference win, place and quinella odds, a "
        "pre-race price series to set against the final price",
    ),  # fmt: skip
    "OW": ("fetch1", "race grain, the eve: reference wide odds (Wide is a first-wave pool)"),
    "OU": ("fetch2", "race grain, the eve: reference exacta odds (exotics follow Win/Place/Wide)"),
    "OT": ("fetch2", "race grain, the eve: reference trio odds (exotics follow Win/Place/Wide)"),
    "HJC": (
        "fetch2",
        "race grain, race day: paid dividends of every pool, a JRDB-side source for "
        "the final-price labels beside the store's own dividends",
    ),  # fmt: skip
    "KTA": (
        "fetch3",
        "runner grain, Monday and Thursday: the entry list days before KYI, an "
        "earlier availability stamp for who was entered; the spec history opens late 2003",
    ),  # fmt: skip
    "OV": ("skip", "reference trifecta odds: the largest record by far; exotics after OU and OT"),
    "BAC": ("parse", "held in full, spec on disk, no reader: race conditions and post time"),
    "KAB": ("parse", "held in full, spec on disk, no reader: going and weather forecast"),
    "KKA": ("parse", "held from 2002, spec on disk, no reader: runner extension to KYI"),
    "SRB": ("parse", "held inside the SED packs, no spec on disk: race-level lap and pace labels"),
    "RCA": ("skip", "csv inside SED packs, no public spec page"),
    "ZED": ("skip", "the last five starts per runner, the SED layout: rebuilt from SED itself"),
    "ZEC": ("skip", "the last five starts per runner: rebuilt from SED itself"),
    "ZKB": ("skip", "the last five starts per runner: rebuilt from SKB itself"),
    "KYH": ("skip", "superseded layout of KYI; year packs of KYI are in the current layout"),
    "KYG": ("skip", "superseded layout of KYI; year packs of KYI are in the current layout"),
    "KAA": ("skip", "older layout of KAB"),
    "BAB": ("skip", "older layout of BAC"),
    "CYA": ("skip", "older layout of CYB"),
    "SEC": ("skip", "older layout of SED, lzh only, no reader"),
    "SRA": ("skip", "older layout of SRB, ships inside SEC"),
    "HJA": ("skip", "older layout of HJC"),
    "SED-soku": ("skip", "preliminary results; the final SED replaces it the Thursday after"),
    "SEC-soku": ("skip", "preliminary results; the final SED replaces it the Thursday after"),
    "CZA": ("skip", "trainer master: rebuilt from the results; weekly stamps only"),
    "CSA": ("skip", "trainer master difference: rebuilt from the results"),
    "KZA": ("skip", "jockey master: rebuilt from the results; weekly stamps only"),
    "KSA": ("skip", "jockey master difference: rebuilt from the results"),
    "MZA": ("skip", "delisted horses: no model input"),
    "MSA": ("skip", "delisted horses difference: no model input"),
    "JRDB": (
        "skip",
        "bundle of the eve data, lzh only, no reader; the member types are fetched alone",
    ),
    "PACI": (
        "skip",
        "bundle of the eve data; a route to JOA/OZ/OW/OU/OT only if their own packs are not served",
    ),  # fmt: skip
    "PACH": ("skip", "member-only lzh bundle, no public spec"),
}


@dataclass
class Entry:
    """One row of the public index: a file type as JRDB lists it."""

    code: str  # the index's code; a race-day (速報) row is "<code>-soku"
    name: str
    section: str
    days: str
    time: str
    summary: str
    docs: list[str] = field(default_factory=list)  # absolute urls of spec and content pages
    off_site: list[str] = field(default_factory=list)  # links not followed


@dataclass
class Page:
    url: str
    text: str | None  # None when it could not be read
    why: str = ""


@dataclass
class Facts:
    """What a spec page says about its file type."""

    record_length: int | None = None
    update: str = ""
    purpose: str = ""
    history_start: str = ""  # the earliest date of the revision history, YYYY-MM-DD
    first_items: list[str] = field(default_factory=list)


def _http() -> dict[str, object]:
    rate = {"requests_per_second": 1.0 / MIN_GAP_S, "jitter": 0.0}
    breaker = {"stop_on_status": [401, 403, 429], "max_consecutive_failures": 5}
    return {
        "hosts": {"default": rate},
        "max_retries": 0,
        "timeout_s": 60,
        "circuit_breaker": breaker,
    }


def open_fetcher() -> Fetcher:
    return Fetcher(SOURCE, http=_http())  # type: ignore[arg-type]


def _public(url: str) -> bool:
    parsed = httpx.URL(url)
    return (
        parsed.scheme == "https" and parsed.host == HOST and parsed.path.startswith(PROGRAM_PREFIX)
    )


def read_page(fetcher: Fetcher, url: str, *, mutable: bool = False) -> Page:
    """The page's text (cp932) or the reason it could not be read. A host that said stop
    (``CircuitOpen``) is not caught: nothing more goes to it."""
    if not _public(url):
        return Page(url, None, "not a public /program/ page of jrdb.com")
    key = httpx.URL(url).path[len(PROGRAM_PREFIX) :].replace("/", "__")
    task = FetchTask(SOURCE, "program", key, url, date.today().year, mutable=mutable)
    try:
        raw = fetcher.fetch(task)
    except FetchError as exc:
        return Page(url, None, f"HTTP {exc.http_status}" if exc.http_status else "fetch failed")
    return Page(url, raw.body.decode(ENCODING, errors="replace"))


def parse_index(text: str) -> list[Entry]:
    """Every file type row of the public data index, in page order: a table row whose name cell
    carries a code in parentheses, under the grey ``◆`` heading of its table."""
    soup = BeautifulSoup(text, "html.parser")
    entries: list[Entry] = []
    section = ""
    for element in soup.find_all(["div", "tr"]):
        if element.name == "div":
            heading = element.get_text(strip=True)
            if heading.startswith("◆"):
                section = heading.lstrip("◆")
            continue
        cells = element.find_all("td", recursive=False)
        found = _CODE.search(cells[2].get_text(" ", strip=True)) if len(cells) >= 4 else None
        if found is None:
            continue
        name = cells[2].get_text(" ", strip=True)
        code = found[1] + ("-soku" if "速報" in name else "")
        entry = Entry(code, _CODE.sub("", name, count=1).strip(), section,
                      cells[0].get_text(strip=True), cells[1].get_text(strip=True),
                      cells[3].get_text(" ", strip=True))  # fmt: skip
        for link in element.find_all("a", href=True):
            url = urljoin(INDEX_URL, str(link["href"]).strip())
            leaf = httpx.URL(url).path.rsplit("/", 1)[-1]
            if not _public(url):
                entry.off_site.append(url)
            elif _TXT.search(leaf) and not _SAMPLE.match(leaf):
                entry.docs.append(url)
        entry.docs = list(dict.fromkeys(entry.docs))
        entries.append(entry)
    return entries


def survey(fetcher: Fetcher) -> tuple[list[Entry], dict[str, Page]]:
    """The index entries and every spec page they link, each read once."""
    index = read_page(fetcher, INDEX_URL, mutable=True)
    if index.text is None:
        raise RuntimeError(f"the public data index could not be read: {index.why}")
    entries = parse_index(index.text)
    pages: dict[str, Page] = {}
    for entry in entries:
        for url in entry.docs:
            if url not in pages:
                pages[url] = read_page(fetcher, url)
    return entries, pages


def _squash(lines: list[str]) -> str:
    return " / ".join(" ".join(line.split()) for line in lines if line.strip())


def facts(text: str) -> Facts:
    """The record length, update slot, purpose line, first revision date and first item names of
    a spec page (any may be missing: a page can point at another's layout)."""
    lines = text.splitlines()
    out = Facts()
    if found := re.search(r"レコード長\s*[：:]?\s*([0-9]+)", text):
        out.record_length = int(found[1])
    for i, line in enumerate(lines):
        label = line.strip()
        if label.startswith("更新日時") and not out.update:
            block = [label.split("：", 1)[-1] if "：" in label else ""]
            for nxt in lines[i + 1 : i + 6]:
                if not nxt.strip() or nxt.strip().startswith("ファイル形式"):
                    break
                block.append(nxt)
            out.update = _squash(block)
        if re.match(r"(概要|目的)\s*[：:]", label) and not out.purpose:
            out.purpose = _squash([label.split("：", 1)[-1]])
    history = [i for i, line in enumerate(lines) if "改版履歴" in line]
    if history:
        dates = _HISTORY_DATE.findall("\n".join(lines[history[0] : history[0] + 14]))
        if dates:
            out.history_start = min(f"{y}-{m}-{d}" for y, m, d in dates)
    start = next((i for i, line in enumerate(lines) if line.strip().startswith("項目名")), None)
    if start is not None:
        for line in lines[start + 1 :]:
            if line.strip() and not line.startswith("*"):
                out.first_items.append(re.split(r"\s+", line.strip())[0])
            if len(out.first_items) >= 8:
                break
    return out


def grain(code: str, found: list[Facts]) -> str:
    """runner, race, meeting, horse or person, from the key items a spec page opens with."""
    names = next(
        ([n for n in f.first_items if n not in _KEY_PARTS] for f in found if f.first_items), None
    )
    items = next((f.first_items for f in found if f.first_items), [])
    if names is None:
        if code.startswith("Z"):
            return "runner x prior start (the results layout)"
        if code.endswith("-soku"):
            return "runner (the results layout)"
        return "unknown (the spec page names no items)"
    if "開催キー" in items:
        return "meeting"
    if "レースキー" in items:
        return "runner" if names and names[0] in {"馬番", "馬名キー"} else "race"
    if names and names[0] == "血統登録番号":
        return "horse"
    if names and names[0] in {"騎手コード", "調教師コード"}:
        return "person (jockey or trainer)"
    return "unclassified"


@dataclass
class Folder:
    packs: set[int] = field(default_factory=set)
    day_files: int = 0
    lzh: int = 0
    other: int = 0
    members: Counter[str] = field(default_factory=Counter)  # member code -> count inside zips
    first_pack_line: dict[int, int] = field(
        default_factory=dict
    )  # the earliest pack's record bytes


@dataclass
class Held:
    folders: dict[str, Folder] = field(default_factory=dict)
    dates: dict[str, set[date]] = field(default_factory=lambda: defaultdict(set))  # member code
    inside: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))  # code -> folders


def _year(yy: str) -> int:
    return 2000 + int(yy) if int(yy) < 80 else 1900 + int(yy)


def _date(stamp: str) -> date | None:
    try:
        return date(_year(stamp[:2]), int(stamp[2:4]), int(stamp[4:6]))
    except ValueError:
        return None


def inventory(raw: Path) -> Held:
    """File names under raw/jrdb and member names inside its zips (nothing is extracted)."""
    held = Held()
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        info = held.folders.setdefault(folder.name.upper(), Folder())
        for path in sorted(folder.iterdir()):
            if (pack := _PACK_FILE.match(path.name)) and pack[3].lower() == "zip":
                info.packs.add(int(pack[2]))
            elif day := _DAY_FILE.match(path.name):
                lzh = day[3].lower() == "lzh"  # no reader: only the name dates it
                info.day_files += not lzh
                info.lzh += lzh
                if stamp := _date(day[2]):
                    held.dates[day[1].upper()].add(stamp)
                    held.inside[day[1].upper()].add(
                        f"{folder.name.upper()} (lzh, unread)" if lzh else folder.name.upper()
                    )
            else:
                info.other += 1
            if path.suffix.lower() == ".zip":
                _read_zip(held, folder.name.upper(), info, path, bool(pack))
    return held


def _read_zip(held: Held, folder: str, info: Folder, path: Path, is_pack: bool) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                found = _MEMBER.match(name.rsplit("/", 1)[-1])
                if found and (day := _date(found[2])):
                    code = found[1].upper()
                    held.dates[code].add(day)
                    held.inside[code].add(folder)
                    info.members[code] += 1
            years = sorted(info.packs)
            if is_pack and years and path.name.endswith(f"_{years[0]}.zip"):
                info.first_pack_line = _line_lengths(archive, folder)
    except (zipfile.BadZipFile, OSError):
        info.other += 1


def _line_lengths(archive: zipfile.ZipFile, family: str) -> dict[int, int]:
    """Byte lengths (terminator included) of the lines of the pack's first own member."""
    for name in archive.namelist():
        found = _MEMBER.match(name.rsplit("/", 1)[-1])
        if found and found[1].upper() == family:
            lines = [ln.rstrip(b"\r") for ln in archive.read(name).split(b"\n") if ln.strip()]
            return dict(Counter(len(ln) + 2 for ln in lines).most_common(2))
    return {}


@dataclass
class Offered:
    """What the member index listed (the downloader's manifest) and our saved link lists show."""

    packs: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    days: dict[str, set[date]] = field(default_factory=lambda: defaultdict(set))
    formats: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))


def offered(raw: Path) -> Offered:
    out = Offered()
    urls: list[str] = []
    try:
        data = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
        urls += [u for u in data.get("index", {}).get("archives", []) if isinstance(u, str)]
    except (OSError, ValueError, AttributeError):
        pass
    for path in sorted(raw.glob("index-*.txt")):
        urls += path.read_text(encoding="utf-8", errors="replace").split()
    for url in urls:
        path = httpx.URL(url).path
        if found := _URL_PACK.search(path):
            code = found[2].upper()
            out.packs[code].add(int(found[3]))
            out.formats[code].add(f"{found[4].lower()} year pack")
        elif found := _URL_DAY.search(path):
            code = found[2].upper()
            if day := _date(found[3]):
                out.days[code].add(day)
            out.formats[code].add(f"{found[4].lower()} day file")
    return out


def _ranges(years: list[int]) -> str:
    """[1999, 2000, 2001, 2005] -> '1999-2001, 2005'."""
    out: list[str] = []
    for _, group in _runs(sorted(years)):
        out.append(f"{group[0]}" if len(group) == 1 else f"{group[0]}-{group[-1]}")
    return ", ".join(out) or "none"


def _runs(years: list[int]) -> list[tuple[int, list[int]]]:
    runs: list[tuple[int, list[int]]] = []
    for year in years:
        if runs and runs[-1][1][-1] == year - 1:
            runs[-1][1].append(year)
        else:
            runs.append((year, [year]))
    return runs


@dataclass
class Row:
    entry: Entry | None
    code: str
    found: list[Facts]
    covered: list[int]  # years with at least one held member
    first_held: date | None
    last_held: date | None
    where: str
    missing: list[int]  # years since the first offered (or 1999), the current year excluded
    gap_days: int  # days the member index listed this year that are not held
    first_offered: str
    formats: str
    record_ok: str


def _row(entry: Entry | None, code: str, pages: dict[str, Page], held: Held, listed: Offered,
         today: date) -> Row:  # fmt: skip
    found = [facts(pages[u].text) for u in (entry.docs if entry else []) if pages[u].text]
    dates = held.dates.get(code, set())
    covered = sorted({d.year for d in dates})
    pack_years = listed.packs.get(code, set())
    start = min(pack_years) if pack_years else FIRST_YEAR
    if pack_years:
        first_offered = (
            f"{min(pack_years)} (member index, year packs {_ranges(sorted(pack_years))})"
        )
    else:
        hist = next((f.history_start for f in found if f.history_start), "")
        first_offered = f"unverified (spec history opens {hist})" if hist else "unverified"
    missing = [y for y in range(max(start, FIRST_YEAR), today.year) if y not in covered]
    where = ", ".join(sorted(held.inside.get(code, set()))) or "not held"
    gap = len({d for d in listed.days.get(code, set()) if d.year == today.year} - dates)
    lengths = held.folders.get(code, Folder()).first_pack_line
    spec_len = next((f.record_length for f in found if f.record_length), None)
    ok = "n/a"
    if lengths and spec_len:
        ok = "yes" if spec_len in lengths else "NO"
    return Row(entry, code, found, covered, min(dates, default=None), max(dates, default=None),
               where, missing if dates or code in PLAN or entry else [], gap, first_offered,
               ", ".join(sorted(listed.formats.get(code, set()))) or "not seen", ok)  # fmt: skip


def _action(row: Row, key: str) -> tuple[str, str]:
    if key in PLAN:
        return PLAN[key]
    if row.code in PARSED and row.covered:
        return ("held", f"parsed into {PARSED[row.code]}")
    return ("review", "no plan recorded")


def render(entries: list[Entry], pages: dict[str, Page], held: Held, listed: Offered,
           today: date) -> str:  # fmt: skip
    keys: dict[str, Entry | None] = {e.code: e for e in entries}
    for extra in ("PACI", "PACH", "RCA"):
        keys.setdefault(extra, None)
    rows = {k: _row(e, k, pages, held, listed, today) for k, e in keys.items()}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    specs = paths.data_dir() / "jrdb" / "specs"
    out = [
        "# JRDB member file types against what we hold (#922)",
        "",
        f"Built {stamp} by `horsetrack japan jrdb catalogue`. Private (D21): file names, years and "
        "counts only. Sources: JRDB's public data index and spec pages (no login), our `raw/jrdb` "
        "folders and its `manifest.json`, the store's tables.",
        "",
        "## 1. The catalogue",
        "",
        "Grain is read from the key items each spec page opens with. Slot is the index's update "
        "day and time (JST); the spec page's own 更新日時 line follows.",
        "",
        "| code | JRDB name | content | grain | record bytes | index slot | spec update line |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, row in rows.items():
        e = row.entry
        if e is None:
            out.append(
                f"| {key} | member-only | {GLOSS.get(key, '')} | unknown | - | - | no public spec |"
            )
            continue
        rec = next((str(f.record_length) for f in row.found if f.record_length), "-")
        upd = next((f.update for f in row.found if f.update), "-")
        slot = f"{e.section}: {e.days} {e.time}"
        content = f"{GLOSS.get(key, e.summary)} ({e.summary})"
        out.append(
            f"| {key} | {e.name} | {content} | {grain(key, row.found)} | {rec} | {slot} | {upd} |"
        )
    out += [
        "",
        "## 2. Format, packs, first year",
        "",
        "The public index says files are lzh and zip is planned; the columns below are what the "
        "member index and our saved link lists show. A code never seen in them is `not seen`: its "
        "format and packs are unverified without a login.",
        "",
        "| code | formats seen | first year offered | spec history opens |",
        "|---|---|---|---|",
    ]
    for key, row in rows.items():
        hist = next((f.history_start for f in row.found if f.history_start), "-")
        out.append(f"| {key} | {row.formats} | {row.first_offered} | {hist} |")
    out += [
        "",
        "## 3. Held, parsed, missing years back to 1999",
        "",
        "Years are those of the member files inside what we hold (year packs and day files). "
        f"Missing years run from the first year offered (else {FIRST_YEAR}) to "
        f"{today.year - 1}; {today.year} is partial, so its gap is the day files the member index "
        "listed that we lack (the listing is the downloader's, read 2026-11-25, so it includes "
        "the eve files of days still ahead then). A code whose first year is unverified shows "
        f"missing years from {FIRST_YEAR}. `line ok` compares the byte length of a line of the "
        "earliest pack's first own day file with the spec's record length (CHA's first days "
        "are in an older layout, which `handicap/workouts.py` reads).",
        "",
        "| code | held in | years held | held first-last | missing years | "
        f"{today.year} days listed, not held | line ok | parsed into | spec on disk |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, row in rows.items():
        span = f"{row.first_held} to {row.last_held}" if row.first_held else "-"
        parsed = PARSED.get(row.code, "no reader") if row.covered else "-"
        spec = "yes" if (specs / f"{row.code.lower()}.csv").exists() else "no"
        out.append(
            f"| {key} | {row.where} | {_ranges(row.covered)} | {span} | {_ranges(row.missing)} | "
            f"{row.gap_days} | {row.record_ok} | {parsed} | {spec} |"
        )
    out += ["", "## 4. Fetch list for the history backfill", "",
            "Master frame: one row per JRA runner from 2003-10-04, every raw pre-race value, "
            "post-race `y_` labels, availability-timed. Owner rule: year packs where served, "
            "else day files back to 1999.", "",
            "| wave | code | why | held now |", "|---|---|---|---|"]  # fmt: skip
    for wave, label in (("fetch1", "1"), ("fetch2", "2"), ("fetch3", "3 (optional)")):
        for key, (action, why) in PLAN.items():
            if action == wave:
                out.append(
                    f"| {label} | {key} | {why} | {rows[key].where if key in rows else '-'} |"
                )
    out += ["", "No fetch needed, a reader is (held, not parsed):", ""]
    out += [f"- {k}: {why}" for k, (a, why) in PLAN.items() if a == "parse"]
    out += ["", "Skipped, with the reason:", ""]
    out += [f"- {k}: {why}" for k, (a, why) in PLAN.items() if a == "skip"]
    unplanned = [k for k, r in rows.items() if _action(r, k)[0] == "review"]
    if unplanned:
        out += ["", "Types with no plan recorded: " + ", ".join(unplanned)]
    unread = [(e.code, u, pages[u].why) for e in entries for u in e.docs if pages[u].text is None]
    out += ["", "## 5. Not verified", "",
            "- Formats, year packs and first year of every code marked `not seen` / `unverified`: "
            "they need one member directory listing with the login.",
            "- Publication times are the pages' statements, not measured; the fetch manifest's "
            "`published_utc` is the measurement.",
            "- Whether a code is served for a given day (a Monday-only type, say) is not visible "
            "without the member index."]  # fmt: skip
    out += [f"- Spec page not read: {c} {u} ({why})" for c, u, why in unread]
    out += [f"- {e.code}: links off the public docs, not read: {', '.join(e.off_site)}"
            for e in entries if e.off_site]  # fmt: skip
    return "\n".join(out) + "\n"


def run(out: Path | None = None) -> Path:
    raw = paths.raw_dir("jrdb")
    with open_fetcher() as fetcher:
        entries, pages = survey(fetcher)
    text = render(entries, pages, inventory(raw), offered(raw), date.today())
    target = out or paths.reports_dir() / REPORT_NAME
    return write_report(target, text, sources=("jrdb",))


def catalogue_command(
    out: Annotated[
        Path | None, typer.Option("--out", help=f"Report path; default reports/{REPORT_NAME}.")
    ] = None,
) -> None:
    """Survey JRDB's public data pages against raw/jrdb and write the private catalogue report."""
    try:
        path = run(out)
    except (CircuitOpen, RuntimeError, OSError, ValueError) as exc:
        typer.echo(f"ERROR {type(exc).__name__}: {' '.join(str(exc).split())[:300]}", err=True)
        raise typer.Exit(EXIT_ERROR) from None
    typer.echo(f"wrote {path}")
