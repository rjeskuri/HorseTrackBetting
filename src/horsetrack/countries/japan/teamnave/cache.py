"""The Team-Nave raw cache (#1129; docs/specs/teamnave.md, The raw cache).

The layout is fixed, shared with the owner's bridge pull: a reply with ret 0 is kept as the API's
bytes unchanged, zstd level 19, at `raw/teamnave/odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`
(`rcs` the JRA venue code, 01 SAP to 10 KOK; `rno` the race number in 2 digits). A file there is a
pulled reply, whoever wrote it. An entry of `raw/teamnave/odds/` that is not a date (the bridge's
`_errors.jsonl`, a `_quarantine/`) is never a race day, and nothing under it is a reply. Failures
are recorded as JSON lines `{opdt, rcs, rno, kind, ret, msg, utc}` in `raw/teamnave/_failures.jsonl`
(this package's) beside the bridge's `odds/_errors.jsonl` (read, never written). A ret -100 reply
(no such race, #1137) is a line with `"permanent": true`; a race and kind whose last line in this
package's record is permanent is a permanent no-race (`permanent_failures`).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import zstandard

from horsetrack.countries.japan.teamnave import parse

SOURCE = "teamnave"
LEVEL = 19
VENUE_CODES = {"SAP": "01", "HAK": "02", "FKS": "03", "NII": "04", "TOK": "05", "NAK": "06",
               "CKY": "07", "KYO": "08", "HSN": "09", "KOK": "10"}  # fmt: skip
CODE_VENUES = {code: venue for venue, code in VENUE_CODES.items()}
FAILURES = "_failures.jsonl"  # relative to raw/teamnave: this package's failure record
BRIDGE_ERRORS = "odds/_errors.jsonl"  # the bridge pull's, read only

_RACE_ID = re.compile(r"jra:([0-9]{4}-[0-9]{2}-[0-9]{2}):([A-Z]{3}):([0-9]{2})")
_DAY_DIR = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_FILE = re.compile(r"(0[1-9]|10)-([0-9]{2})-([A-Z]+)\.json\.zst")
_HEAD = 1 << 16  # decompressed bytes read before a full parse is needed to tell a pool unsold
# A combination key with a non-empty price, in a snapshot as a JSON string (escaped quotes) or as
# an object: the first match is near the start of any reply that has a row.
_PRICED = re.compile(rb'[{,]\s*(\\?)"[0-9]{1,2}(?:-[0-9]{1,2})*\1"\s*:\s*(?:\1"(?!\1")|[0-9])')


class CacheError(ValueError):
    """A cache file that does not read as a ret 0 reply."""


@dataclass(frozen=True)
class Race:
    race_id: str
    day: date
    venue: str
    race_no: int

    @property
    def opdt(self) -> str:
        return f"{self.day:%Y%m%d}"

    @property
    def rcs(self) -> str:
        return VENUE_CODES[self.venue]

    @property
    def rno(self) -> str:
        return f"{self.race_no:02d}"

    def path(self, raw: Path, kind: str) -> Path:
        return raw / "odds" / self.day.isoformat() / f"{self.rcs}-{self.rno}-{kind}.json.zst"

    def failure_key(self, kind: str) -> tuple[str, str, str, str]:
        return self.opdt, self.rcs, self.rno, kind


def race(race_id: str) -> Race:
    """A JRA race of the store (`jra:YYYY-MM-DD:VEN:NN`); ValueError for any other id."""
    found = _RACE_ID.fullmatch(str(race_id))
    if found is None or found[2] not in VENUE_CODES:
        raise ValueError(f"not a JRA race id: {race_id!r}")
    return Race(found[0], date.fromisoformat(found[1]), found[2], int(found[3]))


def races(frame: pd.DataFrame) -> list[Race]:
    """The races of a frame with a `race_id` column, in its order, each once."""
    return [race(race_id) for race_id in dict.fromkeys(str(r) for r in frame["race_id"])]


def write_reply(path: Path, body: bytes) -> None:
    """`body` zstd level 19 at `path`, atomically: a temp file beside it (no `.json.zst` name, so
    never taken for a reply), fsynced, then os.replace."""
    data = zstandard.ZstdCompressor(level=LEVEL).compress(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_reply(path: Path) -> bytes:
    """The reply's bytes of one cache file; CacheError when it does not decompress."""
    try:
        return zstandard.ZstdDecompressor().decompressobj().decompress(path.read_bytes())
    except zstandard.ZstdError:
        raise CacheError(f"{path} is not a zstd file; move it aside and fetch again") from None


def has_rows(head: bytes, more: Iterator[bytes], *, race_id: str, kind: str) -> bool:
    """Whether a ret 0 reply gives a row: `head` (its first bytes) searched for a priced
    combination, else the whole reply (`head` and the rest from `more`) parsed."""
    if _PRICED.search(head):
        return True
    body = head + b"".join(more)
    try:
        return bool(parse.odds_columns(body, race_id=race_id, kind=kind)["race_id"])
    except ValueError as exc:  # ReplyError included
        raise CacheError(f"{race_id} {kind}: not a readable reply ({exc})") from None


def file_has_rows(path: Path, *, race_id: str, kind: str) -> bool:
    """`has_rows` of a cache file, reading only its start when that settles it."""
    try:
        with open(path, "rb") as fh:
            decompressor = zstandard.ZstdDecompressor()
            with decompressor.stream_reader(fh, read_size=16384, closefd=False) as reader:
                head = b""
                while len(head) < _HEAD and (chunk := reader.read(_HEAD - len(head))):
                    head += chunk
                rest = iter(lambda: reader.read(1 << 20), b"")
                return has_rows(head, rest, race_id=race_id, kind=kind)
    except zstandard.ZstdError:
        raise CacheError(f"{path} is not a zstd file; move it aside and fetch again") from None


def cached(raw: Path) -> Iterator[tuple[Race, str, Path]]:
    """Every reply of the cache: (race, kind, path), days ascending, files by name."""
    odds = raw / "odds"
    if not odds.is_dir():
        return
    for day_dir in sorted(odds.iterdir()):
        if not (day_dir.is_dir() and _DAY_DIR.fullmatch(day_dir.name)):
            continue
        for path in sorted(day_dir.iterdir()):
            found = _FILE.fullmatch(path.name)
            if found is None or found[3] not in parse.KINDS or not path.is_file():
                continue
            race_id = f"jra:{day_dir.name}:{CODE_VENUES[found[1]]}:{found[2]}"
            yield race(race_id), found[3], path


def record_failure(raw: Path, line: dict[str, object]) -> None:
    """Append one failure (already free of any credential) to this package's record."""
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / FAILURES, "a", encoding="utf-8") as out:
        out.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        out.flush()
        os.fsync(out.fileno())


def _failure_lines(path: Path) -> Iterator[tuple[tuple[str, str, str, str], dict[str, object]]]:
    """(key, line) of each readable line of a failure record, in order; others skipped."""
    if not path.is_file():
        return
    for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            line = json.loads(text)
        except ValueError:
            continue
        if isinstance(line, dict):
            key = tuple(line.get(k) for k in ("opdt", "rcs", "rno", "kind"))
            if all(isinstance(part, str) for part in key):
                yield key, line  # type: ignore[misc]


def recorded_failures(raw: Path) -> set[tuple[str, str, str, str]]:
    """(opdt, rcs, rno, kind) of every failure in this package's record and the bridge's; a line
    that does not read is skipped."""
    return {key for name in (FAILURES, BRIDGE_ERRORS) for key, _ in _failure_lines(raw / name)}


def permanent_failures(raw: Path) -> set[tuple[str, str, str, str]]:
    """(opdt, rcs, rno, kind) whose last line in this package's record is `"permanent": true`."""
    last = {key: line.get("permanent") is True for key, line in _failure_lines(raw / FAILURES)}
    return {key for key, permanent in last.items() if permanent}
