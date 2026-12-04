"""Ticket #1129: Team-Nave's GAMBLE-OS odds history, pulled for every JRA race from 2020-09-26 in
seven kinds through `core.ingest`, kept as a zstd raw cache and landed as the store table
`teamnave_odds` of its own (the owner's scope of 2026-12-04: no frame block, no merge with the
jravan or logger tables; SANTAN left to a follow-up).

Everything here is offline and synthetic: the API is a fake behind httpx.MockTransport handed to
the run, the keychain a fake `security` behind subprocess.Popen, time one fake clock, and every
reply a made-up board in the reply's real shape (tests/fixtures/synthetic/teamnave/). The login
values are made up too.

Contract pinned here (the coder follows it). Package `horsetrack.countries.japan.teamnave`.

parse     `parse.odds_rows(body: bytes, *, race_id: str, kind: str) -> list[dict]`: one dict per
          (snapshot, combination) of a reply whose `ret` is 0, with at least the keys `race_id`,
          `kind` (the Team-Nave kind as given: TAN, FUKU, UMAFUKU, WAKU, WIDE, UMATAN, SANFUKU,
          SANTAN), `seq` (the snapshot's 0-based index in the reply's list; FUKU's and WIDE's min
          and max lists are parallel), `stamp_label` (the snapshot's `rlsdttm` as served:
          "202110091536", "PRE-LAST-ODDS" or "LAST-ODDS"), `stamp_utc` (an aware UTC datetime
          from the JST stamp, None for the two labels), `combination` ("3"; "1,2"; "1,2,3": the
          horse or bracket numbers unpadded and comma-joined in the reply's order, so UMATAN's
          "02-01" is "2,1"), `odds` and `odds_hi` (FUKU and WIDE: min and max; every other kind:
          the price and None) and `scratched`. Each list item is a JSON string to decode again; a
          results value may also be a single string, a bare object or a list of objects (the
          vendor's known issue without opt=ALL). "0" is unpriced (odds None, not scratched); "取消"
          is scratched (odds None, scratched True); "" is no combination (no row: UMATAN's
          same-horse pairs, SANTAN's impossible ones). The results key is the lower-case kind
          ("fuku-min"/"fuku-max", "wide-min"/"wide-max" for the two-price kinds). A ret 0 reply
          with no snapshot, or with snapshots holding no combination (a WAKU pool not sold: 8
          runners or fewer), is valid and gives no row. Any reply whose ret is not 0 (ret < 0
          with no results, or a JSON without ret such as the bad-parameter reply) raises
          `parse.ReplyError`.
gaps      `gaps.vendor_gap(race_date: date, venue: str, race_no: int) -> None | "final_only" |
          "partial"`: the vendor's documented history gaps (final odds only: 2000-01-05 to
          2020-09-21, 2022-06-18 to 2022-07-10, 2022-07-31, 2022-10-08, 2023-05-07, 2023-12-28,
          2024-02-10, 2025-07-26; partial: 2024-07-27 NII 12R only, and every race of 2024-10-20,
          2024-11-03, 2024-11-17, 2024-11-24, 2025-07-27, 2026-11-07 and 2026-11-08), ranges
          inclusive.
fetch     `fetch.race_list(start=date(2020, 9, 26), end=None) -> pd.DataFrame`: the jravan store's
          JRA races (`processed/jravan/races.parquet`) from start to end inclusive (end None: the
          latest), holdout days included (the owner's decision of 2026-12-04: a download, not an
          opening), with at least the columns `race_id` and `post_time_local`.
          `fetch.run(races, *, kinds=None, credentials, transport, now, sleep, clock,
          free_bytes)`: `races` a DataFrame with a `race_id` column (race_list's shape); `kinds`
          None for the seven pulled kinds. One POST per race and kind to
          https://api.gamble-os.net/systems/get-odds, the form exactly tncid, tncpw, gkindcd=100,
          opdt=YYYYMMDD, rcs (SAP 01 ... KOK 10), rno (2 digits), kind, opt=ALL, sent through
          `core.ingest.fetcher.Fetcher.request` on a Fetcher built with `transport`, `sleep` and
          `clock` (monotonic). `credentials()` returns (CLUB id, password); `now()` is the aware
          UTC wall clock; `free_bytes(path)` the free bytes on the data dir's disk. Each kind goes
          over every race before the next, in the order TAN, FUKU, UMAFUKU, WAKU, WIDE, UMATAN,
          SANFUKU, whatever order `kinds` names them in; SANTAN is never requested. A holdout
          day's race is requested like any other.
          The cache layout is fixed (a bridge pull writes it too): a reply with ret 0 (an empty one
          too) is written as the API's bytes unchanged, zstd (level 19), to
          `raw/teamnave/odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`; a race and kind with that
          file is pulled and never asked for again, whoever wrote it. Any other reply is never
          written there, is recorded as failed with its msg (or its code when it has no ret) in a
          file under `raw/teamnave/` that is not a cache file (the bridge's
          `odds/_errors.jsonl`, or a `_`-prefixed file of the coder's), and is asked for again by
          the next run. A `_`-prefixed entry of `raw/teamnave/odds/` is never a race day and
          nothing under it is a reply. No request is sent 06:00 <= t < 08:00 JST: the run waits
          (on `sleep`) until 08:00 and goes on, and that holds for the send itself, after the
          Fetcher's own spacing. `free_bytes` is asked before every request: below 40 GB the run
          sends nothing more and says why (disk / free space) in its output, its logs, its return
          value or its exception. Two runs never send at once (a second run while one is running
          refuses or waits). The login goes only into the POST body: never into a file, a log
          record, stdout or stderr, an exception, the environment or an argv, even when the
          server echoes it in a msg.
          `fetch.status(races)`: rows (a list of dicts or a DataFrame) with columns `kind`, `year`,
          `pulled` (a cache file with rows), `empty` (a cache file with no snapshot or no
          combination: the pool was not sold), `failed` (no cache file, a failure recorded),
          `pending` (none of these) and `not_pulled` (SANTAN's races: the kind is not pulled), one
          row per kind of the eight and year of `races`.
          `fetch.keychain_credentials() -> (club, password)`: from the keychain item of service
          `horsetrack-teamnave` (the account is the CLUB id) through `/usr/bin/security`, with
          neither value on any argv; no item: an exception naming the item.
tables    `tables.build()`: every day of the raw cache into
          `processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet`, the parse rows with `kind`,
          `race_date` and `is_holdout_day` (`is_holdout_day("japan", day)` at build, looked up at
          call time) columns of the file and `stamp_utc` a UTC timestamp, one row group per race
          day, so `core.eval.holdout.read_development` drops a holdout day unread. No row is made
          up for a vendor gap. A rebuild gives the same rows.
coverage  `coverage.board_shares(races) -> rows` (`races` as race_list returns it): per year,
          `races` (the development races with a TAN reply in the table and in no vendor gap),
          `share_t1` ... `share_t4` (the share of those races with a TAN timed snapshot stamped
          exactly at post - k minutes, the post from race_date and post_time_local, JST), and
          `final_only` and `partial` (the development races with a TAN reply in each vendor gap).
          A holdout day counts nowhere. `coverage.write(races, *, path=None)` writes the private
          report through `core.eval.reports.write_report` (default under
          `$HORSETRACK_DATA_DIR/reports/`), with the races pulled per year and kind and the
          shares, and nothing of a holdout day.
reports   "teamnave" is in `WITHHELD_SOURCES`.
CLI       `horsetrack japan teamnave fetch [--start] [--end] [--kinds TAN,FUKU,...]` and
          `horsetrack japan teamnave status`; an unknown kind exits non-zero before the keychain
          is read or anything is written.

Every expected value is worked out by hand from the synthetic boards below (JST = UTC + 9 h),
never by calling the code under test.
"""

from __future__ import annotations

import base64
import gzip
import importlib
import io
import json
import logging
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.core import env, paths
from horsetrack.core.eval import reports
from horsetrack.core.ingest.fetcher import Fetcher
from horsetrack.core.store.build import arrow_schema

PKG = "horsetrack.countries.japan.teamnave"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "synthetic" / "teamnave"
TOKYO = ZoneInfo("Asia/Tokyo")
API_URL = "https://api.gamble-os.net/systems/get-odds"
USER_AGENT = "horsetrack-tests/1.0 (teamnave)"
SERVICE = "horsetrack-teamnave"
SECURITY = "/usr/bin/security"
# Made-up login. The password needs a real form encoding ('&', '=', '%', '+', a space).
CLUB = "club-FAKE-7731"
PASSWORD = "pw-FAKE-0f9e&x=%2B+ q"
PULLED = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU")  # in pull order
KINDS = (*PULLED, "SANTAN")  # SANTAN: parsed, never pulled here
TWO_PRICE = ("FUKU", "WIDE")
VENUE_CODES = {
    "SAP": "01",
    "HAK": "02",
    "FKS": "03",
    "NII": "04",
    "TOK": "05",
    "NAK": "06",
    "CKY": "07",
    "KYO": "08",
    "HSN": "09",
    "KOK": "10",
}
CODE_VENUES = {code: venue for venue, code in VENUE_CODES.items()}
PLENTY = 10**12  # free bytes on the fake disk
GB = 10**9
SCRATCH = "取消"
JSON_HEADERS = {"Content-Type": "application/json; charset=utf-8"}
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_DAY_DIR = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_REAL_SLEEP = time.sleep
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


# Every way the login could leak: plain, form- and URL-encoded, base64, and distinctive cores.
SECRET_FORMS = (
    CLUB,
    PASSWORD,
    quote(PASSWORD, safe=""),
    quote_plus(PASSWORD),
    _b64(PASSWORD),
    _b64(CLUB),
    _b64(f"{CLUB}:{PASSWORD}"),
    "FAKE-7731",
    "FAKE-0f9e",
)


def secrets_in(text: str) -> list[str]:
    return [form for form in SECRET_FORMS if form in text]


def mod(name: str) -> Any:
    """The module under test (imported per test: red until #1129 lands)."""
    return importlib.import_module(f"{PKG}.{name}")


def zst(data: bytes) -> bytes:
    """A cache file as the bridge pull writes it: zstd level 19 of the reply's bytes."""
    import zstandard  # the cache's codec (#1129 adds the dependency)

    return zstandard.ZstdCompressor(level=19).compress(data)


def unzst(data: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdDecompressor().decompressobj().decompress(data)


def plain(text: str) -> str:
    """CLI output without ANSI escapes (typer colours help under CI)."""
    return _ANSI.sub("", text)


def jst(y: int, m: int, d: int, hh: int, mm: int, ss: float = 0.0) -> datetime:
    """A Tokyo wall-clock time as an aware UTC datetime."""
    local = datetime(y, m, d, hh, mm, tzinfo=TOKYO) + timedelta(seconds=ss)
    return local.astimezone(timezone.utc)


def in_window(when: datetime) -> bool:
    """Whether `when` falls in the maintenance window, 06:00 <= t < 08:00 JST."""
    return dtime(6, 0) <= when.astimezone(TOKYO).time() < dtime(8, 0)


def jra(day: date, venue: str, race_no: int) -> str:
    return f"jra:{day.isoformat()}:{venue}:{race_no:02d}"


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def cache_name(race_id: str, kind: str) -> Path:
    """`odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`, relative to raw/teamnave."""
    _, day, venue, race_no = race_id.split(":")
    return Path("odds") / day / f"{VENUE_CODES[venue]}-{race_no}-{kind}.json.zst"


def is_cache_file(relative: Path) -> bool:
    """Whether a path relative to raw/teamnave is a reply in the cache layout."""
    parts = relative.parts
    return (
        len(parts) == 3
        and parts[0] == "odds"
        and bool(_DAY_DIR.fullmatch(parts[1]))
        and parts[2].endswith(".json.zst")
    )


def races_frame(ids: list[str], posts: dict[str, str] | None = None) -> pd.DataFrame:
    """A race list in race_list's shape."""
    posts = posts or {}
    return pd.DataFrame(
        {
            "race_id": list(ids),
            "race_date": [day_of(r) for r in ids],
            "venue": [r.split(":")[2] for r in ids],
            "race_no": [int(r.split(":")[3]) for r in ids],
            "post_time_local": [posts.get(r, "15:40") for r in ids],
        }
    )


def records(result: Any) -> list[dict[str, Any]]:
    """Rows of a list of dicts or a DataFrame."""
    if isinstance(result, pd.DataFrame):
        return result.to_dict("records")
    return [dict(row) for row in result]


# ---------------------------------------------------------------------------------------------
# Synthetic replies
# ---------------------------------------------------------------------------------------------


def reply(kind: str, snaps: list[tuple[str, dict[str, Any]]]) -> bytes:
    """A ret 0 reply of `kind` in the API's shape: each snapshot a JSON string with `rlsdttm`
    last; FUKU and WIDE as parallel min and max lists of (lo, hi) values."""

    def text(label: str, values: dict[str, str]) -> str:
        return json.dumps({**values, "rlsdttm": label}, ensure_ascii=False, separators=(",", ":"))

    name = kind.lower()
    if kind in TWO_PRICE:
        lows = [text(label, {c: v[0] for c, v in values.items()}) for label, values in snaps]
        highs = [text(label, {c: v[1] for c, v in values.items()}) for label, values in snaps]
        results = {f"{name}-min": lows, f"{name}-max": highs}
    else:
        results = {name: [text(label, values) for label, values in snaps]}
    return json.dumps({"results": results, "ret": 0, "msg": ""}, ensure_ascii=False).encode()


_COMBOS = {
    "TAN": ["01", "02"],
    "FUKU": ["01", "02"],
    "UMAFUKU": ["01-02"],
    "WAKU": ["1-2"],
    "WIDE": ["01-02"],
    "UMATAN": ["01-02", "02-01"],
    "SANFUKU": ["01-02-03"],
    "SANTAN": ["01-02-03", "03-02-01"],
}


def served_reply(race_id: str, kind: str) -> bytes:
    """The fake API's reply for a race and kind: its prices differ by race (day, venue, number),
    so a reply cached under another race's name shows."""
    _, day, venue, race_no = race_id.split(":")
    base = 1 + int(race_no) + int(VENUE_CODES[venue]) / 10 + int(day[-2:]) / 1000
    stamp = day.replace("-", "") + "1000"

    def price(i: int, j: int) -> str:
        return f"{base + i + j / 100:.4f}"

    snaps = []
    for label, j in ((stamp, 0), ("LAST-ODDS", 1)):
        if kind in TWO_PRICE:
            values = {c: (price(i, j), price(i, j + 50)) for i, c in enumerate(_COMBOS[kind])}
        else:
            values = {c: price(i, j) for i, c in enumerate(_COMBOS[kind])}
        snaps.append((label, values))
    return reply(kind, snaps)


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


ERROR_BODY = fixture("error_reply.json")
BAD_PARAMS = fixture("bad_params_reply.json")


# ---------------------------------------------------------------------------------------------
# The fixtures' boards, by hand
# ---------------------------------------------------------------------------------------------

FIX_RACE = "jra:2021-10-09:TOK:11"
X = "scratched"
STAMPS = {  # the fixtures' JST stamps in UTC, converted by hand
    "202110081835": "2021-10-08T09:35:00+00:00",
    "202110082200": "2021-10-08T13:00:00+00:00",
    "202110090805": "2021-10-08T23:05:00+00:00",
    "202110091530": "2021-10-09T06:30:00+00:00",
    "202110091531": "2021-10-09T06:31:00+00:00",
    "202110091532": "2021-10-09T06:32:00+00:00",
    "202110091533": "2021-10-09T06:33:00+00:00",
    "202110091536": "2021-10-09T06:36:00+00:00",
    "202110091538": "2021-10-09T06:38:00+00:00",
    "202010031001": "2020-10-03T01:01:00+00:00",
    "202110161000": "2021-10-16T01:00:00+00:00",
    "202110101000": "2021-10-10T01:00:00+00:00",
    "PRE-LAST-ODDS": None,
    "LAST-ODDS": None,
}
PERMS = ("1,2,3", "1,3,2", "2,1,3", "2,3,1", "3,1,2", "3,2,1")
UMATAN_OPEN = {"1,2": 8.4, "1,3": 15.1, "2,1": 7.9, "2,3": 21.6, "3,1": 13.2, "3,2": 19.8}
UMATAN_LAST = {"1,2": 8.1, "1,3": X, "2,1": 7.6, "2,3": X, "3,1": X, "3,2": X}
# kind -> [(seq, stamp_label, {combination: price})]; a price is a float, (lo, hi), None (unpriced
# "0") or X (取消). A "" in the reply has no entry here: it is no row.
EXPECTED: dict[str, list[tuple[int, str, dict[str, Any]]]] = {
    "TAN": [
        (0, "202110081835", {"1": None, "2": None, "3": None, "4": None, "5": None}),
        (1, "202110082200", {"1": 6.1, "2": 3.4, "3": 11.0, "4": 25.3, "5": 7.7}),
        (2, "PRE-LAST-ODDS", {"1": 6.0, "2": 3.5, "3": 10.8, "4": 24.9, "5": 7.9}),
        (3, "202110090805", {"1": 5.8, "2": 3.6, "3": 10.1, "4": X, "5": 8.2}),
        (4, "202110091536", {"1": 5.4, "2": 3.9, "3": 9.6, "4": X, "5": 8.8}),
        (5, "LAST-ODDS", {"1": 5.3, "2": 4.0, "3": 9.4, "4": X, "5": 9.0}),
    ],
    "FUKU": [
        (0, "202110082200", {"1": (1.8, 2.6), "2": (1.2, 1.7), "3": (2.9, 4.4), "4": None}),
        (1, "PRE-LAST-ODDS", {"1": (1.7, 2.5), "2": (1.2, 1.8), "3": (3.0, 4.6), "4": (4.1, 6.5)}),
        (2, "202110091533", {"1": (1.6, 2.4), "2": (1.3, 1.9), "3": X, "4": (4.2, 6.7)}),
        (3, "LAST-ODDS", {"1": (1.6, 2.3), "2": (1.3, 1.9), "3": X, "4": (4.3, 6.9)}),
    ],
    "UMAFUKU": [
        (0, "202110091530", {"1,2": 4.5, "1,3": 12.8, "2,3": 9.9}),
        (1, "LAST-ODDS", {"1,2": 4.2, "1,3": X, "2,3": 10.6}),
    ],
    "WAKU": [
        (0, "202110091530", {"1,2": 5.5, "1,3": 8.1, "3,3": 30.2}),
        (1, "LAST-ODDS", {"1,2": 5.1, "1,3": 8.4, "3,3": 28.7}),
    ],
    "WIDE": [
        (0, "202110091530", {"1,2": (1.9, 2.4), "1,3": (3.5, 4.6), "2,3": (2.8, 3.7)}),
        (1, "LAST-ODDS", {"1,2": (1.8, 2.3), "1,3": (3.6, 4.8), "2,3": (2.7, 3.6)}),
    ],
    "UMATAN": [  # "01-01", "02-02", "03-03" are "": no row
        (0, "202110091530", UMATAN_OPEN),
        (1, "LAST-ODDS", UMATAN_LAST),
    ],
    "SANFUKU": [
        (0, "202110091531", {"1,2,3": 14.2, "1,2,4": 22.7, "1,3,4": 35.0, "2,3,4": 41.3}),
        (1, "LAST-ODDS", {"1,2,3": 13.9, "1,2,4": 23.5, "1,3,4": 36.8, "2,3,4": 40.1}),
    ],
    "SANTAN": [  # "01-01-02", "01-02-02", "03-03-03" are "": no row
        (0, "202110091532", dict(zip(PERMS, (48.5, 61.0, 52.3, 77.4, 66.9, 83.2), strict=True))),
        (1, "LAST-ODDS", dict(zip(PERMS, (47.1, 63.5, 50.8, 79.9, 64.4, 85.7), strict=True))),
    ],
}
FIXTURE_FILES = {kind: f"{kind.lower()}_reply.json" for kind in KINDS}

Row = tuple[str, str, int, str, str | None, str, float | None, float | None, bool]


def expand(kind: str, race_id: str, board: list[tuple[int, str, dict[str, Any]]]) -> Counter:
    """The rows a board gives, as `norm` writes them."""
    rows: list[Row] = []
    for seq, label, prices in board:
        for combination, price in prices.items():
            if price is X:
                odds, hi, scratched = None, None, True
            elif price is None:
                odds, hi, scratched = None, None, False
            elif isinstance(price, tuple):
                odds, hi, scratched = price[0], price[1], False
            else:
                odds, hi, scratched = price, None, False
            stamp = STAMPS[label]
            rows.append((race_id, kind, seq, label, stamp, combination, odds, hi, scratched))
    return Counter(rows)


def _missing(value: Any) -> bool:
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _num(value: Any) -> float | None:
    return None if _missing(value) else round(float(value), 4)


def norm(row: dict[str, Any]) -> Row:
    """A parse row or a table row as a comparable tuple; stamp_utc must be an aware time."""
    stamp = row["stamp_utc"]
    if _missing(stamp):
        stamp = None
    else:
        assert isinstance(stamp, datetime) and stamp.tzinfo is not None, (
            f"stamp_utc {stamp!r} is not an aware UTC time"
        )
        stamp = stamp.astimezone(timezone.utc).isoformat()
    return (
        str(row["race_id"]),
        str(row["kind"]),
        int(row["seq"]),
        str(row["stamp_label"]),
        stamp,
        str(row["combination"]),
        _num(row["odds"]),
        _num(row["odds_hi"]),
        bool(row["scratched"]),
    )


# ---------------------------------------------------------------------------------------------
# Fakes: the clock, the API, the keychain
# ---------------------------------------------------------------------------------------------


class FakeClock:
    """One fake time line: `now` and `monotonic` move together, only when someone sleeps or a
    request takes its (fake) transfer time."""

    def __init__(self, start_utc: datetime) -> None:
        self.start = start_utc
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.start + timedelta(seconds=self.t)

    def monotonic(self) -> float:
        return 10_000.0 + self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.t += max(0.0, float(seconds))

    def advance(self, seconds: float) -> None:
        self.t += seconds


@dataclass
class Hit:
    utc: datetime  # the fake time the request reached the API
    method: str
    url: str
    content_type: str
    fields: dict[str, Any]  # the form without the login
    auth_ok: bool
    race_id: str | None
    kind: str | None


def race_of(fields: dict[str, Any]) -> str | None:
    """The race a form names, or None when opdt, rcs or rno is malformed."""
    opdt, rcs, rno = fields.get("opdt"), fields.get("rcs"), fields.get("rno")
    if not (isinstance(opdt, str) and re.fullmatch(r"[0-9]{8}", opdt)):
        return None
    if not (isinstance(rno, str) and re.fullmatch(r"[0-9]{2}", rno)) or rcs not in CODE_VENUES:
        return None
    return f"jra:{opdt[:4]}-{opdt[4:6]}-{opdt[6:]}:{CODE_VENUES[rcs]}:{rno}"


Answer = Any  # bytes, or a function of the full form returning bytes


class FakeServer:
    """The API on https://api.gamble-os.net. A request with the right login and form gets
    `served_reply` (or, once each, what `queued` holds for its race and kind); a race and kind in
    `broken` gets a connection error; the wrong login gets ret -991. Every request is recorded on
    the fake clock (before its transfer time) and requests in flight are counted."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.hits: list[Hit] = []
        self.served: dict[tuple[str, str], bytes] = {}
        self.queued: dict[tuple[str, str], list[Answer]] = {}
        self.broken: set[tuple[str, str]] = set()
        self.transfer: Callable[[], float] = lambda: 1.0
        self.on_hit: Callable[[Hit], None] | None = None
        self.in_flight = 0
        self.max_in_flight = 0
        self.overlap = threading.Event()
        self._lock = threading.Lock()

    def handler(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            if self.in_flight > 1:
                self.overlap.set()
        try:
            return self._answer(request)
        finally:
            with self._lock:
                self.in_flight -= 1

    def _answer(self, request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode("utf-8"), keep_blank_values=True)
        fields = {k: v[0] if len(v) == 1 else v for k, v in form.items()}
        auth_ok = form.get("tncid") == [CLUB] and form.get("tncpw") == [PASSWORD]
        public = {k: v for k, v in fields.items() if k not in ("tncid", "tncpw")}
        kind = public.get("kind") if isinstance(public.get("kind"), str) else None
        hit = Hit(
            self.clock.now(),
            request.method,
            str(request.url),
            request.headers.get("content-type", ""),
            public,
            auth_ok,
            race_of(public),
            kind,
        )
        self.hits.append(hit)
        if self.on_hit is not None:
            self.on_hit(hit)
        self.clock.advance(self.transfer())
        key = (hit.race_id, kind)
        if key in self.broken:
            raise httpx.ConnectError("synthetic: connection refused", request=request)
        if not auth_ok:
            return httpx.Response(200, json={"ret": -991, "msg": "Invalid error."})
        valid = public.get("gkindcd") == "100" and public.get("opt") == "ALL"
        if hit.race_id is None or kind not in KINDS or not valid:
            return httpx.Response(200, content=BAD_PARAMS, headers=JSON_HEADERS)
        queued = self.queued.get(key)
        if queued:
            answer = queued.pop(0)
            body = answer(fields) if callable(answer) else answer
            return httpx.Response(200, content=body, headers=JSON_HEADERS)
        body = served_reply(hit.race_id, kind)
        self.served[key] = body
        return httpx.Response(200, content=body, headers=JSON_HEADERS)

    def keys(self, hits: list[Hit] | None = None) -> list[tuple[str | None, str | None]]:
        return [(h.race_id, h.kind) for h in (self.hits if hits is None else hits)]


def flag_value(argv: list[str], flag: str) -> str | None:
    for i, arg in enumerate(argv[:-1]):
        if arg == flag:
            return argv[i + 1]
    return None


class FakeProcess:
    """Enough of a Popen for subprocess.run / check_output / communicate."""

    def __init__(self, argv: list[str], kwargs: dict[str, Any], code: int, out: str, err: str):
        self.args = argv
        self.pid = 4242
        self.returncode: int | None = None
        self._code = code
        text = any(kwargs.get(k) for k in ("text", "universal_newlines", "encoding", "errors"))

        def pipe(data: str, wanted: bool) -> io.IOBase | None:
            if not wanted:
                return None
            return io.StringIO(data) if text else io.BytesIO(data.encode("utf-8"))

        merged = kwargs.get("stderr") == subprocess.STDOUT
        if kwargs.get("stdout") is None:
            sys.stdout.write(out + (err if merged else ""))
        if kwargs.get("stderr") is None:
            sys.stderr.write(err)
        self.stdin = None
        self.stdout = pipe(out + (err if merged else ""), kwargs.get("stdout") == subprocess.PIPE)
        self.stderr = pipe(err, kwargs.get("stderr") == subprocess.PIPE)

    def communicate(self, input: Any = None, timeout: float | None = None) -> tuple[Any, Any]:
        self.returncode = self._code
        out = self.stdout.read() if self.stdout else None
        err = self.stderr.read() if self.stderr else None
        return out, err

    def poll(self) -> int:
        self.returncode = self._code
        return self._code

    def wait(self, timeout: float | None = None) -> int:
        return self.poll()

    def kill(self) -> None:
        pass

    terminate = kill

    def send_signal(self, sig: int) -> None:
        pass

    def __enter__(self) -> FakeProcess:
        return self

    def __exit__(self, *exc: object) -> bool:
        for stream in (self.stdout, self.stderr):
            if stream is not None:
                stream.close()
        return False


NOT_FOUND = (
    "security: SecKeychainSearchCopyNext: The specified item could not be found in the keychain.\n"
)


class FakeKeychain:
    """Stands in for macOS `security` (subprocess.Popen is replaced; the real keychain is never
    read). `items` are (service, account, password); -s and -a filter them as the real tool does
    and the first match wins; no match exits 44. `argvs` records every subprocess argv."""

    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []
        self.argvs: list[list[str]] = []

    def popen(self, real_popen: Callable[..., Any]) -> Callable[..., Any]:
        keychain = self

        def fake_popen(args: Any, *a: Any, **kw: Any) -> Any:
            argv = shlex.split(args) if isinstance(args, str) else [os.fsdecode(x) for x in args]
            keychain.argvs.append(argv)
            if not argv or os.path.basename(argv[0]) != "security":
                return real_popen(args, *a, **kw)
            return FakeProcess(argv, kw, *keychain.answer(argv))

        return fake_popen

    def answer(self, argv: list[str]) -> tuple[int, str, str]:
        if "find-generic-password" not in argv:
            return 1, "", "security: unexpected command in a test\n"
        service, account = flag_value(argv, "-s"), flag_value(argv, "-a")
        found = [
            (s, a, p) for s, a, p in self.items if service in (None, s) and account in (None, a)
        ]
        if not found:
            return 44, "", NOT_FOUND
        item_service, item_account, password = found[0]
        if "-w" in argv:
            return 0, password + "\n", ""
        out = (
            'keychain: "/private/var/tmp/test.keychain-db"\nversion: 512\nclass: "genp"\n'
            f'attributes:\n    0x00000007 <blob>="{item_service}"\n'
            f'    "acct"<blob>="{item_account}"\n    "svce"<blob>="{item_service}"\n'
        )
        return 0, out, (f'password: "{password}"\n' if "-g" in argv else "")

    def security_calls(self) -> list[list[str]]:
        return [a for a in self.argvs if a and os.path.basename(a[0]) == "security"]


def _real_sleep_forbidden(seconds: float) -> None:
    if seconds > 0.05:
        raise AssertionError(f"real time.sleep({seconds}): wait on the injected sleep")
    _REAL_SLEEP(seconds)


def _network_forbidden(*args: object, **kwargs: object) -> None:
    raise RuntimeError("real network access in an offline test (a request outside the Fetcher?)")


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@dataclass
class Box:
    data: Path
    repo: Path
    keychain: FakeKeychain


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Box:
    """A data dir and a repository root of the test's own, no network, no real sleep, a fake
    keychain."""
    data = (tmp_path / "data").resolve()
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", USER_AGENT)
    keychain = FakeKeychain()
    monkeypatch.setattr(subprocess, "Popen", keychain.popen(subprocess.Popen))
    monkeypatch.setattr(time, "sleep", _real_sleep_forbidden)
    for target, attr in (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    ):
        monkeypatch.setattr(target, attr, _network_forbidden)
    return Box(data, repo, keychain)


# (kind, year) -> (pulled, empty, failed, pending, not_pulled)
Status = dict[tuple[str, int], tuple[int, ...]]


@dataclass
class World:
    box: Box
    fetch: Any
    clock: FakeClock
    server: FakeServer
    calls: list[tuple[str, str, str, str]]  # (fetcher source, task source, method, url)
    held: set[date]
    asked: list[date]
    holdout: Callable[[str, date], bool]
    monkeypatch: pytest.MonkeyPatch

    @property
    def data(self) -> Path:
        return self.box.data

    @property
    def raw(self) -> Path:
        return self.box.data / "raw" / "teamnave"

    def cache(self, race_id: str, kind: str) -> Path:
        return self.raw / cache_name(race_id, kind)

    def put(self, race_id: str, kind: str, body: bytes) -> Path:
        """A cache file in the fixed layout, as the bridge pull writes it."""
        path = self.cache(race_id, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zst(body))
        return path

    def load(self, name: str) -> Any:
        """A module under test, with the holdout stand-in on any name it imported."""
        module = mod(name)
        if hasattr(module, "is_holdout_day"):
            self.monkeypatch.setattr(module, "is_holdout_day", self.holdout)
        return module

    def run(self, races: pd.DataFrame, **kwargs: Any) -> Any:
        kwargs.setdefault("credentials", lambda: (CLUB, PASSWORD))
        kwargs.setdefault("transport", httpx.MockTransport(self.server.handler))
        kwargs.setdefault("now", self.clock.now)
        kwargs.setdefault("sleep", self.clock.sleep)
        kwargs.setdefault("clock", self.clock.monotonic)
        kwargs.setdefault("free_bytes", lambda path: PLENTY)
        return self.fetch.run(races, **kwargs)

    def run_catching(self, races: pd.DataFrame, **kwargs: Any) -> tuple[Any, Exception | None]:
        try:
            return self.run(races, **kwargs), None
        except Exception as exc:  # a run may stop by raising; what it says is checked
            return None, exc

    def status(self, races: pd.DataFrame) -> Status:
        out = {}
        for row in records(self.fetch.status(races)):
            key = (str(row["kind"]), int(row["year"]))
            names = ("pulled", "empty", "failed", "pending", "not_pulled")
            out[key] = tuple(int(row[name]) for name in names)
        return out


def all_pulled(sizes: dict[int, int]) -> Status:
    """Every pulled kind pulled for every race; SANTAN not pulled."""
    return {
        (k, y): ((n, 0, 0, 0, 0) if k in PULLED else (0, 0, 0, 0, n))
        for k in KINDS
        for y, n in sizes.items()
    }


@pytest.fixture
def world(box: Box, monkeypatch: pytest.MonkeyPatch) -> World:
    fetch = importlib.import_module(f"{PKG}.fetch")  # red until #1129 lands
    clock = FakeClock(jst(2026, 12, 5, 10, 0))
    server = FakeServer(clock)
    calls: list[tuple[str, str, str, str]] = []
    original = Fetcher.request

    def counting(self: Fetcher, task: Any, *args: Any, **kwargs: Any) -> httpx.Response:
        calls.append((self.source, task.source, task.method, task.url))
        return original(self, task, *args, **kwargs)

    monkeypatch.setattr(Fetcher, "request", counting)
    held: set[date] = set()
    asked: list[date] = []

    def is_holdout_day(country: str, day: date) -> bool:
        day = day.date() if isinstance(day, datetime) else day
        asked.append(day)
        return country == "japan" and day in held

    monkeypatch.setattr(holdout_module, "is_holdout_day", is_holdout_day)
    if hasattr(fetch, "is_holdout_day"):
        monkeypatch.setattr(fetch, "is_holdout_day", is_holdout_day)
    return World(box, fetch, clock, server, calls, held, asked, is_holdout_day, monkeypatch)


R1 = "jra:2021-10-09:TOK:01"
R2 = "jra:2021-10-09:TOK:02"
R3 = "jra:2021-10-10:HSN:05"
R2020A = "jra:2020-10-03:NAK:01"
R2020B = "jra:2020-10-03:NAK:07"


# ---------------------------------------------------------------------------------------------
# DoD: the parser reads every kind, the nested JSON strings, the labels, 取消, min/max and JST
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_parser_reads_every_snapshot_of_every_kind(kind: str) -> None:
    parse = mod("parse")
    rows = parse.odds_rows(fixture(FIXTURE_FILES[kind]), race_id=FIX_RACE, kind=kind)
    assert Counter(norm(r) for r in rows) == expand(kind, FIX_RACE, EXPECTED[kind])


@pytest.mark.parametrize("shape", ["one string", "one object", "a list of objects"])
def test_the_parser_takes_a_results_value_that_is_not_a_list_of_strings(shape: str) -> None:
    """The vendor's known issue: a results value may be a bare object, a single JSON string or a
    list of objects instead of a list of JSON strings."""
    parse = mod("parse")
    first = {"01": "4.4", "02": SCRATCH, "03": "0", "04": "", "rlsdttm": "202110091538"}
    second = {"01": "4.1", "02": SCRATCH, "03": "7.5", "04": "", "rlsdttm": "LAST-ODDS"}
    if shape == "one string":
        value: Any = json.dumps(first, ensure_ascii=False)
    elif shape == "one object":
        value = first
    else:
        value = [first, second]
    body = json.dumps({"results": {"tan": value}, "ret": 0, "msg": ""}, ensure_ascii=False)
    rows = parse.odds_rows(body.encode("utf-8"), race_id=R1, kind="TAN")
    board = [(0, "202110091538", {"1": 4.4, "2": X, "3": None})]
    if shape == "a list of objects":
        board.append((1, "LAST-ODDS", {"1": 4.1, "2": X, "3": 7.5}))
    assert Counter(norm(r) for r in rows) == expand("TAN", R1, board)


EMPTY_WAKU = fixture("waku_empty_reply.json")


@pytest.mark.parametrize(
    "body",
    [
        EMPTY_WAKU,
        b'{"results": {"waku": []}, "ret": 0, "msg": ""}',
        b'{"results": {}, "ret": 0, "msg": ""}',
    ],
    ids=["snapshots without a combination", "no snapshot", "no results key"],
)
def test_a_pool_not_sold_is_a_valid_reply_with_no_row(body: bytes) -> None:
    """Races of 8 runners or fewer have no bracket quinella pool: ret 0, nothing in it."""
    parse = mod("parse")
    assert list(parse.odds_rows(body, race_id=R1, kind="WAKU")) == []


@pytest.mark.parametrize(
    "body",
    [
        fixture("error_reply.json"),
        fixture("quota_reply.json"),
        fixture("bad_params_reply.json"),
        b'{"results": {}, "ret": -1, "msg": "synthetic refusal"}',
    ],
    ids=["ret -991", "ret -205", "no ret", "ret -1 with results"],
)
def test_a_reply_whose_ret_is_not_zero_is_a_reply_error(body: bytes) -> None:
    parse = mod("parse")
    with pytest.raises(parse.ReplyError):
        parse.odds_rows(body, race_id=R1, kind="TAN")


# ---------------------------------------------------------------------------------------------
# The vendor's documented history gaps
# ---------------------------------------------------------------------------------------------

GAP_CASES = [
    # final odds only: the long range, inclusive at both ends, and the next day off it
    (date(2000, 1, 5), "TOK", 1, "final_only"),
    (date(2010, 6, 13), "KYO", 7, "final_only"),
    (date(2020, 9, 21), "HSN", 12, "final_only"),
    (date(2020, 9, 26), "NAK", 1, None),
    (date(2000, 1, 4), "TOK", 1, None),
    # final odds only: the 2022 range and the single days
    (date(2022, 6, 17), "TOK", 1, None),
    (date(2022, 6, 18), "TOK", 1, "final_only"),
    (date(2022, 7, 10), "HAK", 11, "final_only"),
    (date(2022, 7, 11), "HAK", 11, None),
    (date(2022, 7, 31), "SAP", 3, "final_only"),
    (date(2022, 10, 8), "TOK", 9, "final_only"),
    (date(2023, 5, 7), "KYO", 11, "final_only"),
    (date(2023, 12, 28), "NAK", 11, "final_only"),
    (date(2024, 2, 10), "TOK", 1, "final_only"),
    (date(2025, 7, 26), "NII", 5, "final_only"),
    (date(2025, 7, 25), "NII", 5, None),
    # partial: one race only
    (date(2024, 7, 27), "NII", 12, "partial"),
    (date(2024, 7, 27), "NII", 11, None),
    (date(2024, 7, 27), "TOK", 12, None),
    # partial: every venue and race of a day
    (date(2024, 10, 20), "KYO", 3, "partial"),
    (date(2024, 10, 20), "TOK", 11, "partial"),
    (date(2024, 10, 21), "TOK", 11, None),
    (date(2024, 11, 3), "FKS", 2, "partial"),
    (date(2024, 11, 17), "KYO", 12, "partial"),
    (date(2024, 11, 24), "TOK", 10, "partial"),
    (date(2025, 7, 27), "SAP", 1, "partial"),
    (date(2026, 11, 7), "TOK", 6, "partial"),
    (date(2026, 11, 8), "KYO", 4, "partial"),
    (date(2026, 11, 9), "KYO", 4, None),
]


def test_the_vendor_gaps_are_looked_up_by_day_venue_and_race() -> None:
    gaps = mod("gaps")
    got = [(d, v, n, gaps.vendor_gap(d, v, n)) for d, v, n, _ in GAP_CASES]
    assert got == GAP_CASES


# ---------------------------------------------------------------------------------------------
# DoD: `teamnave fetch` pulls through core.ingest, one race and kind per request, into the cache
# ---------------------------------------------------------------------------------------------


def test_every_request_is_one_race_and_one_kind_posted_through_the_fetcher(world: World) -> None:
    ids = [
        jra(date(2021, 10, 9) if i < 5 else date(2021, 10, 10), venue, i + 1)
        for i, venue in enumerate(VENUE_CODES)
    ]
    world.run(races_frame(ids))

    hits = world.server.hits
    assert Counter(world.server.keys()) == Counter({(r, k): 1 for r in ids for k in PULLED})
    for hit in hits:
        assert hit.method == "POST" and hit.url == API_URL, hit
        assert "application/x-www-form-urlencoded" in hit.content_type, hit
        assert hit.auth_ok, f"the login is not tncid/tncpw of the form: {hit}"
        _, day, venue, race_no = str(hit.race_id).split(":")
        assert hit.fields == {
            "gkindcd": "100",
            "opdt": day.replace("-", ""),
            "rcs": VENUE_CODES[venue],
            "rno": race_no,
            "kind": hit.kind,
            "opt": "ALL",
        }, hit
    for race_id in ids:
        for kind in PULLED:
            path = world.cache(race_id, kind)
            assert path.is_file(), f"no cache file {path}"
            served = world.server.served[(race_id, kind)]
            assert unzst(path.read_bytes()) == served, f"{path} is not the reply's bytes"
    assert len(world.calls) == len(hits), "every request goes through Fetcher.request"
    assert set(world.calls) == {("teamnave", "teamnave", "POST", API_URL)}
    assert world.server.max_in_flight == 1
    assert not world.box.keychain.security_calls(), "the injected credentials, not the keychain"


@pytest.mark.parametrize(
    "kinds, order",
    [(None, PULLED), (["SANFUKU", "TAN", "WIDE"], ("TAN", "WIDE", "SANFUKU"))],
    ids=["every pulled kind", "a subset named out of order"],
)
def test_each_kind_goes_over_every_race_before_the_next(
    world: World, kinds: list[str] | None, order: tuple[str, ...]
) -> None:
    ids = [R1, R2, R3]
    world.run(races_frame(ids), **({} if kinds is None else {"kinds": kinds}))
    assert [h.kind for h in world.server.hits] == [k for k in order for _ in ids]
    for kind in order:
        assert {h.race_id for h in world.server.hits if h.kind == kind} == set(ids), kind


def test_santan_is_never_requested_and_shows_as_not_pulled(world: World) -> None:
    races = races_frame([R1, R2])
    world.run_catching(races, kinds=["SANTAN", "TAN"])
    assert "SANTAN" not in {h.kind for h in world.server.hits}
    assert not world.cache(R1, "SANTAN").exists()
    assert world.status(races)[("SANTAN", 2021)] == (0, 0, 0, 0, 2)


# ---------------------------------------------------------------------------------------------
# The owner's decision of 2026-12-04: holdout days are downloaded (not opened), flagged in the
# table, and dropped unread by the development reads
# ---------------------------------------------------------------------------------------------


def day_groups(path: Path) -> list[date]:
    """Each row group's one race day; fails on a group holding more than one day."""
    meta = pq.ParquetFile(path).metadata
    days = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        names = [group.column(j).path_in_schema for j in range(group.num_columns)]
        stats = group.column(names.index("race_date")).statistics
        assert stats is not None and stats.has_min_max, f"{path} group {i} has no day statistics"
        assert stats.min == stats.max, f"{path} group {i} mixes {stats.min} to {stats.max}"
        days.append(stats.min)
    return days


def development_rows(path: Path) -> list[tuple[str, str]]:
    """(race_id, combination) of the rows a development read of a table file returns."""
    with pa.memory_map(str(path)) as handle:
        table = holdout_module.read_development(
            handle, "japan", columns=["race_id", "combination"], dated=True
        )
    return [(str(r["race_id"]), str(r["combination"])) for r in table.to_pylist()]


def test_a_holdout_day_is_downloaded_flagged_and_dropped_by_development_reads(
    world: World,
) -> None:
    tables = world.load("tables")
    dev1, held, dev2 = date(2021, 10, 9), date(2021, 10, 10), date(2021, 10, 16)
    world.held.add(held)
    ids = [jra(dev1, "TOK", 1), jra(held, "TOK", 1), jra(held, "KYO", 2), jra(dev2, "HSN", 3)]
    kinds = ("TAN", "UMAFUKU")
    world.run(races_frame(ids), kinds=list(kinds))

    assert Counter(world.server.keys()) == Counter({(r, k): 1 for r in ids for k in kinds})
    assert all(world.cache(r, k).is_file() for r in ids for k in kinds)

    tables.build()
    root = world.data / "processed" / "teamnave" / "teamnave_odds"
    for kind in kinds:
        path = root / kind / "2021.parquet"
        assert pq.read_schema(path).field("race_date").type == pa.date32()
        rows = table_rows(path)
        flags = {(str(r["race_id"]), r["race_date"], r["is_holdout_day"]) for r in rows}
        assert flags == {(r, day_of(r), day_of(r) == held) for r in ids}, kind
        assert sorted(day_groups(path)) == [dev1, held, dev2], "one row group per race day"
        everything = [(str(r["race_id"]), str(r["combination"])) for r in rows]
        developed = [row for row in everything if day_of(row[0]) != held]
        assert {row[0] for row in developed} == {ids[0], ids[3]}
        assert Counter(development_rows(path)) == Counter(developed), kind
    assert held in world.asked, "the holdout rule was not consulted at build"


def write_races(data: Path, rows: list[tuple[str, str]]) -> None:
    """The jravan store's races, one row group per race day."""
    folder = data / "processed" / "jravan"
    folder.mkdir(parents=True, exist_ok=True)
    schema = arrow_schema("races")
    out = []
    for race_id, post in rows:
        _, day, venue, race_no = race_id.split(":")
        out.append(
            {
                "jurisdiction": "jra",
                "race_id": race_id,
                "meeting_id": race_id.rsplit(":", 1)[0],
                "race_date": date.fromisoformat(day),
                "venue": venue,
                "race_no": int(race_no),
                "season": day[:4],
                "post_time_local": post,
                "source_race_key": f"{day[:4]}{VENUE_CODES[venue]}0101{race_no}",
            }
        )
    table = pa.Table.from_pylist(out, schema=schema)
    with pq.ParquetWriter(folder / "races.parquet", schema) as writer:
        for day in sorted({r["race_date"] for r in out}):
            part = table.filter(pc.equal(table["race_date"], pa.scalar(day, pa.date32())))
            writer.write_table(part, row_group_size=part.num_rows)


def test_the_race_list_holds_every_jra_race_from_2020_09_26_holdout_days_included(
    world: World,
) -> None:
    rows = [
        ("jra:2020-09-19:NAK:01", "10:05"),  # before Team-Nave's history: LAST-ODDS only
        ("jra:2020-09-26:NAK:01", "10:05"),
        ("jra:2020-09-26:NAK:02", "10:35"),
        ("jra:2021-10-09:TOK:11", "15:40"),
        ("jra:2021-10-10:TOK:01", "9:50"),  # a holdout day: downloaded all the same
        ("jra:2021-10-16:KYO:05", "12:15"),
    ]
    write_races(world.data, rows)
    world.held.add(date(2021, 10, 10))
    posts = dict(rows)

    got = world.fetch.race_list()
    ids = [str(r) for r in got["race_id"]]
    want = [r for r, _ in rows[1:]]
    assert sorted(ids) == want
    got_posts = {r: str(p) for r, p in zip(ids, got["post_time_local"], strict=True)}
    assert got_posts == {r: posts[r] for r in want}
    narrowed = world.fetch.race_list(start=date(2021, 1, 1), end=date(2021, 10, 15))
    assert sorted(str(r) for r in narrowed["race_id"]) == [
        "jra:2021-10-09:TOK:11",
        "jra:2021-10-10:TOK:01",
    ]


# ---------------------------------------------------------------------------------------------
# DoD: the maintenance window (06:00-08:00 JST) is never requested in
# ---------------------------------------------------------------------------------------------


def test_no_request_is_sent_in_the_maintenance_window(world: World) -> None:
    """Requests take up to a minute each until one ends 50 ms before 06:00 JST; the next one there
    takes no time, so a run that checks the clock before the Fetcher's own spacing sleep would
    send inside the window."""
    world.clock.start = jst(2026, 12, 5, 5, 50)
    edge = (jst(2026, 12, 5, 6, 0) - world.clock.start).total_seconds() - 0.05
    state = {"at_edge": 0}

    def transfer() -> float:
        t = world.clock.t
        if t < edge - 1e-6:
            return min(60.0, edge - t)
        if abs(t - edge) <= 1e-6 and not state["at_edge"]:
            state["at_edge"] = 1
            return 0.0
        return 60.0

    world.server.transfer = transfer
    ids = [R1, R2, "jra:2021-10-09:TOK:03"]
    world.run(races_frame(ids))

    hits = world.server.hits
    inside = [
        (h.utc.astimezone(TOKYO).time().isoformat(), h.kind) for h in hits if in_window(h.utc)
    ]
    assert not inside, f"requests sent in the maintenance window: {inside}"
    assert Counter(world.server.keys()) == Counter({(r, k): 1 for r in ids for k in PULLED})
    assert all(world.cache(r, k).is_file() for r in ids for k in PULLED)
    after = [h.utc for h in hits if h.utc >= jst(2026, 12, 5, 8, 0)]
    assert after, "the run should wait out the window and go on"
    assert min(after) < jst(2026, 12, 5, 8, 10), "the run should go on from 08:00 JST"


def test_a_run_started_in_the_maintenance_window_waits_until_eight(world: World) -> None:
    world.clock.start = jst(2026, 12, 5, 6, 30)
    ids = [R1, R2, R3]
    world.run(races_frame(ids), kinds=["TAN"])

    hits = world.server.hits
    assert len(hits) == 3 and not [h for h in hits if in_window(h.utc)]
    assert jst(2026, 12, 5, 8, 0) <= hits[0].utc < jst(2026, 12, 5, 8, 10)
    assert all(world.cache(r, "TAN").is_file() for r in ids)


# ---------------------------------------------------------------------------------------------
# DoD: an error reply is not cached as data, is recorded and is asked again; resume
# ---------------------------------------------------------------------------------------------

ERRORS = {
    "ret -991": (fixture("error_reply.json"), "Invalid error."),
    "ret -205": (fixture("quota_reply.json"), "Authentication license quantity over error."),
    "no ret": (fixture("bad_params_reply.json"), "E_MISSING_OR_INVALID_PARAMS"),
    "ret -1 with results": (
        b'{"results": {}, "ret": -1, "msg": "synthetic refusal 4Q"}',
        "synthetic refusal 4Q",
    ),
}


def decoded(raw: bytes) -> list[bytes]:
    """A file's bytes, and decompressed when it is zstd or gzip."""
    out = [raw]
    if raw[:4] == ZSTD_MAGIC:
        out.append(unzst(raw))
    if raw[:2] == b"\x1f\x8b":
        out.append(gzip.decompress(raw))
    return out


def files_holding(root: Path, text: str) -> list[Path]:
    """The files under `root` (relative) whose bytes, decompressed or not, hold `text`."""
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and any(text.encode() in blob for blob in decoded(path.read_bytes())):
            found.append(path.relative_to(root))
    return found


@pytest.mark.parametrize("case", list(ERRORS))
def test_an_error_reply_is_never_cached_and_is_asked_again_by_the_next_run(
    world: World, case: str
) -> None:
    body, reason = ERRORS[case]
    ids = [R1, R2]
    races = races_frame(ids)
    key = (R2, "FUKU")
    world.server.queued[key] = [body]

    world.run_catching(races)
    assert key in world.server.keys(), "the failing race and kind was requested"
    assert not world.cache(*key).exists(), "an error reply was cached as data"
    holding = files_holding(world.raw, reason)
    assert not [p for p in holding if is_cache_file(p)], f"an error in the cache: {holding}"
    assert holding, f"the failure ({reason!r}) is recorded under raw/teamnave"
    status = world.status(races)
    assert status[("FUKU", 2021)][2] == 1, status[("FUKU", 2021)]
    for kind in PULLED:
        assert sum(status[(kind, 2021)][:4]) == len(ids), (kind, status[(kind, 2021)])
    cached = {(r, k) for r in ids for k in PULLED if world.cache(r, k).exists()}

    first = len(world.server.hits)
    world.run(races)
    again = world.server.keys(world.server.hits[first:])
    assert again.count(key) == 1, "the failed race and kind is asked again by the next run"
    assert not cached & set(again), "a cached race and kind was asked again"
    assert all(world.cache(r, k).is_file() for r in ids for k in PULLED)
    assert world.status(races) == all_pulled({2021: len(ids)})


def test_status_counts_pulled_failed_and_pending_by_kind_and_year(world: World) -> None:
    ids = [R2020A, R2020B, R1]
    races = races_frame(ids)
    sizes = {2020: 2, 2021: 1}
    nothing = {
        (k, y): ((0, 0, 0, n, 0) if k in PULLED else (0, 0, 0, 0, n))
        for k in KINDS
        for y, n in sizes.items()
    }
    assert world.status(races) == nothing

    world.run(races, kinds=["TAN"])
    assert world.status(races) == {
        **nothing,
        **{("TAN", y): (n, 0, 0, 0, 0) for y, n in sizes.items()},
    }

    last_kind = PULLED[-1]
    seen: list[Hit] = []

    def fail_the_last_request(hit: Hit) -> None:  # answers -991
        if hit.kind == last_kind:
            seen.append(hit)
            if len(seen) == len(ids):
                world.server.queued[(str(hit.race_id), last_kind)] = [ERROR_BODY]

    world.server.on_hit = fail_the_last_request
    first = len(world.server.hits)
    world.run_catching(races)
    second = world.server.keys(world.server.hits[first:])
    assert not [k for k in second if k[1] == "TAN"], "a pulled race and kind was asked again"
    assert Counter(second) == Counter({(r, k): 1 for r in ids for k in PULLED if k != "TAN"})
    failed_race = str(seen[-1].race_id)
    failed_year = day_of(failed_race).year
    want = all_pulled(sizes)
    want[(last_kind, failed_year)] = (sizes[failed_year] - 1, 0, 1, 0, 0)
    assert world.status(races) == want

    world.server.on_hit = None
    third = len(world.server.hits)
    world.run(races)
    assert world.server.keys(world.server.hits[third:]) == [(failed_race, last_kind)]
    assert world.status(races) == all_pulled(sizes)


def test_a_cache_file_in_the_bridge_layout_is_pulled_and_never_requested(world: World) -> None:
    races = races_frame([R1])
    earlier = reply("UMAFUKU", [("202110091000", {"01-02": "77.7"}), ("LAST-ODDS", {"01-02": "7"})])
    path = world.put(R1, "UMAFUKU", earlier)
    before = path.read_bytes()
    assert world.status(races)[("UMAFUKU", 2021)] == (1, 0, 0, 0, 0)

    world.run(races)
    assert (R1, "UMAFUKU") not in world.server.keys()
    assert path.read_bytes() == before
    assert Counter(world.server.keys()) == Counter({(R1, k): 1 for k in PULLED if k != "UMAFUKU"})
    count = len(world.server.hits)
    world.run(races)
    assert len(world.server.hits) == count, "a second run over a pulled race sends nothing"


NO_SNAPSHOT = b'{"results": {"waku": []}, "ret": 0, "msg": ""}'


def test_a_pool_not_sold_is_cached_counted_as_empty_and_gives_no_row(world: World) -> None:
    """A WAKU pool not sold answers ret 0 with nothing priced: valid data, cached as served,
    counted as empty (not failed, not pulled) and never asked again."""
    tables = world.load("tables")
    races = races_frame([R1, R2, R2020A])
    world.server.queued[(R1, "WAKU")] = [EMPTY_WAKU]
    world.server.queued[(R2020A, "WAKU")] = [NO_SNAPSHOT]
    world.run(races, kinds=["TAN", "WAKU"])

    assert unzst(world.cache(R1, "WAKU").read_bytes()) == EMPTY_WAKU
    assert unzst(world.cache(R2020A, "WAKU").read_bytes()) == NO_SNAPSHOT
    status = world.status(races)
    assert status[("WAKU", 2021)] == (1, 1, 0, 0, 0)
    assert status[("WAKU", 2020)] == (0, 1, 0, 0, 0)
    assert status[("TAN", 2021)] == (2, 0, 0, 0, 0)
    count = len(world.server.hits)
    world.run(races, kinds=["WAKU"])
    assert len(world.server.hits) == count, "an empty reply was asked again"

    tables.build()
    every = every_table_row(world.data / "processed" / "teamnave" / "teamnave_odds")
    assert {r[0] for r in every if r[1] == "WAKU"} == {R2}
    assert {r[0] for r in every if r[1] == "TAN"} == {R1, R2, R2020A}


def test_underscore_entries_beside_the_days_are_never_days_or_replies(world: World) -> None:
    tables = world.load("tables")
    odds = world.raw / "odds"
    odds.mkdir(parents=True, exist_ok=True)
    bridge_log = odds / "_errors.jsonl"
    line = {
        "opdt": "20211009",
        "rcs": "05",
        "rno": "01",
        "kind": "TAN",
        "ret": -205,
        "msg": "Authentication license quantity over error.",
    }
    bridge_log.write_text(json.dumps(line) + "\n", encoding="utf-8")
    stray = odds / "_quarantine" / f"{VENUE_CODES['TOK']}-01-TAN.json.zst"
    stray.parent.mkdir()
    stray.write_bytes(zst(served_reply(R1, "TAN")))
    world.put(R2, "TAN", served_reply(R2, "TAN"))
    races = races_frame([R1, R2])

    tan = world.status(races)[("TAN", 2021)]
    assert tan[0] == 1, f"only R2's reply is pulled: {tan}"
    tables.build()
    root = world.data / "processed" / "teamnave" / "teamnave_odds"
    assert {row[0] for row in every_table_row(root)} == {R2}
    world.run(races, kinds=["TAN"])
    assert world.server.keys() == [(R1, "TAN")]
    assert bridge_log.read_text(encoding="utf-8").splitlines()[0] == json.dumps(line)


# ---------------------------------------------------------------------------------------------
# DoD: the login stays out of every log, record, file and output
# ---------------------------------------------------------------------------------------------


def secrets_in_files(root: Path) -> list[str]:
    found = []
    for path in sorted(root.rglob("*")):
        found += [f"name {path}: {s}" for s in secrets_in(str(path))]
        if path.is_file():
            for blob in decoded(path.read_bytes()):
                text = blob.decode("utf-8", "replace")
                found += [f"{path.relative_to(root)}: {s}" for s in secrets_in(text)]
    return found


def test_the_login_stays_out_of_every_file_log_record_and_output(
    world: World, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    ids = [R1, R2, R3]
    races = races_frame(ids)
    echoed: list[str] = []

    def echo(fields: dict[str, Any]) -> bytes:  # a server that repeats what it was sent
        msg = f"Invalid error. tncid={fields.get('tncid')} tncpw={fields.get('tncpw')}"
        echoed.append(msg)
        return json.dumps({"ret": -991, "msg": msg}).encode()

    world.server.queued[(R1, "WAKU")] = [echo]
    world.server.broken.add((R2, "TAN"))
    errors: list[Exception] = []
    for _ in range(3):
        _, error = world.run_catching(races)
        if error is not None:
            errors.append(error)
        world.server.broken.clear()
        if all(world.cache(r, k).is_file() for r in ids for k in PULLED):
            break
    assert all(world.cache(r, k).is_file() for r in ids for k in PULLED)
    assert echoed and secrets_in(echoed[0]), "the echoing reply was served"
    assert (R2, "TAN") in world.server.keys(), "the broken request was tried"

    leaks = secrets_in_files(world.data)
    assert not leaks, leaks
    out, err = capsys.readouterr()
    for where, text in (("stdout", out), ("stderr", err), ("logs", caplog.text)):
        assert not secrets_in(text), (where, secrets_in(text))
    for record in caplog.records:
        assert not secrets_in(record.getMessage()), record.getMessage()
    for error in errors:
        text = "".join(traceback.format_exception(error))
        assert not secrets_in(text), text
    assert not [k for k, v in os.environ.items() if secrets_in(v)], "the login is in the env"
    assert not secrets_in(repr(world.fetch.status(races)))


def test_the_keychain_item_gives_the_login_with_neither_value_on_an_argv(
    box: Box, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch = mod("fetch")
    box.keychain.items = [
        ("horsetrack-other", "decoy-acct-5150", "decoy-pw-5150"),
        (SERVICE, CLUB, PASSWORD),
    ]
    assert fetch.keychain_credentials() == (CLUB, PASSWORD)
    calls = box.keychain.security_calls()
    assert calls, "the login comes from `security`"
    for argv in calls:
        assert argv[0] == SECURITY, argv
        assert flag_value(argv, "-s") == SERVICE, argv
        assert not [arg for arg in argv if secrets_in(arg)], argv
    out, err = capsys.readouterr()
    assert not secrets_in(out + err)

    box.keychain.items = [("horsetrack-other", "decoy-acct-5150", "decoy-pw-5150")]
    with pytest.raises(Exception) as missing:
        fetch.keychain_credentials()
    assert SERVICE in str(missing.value)
    assert "decoy" not in str(missing.value)


# ---------------------------------------------------------------------------------------------
# Owner's scope: the disk guard and one run at a time
# ---------------------------------------------------------------------------------------------


def said(result: Any, error: Exception | None, out: str, err: str, logs: str) -> str:
    return "\n".join([str(result) if result is not None else "", str(error or ""), out, err, logs])


def test_low_free_disk_stops_the_run_before_the_next_request_and_says_why(
    world: World, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    races = races_frame([R1, R2])
    state = {"free": 50 * GB}
    probed: list[Any] = []

    def free_bytes(path: Any) -> int:
        probed.append(path)
        return state["free"]

    def fill_disk(hit: Hit) -> None:  # the disk drops under 40 GB during the third request
        if len(world.server.hits) == 3:
            state["free"] = 39 * GB

    world.server.on_hit = fill_disk
    result, error = world.run_catching(races, free_bytes=free_bytes)
    assert len(world.server.hits) == 3, "the run went on to the next request with a low disk"
    assert all(world.cache(str(r), str(k)).is_file() for r, k in world.server.keys())
    assert probed and all(isinstance(p, (str, os.PathLike)) for p in probed)
    out, err = capsys.readouterr()
    assert re.search(r"disk|space", said(result, error, out, err, caplog.text), re.I)

    caplog.clear()
    result, error = world.run_catching(races, free_bytes=lambda path: 39 * GB)
    assert len(world.server.hits) == 3, "a run started on a low disk sends nothing"
    out, err = capsys.readouterr()
    assert re.search(r"disk|space", said(result, error, out, err, caplog.text), re.I)


def test_a_second_run_never_sends_while_one_is_running(world: World) -> None:
    """The licence allows one connection from one machine: a run started while another is
    running refuses or waits, and its requests never overlap the first run's."""
    outer, inner = races_frame([R1, R2]), races_frame([R3])
    done = threading.Event()
    threads: list[threading.Thread] = []

    def second_run() -> None:
        try:
            world.run_catching(inner, kinds=["TAN"])
        finally:
            done.set()

    def start_second_run(hit: Hit) -> None:
        if threads:
            return
        thread = threading.Thread(target=second_run, daemon=True)
        threads.append(thread)
        thread.start()
        deadline = time.monotonic() + 3.0  # while this request is in flight
        while not (done.is_set() or world.server.overlap.is_set()) and time.monotonic() < deadline:
            done.wait(0.01)

    world.server.on_hit = start_second_run
    world.run(outer, kinds=["TAN"])
    threads[0].join(timeout=10)
    assert not threads[0].is_alive(), "the second run never finished"
    assert world.server.max_in_flight == 1 and not world.server.overlap.is_set()
    keys = world.server.keys()
    outer_at = [i for i, k in enumerate(keys) if k[0] in (R1, R2)]
    inner_at = [i for i, k in enumerate(keys) if k[0] == R3]
    assert len(outer_at) == 2
    assert all(i > max(outer_at) for i in inner_at), "the second run sent during the first"

    world.server.on_hit = None
    world.run(inner, kinds=["TAN"])  # the first run's hold is released
    assert world.cache(R3, "TAN").is_file()


# ---------------------------------------------------------------------------------------------
# DoD: `teamnave_odds` is built for every pulled day, by kind and year
# ---------------------------------------------------------------------------------------------

TABLE_COLUMNS = {
    "race_id",
    "kind",
    "seq",
    "stamp_utc",
    "stamp_label",
    "combination",
    "odds",
    "odds_hi",
    "scratched",
    "race_date",
    "is_holdout_day",
}


def table_rows(path: Path) -> list[dict[str, Any]]:
    table = pq.read_table(path)
    missing = TABLE_COLUMNS - set(table.column_names)
    assert not missing, f"{path} lacks {sorted(missing)}"
    return table.to_pylist()


GAP_RACE = "jra:2022-07-31:SAP:03"  # on a final-odds-only day of the vendor's
GAP_BOARD = [(0, "LAST-ODDS", {"1": 4.0, "2": 6.5})]


def every_table_row(root: Path) -> Counter:
    return Counter(norm(r) for p in sorted(root.rglob("*.parquet")) for r in table_rows(p))


def test_the_store_table_holds_every_snapshot_by_kind_and_year(world: World) -> None:
    tables = world.load("tables")
    for kind in PULLED:
        world.put(FIX_RACE, kind, fixture(FIXTURE_FILES[kind]))
    old_snaps = [
        ("202010031001", {"01": "3.3", "02": "4.4"}),
        ("LAST-ODDS", {"01": "3.1", "02": "4.6"}),
    ]
    old_board = [(0, "202010031001", {"1": 3.3, "2": 4.4}), (1, "LAST-ODDS", {"1": 3.1, "2": 4.6})]
    world.put(R2020A, "TAN", reply("TAN", old_snaps))
    venue_day = date(2021, 10, 16)
    venue_races = {jra(venue_day, v, i + 2): 2.5 + i for i, v in enumerate(VENUE_CODES)}
    for race_id, price in venue_races.items():
        world.put(race_id, "TAN", reply("TAN", [("202110161000", {"01": f"{price}"})]))
    held = date(2021, 10, 10)
    world.held.add(held)
    held_race = jra(held, "TOK", 1)
    world.put(held_race, "TAN", reply("TAN", [("202110101000", {"01": "9.9"})]))
    world.put(GAP_RACE, "TAN", reply("TAN", [("LAST-ODDS", {"01": "4.0", "02": "6.5"})]))

    tables.build()
    root = world.data / "processed" / "teamnave" / "teamnave_odds"
    for kind in PULLED:
        rows = table_rows(root / kind / "2021.parquet")
        assert {str(r["kind"]) for r in rows} == {kind}
        got = Counter(norm(r) for r in rows if r["race_id"] == FIX_RACE)
        assert got == expand(kind, FIX_RACE, EXPECTED[kind]), kind
    tan_2021 = [norm(r) for r in table_rows(root / "TAN" / "2021.parquet")]
    for race_id, price in venue_races.items():
        board = [(0, "202110161000", {"1": price})]
        assert Counter(r for r in tan_2021 if r[0] == race_id) == expand("TAN", race_id, board)
    old = Counter(norm(r) for r in table_rows(root / "TAN" / "2020.parquet"))
    assert old == expand("TAN", R2020A, old_board)
    gap = Counter(norm(r) for r in table_rows(root / "TAN" / "2022.parquet"))
    assert gap == expand("TAN", GAP_RACE, GAP_BOARD), "a vendor gap is not filled in"
    every = every_table_row(root)
    held_board = [(0, "202110101000", {"1": 9.9})]
    assert Counter(r for r in every if r[0] == held_race) == expand("TAN", held_race, held_board)
    for path in sorted(root.rglob("*.parquet")):
        for row in table_rows(path):
            day = day_of(str(row["race_id"]))
            assert row["race_date"] == day, (path, row)
            assert row["is_holdout_day"] is (day == held), (path, row)

    tables.build()
    assert every_table_row(root) == every, "a rebuild changes the table"


# ---------------------------------------------------------------------------------------------
# DoD: the private coverage report: pulled per year x kind, and the board shares at post - k
# ---------------------------------------------------------------------------------------------

# race_id -> (post_time_local, the kind pulled or None, its stamps)
COVERAGE: dict[str, tuple[str, str | None, list[str]]] = {
    # post 10:05: the eve, the day before at post - 2's clock, then post - 4 and post - 2
    "jra:2020-10-03:NAK:01": (
        "10:05",
        "TAN",
        ["202010021900", "202010021003", "202010031001", "202010031003", "LAST-ODDS"],
    ),
    # post 10:35: post - 3, post - 1, and one at the post itself
    "jra:2020-10-03:NAK:02": (
        "10:35",
        "TAN",
        ["202010031032", "202010031034", "202010031035", "LAST-ODDS"],
    ),
    # post 11:05: post - 5, post - 2, post - 1 and both labels
    "jra:2020-10-03:NAK:03": (
        "11:05",
        "TAN",
        ["202010031100", "202010031103", "202010031104", "PRE-LAST-ODDS", "LAST-ODDS"],
    ),
    # post 11:35: Place only, at post - 4 to post - 1: not a race with a Win board
    "jra:2020-10-03:NAK:04": (
        "11:35",
        "FUKU",
        ["202010031131", "202010031132", "202010031133", "202010031134"],
    ),
    "jra:2020-10-03:NAK:05": ("12:05", None, []),  # nothing pulled
    "jra:2021-10-09:TOK:01": ("10:10", "TAN", ["202110091009", "LAST-ODDS"]),  # post - 1
    "jra:2021-10-09:TOK:02": ("9:50", "TAN", ["202110090946"]),  # post - 4, an H:MM post
    # a holdout day with a board at post - 1 to post - 4: counts nowhere
    "jra:2021-10-10:TOK:03": (
        "11:00",
        "TAN",
        ["202110101056", "202110101057", "202110101058", "202110101059", "LAST-ODDS"],
    ),
    "jra:2024-06-01:TOK:01": ("10:05", "TAN", ["202406011004", "LAST-ODDS"]),  # post - 1
    "jra:2024-07-27:NII:11": ("15:05", "TAN", ["202407271502", "LAST-ODDS"]),  # post - 3
    # the vendor's partial gaps (NII 12R of 2024-07-27; every race of 2024-11-03): not shared
    "jra:2024-07-27:NII:12": ("15:40", "TAN", ["202407271538", "LAST-ODDS"]),
    "jra:2024-11-03:KYO:11": ("15:40", "TAN", ["202411031536", "202411031539", "LAST-ODDS"]),
    # the vendor's final-only day 2024-02-10: one Win reply, one Place reply only
    "jra:2024-02-10:TOK:03": ("11:00", "TAN", ["LAST-ODDS"]),
    "jra:2024-02-10:TOK:04": ("11:30", "FUKU", ["LAST-ODDS"]),
}
HELD_COVERAGE_DAY = date(2021, 10, 10)
# by hand: 2020 has three races with a Win board: t1 NAK:02, NAK:03; t2 NAK:01, NAK:03; t3
# NAK:02; t4 NAK:01. 2021 has two (TOK:03 is on a holdout day): t1 TOK:01; t4 TOK:02. 2024 has
# two outside the vendor gaps: t1 TOK:01; t3 NII:11; and one final-only and two partial races
# with a Win reply.
# year -> (races, share_t1, share_t2, share_t3, share_t4, final_only, partial)
SHARES = {
    2020: (3, 2 / 3, 2 / 3, 1 / 3, 1 / 3, 0, 0),
    2021: (2, 1 / 2, 0.0, 0.0, 1 / 2, 0, 0),
    2024: (2, 1 / 2, 0.0, 1 / 2, 0.0, 1, 2),
}


def put_coverage(world: World) -> pd.DataFrame:
    world.held.add(HELD_COVERAGE_DAY)
    for race_id, (_, kind, stamps) in COVERAGE.items():
        if kind is not None:
            prices = ("2.2", "3.3") if kind in TWO_PRICE else "2.2"
            world.put(race_id, kind, reply(kind, [(s, {"01": prices}) for s in stamps]))
    posts = {race_id: post for race_id, (post, _, _) in COVERAGE.items()}
    return races_frame(list(COVERAGE), posts=posts)


def test_the_coverage_shares_count_races_with_a_win_board_at_post_minus_k(world: World) -> None:
    tables, coverage = world.load("tables"), world.load("coverage")
    races = put_coverage(world)
    tables.build()

    got = {int(r["year"]): r for r in records(coverage.board_shares(races))}
    assert set(got) == set(SHARES)
    for year, (races_n, *shares, final_only, partial) in SHARES.items():
        assert int(got[year]["races"]) == races_n, year
        for k, share in zip((1, 2, 3, 4), shares, strict=True):
            assert math.isclose(float(got[year][f"share_t{k}"]), share, abs_tol=1e-9), (year, k)
        assert int(got[year]["final_only"]) == final_only, year
        assert int(got[year]["partial"]) == partial, year


def test_the_coverage_report_is_written_privately(world: World) -> None:
    tables, coverage = world.load("tables"), world.load("coverage")
    races = put_coverage(world)
    tables.build()

    inside = world.box.repo / "docs" / "teamnave-coverage.md"
    with pytest.raises(reports.LicensedOutputInRepo):
        coverage.write(races, path=inside)
    assert not inside.exists()
    path = Path(coverage.write(races))
    assert path.is_file()
    assert reports.is_inside(path, world.data / "reports")
    text = path.read_text(encoding="utf-8")
    for token in ("2020", "2021", "2024", *PULLED):
        assert token in text, token
    held = [r for r in COVERAGE if day_of(r) == HELD_COVERAGE_DAY]
    for token in (HELD_COVERAGE_DAY.isoformat(), HELD_COVERAGE_DAY.strftime("%Y%m%d"), *held):
        assert token not in text, f"the report shows the holdout day: {token}"


# ---------------------------------------------------------------------------------------------
# DoD: `teamnave` is withheld; the commands exist
# ---------------------------------------------------------------------------------------------


def test_teamnave_is_a_withheld_source(tmp_path: Path) -> None:
    assert "teamnave" in reports.WITHHELD_SOURCES
    for spelling in ("teamnave", "TeamNave", "team-nave", "Team Nave"):
        assert reports.is_withheld([spelling]), spelling
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(reports.LicensedOutputInRepo):
        reports.write_report(repo / "teamnave.md", "x", sources=("teamnave",), repo_root=repo)
    assert not (repo / "teamnave.md").exists()


def test_the_cli_has_teamnave_fetch_and_status_and_refuses_an_unknown_kind(box: Box) -> None:
    from horsetrack.cli import app

    runner = CliRunner()
    group = runner.invoke(app, ["japan", "teamnave", "--help"])
    assert group.exit_code == 0, group.output
    assert "fetch" in plain(group.output) and "status" in plain(group.output)
    fetch_help = runner.invoke(app, ["japan", "teamnave", "fetch", "--help"])
    assert fetch_help.exit_code == 0, fetch_help.output
    for option in ("--start", "--end", "--kinds"):
        assert option in plain(fetch_help.output), option
    status_help = runner.invoke(app, ["japan", "teamnave", "status", "--help"])
    assert status_help.exit_code == 0, status_help.output

    refused = runner.invoke(app, ["japan", "teamnave", "fetch", "--kinds", "TAN,EXACTA"])
    assert refused.exit_code != 0
    assert not box.keychain.security_calls(), "the keychain was read for a refused kind"
    assert not (box.data / "raw" / "teamnave").exists()


# ---------------------------------------------------------------------------------------------
# Review fix: no race day that is not over is ever on the race list (a card row the API would
# answer with the boards so far, cached as pulled and never asked again)
# ---------------------------------------------------------------------------------------------
#
# Seam: `fetch.race_list(start=FIRST_DAY, end=None, *, now=None)`. `now` is a zero-argument
# callable returning an aware datetime, as `run`'s; with `now` None the module's `utc_now()` is
# called at call time. A race is listed only when its race_date is strictly before today in JST,
# today = now() in Asia/Tokyo; an explicit `end` narrows the list but never reaches past today.

OVER_RACES = [
    ("jra:2026-11-29:NAK:11", "15:40"),
    ("jra:2026-12-03:CKY:01", "10:05"),
    ("jra:2026-12-04:CKY:12", "16:10"),
    ("jra:2026-12-04:HSN:01", "9:55"),
    ("jra:2026-12-05:NAK:01", "9:50"),
    ("jra:2026-12-05:HSN:11", "15:30"),
    ("jra:2026-12-06:NAK:11", "15:40"),  # a card row of a day not run yet
    ("jra:2026-12-27:NAK:11", "15:25"),
]


def _through(last: date, first: date = date(2000, 1, 1)) -> list[str]:
    return [race_id for race_id, _ in OVER_RACES if first <= day_of(race_id) <= last]


# (now as a Tokyo wall-clock time, start, end, the last race day listed)
RACE_DAY_OVER_CASES = {
    "00:30 JST on 12-05 is 15:30 UTC on 12-04: 12-04 is over": (
        jst(2026, 12, 5, 0, 30),
        None,
        None,
        _through(date(2026, 12, 4)),
    ),
    "23:59 JST on 12-04: 12-04 is not over": (
        jst(2026, 12, 4, 23, 59),
        None,
        None,
        _through(date(2026, 12, 3)),
    ),
    "00:00 JST on 12-04 is 15:00 UTC on 12-03: 12-03 is over": (
        jst(2026, 12, 4, 0, 0),
        None,
        None,
        _through(date(2026, 12, 3)),
    ),
    "23:00 JST on 12-03: only 11-29": (
        jst(2026, 12, 3, 23, 0),
        None,
        None,
        _through(date(2026, 12, 2)),
    ),
    "noon JST on 12-07: through the 12-06 card": (
        jst(2026, 12, 7, 12, 0),
        None,
        None,
        _through(date(2026, 12, 6)),
    ),
    "an explicit end on today is capped": (
        jst(2026, 12, 5, 0, 30),
        None,
        date(2026, 12, 5),
        _through(date(2026, 12, 4)),
    ),
    "an explicit end in the future is capped": (
        jst(2026, 12, 5, 0, 30),
        None,
        date(2027, 1, 31),
        _through(date(2026, 12, 4)),
    ),
    "an explicit end before today still narrows": (
        jst(2026, 12, 5, 0, 30),
        None,
        date(2026, 12, 3),
        _through(date(2026, 12, 3)),
    ),
    "an explicit end before a later today still narrows": (
        jst(2026, 12, 7, 12, 0),
        None,
        date(2026, 12, 5),
        _through(date(2026, 12, 5)),
    ),
    "a start and a future end": (
        jst(2026, 12, 5, 0, 30),
        date(2026, 12, 4),
        date(2026, 12, 31),
        _through(date(2026, 12, 4), first=date(2026, 12, 4)),
    ),
}


@pytest.mark.parametrize("case", list(RACE_DAY_OVER_CASES))
def test_the_race_list_holds_only_race_days_that_are_over_in_jst(world: World, case: str) -> None:
    """Today is the JST date of `now`; a holdout day that is over stays listed."""
    when, start, end, want = RACE_DAY_OVER_CASES[case]
    write_races(world.data, OVER_RACES)
    world.held.add(date(2026, 12, 4))
    bounds: dict[str, Any] = {}
    if start is not None:
        bounds["start"] = start
    if end is not None:
        bounds["end"] = end

    given = world.fetch.race_list(**bounds, now=lambda: when)
    assert sorted(str(r) for r in given["race_id"]) == sorted(want), "with now= given"

    world.monkeypatch.setattr(world.fetch, "utc_now", lambda: when)
    default = world.fetch.race_list(**bounds)
    assert sorted(str(r) for r in default["race_id"]) == sorted(want), "with the module's utc_now"


def test_teamnave_fetch_sends_no_request_for_a_race_day_not_over(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI's fetch, with or without --end, asks only for the races of days that are over:
    today's races (12-05 JST on the fake clock) and the next day's card are never requested or
    cached."""
    from horsetrack.cli import app

    past = "jra:2026-11-29:NAK:11"
    not_over = ["jra:2026-12-05:NAK:01", "jra:2026-12-05:HSN:11", "jra:2026-12-06:NAK:11"]
    write_races(world.data, [(past, "15:40"), *((r, "15:30") for r in not_over)])
    world.box.keychain.items.append((SERVICE, CLUB, PASSWORD))
    monkeypatch.setattr(world.fetch, "utc_now", world.clock.now)
    real_run = world.fetch.run

    def offline_run(races: pd.DataFrame, **kwargs: Any) -> Any:
        """The CLI's run on the fake API, clock and disk (the race list is the CLI's own)."""
        kwargs.setdefault("transport", httpx.MockTransport(world.server.handler))
        kwargs.setdefault("now", world.clock.now)
        kwargs.setdefault("sleep", world.clock.sleep)
        kwargs.setdefault("clock", world.clock.monotonic)
        kwargs.setdefault("free_bytes", lambda path: PLENTY)
        return real_run(races, **kwargs)

    monkeypatch.setattr(world.fetch, "run", offline_run)
    runner = CliRunner()
    for argv, kind in (
        (["--start", "2026-11-28", "--kinds", "TAN"], "TAN"),
        (["--start", "2026-11-28", "--end", "2026-12-31", "--kinds", "FUKU"], "FUKU"),
    ):
        first = len(world.server.hits)
        result = runner.invoke(app, ["japan", "teamnave", "fetch", *argv])
        assert result.exit_code == 0, plain(result.output)
        assert world.server.keys(world.server.hits[first:]) == [(past, kind)], argv
        assert world.cache(past, kind).is_file()
    for race_id in not_over:
        for kind in PULLED:
            assert not world.cache(race_id, kind).exists(), (race_id, kind)


# ---------------------------------------------------------------------------------------------
# Review fix: a price whose value is zero is unpriced however the vendor spells it
# ---------------------------------------------------------------------------------------------

ZERO_SPELLINGS = ["0.0", "0.00", " 0.00 ", "00"]


@pytest.mark.parametrize("kind", ["TAN", "FUKU", "UMATAN"])
@pytest.mark.parametrize("zero", ZERO_SPELLINGS)
def test_a_zero_price_in_any_spelling_is_unpriced_and_keeps_its_row_and_stamp(
    kind: str, zero: str
) -> None:
    """A pre-vote snapshot carries a zero for every runner: each is a row with odds None, not
    scratched, at the snapshot's stamp. A price like "10.0" or "1.0" is still a price."""
    parse = mod("parse")
    combos = {"TAN": ["01", "02", "03"], "FUKU": ["01", "02", "03"], "UMATAN": ["01-02", "02-01"]}
    keys = combos[kind]
    names = {key: ",".join(str(int(p)) for p in key.split("-")) for key in keys}

    def text(value: Any) -> Any:
        return (value, value) if kind in TWO_PRICE else value

    all_zero = {key: text(zero) for key in keys}
    later_texts = ["10.0", zero, "1.0"][: len(keys)]
    later = {key: text(v) for key, v in zip(keys, later_texts, strict=True)}
    if kind in TWO_PRICE:
        later[keys[0]] = ("10.0", "12.5")
    last = {key: text(v) for key, v in zip(keys, ["9.5", SCRATCH, "1.2"][: len(keys)], strict=True)}
    snaps = [("202110082200", all_zero), ("202110091530", later), ("LAST-ODDS", last)]
    if kind == "UMATAN":
        snaps = [(label, {**values, "01-01": ""}) for label, values in snaps]
    body = reply(kind, snaps)

    def price(value: str) -> Any:
        if value == SCRATCH:
            return X
        return None if float(value) == 0 else float(value)

    board = []
    for seq, (label, values) in enumerate(snaps):
        prices = {}
        for key, value in values.items():
            if value == "":
                continue
            if kind in TWO_PRICE:
                lo, hi = price(value[0]), price(value[1])
                prices[names[key]] = lo if lo is None or lo is X else (lo, hi)
            else:
                prices[names[key]] = price(value)
        board.append((seq, label, prices))
    assert board[0][2] == {names[key]: None for key in keys}, "the all-zero snapshot, by hand"

    rows = parse.odds_rows(body, race_id=R1, kind=kind)
    assert Counter(norm(r) for r in rows) == expand(kind, R1, board)
    first = [r for r in rows if r["stamp_label"] == "202110082200"]
    assert len(first) == len(keys), "the all-zero snapshot keeps a row per combination"
    assert all(r["stamp_utc"] is not None for r in first)


# ---------------------------------------------------------------------------------------------
# Ticket #1137: an abandoned race is never asked for; a ret -100 reply is a permanent no-race
# ---------------------------------------------------------------------------------------------
#
# Contract pinned here (the coder follows it):
# - `fetch.RACE_COLUMNS` holds "status". `fetch.race_list(start, end, *, now=None,
#   include_abandoned=False)` leaves out a race whose jravan `status` is "abandoned";
#   include_abandoned=True keeps it, the frame then carrying a `status` column. Any other status
#   (run, scheduled, null) is listed.
# - `fetch.run(races, ..., retry_permanent=False)`: a row of `races` whose `status` column is
#   "abandoned" is never requested, retry_permanent or not, and is counted once per race in
#   `RunReport.abandoned`. A reply whose ret is the integer -100 ("Parameters error.": no such
#   race) is never cached, is recorded once in raw/teamnave/_failures.jsonl (cache.FAILURES) with
#   `"permanent": true`, counts in `RunReport.no_race` (race x kind) and not in `failed`, never
#   counts toward the error streak, and is not asked for again unless a run passes
#   retry_permanent=True. Every other failure keeps #1129's rules (streak of 5, asked again).
# - `fetch.status(races)` gains the columns `abandoned` (each pulled kind of a race whose `status`
#   is "abandoned") and `no_race` (no cache file, a permanent failure recorded), apart from
#   `failed` and `pending`.
# - CLI: `teamnave fetch --retry-permanent`; `teamnave fetch` hands the run the abandoned races so
#   its report counts them; `teamnave status` and `teamnave coverage` show them (the coverage
#   report's `| kind | year | ...` table carries `abandoned` and `no_race` beside `failed`); the
#   vendor gaps stay in the shares table.

NO_RACE = fixture("no_race_reply.json")  # {"ret": -100, "msg": "Parameters error."}
NO_RACE_SHAPES = (NO_RACE, b'{"results": {}, "ret": -100, "msg": "synthetic: race not held"}')
FAILURES_FILE = "_failures.jsonl"
KYO_ABANDONED = [jra(date(2025, 2, 8), "KYO", n) for n in range(1, 13)]
KYO_RERUN = [jra(date(2025, 2, 10), "KYO", n) for n in range(1, 13)]
STATE_NAMES = ("pulled", "empty", "failed", "pending", "abandoned", "no_race")


def write_races_status(data: Path, rows: list[tuple[str, str, str | None]]) -> None:
    """The jravan store's races with their `status`, one row group per race day."""
    folder = data / "processed" / "jravan"
    folder.mkdir(parents=True, exist_ok=True)
    schema = arrow_schema("races")
    out = []
    for race_id, post, state in rows:
        _, day, venue, race_no = race_id.split(":")
        out.append(
            {
                "jurisdiction": "jra",
                "race_id": race_id,
                "meeting_id": race_id.rsplit(":", 1)[0],
                "race_date": date.fromisoformat(day),
                "venue": venue,
                "race_no": int(race_no),
                "season": day[:4],
                "post_time_local": post,
                "status": state,
                "source_race_key": f"{day[:4]}{VENUE_CODES[venue]}0101{race_no}",
            }
        )
    table = pa.Table.from_pylist(out, schema=schema)
    with pq.ParquetWriter(folder / "races.parquet", schema) as writer:
        for day in sorted({r["race_date"] for r in out}):
            part = table.filter(pc.equal(table["race_date"], pa.scalar(day, pa.date32())))
            writer.write_table(part, row_group_size=part.num_rows)


def status_frame(states: dict[str, str | None]) -> pd.DataFrame:
    """race_list's shape with the `status` column include_abandoned=True gives."""
    frame = races_frame(list(states))
    frame["status"] = list(states.values())
    return frame


def failure_lines(world: World) -> list[dict[str, Any]]:
    path = world.raw / FAILURES_FILE
    if not path.is_file():
        return []
    return [json.loads(t) for t in path.read_text(encoding="utf-8").splitlines() if t.strip()]


def failure_key(race_id: str, kind: str) -> tuple[str, str, str, str]:
    _, day, venue, race_no = race_id.split(":")
    return day.replace("-", ""), VENUE_CODES[venue], race_no, kind


def line_key(line: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(line.get(k) for k in ("opdt", "rcs", "rno", "kind"))


def state_counts(world: World, races: pd.DataFrame) -> dict[tuple[str, int], dict[str, int]]:
    out = {}
    for row in records(world.fetch.status(races)):
        out[(str(row["kind"]), int(row["year"]))] = {n: int(row[n]) for n in STATE_NAMES}
    return out


def counted(**given: int) -> dict[str, int]:
    return {name: given.get(name, 0) for name in STATE_NAMES}


def offline_cli(world: World, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The CLI's fetch on the fake API, clock and disk; returns the list its run reports go to."""
    world.box.keychain.items.append((SERVICE, CLUB, PASSWORD))
    monkeypatch.setattr(world.fetch, "utc_now", world.clock.now)
    real_run = world.fetch.run
    reports_seen: list[Any] = []

    def offline_run(races: pd.DataFrame, **kwargs: Any) -> Any:
        kwargs.setdefault("transport", httpx.MockTransport(world.server.handler))
        kwargs.setdefault("now", world.clock.now)
        kwargs.setdefault("sleep", world.clock.sleep)
        kwargs.setdefault("clock", world.clock.monotonic)
        kwargs.setdefault("free_bytes", lambda path: PLENTY)
        report = real_run(races, **kwargs)
        reports_seen.append(report)
        return report

    monkeypatch.setattr(world.fetch, "run", offline_run)
    return reports_seen


# (race_id, post, jravan status): 13 abandoned races (Kyoto's 12 of 2025-02-08, rerun 02-10 as
# races of their own, and one of 2021), 15 listed (run, null and scheduled alike)
ABANDONED_TABLE: list[tuple[str, str, str | None]] = [
    ("jra:2021-10-09:TOK:05", "12:20", "abandoned"),
    ("jra:2021-10-09:TOK:06", "12:50", None),
    ("jra:2021-10-10:HSN:01", "10:05", "scheduled"),
    *((r, "10:00", "abandoned") for r in KYO_ABANDONED),
    ("jra:2025-02-09:TOK:01", "10:05", "run"),
    *((r, "10:00", "run") for r in KYO_RERUN),
]
ABANDONED_IDS = [r for r, _, s in ABANDONED_TABLE if s == "abandoned"]
LISTED_IDS = [r for r, _, s in ABANDONED_TABLE if s != "abandoned"]


def test_the_race_list_leaves_out_abandoned_races_unless_asked(world: World) -> None:
    write_races_status(world.data, ABANDONED_TABLE)
    now = lambda: jst(2026, 12, 5, 10, 0)  # noqa: E731

    assert "status" in world.fetch.RACE_COLUMNS
    listed = world.fetch.race_list(now=now)
    assert sorted(str(r) for r in listed["race_id"]) == sorted(LISTED_IDS)

    everything = world.fetch.race_list(now=now, include_abandoned=True)
    assert sorted(str(r) for r in everything["race_id"]) == sorted(r for r, _, _ in ABANDONED_TABLE)
    marked = {str(r) for r, s in zip(everything["race_id"], everything["status"], strict=True)
              if s == "abandoned"}  # fmt: skip
    assert marked == set(ABANDONED_IDS)

    since = date(2025, 1, 1)
    narrowed = world.fetch.race_list(start=since, now=now)
    assert sorted(str(r) for r in narrowed["race_id"]) == sorted(
        r for r in LISTED_IDS if day_of(r) >= since
    )
    narrowed_all = world.fetch.race_list(start=since, now=now, include_abandoned=True)
    assert sum(1 for s in narrowed_all["status"] if s == "abandoned") == len(KYO_ABANDONED)


ABANDONED_RUN_CASES = {
    "kyoto's abandoned day and its rerun": (
        {**{r: "abandoned" for r in KYO_ABANDONED}, **{r: "run" for r in KYO_RERUN[:3]}},
        12,
    ),
    "one abandoned race among others": (
        {R1: "run", R2: "abandoned", R3: None, "jra:2021-10-10:HSN:06": "scheduled"},
        1,
    ),
}


@pytest.mark.parametrize("case", list(ABANDONED_RUN_CASES))
def test_an_abandoned_race_is_never_requested_and_is_counted_in_the_run_report(
    world: World, case: str
) -> None:
    states, n_abandoned = ABANDONED_RUN_CASES[case]
    races = status_frame(states)
    abandoned = [r for r, s in states.items() if s == "abandoned"]
    listed = [r for r, s in states.items() if s != "abandoned"]
    kinds = ["TAN", "WAKU"]

    report = world.run(races, kinds=kinds)
    assert report.stopped is None, report.stopped
    assert Counter(world.server.keys()) == Counter({(r, k): 1 for r in listed for k in kinds})
    assert report.abandoned == n_abandoned == len(abandoned)
    assert not [r for r in abandoned for k in PULLED if world.cache(r, k).exists()]
    assert not failure_lines(world), "an abandoned race is not a failure"

    first = len(world.server.hits)
    again = world.run(races, kinds=kinds, retry_permanent=True)
    assert world.server.hits[first:] == [], "an abandoned race was asked for on a retry run"
    assert again.abandoned == n_abandoned


def test_teamnave_fetch_never_requests_an_abandoned_race_and_reports_the_count(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horsetrack.cli import app

    write_races_status(world.data, ABANDONED_TABLE)
    seen = offline_cli(world, monkeypatch)
    runner = CliRunner()

    result = runner.invoke(app, ["japan", "teamnave", "fetch", "--start", "2021-01-01",
                                 "--kinds", "TAN"])  # fmt: skip
    assert result.exit_code == 0, plain(result.output)
    assert Counter(world.server.keys()) == Counter({(r, "TAN"): 1 for r in LISTED_IDS})
    assert seen[-1].abandoned == len(ABANDONED_IDS) == 13

    result = runner.invoke(app, ["japan", "teamnave", "fetch", "--start", "2025-01-01",
                                 "--kinds", "TAN", "--retry-permanent"])  # fmt: skip
    assert result.exit_code == 0, plain(result.output)
    assert len(world.server.hits) == len(LISTED_IDS), "nothing new to ask for"
    assert seen[-1].abandoned == len(KYO_ABANDONED) == 12


def test_twelve_no_race_replies_in_a_row_never_stop_the_run_and_are_not_asked_again(
    world: World,
) -> None:
    """Kyoto's abandoned day, listed as run (the table not yet saying so): every race answers
    ret -100 in TAN and FUKU, twelve in a row per kind; the rerun's races answer as usual."""
    ids = [*KYO_ABANDONED, *KYO_RERUN[:2]]
    races = races_frame(ids)
    kinds = ["TAN", "FUKU"]
    dead = [(r, k) for k in kinds for r in KYO_ABANDONED]
    for i, key in enumerate(dead):
        world.server.queued[key] = [NO_RACE_SHAPES[i % 2]]
    stubborn = (KYO_ABANDONED[0], "TAN")
    world.server.queued[stubborn] = [NO_RACE, NO_RACE]  # -100 again on the retry run

    report = world.run(races, kinds=kinds)
    assert report.stopped is None, report.stopped
    assert Counter(world.server.keys()) == Counter({(r, k): 1 for r in ids for k in kinds})
    assert report.no_race == len(dead) == 24
    assert report.failed == 0, "a no-race reply is not a failed pull"
    assert report.pulled == 4
    assert not [key for key in dead if world.cache(*key).exists()], "a -100 reply was cached"
    lines = failure_lines(world)
    assert Counter(line_key(line) for line in lines) == Counter(
        {failure_key(*key): 1 for key in dead}
    )
    assert all(line.get("permanent") is True and line.get("ret") == -100 for line in lines)
    assert state_counts(world, races)[("TAN", 2025)] == counted(pulled=2, no_race=12)

    first = len(world.server.hits)
    second = world.run(races, kinds=kinds)
    assert second.stopped is None
    assert world.server.hits[first:] == [], "a permanent no-race was asked for again"
    assert len(failure_lines(world)) == len(dead), "a permanent no-race is recorded once"

    first = len(world.server.hits)
    retried = world.run(races, kinds=kinds, retry_permanent=True)
    assert retried.stopped is None
    assert Counter(world.server.keys(world.server.hits[first:])) == Counter(
        {key: 1 for key in dead}
    )
    assert retried.no_race == 1
    after = state_counts(world, races)
    assert after[("TAN", 2025)] == counted(pulled=13, no_race=1)
    assert after[("FUKU", 2025)] == counted(pulled=14)
    assert not world.cache(*stubborn).exists()


OTHER_ERRORS = {
    "ret -991": ERROR_BODY,
    "no ret": BAD_PARAMS,
    "ret -1 with results": b'{"results": {}, "ret": -1, "msg": "synthetic refusal 4Q"}',
    "ret -101": b'{"ret": -101, "msg": "Parameters error."}',
    "ret '-100' as text": b'{"ret": "-100", "msg": "Parameters error."}',
}


@pytest.mark.parametrize("case", list(OTHER_ERRORS))
def test_the_error_streak_still_trips_on_other_errors_after_no_race_replies(
    world: World, case: str
) -> None:
    """Twelve -100 replies, then five other failures in a row: the run stops on the fifth, and
    those five (not the twelve) are asked for again by the next run."""
    ids = [jra(date(2021, 10, 9), "TOK", n) for n in range(1, 13)]
    ids += [jra(date(2021, 10, 10), "HSN", n) for n in range(1, 9)]
    races = races_frame(ids)
    dead, failing, untouched = ids[:12], ids[12:17], ids[17:]
    for race_id in dead:
        world.server.queued[(race_id, "TAN")] = [NO_RACE]
    for race_id in failing:
        world.server.queued[(race_id, "TAN")] = [OTHER_ERRORS[case]]

    report = world.run(races, kinds=["TAN"])
    assert report.stopped, "five failures in a row should stop the run"
    assert world.server.keys() == [(r, "TAN") for r in [*dead, *failing]]
    assert report.no_race == 12 and report.failed == 5
    permanent = {line_key(line) for line in failure_lines(world) if line.get("permanent")}
    assert permanent == {failure_key(r, "TAN") for r in dead}

    first = len(world.server.hits)
    world.run(races, kinds=["TAN"])
    assert world.server.keys(world.server.hits[first:]) == [
        (r, "TAN") for r in [*failing, *untouched]
    ]
    counts = state_counts(world, races)[("TAN", 2021)]
    assert counts == counted(pulled=8, no_race=12)


def test_teamnave_fetch_retry_permanent_asks_for_a_no_race_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horsetrack.cli import app

    ids = [R1, R2, "jra:2021-10-09:TOK:03"]
    write_races_status(world.data, [(r, "15:40", "run") for r in ids])
    seen = offline_cli(world, monkeypatch)
    world.server.queued[(R2, "TAN")] = [NO_RACE]
    runner = CliRunner()
    argv = ["japan", "teamnave", "fetch", "--start", "2021-10-01", "--kinds", "TAN"]

    result = runner.invoke(app, argv)
    assert result.exit_code == 0, plain(result.output)
    assert sorted(world.server.keys()) == sorted((r, "TAN") for r in ids)
    assert seen[-1].no_race == 1

    first = len(world.server.hits)
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, plain(result.output)
    assert world.server.hits[first:] == [], "the no-race was asked for without --retry-permanent"

    first = len(world.server.hits)
    result = runner.invoke(app, [*argv, "--retry-permanent"])
    assert result.exit_code == 0, plain(result.output)
    assert world.server.keys(world.server.hits[first:]) == [(R2, "TAN")]
    assert world.cache(R2, "TAN").is_file()


# One scenario for status and coverage: 2022-07-31 is a vendor final-only day.
SEP_PULLED_GAP = "jra:2022-07-31:SAP:01"  # a TAN reply on a final-only day: pulled, final_only
SEP_ABANDONED_GAP = "jra:2022-07-31:SAP:02"  # abandoned on that day: abandoned, never a gap
SEP_NO_RACE = "jra:2022-08-06:NII:01"  # TAN -100: no_race
SEP_FAILED = "jra:2022-08-06:NII:02"  # TAN -991: failed
SEP_ABANDONED = "jra:2022-08-06:NII:03"
SEP_PENDING = "jra:2022-08-07:NII:01"  # never asked
SEP_ABANDONED_23 = "jra:2023-05-07:TOK:01"  # on a final-only day too
SEP_NO_RACE_23 = ["jra:2023-05-13:TOK:02", "jra:2023-05-13:TOK:03"]
SEP_STATES: dict[str, str | None] = {
    SEP_PULLED_GAP: "run",
    SEP_ABANDONED_GAP: "abandoned",
    SEP_NO_RACE: "run",
    SEP_FAILED: "run",
    SEP_ABANDONED: "abandoned",
    SEP_PENDING: "run",
    SEP_ABANDONED_23: "abandoned",
    **{r: "run" for r in SEP_NO_RACE_23},
}
# by hand, (kind, year) -> counts, for TAN and for every other pulled kind (nothing asked)
SEP_WANT = {
    ("TAN", 2022): counted(pulled=1, failed=1, pending=1, abandoned=2, no_race=1),
    ("TAN", 2023): counted(abandoned=1, no_race=2),
    ("other", 2022): counted(pending=4, abandoned=2),
    ("other", 2023): counted(pending=2, abandoned=1),
}


def put_separation(world: World) -> pd.DataFrame:
    write_races_status(world.data, [(r, "15:40", s) for r, s in SEP_STATES.items()])
    world.put(SEP_PULLED_GAP, "TAN", reply("TAN", [("LAST-ODDS", {"01": "2.2"})]))
    for race_id in (SEP_NO_RACE, *SEP_NO_RACE_23):
        world.server.queued[(race_id, "TAN")] = [NO_RACE]
    world.server.queued[(SEP_FAILED, "TAN")] = [ERROR_BODY]
    report = world.run(races_frame([SEP_NO_RACE, SEP_FAILED, *SEP_NO_RACE_23]), kinds=["TAN"])
    assert report.stopped is None, report.stopped
    return status_frame(SEP_STATES)


def assert_separated(got: dict[tuple[str, int], dict[str, int]]) -> None:
    for kind in PULLED:
        for year in (2022, 2023):
            want = SEP_WANT[(kind if kind == "TAN" else "other", year)]
            assert got[(kind, year)] == want, (kind, year, got[(kind, year)])


def test_status_shows_abandoned_and_no_race_apart_from_failed_and_pending(world: World) -> None:
    races = put_separation(world)
    assert_separated(state_counts(world, races))


def test_teamnave_status_shows_abandoned_and_no_race_apart_from_failed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horsetrack.cli import app

    put_separation(world)
    monkeypatch.setattr(world.fetch, "utc_now", world.clock.now)
    result = CliRunner().invoke(app, ["japan", "teamnave", "status", "--start", "2022-01-01"])
    assert result.exit_code == 0, plain(result.output)
    lines = [line.split() for line in plain(result.output).splitlines() if line.strip()]
    head = lines[0]
    got = {}
    for cells in lines[1:]:
        row = dict(zip(head, cells, strict=True))
        got[(row["kind"], int(row["year"]))] = {n: int(row[n]) for n in STATE_NAMES}
    assert_separated(got)


def markdown_rows(text: str) -> list[dict[str, str]]:
    """The rows of the report's `| kind | year | ...` table."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        head = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and head[:2] == ["kind", "year"]:
            rows = []
            for body in lines[i + 2 :]:
                if not body.startswith("|"):
                    break
                cells = [c.strip() for c in body.strip().strip("|").split("|")]
                rows.append(dict(zip(head, cells, strict=True)))
            return rows
    raise AssertionError("no | kind | year | table in the report")


def test_teamnave_coverage_shows_abandoned_and_no_race_apart_from_gaps_and_failed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horsetrack.cli import app

    tables, coverage = world.load("tables"), world.load("coverage")
    races = put_separation(world)
    tables.build()
    monkeypatch.setattr(world.fetch, "utc_now", world.clock.now)

    result = CliRunner().invoke(app, ["japan", "teamnave", "coverage", "--start", "2022-01-01"])
    assert result.exit_code == 0, plain(result.output)
    written = sorted((world.data / "reports").rglob("teamnave-coverage.md"))
    assert len(written) == 1, written
    got = {}
    for row in markdown_rows(written[0].read_text(encoding="utf-8")):
        got[(row["kind"], int(row["year"]))] = {n: int(row[n]) for n in STATE_NAMES}
    assert_separated(got)

    shares = {int(r["year"]): r for r in records(coverage.board_shares(races))}
    assert int(shares[2022]["final_only"]) == 1, "only the pulled race is in the vendor gap"
    assert int(shares[2022]["races"]) == 0
    assert 2023 not in shares or int(shares[2023]["final_only"]) == 0
