"""`horsetrack japan jrdb backfill` (ticket #923): JRDB's member files from 1999, a year pack where
JRDB serves one, else each race day's day file, fetched under the rules of `jrdb fetch` (#718).

Everything here is offline and synthetic, on the fakes of test_jrdb_fetch.py (the member site
behind httpx.MockTransport wired in through `Fetcher.__init__`, the fake `security`, one fake
clock), extended with year packs. The race days are a made-up jravan `meetings` table under a tmp
data dir, and the holdout is a stand-in (its definition patched), never the committed seed. No JRDB
byte, record or value is in this file; every account and password is made up.

Contract pinned here (the orchestrator's rulings on #923; the coder follows them).
Module      `horsetrack.countries.japan.jrdb.backfill`, registered as `jrdb.command("backfill")`;
            its seam `_utc_now()`, looked up at call time (fetch.py's is patched too).
CLI         `horsetrack japan jrdb backfill --families X,Y [--from YYYY] [--to YYYY-MM-DD]
            [--dry-run] [--retry-missing]`. --families is required: fetch.ZIP_FAMILIES plus JOA,
            OZ, OW, OU, OT, HJC; an unknown code (an lzh family too) exits 2, nothing sent or
            written. --from: a year, default 1999. --to: default today in Asia/Tokyo.
Plan        per family and year: the year pack /member/datazip/<Fam>/<FAM>_<YYYY>.zip when the
            whole year is inside [Jan 1 of --from, --to], the year is before the current Tokyo
            year, no race day of it is a holdout day and the pack is not recorded missing; else
            fetch.py's day file of every race day of the jravan `meetings` table (race_date) inside
            the range that is not a holdout day. A held pack covers its year. Packs first, then day
            files; the dry run lists that plan (each file's URL path), sends and writes nothing, and
            still resolves the login; a real run requests exactly it, in that order.
Missing     a pack answering 404/410 is recorded in "missing" and its year's day files are asked
            for after the planned items, in the same run. Anything recorded missing is asked for
            again only with --retry-missing (no recheck interval).
Storage     a pack is raw/jrdb/<FAM>/<FAM>_<YYYY>.zip as served, its .txt members unpacked beside
            it as fetch.py does for a day file, and a "files" entry with the same six keys.
Rules       fetch.py's: held files never requested; the stop rule (exit 1, one request, an ERROR
            line without the body, nothing of that file stored, earlier files kept); closed hours
            Sat/Sun 08:00-19:00 JST (a run starting then sends nothing and exits 0, a run reaching
            them stops before its next request); the login from HORSETRACK_JRDB_ACCOUNT and the
            keychain only, never in argv, output, logs or files.

Every expected value (URL paths, years, days, bytes) is worked out here from these rules and the
made-up calendar below, never by calling the code under test.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.eval import holdout
from horsetrack.core.ingest.fetcher import Fetcher
from horsetrack.core.store import schemas
from horsetrack.core.store import tables as store_tables
from horsetrack.countries.japan.jrdb import tables

# isort: split
# (its own block: the sibling test module whose offline JRDB world is reused)
import test_jrdb_fetch as jf

BACKFILL = "horsetrack.countries.japan.jrdb.backfill"
FETCH = "horsetrack.countries.japan.jrdb.fetch"
TOKYO = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 12, 2, 10, 0, tzinfo=TOKYO)  # a Wednesday: JRDB open
TODAY = NOW.date()
NEW_YEAR = datetime(2027, 1, 1, 1, 0, tzinfo=TOKYO)  # still 2026-12-31 in UTC
NEW_FAMILIES = ("JOA", "OZ", "OW", "OU", "OT", "HJC")
KNOWN_FAMILIES = ("BAC", "KAB", "KYI", "CYB", "CHA", "KKA", "UKC", "TYB", "SED", "SKB")
ENTRY_KEYS = {"file", "url_path", "size", "sha256", "fetched_utc", "published_utc"}
STAND_IN_SEED = "stand-in-seed:japan"

# ---------------------------------------------------------------- the made-up race calendar

# One race day a year from 1998 to 2022, then a few a year with several venues each (one day
# file per race day, whatever the venues), and two days after TODAY (past the default --to).
_VENUES = ("TOK", "NAK", "KYO", "HAN", "SAP")
_ONE_A_YEAR = {date(y, 4, 6 + y % 20): (_VENUES[y % 5],) for y in range(1998, 2023)}
MEETINGS: dict[date, tuple[str, ...]] = {
    **_ONE_A_YEAR,
    date(2023, 1, 5): ("NAK", "KYO"),
    date(2023, 12, 28): ("NAK", "HAN"),
    date(2024, 1, 6): ("NAK", "KYO"),
    date(2024, 6, 2): ("TOK", "KYO", "HAK"),
    date(2024, 12, 28): ("NAK", "HAN"),
    date(2025, 1, 5): ("NAK", "KYO"),
    date(2025, 6, 29): ("TOK", "HAN", "FUK"),
    date(2025, 7, 5): ("FUK", "HAK"),
    date(2025, 12, 28): ("NAK", "HAN"),
    date(2026, 1, 4): ("NAK", "KYO"),
    date(2026, 3, 8): ("NAK", "HAN", "CHU"),
    date(2026, 6, 28): ("TOK", "HAN"),
    date(2026, 11, 29): ("TOK", "KYO"),
    date(2026, 12, 5): ("NAK", "CHU", "HAN"),
    date(2026, 12, 6): ("NAK", "CHU"),
}  # fmt: skip
DAYS_2026_TO_TODAY = [date(2026, 1, 4), date(2026, 3, 8), date(2026, 6, 28), date(2026, 11, 29)]


def write_meetings() -> Path:
    """The jravan store's meetings.parquet, in the store's columns and types, sorted."""
    spec = schemas.TABLES["meetings"]
    rows = [
        {"jurisdiction": "jra", "meeting_id": f"jra:{day.isoformat()}:{venue}", "race_date": day,
         "venue": venue, "status": "run"}
        for day in sorted(MEETINGS)
        for venue in sorted(MEETINGS[day])
    ]  # fmt: skip
    schema = pa.schema([(c, store_tables.ARROW_TYPES[k]) for c, k in spec.columns.items()])
    columns = {c: [r.get(c) for r in rows] for c in spec.columns}
    path = paths.processed_dir("jravan") / "meetings.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=schema), path)
    return path


# ---------------------------------------------------------------- names


def pack_path(family: str, year: int) -> str:
    return f"/member/datazip/{family.capitalize()}/{family}_{year}.zip"


def pack_file(family: str, year: int) -> str:
    return f"{family}/{family}_{year}.zip"


day_path = jf.zip_path  # /member/datazip/<Fam>/<yyyy>/<FAM><yymmdd>.zip

_LISTED = re.compile(r"/member/datazip/[A-Za-z]+/(?:[0-9]{4}/[A-Z]+[0-9]{6}|[A-Z]+_[0-9]{4})\.zip")
_PACK_URL = re.compile(r"/member/datazip/([A-Z][a-z]+)/([A-Z]+)_([0-9]{4})\.zip")


def listed(output: str) -> list[str]:
    """Every pack or day-file URL path in `output`, once, in the order first shown."""
    return list(dict.fromkeys(_LISTED.findall(output)))


# ---------------------------------------------------------------- the world


class PackSite(jf.FakeJrdb):
    """test_jrdb_fetch's member site, serving year packs too: a published pack, or with
    `publish_packs` (and `publish_all`) any pack URL of the pinned shape. `slow` adds fake seconds
    to the transfer of the n-th request."""

    def __init__(self, clock: jf.FakeClock) -> None:
        super().__init__(clock)
        self.publish_packs = False
        self.slow: dict[int, float] = {}

    def publish_pack(
        self,
        family: str,
        year: int,
        *,
        members: dict[str, bytes] | None = None,
        last_modified: datetime | None = None,
    ) -> jf.Delivery:
        if members is None:  # one made-up member per race day of the year
            days = [d for d in sorted(MEETINGS) if d.year == year] or [date(year, 1, 5)]
            members = {
                f"{jf.stem(family, d)}.txt": jf.member_bytes(f"pack:{jf.stem(family, d)}")
                for d in days
            }
        path = pack_path(family, year)
        found = jf.Delivery(family, date(year, 1, 1), path, pack_file(family, year),
                            jf.zip_bytes(members), members, last_modified)  # fmt: skip
        self.deliveries[path] = found
        return found

    def _generated(self, path: str) -> jf.Delivery | None:
        if match := _PACK_URL.fullmatch(path):
            folder, family, year = match.groups()
            if self.publish_packs and folder == family.capitalize():
                return self.publish_pack(family, int(year))
            return None
        return super()._generated(path)

    def handler(self, request: httpx.Request) -> httpx.Response:
        try:
            return super().handler(request)
        finally:
            self.clock.advance(self.slow.get(len(self.hits), 0.0))


@dataclass
class World(jf.World):
    holdout_days: set[date] = field(default_factory=set)  # the stand-in holdout

    def backfill(self, *args: str) -> Result:
        return CliRunner().invoke(app, ["japan", "jrdb", "backfill", *args])

    def sent(self) -> list[str]:
        """The URL paths requested on jrdb.com, in order."""
        return [h.path for h in self.site.hits if h.host == jf.HOST]

    def publish_everything(self) -> None:
        self.site.publish_all = True
        self.site.publish_packs = True

    def write_manifest(self, manifest: dict[str, Any]) -> bytes:
        """Written in a layout no rewrite reproduces (indent 3, a trailing newline), so a run that
        rewrites the manifest unchanged still changes its bytes."""
        self.raw.mkdir(parents=True, exist_ok=True)
        body = (json.dumps(manifest, indent=3) + "\n").encode("utf-8")
        self.manifest_path.write_bytes(body)
        return body


@pytest.fixture
def world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> World:
    backfill = importlib.import_module(BACKFILL)  # red until #923 lands: the module does not exist
    fetch = importlib.import_module(FETCH)

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)  # never the real .env
    data = tmp_path / "data"
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data))
    monkeypatch.setenv("HORSETRACK_USER_AGENT", jf.USER_AGENT)
    monkeypatch.setenv(jf.ACCOUNT_VAR, jf.ENV.user)  # ENV's password is in the fake keychain
    for name, value in jf.DECOY_ENV.items():
        monkeypatch.setenv(name, value)

    clock = jf.FakeClock(NOW.astimezone(timezone.utc))
    monkeypatch.setattr(backfill, "_utc_now", clock.utc_now)  # raising=True: the seam must exist
    monkeypatch.setattr(fetch, "_utc_now", clock.utc_now)
    monkeypatch.setattr(time, "sleep", jf._real_sleep_forbidden)

    site = PackSite(clock)
    original = Fetcher.__init__

    def offline_init(self: Fetcher, *args: Any, **kwargs: Any) -> None:
        kwargs.update(
            transport=httpx.MockTransport(site.handler), sleep=clock.sleep, clock=clock.monotonic
        )
        original(self, *args, **kwargs)

    monkeypatch.setattr(Fetcher, "__init__", offline_init)

    keychain = jf.FakeKeychain()
    keychain.items = jf.keychain_items(jf.ENV)
    monkeypatch.setattr(subprocess, "Popen", keychain.popen(subprocess.Popen))
    shim = tmp_path / "bin"  # a `security` on PATH that never reads a keychain
    shim.mkdir()
    (shim / "security").write_text(
        "#!/bin/sh\necho 'stub security: Popen was bypassed' >&2\nexit 97\n"
    )
    (shim / "security").chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ.get('PATH', '')}")
    for target, attr in (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    ):
        monkeypatch.setattr(target, attr, jf._network_forbidden)

    # The stand-in holdout: exactly `held` are Japan's holdout days, whoever asks
    # `is_holdout_day` (or `development_filter`), however it was imported.
    held: set[date] = set()
    monkeypatch.setattr(
        holdout,
        "_load_definition",
        lambda countries_dir, country: (date(1900, 1, 1), f"stand-in-seed:{country}", TOKYO),
    )
    monkeypatch.setattr(
        holdout,
        "_is_holdout_day",
        lambda seed, day: seed == STAND_IN_SEED and date.fromisoformat(day) in held,
    )

    caplog.set_level(logging.DEBUG)
    for name in ("httpx", "httpcore", "horsetrack"):
        caplog.set_level(logging.DEBUG, logger=name)
    write_meetings()
    return World(tmp_path, root, data, clock, site, keychain, caplog, monkeypatch, held)


def assert_gaps_and_agent(world: World) -> None:
    hits = world.site.hits
    gaps = [hits[i + 1].mono - hits[i].mono for i in range(len(hits) - 1)]
    assert not gaps or min(gaps) >= jf.MIN_GAP_S - 1e-6, gaps
    assert {h.user_agent for h in hits} <= {jf.USER_AGENT}
    assert {(h.scheme, h.host) for h in hits} <= {("https", jf.HOST)}


# ---------------------------------------------------------------- the plan


DRY_RUNS = [
    # (families, arguments, clock, years served as packs, race days served as day files)
    pytest.param(("JOA", "OZ"), ["--from", "2024"], NOW, [2024, 2025], DAYS_2026_TO_TODAY,
                 id="from 2024: packs of past years, then this year's days up to today"),
    pytest.param(("OW",), ["--from", "2024", "--to", "2025-06-29"], NOW, [2024],
                 [date(2025, 1, 5), date(2025, 6, 29)],
                 id="--to inside 2025: 2025 as day files up to --to, inclusive"),
    pytest.param(("HJC", "OT"), ["--from", "2023", "--to", "2025-12-31"], NOW, [2023, 2024, 2025],
                 [], id="--to the last day of 2025: packs only"),
    pytest.param(("OU",), ["--to", "2026-03-08"], NOW, list(range(1999, 2026)),
                 [date(2026, 1, 4), date(2026, 3, 8)], id="--from defaults to 1999"),
    pytest.param(("KYI", "SED"), ["--from", "2026"], NOW, [], DAYS_2026_TO_TODAY,
                 id="fetch families, the current year: day files only"),
    pytest.param(("OT",), ["--from", "2026"], NEW_YEAR, [2026], [],
                 id="01:00 JST on New Year's Day: 2026 is a past year in Tokyo"),
]  # fmt: skip


@pytest.mark.parametrize(("families", "args", "now", "pack_years", "days"), DRY_RUNS)
def test_dry_run_lists_year_packs_then_day_files_and_sends_nothing(
    world: World,
    families: tuple[str, ...],
    args: list[str],
    now: datetime,
    pack_years: list[int],
    days: list[date],
) -> None:
    world.clock.set_utc(now.astimezone(timezone.utc))
    world.publish_everything()
    world.write_manifest({"files": [], "missing": [], "note": {"kept": True}})
    before = jf.tree(world.data)
    packs = [pack_path(f, y) for f in families for y in pack_years]
    day_files = [day_path(f, d) for f in families for d in days]

    dry = world.backfill("--dry-run", "--families", ",".join(families), *args)

    assert dry.exit_code == 0, dry.output
    shown = listed(dry.output)
    assert sorted(shown) == sorted(packs + day_files), dry.output
    assert set(shown[: len(packs)]) == set(packs), "the year packs are listed before the day files"
    assert world.site.hits == []
    assert jf.tree(world.data) == before

    real = world.backfill("--families", ",".join(families), *args)

    assert real.exit_code == 0, real.output
    assert world.sent() == shown, "a real run requests the dry run's plan, in its order"
    assert_gaps_and_agent(world)
    files = world.manifest()["files"]
    assert sorted(e["url_path"] for e in files) == sorted(shown)
    jf.assert_entries_match_disk(world, files)
    jf.assert_no_leak(world, dry, real)


@pytest.mark.parametrize("lacking", ["the account", "the keychain item"])
def test_a_dry_run_still_resolves_the_login(world: World, lacking: str) -> None:
    if lacking == "the account":
        world.set_env({jf.ACCOUNT_VAR: None})
    else:  # the right password, but under another service only
        world.keychain.items = [("jrdb-decoy", jf.ENV.user, jf.ENV.password)]
    world.publish_everything()
    before = jf.tree(world.data)

    result = world.backfill("--dry-run", "--families", "JOA", "--from", "2024")

    assert result.exit_code != 0, result.output
    assert world.site.hits == []
    assert jf.tree(world.data) == before
    jf.assert_no_leak(world, result)


# ---------------------------------------------------------------- held files


@pytest.mark.parametrize("held_by", ["an earlier run", "a manifest entry", "the file on disk"])
def test_held_files_are_never_requested(world: World, held_by: str) -> None:
    world.publish_everything()
    # The run's plan: the 2024 packs of JOA and OT, then both families' day files of 2025-01-05
    # and 2025-06-29 (2025 is not whole inside --to). Held: JOA's 2024 and 2025 packs (the 2025
    # one covers JOA's 2025 days) and OT's day file of 2025-06-29.
    args = ["--families", "JOA,OT", "--from", "2024", "--to", "2025-06-29"]
    joa_packs = [world.site.publish_pack("JOA", y) for y in (2024, 2025)]
    ot_day = world.site.publish("OT", date(2025, 6, 29))
    covered = [day_path("JOA", date(2025, 1, 5)), day_path("JOA", date(2025, 6, 29))]
    on_disk: dict[str, bytes] = {}
    old_files: list[dict[str, Any]] = []
    if held_by == "an earlier run":
        wide = world.backfill("--families", "JOA", "--from", "2024", "--to", "2025-12-31")
        assert wide.exit_code == 0, wide.output
        assert sorted(world.sent()) == sorted(d.url_path for d in joa_packs)
        ot_days = world.backfill("--families", "OT", "--from", "2025", "--to", "2025-06-29")
        assert ot_days.exit_code == 0, ot_days.output
        expected = [pack_path("OT", 2024)]  # OT's 2025-01-05 came in the earlier run too
        old_files = world.manifest()["files"]
        on_disk = {e["file"]: (world.raw / e["file"]).read_bytes() for e in old_files}
    else:
        expected = [pack_path("OT", 2024), day_path("OT", date(2025, 1, 5))]
        for delivery in (*joa_packs, ot_day):
            if held_by == "a manifest entry":  # the entry alone: the archive is not on disk
                old_files.append({"file": delivery.file, "url_path": delivery.url_path,
                                  "size": len(delivery.body), "sha256": delivery.sha256,
                                  "fetched_utc": "2026-11-20T10:00:00+00:00",
                                  "published_utc": None})  # fmt: skip
            else:
                path = world.raw / delivery.file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(delivery.body)
                on_disk[delivery.file] = delivery.body
        if old_files:
            world.write_manifest({"files": old_files, "missing": []})
    held = {d.url_path for d in (*joa_packs, ot_day)}
    n = len(world.site.hits)

    result = world.backfill(*args)

    assert result.exit_code == 0, result.output
    sent = world.sent()[n:]
    assert not held & set(sent), "a held file was requested again"
    assert not set(covered) & set(sent), "a day file of a year whose pack is held was requested"
    assert sorted(sent) == sorted(expected)
    files = world.manifest()["files"]
    assert files[: len(old_files)] == old_files  # kept, in order, ahead of the new ones
    assert sorted(e["url_path"] for e in files[len(old_files) :]) == sorted(expected)
    assert {p: (world.raw / p).read_bytes() for p in on_disk} == on_disk  # not rewritten
    if held_by == "a manifest entry":
        assert not (world.raw / pack_file("JOA", 2025)).exists()

    again = world.backfill(*args)

    assert again.exit_code == 0, again.output
    assert world.sent()[n + len(sent) :] == [], "a file fetched by the last run was requested again"
    jf.assert_no_leak(world, result, again)


# ---------------------------------------------------------------- holdout days (D14)


def test_holdout_days_are_never_requested(world: World) -> None:
    world.holdout_days.update({date(2024, 6, 2), date(2026, 3, 8)})
    world.publish_everything()
    args = ["--families", "JOA,OW", "--from", "2023"]
    # 2023 and 2025 hold no holdout day: packs. 2024 holds one: its other days as day files, and
    # no 2024 pack (it would carry the holdout day). 2026, the current year: day files but 03-08.
    dev_days = [date(2024, 1, 6), date(2024, 12, 28), date(2026, 1, 4), date(2026, 6, 28),
                date(2026, 11, 29)]  # fmt: skip
    expected = [pack_path(f, y) for f in ("JOA", "OW") for y in (2023, 2025)]
    expected += [day_path(f, d) for f in ("JOA", "OW") for d in dev_days]

    dry = world.backfill("--dry-run", *args)
    real = world.backfill(*args)

    assert dry.exit_code == 0, dry.output
    assert real.exit_code == 0, real.output
    assert sorted(listed(dry.output)) == sorted(expected), dry.output
    sent = world.sent()
    assert sorted(sent) == sorted(expected)
    for family in ("JOA", "OW"):
        assert pack_path(family, 2024) not in sent
        for day in sorted(world.holdout_days):
            assert day_path(family, day) not in sent
            assert not (world.raw / family / f"{jf.stem(family, day)}.txt").exists()
    held_stems = {f"{day:%y%m%d}" for day in world.holdout_days}
    assert not [p for p in sent if any(s in p for s in held_stems)], sent


# ---------------------------------------------------------------- stops


def stop_answer(world: World, answer: Any, delivery: jf.Delivery) -> jf.Answer:
    if answer == "cut":
        return jf.cut_body(delivery.body)
    if answer == "redirect":
        world.site.foreign[delivery.url_path] = delivery.body
        return jf.redirect_to(f"https://{jf.FOREIGN_HOST}{delivery.url_path}")
    return answer


@pytest.mark.parametrize(
    "answer", [*jf.STOPS, pytest.param("redirect", id="a redirect off jrdb.com")]
)
def test_a_refusal_stops_the_run_after_one_request(world: World, answer: Any) -> None:
    world.publish_everything()  # every day file is there too: no request may reach one
    for year in (2024, 2025):  # the plan: these two packs, whichever comes first
        delivery = world.site.publish_pack("JOA", year)
        world.site.forced[delivery.url_path] = stop_answer(world, answer, delivery)

    result = world.backfill("--families", "JOA", "--from", "2024", "--to", "2025-12-31")

    assert result.exit_code == 1, result.output
    assert len(world.sent()) == 1, f"{world.sent()}: no retry, no next file"
    assert jf.error_lines(result), result.output
    assert jf.ECHO not in result.output, "the response body was echoed"
    assert jf.files_under(world.raw) <= {"manifest.json"}, "a refused or partial file was kept"
    if world.manifest_path.exists():
        assert world.manifest()["files"] == []
    jf.assert_no_leak(world, result)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(jf.status_answer(403), id="403"),
        pytest.param(jf.login_page, id="200 not a zip"),
    ],
)
def test_files_stored_before_a_stop_stay_stored_and_listed(world: World, answer: Any) -> None:
    world.publish_everything()
    packs = [world.site.publish_pack("JOA", y) for y in (2024, 2025)]
    refused = [day_path("JOA", d) for d in DAYS_2026_TO_TODAY]
    for path in refused:
        world.site.forced[path] = answer

    result = world.backfill("--families", "JOA", "--from", "2024")

    assert result.exit_code == 1, result.output
    assert jf.error_lines(result), result.output
    assert jf.ECHO not in result.output
    sent = world.sent()
    assert len(sent) == 3, sent
    assert sorted(sent[:2]) == sorted(p.url_path for p in packs)
    assert sent[2] in refused
    files = world.manifest()["files"]
    assert sorted(e["url_path"] for e in files) == sorted(p.url_path for p in packs)
    jf.assert_entries_match_disk(world, files)
    stored = {p.file for p in packs} | {f"JOA/{name}" for p in packs for name in p.members}
    assert jf.files_under(world.raw) == {"manifest.json"} | stored
    jf.assert_no_leak(world, result)


# ---------------------------------------------------------------- missing packs and files


@pytest.mark.parametrize("status", [404, 410])
def test_a_missing_year_pack_is_recorded_and_its_year_comes_as_day_files(
    world: World, status: int
) -> None:
    world.publish_everything()
    gone = pack_path("JOA", 2024)
    world.site.forced[gone] = jf.status_answer(status)
    gap = day_path("JOA", date(2024, 6, 2))  # one of that year's day files is not served either
    world.site.forced[gap] = jf.status_answer(404)
    args = ["--families", "JOA,OZ", "--from", "2024", "--to", "2025-12-31"]
    packs = [pack_path(f, y) for f in ("JOA", "OZ") for y in (2024, 2025)]
    fallback = [
        day_path("JOA", d) for d in (date(2024, 1, 6), date(2024, 6, 2), date(2024, 12, 28))
    ]

    first = world.backfill(*args)

    assert first.exit_code == 0, first.output
    sent = world.sent()
    assert sorted(sent) == sorted(packs + fallback)
    assert set(sent[: len(packs)]) == set(packs), "the fallback day files come after the plan"
    manifest = world.manifest()
    missing = {m["url_path"]: m["status"] for m in manifest["missing"]}
    assert missing == {gone: status, gap: 404}
    assert sorted(e["url_path"] for e in manifest["files"]) == sorted(
        set(packs + fallback) - {gone, gap}
    )
    jf.assert_entries_match_disk(world, manifest["files"])
    assert not (world.raw / pack_file("JOA", 2024)).exists()
    assert jf.ECHO not in first.output

    world.clock.set_utc(NOW.astimezone(timezone.utc) + timedelta(days=1))
    n = len(world.site.hits)
    later = world.backfill(*args)

    assert later.exit_code == 0, later.output
    assert world.sent()[n:] == [], "a file recorded missing was asked for again a day later"

    retry = world.backfill(*args, "--retry-missing")

    assert retry.exit_code == 0, retry.output
    assert sorted(world.sent()[n:]) == sorted([gone, gap])
    jf.assert_no_leak(world, first, later, retry)


# ---------------------------------------------------------------- closed hours


CLOSED_HOURS = [
    # (JST wall time of the start, requests expected for the two planned packs)
    pytest.param(datetime(2026, 12, 5, 8, 0, tzinfo=TOKYO), 0, id="Sat 08:00"),
    pytest.param(datetime(2026, 12, 5, 10, 0, tzinfo=TOKYO), 0, id="Sat 10:00"),
    pytest.param(datetime(2026, 12, 5, 18, 59, tzinfo=TOKYO), 0, id="Sat 18:59"),
    pytest.param(datetime(2026, 12, 6, 8, 0, tzinfo=TOKYO), 0, id="Sun 08:00"),
    pytest.param(datetime(2026, 12, 6, 15, 30, tzinfo=TOKYO), 0, id="Sun 15:30"),
    pytest.param(datetime(2026, 12, 5, 7, 59, tzinfo=TOKYO), 2, id="Sat 07:59"),
    pytest.param(datetime(2026, 12, 5, 19, 0, tzinfo=TOKYO), 2, id="Sat 19:00"),
    pytest.param(datetime(2026, 12, 4, 12, 0, tzinfo=TOKYO), 2, id="Fri 12:00"),
    pytest.param(datetime(2026, 12, 7, 10, 0, tzinfo=TOKYO), 2, id="Mon 10:00"),
]


@pytest.mark.parametrize(("local", "expected"), CLOSED_HOURS)
def test_weekend_race_hours_send_nothing(world: World, local: datetime, expected: int) -> None:
    world.clock.set_utc(local.astimezone(timezone.utc))
    world.publish_everything()
    world.write_manifest({"files": [], "missing": [], "note": {"kept": True}})
    before = jf.tree(world.data)

    result = world.backfill("--families", "JOA", "--from", "2024", "--to", "2025-12-31")

    assert result.exit_code == 0, result.output
    assert len(world.site.hits) == expected, result.output
    if expected:
        files = world.manifest()["files"]
        assert sorted(e["url_path"] for e in files) == [pack_path("JOA", y) for y in (2024, 2025)]
    else:
        assert result.output.strip(), "a run in the closed hours says why it sent nothing"
        assert jf.tree(world.data) == before  # the manifest too, byte for byte


def test_a_run_that_reaches_the_closed_hours_stops_before_its_next_request(world: World) -> None:
    window = datetime(2026, 12, 5, 8, 0, tzinfo=TOKYO)
    world.clock.set_utc((window - timedelta(minutes=2)).astimezone(timezone.utc))
    world.publish_everything()
    world.site.slow[2] = 150.0  # the second transfer ends inside the window
    planned = [pack_path(f, y) for f in ("JOA", "OZ") for y in (2024, 2025)]

    result = world.backfill("--families", "JOA,OZ", "--from", "2024", "--to", "2025-12-31")

    assert result.exit_code == 0, result.output
    sent = world.sent()
    assert len(sent) == 2, sent
    assert set(sent) <= set(planned)
    assert all(h.utc < window for h in world.site.hits)
    files = world.manifest()["files"]
    assert [e["url_path"] for e in files] == sent  # the two fetched before stay stored and listed
    jf.assert_entries_match_disk(world, files)


# ---------------------------------------------------------------- secrets


def test_the_password_never_appears_in_argv_logs_or_output(world: World) -> None:
    world.publish_everything()

    fetched = world.backfill("--families", "JOA,OZ", "--from", "2025", "--to", "2026-06-28")

    assert fetched.exit_code == 0, fetched.output
    assert len(world.sent()) == 2 + 2 * 3, world.sent()  # two 2025 packs, three 2026 days each
    assert {h.authorization for h in world.site.hits} == {jf.ENV.basic}
    assert len(world.manifest()["files"]) == len(world.site.hits)

    for year in (2024, 2025):  # a refusal whose body echoes the credentials it was sent
        world.site.forced[pack_path("OW", year)] = jf.status_answer(401)
    refused = world.backfill("--families", "OW", "--from", "2024", "--to", "2025-12-31")

    assert refused.exit_code == 1, refused.output

    dry = world.backfill("--dry-run", "--families", "HJC", "--from", "2024")

    assert dry.exit_code == 0, dry.output
    assert pack_path("HJC", 2024) in dry.output
    # No password form on any subprocess argv; no form of the login, the account included, in
    # the output, exception text, logs (DEBUG, every logger) or any file under the tmp dirs.
    jf.assert_no_leak(world, fetched, refused, dry)


# ---------------------------------------------------------------- storage


PACKS = [
    pytest.param("JOA", 2024, datetime(2025, 1, 10, 3, 4, 5, tzinfo=timezone.utc),
                 id="JOA 2024 with Last-Modified"),
    pytest.param("HJC", 2005, None, id="HJC 2005 without Last-Modified"),
]  # fmt: skip


@pytest.mark.parametrize(("family", "year", "last_modified"), PACKS)
def test_a_year_pack_is_unpacked_like_a_day_file(
    world: World, family: str, year: int, last_modified: datetime | None
) -> None:
    days = [d for d in sorted(MEETINGS) if d.year == year]
    members = {f"{jf.stem(family, d)}.txt": jf.member_bytes(f"{family}:{d}") for d in days}
    nested = f"{jf.stem(family, date(year, 12, 30))}.txt"
    members[f"sub/{nested}"] = jf.member_bytes(nested)  # a folder in the zip: unpacked by base name
    members["../../escape.txt"] = b"ESCAPE\r\n"  # climbs out: stays in the zip
    members["notes.html"] = b"<html>not a data file</html>"  # not a .txt: stays in the zip
    pack = world.site.publish_pack(family, year, members=members, last_modified=last_modified)
    unpacked = {f"{jf.stem(family, d)}.txt": members[f"{jf.stem(family, d)}.txt"] for d in days}
    unpacked[nested] = members[f"sub/{nested}"]

    result = world.backfill("--families", family, "--from", str(year), "--to", f"{year}-12-31")

    assert result.exit_code == 0, result.output
    (hit,) = world.site.hits
    assert hit.path == pack_path(family, year)
    assert (world.raw / pack_file(family, year)).read_bytes() == pack.body
    for name, data in unpacked.items():
        assert (world.raw / family / name).read_bytes() == data, f"{name} not unpacked"
    expected = {"manifest.json", pack_file(family, year)} | {f"{family}/{n}" for n in unpacked}
    assert jf.files_under(world.raw) == expected
    assert not [p for p in jf.files_under(world.tmp) if p.endswith("escape.txt")]

    (entry,) = world.manifest()["files"]
    assert set(entry) == ENTRY_KEYS
    assert entry["file"] == pack_file(family, year)
    assert entry["url_path"] == pack_path(family, year)
    assert entry["size"] == len(pack.body)
    assert entry["sha256"] == hashlib.sha256(pack.body).hexdigest()
    jf.assert_utc_near(entry["fetched_utc"], hit.utc)
    if last_modified is None:
        assert entry["published_utc"] is None
    else:
        jf.assert_utc_near(entry["published_utc"], last_modified, slack_s=0)

    collected = tables.collect([family])  # what `jrdb build` reads: each day's delivery once
    assert collected.lzh_only == []
    found = collected.deliveries[family]
    assert [d.name for d in found] == sorted(Path(n).stem for n in unpacked)
    assert {f"{d.name}.txt": d.data for d in found} == unpacked
    jf.assert_no_leak(world, result)


# ---------------------------------------------------------------- arguments


def test_every_named_family_is_accepted(world: World) -> None:
    families = (*KNOWN_FAMILIES, *NEW_FAMILIES)
    before = jf.tree(world.data)  # no manifest yet: a dry run creates none

    result = world.backfill("--dry-run", "--families", ",".join(families), "--from", "2026")

    assert result.exit_code == 0, result.output
    shown = listed(result.output)
    assert sorted(shown) == sorted(day_path(f, d) for f in families for d in DAYS_2026_TO_TODAY)
    assert world.site.hits == []
    assert jf.tree(world.data) == before


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        pytest.param(["--from", "2024"], 2, id="no --families"),
        pytest.param(["--families", "XYZ", "--from", "2024"], 2, id="an unknown family"),
        pytest.param(["--families", "JOA,XYZ", "--from", "2024"], 2, id="one unknown among known"),
        pytest.param(["--families", "SEC", "--from", "2024"], 2, id="an lzh family"),
        pytest.param(["--families", "../JOA", "--from", "2024"], 2, id="a path"),
        pytest.param(["--families", "", "--from", "2024"], 2, id="empty"),
        pytest.param(["--families", "JOA", "--from", "nineteen"], None, id="--from not a year"),
        pytest.param(["--families", "JOA", "--to", "2025-13-01"], None, id="--to no month 13"),
        pytest.param(["--families", "JOA", "--to", "29 Jun 2025"], None, id="--to not ISO"),
    ],
)
def test_bad_arguments_send_and_write_nothing(
    world: World, args: list[str], exit_code: int | None
) -> None:
    world.publish_everything()
    before = jf.tree(world.data)

    result = world.backfill(*args)

    if exit_code is None:
        assert result.exit_code != 0, result.output
    else:
        assert result.exit_code == exit_code, result.output
    assert world.site.hits == []
    assert jf.tree(world.data) == before
