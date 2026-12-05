"""`horsetrack japan jrdb backfill` (ticket #923): JRDB's member files from 1999, fetched with the
owner's login into raw/jrdb/<FAM>/ under the rules of `jrdb fetch` (#718). Spec:
docs/specs/jrdb-fetch.md, "The backfill".

Per family and year: the year pack /member/datazip/<Fam>/<FAM>_<YYYY>.zip when the whole year is
inside the range, the year is before the current Tokyo year, no day of it is a holdout day and the
pack is not recorded missing; else the day file of every race day of the jravan meetings table in
the range that is not a holdout day. A held pack covers its year. Packs first, then day files. A
pack answering 404/410 is recorded missing and its year's day files are asked for after the plan,
in the same run. A file recorded missing is asked for again only with --retry-missing. Requests,
the stop rule, the closed hours, the manifest, the unpacking and the login are fetch.py's own code.

JOA by carrier (#984): JRDB serves no JOA folder; JOA comes inside the PACI eve bundle, day files
only. For JOA the plan is the PACI day file /member/datazip/Paci/<yyyy>/PACI<yymmdd>.zip of every
race day in the range from frame.spec.FRAME_START on (whatever --from says), under the day-file
rules above, never a pack. It is stored and recorded as a day file (raw/jrdb/PACI/), and only its
JOA .txt members are unpacked, into raw/jrdb/JOA/. A held PACI zip on disk (not a holdout day) is
not asked for again: a real run unpacks its JOA members from disk before the first request.

Seam, looked up at call time: `_utc_now()`, the aware UTC now.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval import holdout
from horsetrack.core.ingest.fetcher import Fetcher, OriginAuth
from horsetrack.countries.japan.frame.spec import FRAME_START
from horsetrack.countries.japan.jrdb import fetch
from horsetrack.countries.japan.jrdb.fetch import CLOSED, ORIGIN, SOURCE, TOKYO, Item, Stop

COUNTRY = "japan"
FIRST_YEAR = 1999
NEW_FAMILIES = ("JOA", "OZ", "OW", "OU", "OT", "HJC")  # never pulled before #923
FAMILIES = (*fetch.ZIP_FAMILIES, *NEW_FAMILIES)  # the datazip shapes, JOA by carrier; no lzh family
CARRIED, CARRIER = "JOA", "PACI"  # JOA has no JRDB folder: it comes inside PACI's day files (#984)
_YEAR = re.compile(r"[0-9]{4}")
_LETTERS = re.compile(r"[A-Za-z]*")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Pack(Item):
    """One family's year pack; `day` is its 1 January. Stored, unpacked and recorded as a day
    file is (raw/jrdb/<FAM>/<FAM>_<YYYY>.zip)."""

    @property
    def name(self) -> str:
        return f"{self.family}_{self.day:%Y}"

    @property
    def url_path(self) -> str:
        return f"/member/datazip/{self.family.capitalize()}/{self.name}.zip"


class Carried(Item):
    """JOA's carrier: `Carried(CARRIER, day)`, PACI's day file, fetched, stored and recorded as a
    day file is (raw/jrdb/PACI/PACI<yymmdd>.zip), of which only JOA's .txt members are unpacked,
    into raw/jrdb/JOA/ under their base names; every other member stays in the zip."""

    @property
    def folder(self) -> str:
        return CARRIED

    def keeps(self, member: str) -> bool:
        """JOA's member: its name starts with the letters JOA and no others, in any case, as
        `tables.collect` tells a family's file (JOA251205.txt, not KYI251205JOA.txt)."""
        letters = _LETTERS.match(member)
        return letters is not None and letters[0].upper() == CARRIED


@dataclass
class Plan:
    packs: list[Pack] = field(default_factory=list)
    days: list[Item] = field(default_factory=list)
    fallback: dict[Pack, list[Item]] = field(default_factory=dict)  # a pack's year as day files
    left_out: Counter[str] = field(default_factory=Counter)  # held, missing, holdout
    unpack: list[Carried] = field(default_factory=list)  # held carriers on disk, not holdout days


def race_days() -> list[date]:
    """The distinct race days of the jravan meetings table, sorted; only its race_date column is
    read. Stop when there is no table."""
    path = paths.processed_dir("jravan") / "meetings.parquet"
    if not path.is_file():
        raise Stop(
            f"no jravan meetings table at {path}: build the jravan store first; nothing sent"
        )
    column = pq.read_table(path, columns=["race_date"]).column("race_date")
    days = {d.date() if isinstance(d, datetime) else d for d in pc.unique(column).to_pylist()}
    return sorted(d for d in days if d is not None)


def _recorded_missing(manifest: dict[str, Any]) -> set[Any]:
    """The url_paths the manifest's "missing" names."""
    return {e.get("url_path") for e in manifest["missing"] if isinstance(e, dict)}


def _clean(year: int) -> bool:
    """No day of `year`, raced or not, is a holdout day: a pack carries whatever JRDB served."""
    first = date(year, 1, 1)
    days = (first + timedelta(days=k) for k in range((date(year + 1, 1, 1) - first).days))
    return not any(holdout.is_holdout_day(COUNTRY, d) for d in days)


def _wanted(
    items: list[Item],
    manifest: dict[str, Any],
    raw: Path,
    retry_missing: bool,
    left_out: Counter[str],
) -> list[Item]:
    """`items` less holdout days, held files and (without retry_missing) files recorded missing,
    each counted in `left_out` by reason."""
    held, missing = fetch._holdings(manifest), _recorded_missing(manifest)
    keep = []
    for item in items:
        if holdout.is_holdout_day(COUNTRY, item.day):
            left_out["holdout"] += 1
        elif fetch._held(item, manifest, raw, held):
            left_out["held"] += 1
        elif not retry_missing and item.url_path in missing:
            left_out["missing"] += 1
        else:
            keep.append(item)
    return keep


def plan(
    families: list[str],
    first: int,
    last: date,
    today: date,
    days: list[date],
    manifest: dict[str, Any],
    raw: Path,
    retry_missing: bool,
) -> Plan:
    """What a run from 1 January `first` to `last` requests: packs, then day files (family by
    family, in time order), with the day files that stand in for each pack should it be missing.
    JOA's day files are PACI's, from FRAME_START on; the held ones on disk are `unpack`."""
    out = Plan()
    held, missing = fetch._holdings(manifest), _recorded_missing(manifest)
    clean: dict[int, bool] = {}
    candidates: list[Item] = []
    for family in families:
        if family == CARRIED:  # never a pack; nothing before FRAME_START is asked for
            floor = max(date(first, 1, 1), FRAME_START)
            carried = [Carried(CARRIER, d) for d in days if floor <= d <= last]
            out.unpack += [c for c in carried if (raw / c.file).exists()
                           and not holdout.is_holdout_day(COUNTRY, c.day)]  # fmt: skip
            candidates += carried
            continue
        for year in range(first, last.year + 1):
            pack = Pack(family, date(year, 1, 1))
            year_days = [Item(family, d) for d in days if d.year == year and d <= last]
            if fetch._held(pack, manifest, raw, held):
                out.left_out["held"] += 1  # a held pack covers its year
                continue
            whole = date(year, 12, 31) <= last and year < today.year
            if whole and year not in clean:
                clean[year] = _clean(year)
            if whole and clean[year]:
                if retry_missing or pack.url_path not in missing:
                    out.packs.append(pack)
                    out.fallback[pack] = year_days
                    continue
                out.left_out["missing"] += 1
            candidates += year_days
    out.days = _wanted(candidates, manifest, raw, retry_missing, out.left_out)
    return out


def _fetch(
    work: Plan,
    manifest: dict[str, Any],
    manifest_path: Path,
    auth: OriginAuth,
    retry_missing: bool,
) -> tuple[int, int]:
    """Request the plan in turn, a missing pack's day files after it; (fetched, missing)."""
    queue: deque[Item] = deque([*work.packs, *work.days])
    bound = len(queue) + sum(len(v) for v in work.fallback.values())
    fetched = missing = 0
    with Fetcher(SOURCE, http=fetch._http(bound)) as fetcher:
        while queue:
            item = queue.popleft()
            when = _utc_now()
            if fetch.closed(when):
                typer.echo(f"stopped at {fetch._jst(when)}: JRDB's closed hours ({CLOSED}); the "
                           "rest after 19:00 JST")  # fmt: skip
                break
            try:
                got = fetch._take(fetcher, item, manifest, manifest_path, auth, when)
            except Stop as stop:
                raise Stop(f"{stop} ({fetched} fetched and {missing} missing before)") from None
            if isinstance(got, int):
                missing += 1
                note = "asked again only with --retry-missing"
                if isinstance(item, Pack):
                    raw = manifest_path.parent
                    after = _wanted(work.fallback[item], manifest, raw, retry_missing, Counter())
                    queue.extend(after)
                    note = f"its year follows as {len(after)} day files; {note}"
                typer.echo(f"  missing {item.name}: HTTP {got} ({note})")
                continue
            entry, members = got
            fetched += 1
            typer.echo(f"  fetched {item.file} ({entry['size']} bytes, {members} members "
                       f"unpacked, published {entry['published_utc'] or 'unknown'})")  # fmt: skip
    return fetched, missing


def _unpack_held(held: list[Carried], raw: Path) -> int:
    """Unpack JOA's members of each held carrier zip on disk, as a fetched one's are; the count.
    The zips are read only. Stop at one that does not open (or fails a CRC), naming it."""
    count = 0
    for item in held:
        try:
            count += fetch._unpack(item, (raw / item.file).read_bytes(), raw)
        except Stop as stop:
            raise Stop(f"{item.file} on disk: {stop}; move it aside and run again; nothing "
                       "sent") from None  # fmt: skip
    return count


def run(
    families: list[str],
    first: int,
    last: date,
    now: datetime,
    *,
    dry_run: bool,
    retry_missing: bool,
) -> None:
    """Fetch (or with dry_run list) the plan, echoing as it goes; Stop on the first refusal or
    failure."""
    if fetch.closed(now) and not dry_run:
        typer.echo(f"nothing sent: it is {fetch._jst(now)}, inside JRDB's closed hours ({CLOSED}); "
                   "run again after 19:00 JST")  # fmt: skip
        return
    manifest_path = paths.raw_dir(SOURCE) / "manifest.json"
    manifest = fetch.load_manifest(manifest_path)
    auth = OriginAuth.basic(ORIGIN, *fetch.credentials())
    today = now.astimezone(TOKYO).date()
    work = plan(families, first, last, today, race_days(), manifest, manifest_path.parent,
                retry_missing)  # fmt: skip
    left = work.left_out
    head = (f"jrdb backfill {','.join(families)} {first}..{last}{', dry run' if dry_run else ''}: "
            f"{len(work.packs)} year packs and {len(work.days)} day files to fetch; left out "
            f"{left['held']} held, {left['missing']} recorded missing (asked again only with "
            f"--retry-missing), {left['holdout']} holdout days")  # fmt: skip
    if work.unpack:
        head += f"; JOA unpacked from {len(work.unpack)} held {CARRIER} files on disk"
    if not dry_run:
        typer.echo(head)
        if work.unpack:
            members = _unpack_held(work.unpack, manifest_path.parent)
            typer.echo(f"  unpacked {members} JOA members from {len(work.unpack)} held {CARRIER} "
                       "files")  # fmt: skip
        todo = work.packs or work.days
        fetched, missing = (
            _fetch(work, manifest, manifest_path, auth, retry_missing) if todo else (0, 0)
        )
        typer.echo(f"jrdb backfill: {fetched} fetched, {missing} missing; manifest {manifest_path}")
        return
    typer.echo(f"{head}; nothing sent, nothing written")
    for item in (*work.packs, *work.days):
        typer.echo(f"  fetch   {item.name}  {item.url_path}")
    if fetch.closed(now):
        typer.echo(f"note: it is {fetch._jst(now)}, inside JRDB's closed hours ({CLOSED}): "
                   "a real run now sends nothing")  # fmt: skip


# ------------------------------------------------------------------ the command


def _first(text: str) -> int:
    if not _YEAR.fullmatch(text):
        raise typer.BadParameter("a year as YYYY", param_hint="--from")
    return int(text)


def _last(text: str | None, today: date) -> date:
    if text is None:
        return today
    try:
        if not fetch._DATE.fullmatch(text):
            raise ValueError(text)
        last = date.fromisoformat(text)
    except ValueError:
        raise typer.BadParameter("a date as YYYY-MM-DD", param_hint="--to") from None
    if last > today:
        raise typer.BadParameter(
            f"after today ({today} in Asia/Tokyo): a backfill takes what JRDB has published",
            param_hint="--to",
        )
    return last


def backfill_command(
    families: str = typer.Option(
        ...,
        "--families",
        help=f"JRDB families, e.g. JOA,OZ; any of {','.join(FAMILIES)}.",
    ),
    first: str = typer.Option(
        str(FIRST_YEAR), "--from", help=f"First year (YYYY); default {FIRST_YEAR}."
    ),
    last: str | None = typer.Option(
        None, "--to", help="Last day (YYYY-MM-DD); default today in Asia/Tokyo."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List the files a run would fetch; send and write nothing."
    ),
    retry_missing: bool = typer.Option(
        False, "--retry-missing", help="Ask again for files recorded missing."
    ),
) -> None:
    """Fetch JRDB's member files from 1999 into raw/jrdb/<FAM>/: year packs, else day files; JOA
    from 2003-10-04 out of PACI's day files."""
    now = _utc_now()
    wanted = fetch._families(families, FAMILIES)
    first_year = _first(first)
    last_day = _last(last, now.astimezone(TOKYO).date())
    if last_day < date(first_year, 1, 1):
        raise typer.BadParameter(f"before 1 January {first_year} (--from)", param_hint="--to")
    try:
        run(wanted, first_year, last_day, now, dry_run=dry_run, retry_missing=retry_missing)
    except Stop as stop:
        typer.echo(f"ERROR {stop}", err=True)
        raise typer.Exit(fetch.EXIT_ERROR) from None
    except (OSError, ValueError, RuntimeError) as exc:  # the data dir, a write, the holdout
        typer.echo(f"ERROR {type(exc).__name__}: {' '.join(str(exc).split())[:300]}", err=True)
        raise typer.Exit(fetch.EXIT_ERROR) from None
