"""The JRDB store tables ``jrdb_pre_race`` and ``jrdb_post_race``: one row per runner matched to our
JRA store, ``jrdb_races`` and ``jrdb_meetings`` (#910), the odds tables (#924), and ``horsetrack
japan jrdb build`` (ticket #57).

Ported from HKTrack's ``sources/jra/jrdb/tables.py`` without its backfill checks.

``jrdb_pre_race`` merges KYI, CYB, JOA, TYB, KKA (#910) and OZ (#924); ``jrdb_post_race`` merges
SED and SKB. A table's families are merged on (race_key, horse_no) (outer: a runner in any one
family is a row), joined to the store's races and runners (``join.join_store``), and only rows
whose race AND horse matched are kept. The store here is the history races and runners plus every
upcoming meeting folder ``processed/jra/upcoming/<meeting>/`` holding both ``races.parquet`` and
``racecard_runners.parquet``; a card race's missing ``venue`` and ``race_date`` come from its
``meeting_id`` (``with_meeting_keys``), and history wins a race_id over a card. Beside them, the
jravan store's races and runners (``processed/jravan``, #909) for every race those lack (by the
join's source race key or race_id; ``join.extend_store``), so the 1999-2009 deliveries match; a
race in both keeps the jra store's match. No jravan store: the jra store alone. Both stores are
read with holdout days dropped. The tables record no store; the report counts it.
``jrdb_horse_id`` is the first family's (table order) that prints one. Columns: the key columns
the store declares (``schemas.TABLES[table].columns``, ``jurisdiction`` "jra" included), then
every other parsed column of family F as ``<f>_<column>`` (``kyi_idm``, ``tyb_paddock_index``).
A family that was not delivered still has its columns, all null; a ``date``-kind field is a
date32 column either way. Rows are stored in the table's sort order (race_id, horse_no), one row
group per race day (``jravan.records.write_days``, #908), so a development read skips a holdout
day's group from the footer.

``jrdb_pre_race`` ends with ``tyb_fetched_utc`` (ticket #603), a UTC timestamp: when the TYB
delivery behind the row was fetched, the ``fetched_utc`` that the downloader (HKTrack's, or
``jrdb fetch``) wrote for the delivery's archive in ``raw/jrdb/manifest.json`` (``{"files":
[{"file": "TYB/TYB261128.zip", "fetched_utc": "..."}]}``, ``file`` relative to raw/jrdb; a member
of a year pack takes its pack's time; a .txt with no entry of its own takes the entry of the .zip
of the same stem beside it, which ``jrdb fetch`` unpacked it from). It is null when there is no
manifest, no entry for the archive (nor, for a .txt, its sibling .zip), or the entry's time is
missing or unparseable, and for a runner TYB does not print; the file's mtime is never a
fallback. ``jrdb_post_race`` has no such column.

``run`` reads every archive under ``paths.raw_dir("jrdb") / <FAM>/`` and writes both tables to
``paths.processed_dir("jra")`` and ``paths.reports_dir() / "jrdb-build.json"`` (per table the
``JoinReport`` counts and rates plus ``table_rows`` and ``matched_by_store``, the kept rows per
store, ``jra`` (cards included) and ``jravan``, by race_date year). Each delivery file
(``<FAM>yymmdd``: a day file, or a member of a year pack) is read once: from a day file before a
year pack, and within one kind from the first by name. A family whose folder holds only .lzh
archives (no reader) stops the build before anything is written; a .lzh beside a readable .zip or
.txt is skipped.

The UKC horse master (ticket #209) is read the same way from ``raw/jrdb/UKC/``. When it holds
deliveries, ``pedigree.build_horse_pedigree`` of them is merged over the ``horse_pedigree`` already
in ``processed/jra`` (the netkeiba one; absent or unreadable counts as none) with
``pedigree.merge_pedigree`` and written with ``PEDIGREE_SCHEMA`` to its own table,
``pedigree.JRDB_HORSE_PEDIGREE`` (#752): the netkeiba ``horse_pedigree`` is never written here
(E37's public lineage study reads it, D21), and an earlier build's merged file is never read. The
report gets a ``jrdb_horse_pedigree`` entry (``pedigree.coverage`` plus ``ukc_rows``,
``netkeiba_rows``, ``path``). No UKC delivery (or only .lzh ones): neither file is touched and the
report has no such entry.

BAC and KAB (#910) are read the same way from ``raw/jrdb/BAC/`` and ``raw/jrdb/KAB/`` into two
more tables of ``processed/jra``, declared in ``schemas.TABLES`` and written one row group per race
day; a family not delivered gives an empty table with its columns. A race printed in two
deliveries keeps the later delivery's record, as a runner does; a meeting key, the later record per
printed date (a meeting postponed partway through runs on two race days under one key). Both match
the store above.
- ``jrdb_races``: one row per BAC race the store holds (``join.match_races`` on race_key):
  ``jurisdiction``, ``race_id``, ``race_date`` (the store's), ``race_key``, then every parsed BAC
  column as ``bac_<column>``; sorted by race_id.
- ``jrdb_meetings``: one row per KAB meeting day the store holds a race of (``join.match_meetings``,
  the meeting key against the store races' source race keys, on the printed date when the key has
  a store race that day, else the key's first store race day; two records on one (race_date,
  venue) keep the one printing that day, else the later delivery's): ``jurisdiction``,
  ``meeting_id`` (``jra:<race_date>:<venue>``), ``race_date`` and ``venue`` (the store race's),
  ``meeting_key`` (as printed), then every parsed KAB column as ``kab_<column>``; sorted by
  (race_date, venue).

OZ, OW and OU (#924), JRDB's odds families, are race-keyed records whose slots the spec names
(``SLOTTED``; ``slot``): a per-horse slot ``<stem>_<NN>`` (NN the horse number), a pair slot
``<stem>_<NN>_<MM>``; any other parsed field is a plain field. The slot counts come from the names,
never from a constant.
- OZ joins ``jrdb_pre_race`` (``per_runner``): each record is one row per horse number i up to its
  head count ``runners`` (a slot past it is no row), carrying OZ's plain fields and slot i of each
  per-horse stem as ``oz_<name>`` (``oz_runners``, ``oz_win_odds``, ``oz_place_odds``), merged on
  (race_key, horse_no) like the other families (OZ prints no jrdb_horse_id: matched by number).
- The pair slots become three race tables (``PAIRS``), built as ``jrdb_races`` is (one row per race
  the store holds, ``join.match_races``, the later delivery's record for a repeated key):
  ``jrdb_quinella_odds`` (OZ), ``jrdb_wide_odds`` (OW) and ``jrdb_exacta_odds`` (OU), columns
  ``jurisdiction``, ``race_id``, ``race_date``, ``race_key``, then the pair slots as
  ``<fam>_<stem>_<NN>_<MM>`` in spec order; no head count. Sorted by race_id, one row group per race
  day; a family not delivered gives an empty table with its columns.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.store import schemas
from horsetrack.core.store import tables as store_tables
from horsetrack.countries.japan.jravan.records import write_days
from horsetrack.countries.japan.jrdb import join, parse, pedigree

PRE_RACE, POST_RACE = "jrdb_pre_race", "jrdb_post_race"
# family order is merge order: the first family that prints a jrdb_horse_id supplies it
TABLES: dict[str, tuple[str, ...]] = {
    PRE_RACE: ("KYI", "CYB", "JOA", "TYB", "KKA", "OZ"),
    POST_RACE: ("SED", "SKB"),
}
RACES, MEETINGS = "jrdb_races", "jrdb_meetings"
# one record per race (BAC) and one per meeting day (KAB), #910: table -> (family, its key column)
KEYED: dict[str, tuple[str, str]] = {RACES: ("BAC", "race_key"), MEETINGS: ("KAB", "meeting_key")}
# the odds families' pair slots, one row per race (#924): table -> family
QUINELLA, WIDE, EXACTA = "jrdb_quinella_odds", "jrdb_wide_odds", "jrdb_exacta_odds"
PAIRS: dict[str, str] = {QUINELLA: "OZ", WIDE: "OW", EXACTA: "OU"}
# the families whose slots are named by the spec (#924): `<stem>_<NN>`, `<stem>_<NN>_<MM>`
SLOTTED = ("OZ", "OW", "OU")
HEAD_COUNT = "runners"  # a slotted record's head count: a per-horse slot past it is no row
REPORT = "jrdb-build.json"
MANIFEST = "manifest.json"  # the downloader's log under raw/jrdb
FETCHED = "tyb_fetched_utc"
UPCOMING_DIR = "upcoming"  # processed/jra/upcoming/<meeting_id with ':' as '_'>/
_RACE_COLUMNS = ("race_id", "race_date", "venue", "race_no", "kai", "nichi", "source_race_key")
_RUNNER_COLUMNS = ["race_id", "horse_no", "horse_id"]
MERGE_KEYS = ["race_key", "horse_no"]
_UNPREFIXED = ("race_key", "horse_no", "jrdb_horse_id")
_READABLE = (".zip", ".txt")
_DELIVERY = re.compile(r"[A-Z]+[0-9]{6}")  # a day file: KYI261128
_LETTERS = re.compile(r"[A-Z]*")
_SLOT = re.compile(r"(?P<stem>.*[^0-9_])_(?P<i>[0-9]+)(?:_(?P<j>[0-9]+))?")
_KIND_TYPES = {"num": pa.float64(), "date": pa.date32(), "text": pa.string(), "code": pa.string()}
_BIRTH_YEARS = ("sire_birth_year", "dam_birth_year", "dam_sire_birth_year")
# The written jrdb_horse_pedigree: HKTrack's (the copied store's) schema, whatever the data holds.
PEDIGREE_SCHEMA = pa.schema(
    [(c, pa.int64() if c in _BIRTH_YEARS else pa.string()) for c in pedigree.OUTPUT_COLUMNS]
)


def slot(name: str) -> tuple[str, int, int | None] | None:
    """(stem, i, j) of a slotted family's slot field (#924): ``win_odds_03`` -> ('win_odds', 3,
    None), ``exacta_odds_02_01`` -> ('exacta_odds', 2, 1); None for any other field."""
    m = _SLOT.fullmatch(name)
    if m is None:
        return None
    return m["stem"], int(m["i"]), None if m["j"] is None else int(m["j"])


def _family_columns(
    family: str, unprefixed: tuple[str, ...] = _UNPREFIXED
) -> dict[str, pa.DataType]:
    """``<f>_<column>`` -> Arrow type, for every parsed column of ``family`` but ``unprefixed``.
    A slotted family's per-horse slots give one column per stem, its pair slots none."""
    out: dict[str, pa.DataType] = {}
    for f in parse.spec(family):
        if f.kind == "skip" or f.name in unprefixed:
            continue
        name, parts = f.name, slot(f.name) if family in SLOTTED else None
        if parts is not None:
            if parts[2] is not None:
                continue
            name = parts[0]
        out.setdefault(f"{family.lower()}_{name}", _KIND_TYPES[f.kind])
    return out


def _pair_columns(family: str) -> dict[str, pa.DataType]:
    """``<f>_<stem>_<NN>_<MM>`` -> Arrow type, for every pair slot of ``family``, in spec order."""
    return {
        f"{family.lower()}_{f.name}": _KIND_TYPES[f.kind]
        for f in parse.spec(family)
        if f.kind != "skip" and (parts := slot(f.name)) is not None and parts[2] is not None
    }


def per_runner(family: str, rows: pd.DataFrame) -> pd.DataFrame:
    """A slotted family's race records as one row per horse number i (#924): race_key, its plain
    fields, ``horse_no`` and, per per-horse stem, its slot i, for i up to the record's head count
    (``HEAD_COUNT``; a blank head count gives no row). A race printed twice keeps the later record.
    The pair slots are left out."""
    fields = [f for f in parse.spec(family) if f.kind != "skip"]
    plain = [f.name for f in fields if slot(f.name) is None]
    if HEAD_COUNT not in plain:
        raise ValueError(f"{family}: the spec has no head count field {HEAD_COUNT!r}")
    stems: dict[str, dict[int, str]] = {}
    for f in fields:
        parts = slot(f.name)
        if parts is not None and parts[2] is None:
            stems.setdefault(parts[0], {})[parts[1]] = f.name
    rows = rows.drop_duplicates("race_key", keep="last").reset_index(drop=True)
    head = pd.to_numeric(rows[HEAD_COUNT], errors="coerce")
    columns = ["race_key", *plain, "horse_no", *stems]
    pieces = []
    for i in sorted({i for slots in stems.values() for i in slots}):
        keep = (head >= i).to_numpy()
        piece = rows.loc[keep, ["race_key", *plain]].copy()
        piece["horse_no"] = float(i)
        for stem, slots in stems.items():
            piece[stem] = rows.loc[keep, slots[i]] if i in slots else np.nan
        pieces.append(piece)
    if not pieces:
        return pd.DataFrame({c: pd.Series([], dtype=object) for c in columns})
    return pd.concat(pieces, ignore_index=True).reindex(columns=columns)


def table_schema(table: str) -> pa.Schema:
    """The written file's schema: the store's key columns, then each family's columns."""
    keys = schemas.TABLES[table].columns
    fields = [(c, store_tables.ARROW_TYPES[kind]) for c, kind in keys.items()]
    if table in KEYED:  # every parsed field of BAC or KAB is prefixed (its key is not a field)
        return pa.schema(fields + list(_family_columns(KEYED[table][0], ()).items()))
    if table in PAIRS:  # the family's pair slots only, as printed (#924)
        return pa.schema(fields + list(_pair_columns(PAIRS[table]).items()))
    for family in TABLES[table]:
        fields += list(_family_columns(family).items())
    if table == PRE_RACE:
        fields.append((FETCHED, pa.timestamp("us", tz="UTC")))
    return pa.schema(fields)


def _prefixed(family: str, frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["horse_no"] = pd.to_numeric(frame["horse_no"], errors="coerce").astype("float64")
    frame = frame.drop_duplicates(MERGE_KEYS, keep="last")  # a runner in two deliveries: the later
    if "jrdb_horse_id" not in frame.columns:
        frame["jrdb_horse_id"] = None
    rename = {c: f"{family.lower()}_{c}" for c in frame.columns if c not in _UNPREFIXED}
    return frame.rename(columns=rename).rename(columns={"jrdb_horse_id": f"_id_{family}"})


def merge_families(parsed: Mapping[str, pd.DataFrame], families: tuple[str, ...]) -> pd.DataFrame:
    """The families' rows merged on (race_key, horse_no); ``jrdb_horse_id`` from the first family
    that prints one."""
    merged: pd.DataFrame | None = None
    for family in families:
        rows = parsed[family] if family in parsed else parse.parse_bytes(family, b"")
        if family in SLOTTED:  # a race record: one row per horse number (#924)
            rows = per_runner(family, rows)
        frame = _prefixed(family, rows)
        merged = frame if merged is None else merged.merge(frame, on=MERGE_KEYS, how="outer")
    assert merged is not None
    ids = [f"_id_{family}" for family in families]
    jrdb_id = merged[ids[0]].astype("object")
    for column in ids[1:]:
        jrdb_id = jrdb_id.where(jrdb_id.notna(), merged[column].astype("object"))
    merged["jrdb_horse_id"] = jrdb_id.where(jrdb_id.notna(), None)
    return merged.drop(columns=ids).reset_index(drop=True)


def build_table(
    table: str, parsed: Mapping[str, pd.DataFrame], races: pd.DataFrame, runners: pd.DataFrame
) -> tuple[pa.Table, join.JoinReport]:
    """``table`` from parsed family frames (any subset) and the store's races and runners."""
    merged = merge_families(parsed, TABLES[table])
    joined, report = join.join_store(merged, races, runners)
    kept = joined[joined["matched_by"].notna()].copy()
    kept["jurisdiction"] = join.SOURCE
    kept["horse_no"] = kept["horse_no"].round().astype("Int64")
    kept = kept.sort_values(["race_id", "horse_no"], kind="stable").reset_index(drop=True)
    schema = table_schema(table)
    frame = kept.reindex(columns=schema.names)
    if FETCHED in frame.columns:  # all null when TYB was not delivered or has no recorded time
        frame[FETCHED] = pd.to_datetime(frame[FETCHED], utc=True)
    return pa.Table.from_pandas(frame, schema=schema, preserve_index=False), report


def build_keyed(table: str, rows: pd.DataFrame | None, races: pd.DataFrame) -> tuple[pa.Table, int]:
    """``jrdb_races`` or ``jrdb_meetings`` (``KEYED``), or an odds table (``PAIRS``, matched as
    jrdb_races is, #924), from the family's parsed records (None: not delivered) and the store's
    races; and the records read, a repeated key counted once."""
    family, key = KEYED[table] if table in KEYED else (PAIRS[table], "race_key")
    rows = parse.parse_bytes(family, b"") if rows is None else rows
    # a key printed twice keeps the later delivery's record; a meeting key, once per printed date
    # (a meeting postponed partway through runs on two race days under one key)
    unique = [key] if table != MEETINGS else [key, "race_date"]
    rows = rows.drop_duplicates(unique, keep="last").reset_index(drop=True)
    prefix = family.lower()
    frame = rows.rename(columns={c: f"{prefix}_{c}" for c in rows.columns if c != key})
    if table != MEETINGS:
        found = join.match_races(rows[key], races)
        frame["race_id"], frame["race_date"] = found["race_id"], found["race_date"]
        order = ["race_id"]
    else:
        found = join.match_meetings(rows[key], races, rows["race_date"])
        frame["race_date"], frame["venue"] = found["race_date"], found["venue"]
        # two records on one (race_date, venue), e.g. a blank or wrong printed date falling back
        # onto a day another record prints: the one printing that day, else the later delivery
        printed = join._as_dates(rows["race_date"])
        rank = frame.assign(_exact=printed == found["race_date"], _order=range(len(frame)))
        rank = rank.sort_values(["_exact", "_order"], kind="stable")
        kept_one = ~rank.duplicated(["race_date", "venue"], keep="last")
        frame = frame[kept_one.reindex(frame.index)].copy()
        frame["meeting_id"] = [
            None if day is None else f"{join.SOURCE}:{day.isoformat()}:{venue}"
            for day, venue in zip(frame["race_date"], frame["venue"], strict=True)
        ]
        order = ["race_date", "venue"]
    kept = frame[frame["race_date"].notna()].copy()
    kept["jurisdiction"] = join.SOURCE
    kept = kept.sort_values(order, kind="stable").reset_index(drop=True)
    schema = table_schema(table)
    data = kept.reindex(columns=schema.names)
    return pa.Table.from_pandas(data, schema=schema, preserve_index=False), len(rows)


# ------------------------------------------------------------------------------------------------
# horsetrack japan jrdb build
# ------------------------------------------------------------------------------------------------


@dataclass
class BuildOutcome:
    lines: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class Delivery:
    """One delivered file: a day file, or a member of a year pack."""

    family: str
    name: str  # the file's stem in upper case, e.g. KYI261128
    data: bytes
    archive: str  # the archive it was read from, relative to raw/jrdb


@dataclass
class Archives:
    deliveries: dict[str, list[Delivery]] = field(default_factory=dict)
    read: int = 0
    skipped: list[str] = field(default_factory=list)
    lzh_only: list[str] = field(default_factory=list)


def _rank(path: Path) -> tuple[int, str]:
    """Day files first, then year packs; within one kind by name."""
    return (0 if _DELIVERY.fullmatch(path.stem.upper()) else 1, path.name)


def _folders(families: list[str]) -> dict[str, list[Path]]:
    root = paths.raw_dir("jrdb")
    out = {}
    for family in families:
        folder = root / family
        out[family] = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    return out


def collect(families: list[str]) -> Archives:
    """Every delivery under raw/jrdb/<FAM>/, each once (see the module docstring). When any family
    holds only .lzh archives nothing is read: ``lzh_only`` names them."""
    folders = _folders(families)
    found = Archives()
    for family, files in folders.items():
        readable = [p for p in files if p.suffix.lower() in _READABLE]
        found.skipped += [p.name for p in files if p not in readable]
        if files and not readable:
            found.lzh_only.append(family)
    if found.lzh_only:
        return found

    for family, files in folders.items():
        chosen: dict[str, Delivery] = {}
        readable = [p for p in files if p.suffix.lower() in _READABLE]
        for path in sorted(readable, key=_rank):
            found.read += 1
            for member, data in parse.members(path):
                name = Path(member).stem.upper()
                if _LETTERS.match(name)[0] != family:  # type: ignore[index]
                    continue  # another family's file in a pack
                if name not in chosen:
                    chosen[name] = Delivery(family, name, data, f"{family}/{path.name}")
        if chosen:
            found.deliveries[family] = [chosen[name] for name in sorted(chosen)]
    return found


def fetch_times() -> dict[str, pd.Timestamp]:
    """Archive (relative to raw/jrdb) -> the UTC instant the downloader's manifest says it was
    fetched. An absent or unreadable manifest, or an entry with a missing or unparseable time,
    leaves the archive out."""
    try:
        files = json.loads((paths.raw_dir("jrdb") / MANIFEST).read_text(encoding="utf-8"))["files"]
        entries = [e for e in files if isinstance(e, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    out: dict[str, pd.Timestamp] = {}
    for entry in entries:
        try:
            when = pd.Timestamp(entry["fetched_utc"])
            name = entry["file"]
        except (KeyError, ValueError, TypeError):
            continue
        if isinstance(name, str) and not pd.isna(when):
            out[name] = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
    return out


def _fetched_at(archive: str, fetched: Mapping[str, pd.Timestamp]) -> pd.Timestamp:
    """``archive``'s instant in ``fetched``; a .txt with none of its own takes the .zip's of the
    same stem in its folder (``jrdb fetch`` unpacks a zip's members beside it), else NaT."""
    if archive in fetched:
        return fetched[archive]
    path = PurePosixPath(archive)
    if path.suffix.lower() == ".txt":
        return fetched.get(str(path.with_suffix(".zip")), pd.NaT)
    return pd.NaT


def parse_deliveries(
    deliveries: list[Delivery], fetched: Mapping[str, pd.Timestamp] | None = None
) -> pd.DataFrame:
    """The deliveries' records as one frame, in delivery-name order. With ``fetched`` (archive ->
    instant, see ``fetch_times``) each row also carries its archive's ``fetched_utc``
    (``_fetched_at``: an unpacked .txt takes its sibling .zip's), null for an archive not in it."""
    frames = []
    for d in deliveries:
        try:
            frame = parse.parse_bytes(d.family, d.data)
        except parse.RecordLengthError as exc:
            raise ValueError(f"{d.archive} {d.name}: {exc}") from exc
        if fetched is not None:
            when = _fetched_at(d.archive, fetched)
            frame["fetched_utc"] = pd.Series(when, index=frame.index, dtype="datetime64[us, UTC]")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def with_meeting_keys(races: pd.DataFrame) -> pd.DataFrame:
    """Fill ``venue`` and ``race_date`` from ``meeting_id``
    (``<jurisdiction>:<YYYY-MM-DD>:<venue>``) where a card race lacks them: the JRDB race key of a
    race without a ``source_race_key`` cannot be built without both."""
    need = [c for c in ("venue", "race_date") if c not in races.columns or races[c].isna().any()]
    if not need or "meeting_id" not in races.columns:
        return races
    parts = races["meeting_id"].astype("string").str.split(":", n=2, expand=True)
    if parts.shape[1] < 3:
        return races
    out = races.copy()
    derived = {
        "venue": parts[2].astype("object"),
        "race_date": pd.to_datetime(parts[1], errors="coerce").dt.date,
    }
    for column in need:
        value = derived[column]
        if column in out.columns:
            value = out[column].astype("object").where(out[column].notna(), value)
        out[column] = value
    return out


def _history(source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``source``'s races and runners, the join's columns only, holdout days dropped."""
    race_columns = [c for c in _RACE_COLUMNS if c in schemas.TABLES["races"].columns]
    scope = {"development": join.COUNTRY}
    return (
        store_tables.read_table(source, "races", race_columns, **scope),
        store_tables.read_table(source, "runners", _RUNNER_COLUMNS, **scope),
    )


def _store() -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """The jra store's races and runners (only the columns the join reads, holdout days dropped),
    plus every upcoming meeting's card races and runners (history wins a race_id, then the first
    folder by name), then the jravan store's for the races those lack (#909); and the race_ids
    taken from the jravan store."""
    history, history_runners = _history(join.SOURCE)
    races = [history]
    runners = [history_runners]
    seen = set(history["race_id"].dropna())
    upcoming = paths.processed_dir(join.SOURCE) / UPCOMING_DIR
    folders = sorted(p for p in upcoming.iterdir() if p.is_dir()) if upcoming.is_dir() else []
    for folder in folders:
        card_races, card = folder / "races.parquet", folder / "racecard_runners.parquet"
        if not (card_races.is_file() and card.is_file()):
            continue
        frame = with_meeting_keys(pd.read_parquet(card_races))
        frame = frame[~frame["race_id"].isin(seen)]
        races.append(frame[[c for c in _RACE_COLUMNS if c in frame.columns]])
        entries = pd.read_parquet(card, columns=_RUNNER_COLUMNS)
        runners.append(entries[entries["race_id"].isin(set(frame["race_id"]))])
        seen |= set(frame["race_id"].dropna())
    jra_races = pd.concat(races, ignore_index=True)
    jra_runners = pd.concat(runners, ignore_index=True)
    if not store_tables.table_path(join.SECOND_SOURCE, "races").is_file():
        return jra_races, jra_runners, set()
    all_races, all_runners = join.extend_store(
        jra_races, jra_runners, *_history(join.SECOND_SOURCE)
    )
    return all_races, all_runners, set(all_races["race_id"].iloc[len(jra_races) :])


def matched_by_store(table: pa.Table, jravan_ids: set[str]) -> dict[str, dict[str, int]]:
    """The table's rows per store their race was matched through and the race_date's year."""
    counts: dict[str, dict[str, int]] = {join.SOURCE: {}, join.SECOND_SOURCE: {}}
    for race_id, day in zip(
        table.column("race_id").to_pylist(), table.column("race_date").to_pylist(), strict=True
    ):
        years = counts[join.SECOND_SOURCE if race_id in jravan_ids else join.SOURCE]
        years[str(day.year)] = years.get(str(day.year), 0) + 1
    return {store: dict(sorted(years.items())) for store, years in counts.items()}


def _write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_days(table: pa.Table, path: Path) -> None:
    """`table` to `path`, one row group per race day (`jravan.records.write_days`, #908)."""
    with pq.ParquetWriter(path, table.schema) as writer:
        write_days(writer, table)


def _rate(value: float) -> str:
    return "-" if value != value else f"{value:.1%}"


def _read_pedigree(path: Path) -> pd.DataFrame | None:
    """The netkeiba horse_pedigree on disk, or None when there is none (or it is unreadable)."""
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError):
        return None


@dataclass
class PedigreeBuild:
    table: pa.Table
    ukc_rows: int
    path: Path


def _build_pedigree() -> PedigreeBuild | None:
    """UKC deliveries merged over the netkeiba horse_pedigree on disk, to be written to
    jrdb_horse_pedigree, or None without a UKC delivery."""
    ukc = collect([pedigree.UKC_FAMILY]).deliveries.get(pedigree.UKC_FAMILY)
    if not ukc:
        return None
    table = pedigree.build_horse_pedigree(parse_deliveries(ukc))
    netkeiba = _read_pedigree(store_tables.table_path(join.SOURCE, pedigree.HORSE_PEDIGREE))
    path = store_tables.table_path(join.SOURCE, pedigree.JRDB_HORSE_PEDIGREE)
    merged = pedigree.merge_pedigree(table, netkeiba)
    frame = merged.reindex(columns=PEDIGREE_SCHEMA.names)
    data = pa.Table.from_pandas(frame, schema=PEDIGREE_SCHEMA, preserve_index=False)
    return PedigreeBuild(data, len(table), path)


def run() -> BuildOutcome:
    """Parse every archive, build and write both tables and jrdb-build.json (module docstring)."""
    outcome = BuildOutcome()
    try:
        races, runners, jravan_ids = _store()
    except FileNotFoundError as exc:
        outcome.error = f"no jra store: {exc}"
        return outcome
    runner_families = [f for families in TABLES.values() for f in families]
    race_families = [family for family, _ in KEYED.values()]
    race_families += [f for f in PAIRS.values() if f not in runner_families]  # OW, OU (#924)
    archives = collect(runner_families + race_families)
    if archives.lzh_only:
        outcome.error = (
            f"{', '.join(archives.lzh_only)}: only .lzh archives, which cannot be read; "
            "download the .zip versions"
        )
        return outcome
    fetched = fetch_times()
    parsed = {
        fam: parse_deliveries(d, fetched if fam == "TYB" else None)
        for fam, d in archives.deliveries.items()
    }
    counts = ", ".join(f"{k} {len(v)}" for k, v in parsed.items()) or "none"
    outcome.lines.append(
        f"jrdb build: {archives.read} archives, "
        f"{sum(len(d) for d in archives.deliveries.values())} delivery files, "
        f"{sum(len(f) for f in parsed.values())} records ({counts})"
    )
    if archives.skipped:
        outcome.lines.append(
            f"  skipped {len(archives.skipped)} files that are not .zip or .txt, "
            f"e.g. {archives.skipped[0]}"
        )

    built = {table: build_table(table, parsed, races, runners) for table in TABLES}
    keyed = {table: build_keyed(table, parsed.get(fam), races) for table, (fam, _) in KEYED.items()}
    keyed |= {table: build_keyed(table, parsed.get(fam), races) for table, fam in PAIRS.items()}
    ped = _build_pedigree()  # built before anything is written: a failure writes nothing
    summary: dict[str, Any] = {}
    for table, (data, report) in built.items():
        path = store_tables.table_path(join.SOURCE, table)
        _write_atomic(path, lambda tmp, data=data: _write_days(data, tmp))
        summary[table] = {
            **report.to_json(),
            "table_rows": data.num_rows,
            "matched_by_store": matched_by_store(data, jravan_ids),
            "path": str(path),
        }
        outcome.lines.append(
            f"  {table}: {data.num_rows} rows kept of {report.rows}; races not found "
            f"{_rate(report.race_unmatched_rate)}, horses not matched "
            f"{_rate(report.horse_unmatched_rate)} ({report.matched_by_horse_no} by number, "
            f"{len(report.mismatches)} id mismatches)"
        )
    for table, (data, records) in keyed.items():
        path = store_tables.table_path(join.SOURCE, table)
        _write_atomic(path, lambda tmp, data=data: _write_days(data, tmp))
        summary[table] = {"rows": records, "table_rows": data.num_rows, "path": str(path)}
        if table != MEETINGS:
            summary[table]["matched_by_store"] = matched_by_store(data, jravan_ids)
        outcome.lines.append(f"  {table}: {data.num_rows} rows kept of {records}")
    if ped is not None:
        _write_atomic(ped.path, lambda tmp: pq.write_table(ped.table, tmp))
        cov = pedigree.coverage(ped.table.to_pandas())
        fallback = ped.table.num_rows - ped.ukc_rows
        summary[pedigree.JRDB_HORSE_PEDIGREE] = {
            **cov,
            "ukc_rows": ped.ukc_rows,
            "netkeiba_rows": fallback,
            "path": str(ped.path),
        }
        outcome.lines.append(
            f"  {pedigree.JRDB_HORSE_PEDIGREE}: {cov['rows']} rows, "
            f"{cov['distinct_horse_ids']} horses, {_rate(cov['sire_line_code_rate'])} with a "
            f"sire-line code (UKC {ped.ukc_rows}, "
            f"netkeiba fallback {fallback}, paternal grandsire {cov['with_paternal_grandsire']})"
        )
    summary["archives"] = {"read": archives.read, "skipped": archives.skipped}
    detail = paths.reports_dir() / REPORT
    text = json.dumps(summary, indent=1, ensure_ascii=False, default=str) + "\n"
    _write_atomic(detail, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    outcome.lines.append(f"  details {detail}")
    return outcome


def _die(message: str) -> NoReturn:
    typer.echo(f"ERROR {message}", err=True)
    raise typer.Exit(1)


def build_command() -> None:
    """Parse the archives under raw/jrdb into processed/jra/jrdb_{pre,post}_race.parquet,
    jrdb_{races,meetings}.parquet and jrdb_{quinella,wide,exacta}_odds.parquet, joined to the jra
    store, and the UKC horse master merged over the netkeiba horse_pedigree into
    jrdb_horse_pedigree.parquet; row counts and join rates in reports/jrdb-build.json."""
    try:
        outcome = run()
    except (ValueError, LookupError, OSError, zipfile.BadZipFile) as exc:
        _die(f"jrdb build failed: {type(exc).__name__}: {exc}")
    if outcome.error:
        _die(outcome.error)
    for line in outcome.lines:
        typer.echo(line)
