"""The frame blocks of the jravan TK, YS and CS tables (#915): `special_reg`, `schedule` and
`course_note`, one row per spine runner each (docs/specs/frame.md).

- `special_reg`: the `special_registrations` row of the runner's (race_id, horse_id).
- `schedule`: the `schedule` row of the runner's meeting day (the race_id without its race
  number, the table's meeting_id), the same for every runner of the day.
- `course_note`: the `course_notes` version of the runner's course, the jravan races' (venue,
  distance_m, surface, course_config), a note's track_code giving its surface and course_config
  through the races builder's own mapping (`jravan.races.SURFACES`, `INNER_TRACKS`,
  `OUTER_TRACKS`). Of the matching versions, the one with the latest renovated_on on or before
  the race_date applies (a version without a renovation date never does); a tie on that date
  goes to the later track_code and is counted (`course_note_ties`).

Each block carries every column of its table but those the spine holds, as `<block>_<column>`
with the table's type, null where the runner has no row (`has_<block>` 0, else 1). Its rule is
`block_rule(<table>)`: 'avail' since #916 (TK and YS on created_utc, CS on renovated_on), so
`<block>_avail_utc` is `rules.avail_utc` of the row (a table without a rule would be 'pending',
its time all null; a 'static' block has no avail column). TK and YS are read through
`spec.read_year` (holdout days dropped), CS, which has no race
day, through `spec.read_undated`.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import (
    KEYS,
    Block,
    Column,
    count,
    read_undated,
    read_year,
)
from horsetrack.countries.japan.jravan import notices
from horsetrack.countries.japan.jravan.races import INNER_TRACKS, OUTER_TRACKS, SURFACES

_DTYPES = {
    pa.string(): "string",
    pa.int64(): "int64",
    pa.float64(): "float64",
    pa.date32(): "date32",
    pa.timestamp("us", tz="UTC"): "timestamp[us, UTC]",
}
_AVAIL = "timestamp[us, UTC]"
_UTC_PANDAS = "datetime64[us, UTC]"


@dataclass(frozen=True)
class _Notice:
    name: str  # the block
    table: str
    schema: pa.Schema
    held: tuple[str, ...]  # the table's columns the spine already carries
    # (year, spine, the table's source columns) -> the table read, and per spine row its row
    match: Callable[[int, pd.DataFrame, list[str]], tuple[pa.Table, pa.Array]]

    @property
    def features(self) -> list[str]:
        return [c for c in self.schema.names if c not in self.held]

    @property
    def rule(self) -> str:
        return block_rule(self.table)


def _rule_text(table: str) -> str:
    rule = block_rule(table)
    if rule == "pending":
        return f"{table}: pending, no availability rule yet (#916; availability.yaml)"
    return f"{table}: {rule} (availability.yaml)"


def _columns(notice: _Notice) -> list[Column]:
    source, rule = f"jravan/{notice.table}", _rule_text(notice.table)
    out = [Column(k, "key", "string", f"jravan/runners.{k}", "the spine's") for k in KEYS]
    for c in notice.features:
        dtype = _DTYPES[notice.schema.field(c).type]
        out.append(Column(f"{notice.name}_{c}", "feature", dtype, f"{source}.{c}", rule))
    if notice.rule in ("avail", "pending"):
        out.append(Column(f"{notice.name}_avail_utc", "avail", _AVAIL, source, rule))
    out.append(Column(f"has_{notice.name}", "has", "int8", source, rule))
    return out


def _build(notice: _Notice, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    table, rows = notice.match(year, spine, notice.features)
    taken = table.select(notice.features).take(rows)
    found = rows.is_valid().to_numpy(zero_copy_only=False)
    features = taken.to_pandas(types_mapper=pd.ArrowDtype).set_axis(spine.index)
    features.columns = [f"{notice.name}_{c}" for c in notice.features]
    out = pd.concat([spine.loc[:, list(KEYS)], features], axis=1)
    if notice.rule == "avail":
        known = pd.concat([spine, taken.to_pandas().set_axis(spine.index)], axis=1)
        when = avail_utc(notice.table, known).astype(_UTC_PANDAS)
        out[f"{notice.name}_avail_utc"] = when.where(found)
    elif notice.rule == "pending":
        out[f"{notice.name}_avail_utc"] = pd.Series(pd.NaT, index=spine.index, dtype=_UTC_PANDAS)
    out[f"has_{notice.name}"] = found.astype(np.int8)
    count("rows_matched", int(found.sum()))
    return out


def _rows(index: dict, wanted: list) -> pa.Array:
    """Per wanted key, its row in the table (null when it has none)."""
    picked = [index.get(k) for k in wanted]
    return pa.array(picked, type=pa.int64())


def _unique_index(keys: list, table: str) -> dict:
    index: dict = {}
    for i, k in enumerate(keys):
        if k in index:
            raise ValueError(f"{table} holds {k} twice")
        index[k] = i
    return index


def _special_reg(year: int, spine: pd.DataFrame, features: list[str]) -> tuple:
    table = read_year("special_registrations", columns=[*KEYS, *features], year=year)
    pairs = list(zip(*(table.column(k).to_pylist() for k in KEYS), strict=True))
    index = _unique_index(pairs, "special_registrations")
    wanted = list(zip(*(spine[k].tolist() for k in KEYS), strict=True))
    return table, _rows(index, wanted)


def _meeting_of(race_id: str) -> str:
    return race_id.rsplit(":", 1)[0]  # jra:YYYY-MM-DD:VENUE:NN -> jra:YYYY-MM-DD:VENUE


def _schedule(year: int, spine: pd.DataFrame, features: list[str]) -> tuple:
    table = read_year("schedule", columns=["meeting_id", *features], year=year)
    index = _unique_index(table.column("meeting_id").to_pylist(), "schedule")
    return table, _rows(index, [_meeting_of(r) for r in spine["race_id"].tolist()])


def _course(track: str | None) -> tuple[str | None, str | None]:
    """A track code's (surface, course_config), as the jravan races builder maps it."""
    config = "inner" if track in INNER_TRACKS else "outer" if track in OUTER_TRACKS else None
    return SURFACES.get(track or ""), config


def _course_note(year: int, spine: pd.DataFrame, features: list[str]) -> tuple:
    table = read_undated("course_notes", columns=["venue", *features])
    races = read_year(
        "races",
        columns=["race_id", "race_date", "venue", "distance_m", "surface", "course_config"],
        year=year,
    ).to_pylist()
    versions: dict[tuple, list[tuple]] = {}  # course -> [(renovated_on, track_code, row)]
    for i, note in enumerate(table.select(["venue", "distance_m", "track_code", "renovated_on"])
                             .to_pylist()):  # fmt: skip
        surface, config = _course(note["track_code"])
        if surface is None or note["distance_m"] is None or note["renovated_on"] is None:
            continue
        course = (note["venue"], note["distance_m"], surface, config)
        versions.setdefault(course, []).append((note["renovated_on"], note["track_code"], i))
    for found in versions.values():
        found.sort()
    of_race: dict[str, int] = {}
    ties = 0
    for race in races:
        course = (race["venue"], race["distance_m"], race["surface"], race["course_config"])
        found = versions.get(course, [])
        if not found or race["race_date"] is None:
            continue
        at = bisect.bisect_right([v[0] for v in found], race["race_date"])
        if at == 0:
            continue
        of_race[race["race_id"]] = found[at - 1][2]
        ties += at > 1 and found[at - 2][0] == found[at - 1][0]
    count("course_note_ties", ties)
    return table, _rows(of_race, spine["race_id"].tolist())


NOTICES = (
    _Notice(
        "special_reg",
        "special_registrations",
        notices.SPECIAL_REGISTRATIONS_SCHEMA,
        ("jurisdiction", "race_id", "race_date", "venue", "race_no", "horse_id"),
        _special_reg,
    ),
    _Notice(
        "schedule",
        "schedule",
        notices.SCHEDULE_SCHEMA,
        ("jurisdiction", "meeting_id", "race_date", "venue"),
        _schedule,
    ),
    _Notice(
        "course_note",
        "course_notes",
        notices.COURSE_NOTES_SCHEMA,
        ("jurisdiction", "venue"),
        _course_note,
    ),
)


def _block(notice: _Notice) -> Block:
    return Block(
        name=notice.name,
        panel="runners",
        rule=notice.rule,
        sources=("jravan",),
        build=lambda year, spine: _build(notice, year, spine),
        columns=lambda: _columns(notice),
    )


BLOCKS = tuple(_block(n) for n in NOTICES)
