"""The JRDB blocks of the frame (#903, docs/specs/frame.md): JRDB's pre-race, workout and
post-race tables under `processed/jra`, one block per family, joined to the spine on
(race_id, horse_no) (a JRDB row's horse_id is not the spine's); and its race, odds and meeting
tables (#910, #924), joined on race_id and on (race_date, venue).

- `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`, `jrdb_kka` (#910): the `kyi_*`, `cyb_*`, `joa_*`, `kka_*`
  columns of `jrdb_pre_race` renamed `jrdb_kyi_*` etc., with `jrdb_<fam>_avail_utc` from the
  jrdb_pre_race rule (`rules.avail_utc`) and `has_jrdb_<fam>`.
- `jrdb_bac`, `jrdb_kab` (#910): the `bac_*` columns of `jrdb_races` (the race's row on each of
  its runners) and the `kab_*` columns of `jrdb_meetings` (the venue's row of the race day),
  renamed `jrdb_bac_*`, `jrdb_kab_*`; rule `block_rule(<table>)` at module load: `pending` while
  availability.yaml has no rule for the table, with a null avail, else the rule's `avail_utc`.
- `jrdb_oz` (#924): the `oz_*` columns of `jrdb_pre_race` (OZ's head count and its per-horse win
  and place odds) renamed `jrdb_oz_*`, on `block_rule("jrdb_pre_race")`.
- `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds` (#924): every non-key column of the
  table of the same name (OZ's, OW's, OU's pair slots) renamed `jrdb_<column>`, the race's row on
  each of its runners, joined on race_id; rule `block_rule(<table>)` at module load, `pending`
  with a null avail while availability.yaml has no rule for the table (#988).
- `jrdb_tyb`: the `tyb_*` columns, `tyb_fetched_utc` included, renamed `jrdb_tyb_*`; rule
  `pending` (availability.yaml keeps tyb_ a label prefix). Its avail is the fetch time where the
  fetch was live, strictly before the spine's post_utc, else null (the owner's answer on #892).
- `jrdb_cha`: the workout columns of `jrdb_workouts` renamed `jrdb_cha_*`, known from
  `handicap.workouts.published_at(race_date)`, (D-1) 20:00 Asia/Tokyo.
- `y_jrdb_sed`, `y_jrdb_skb`: the `sed_*`, `skb_*` columns of `jrdb_post_race` renamed
  `y_jrdb_sed_*` etc., labels, with the flag `y_has_jrdb_<fam>`.

The value columns follow the source file's schema at run time (its footer); without the file a
block declares its keys and flags only, and building it raises. `has_` is 1 where the family
printed the runner (race, meeting day: the row is there and the family's columns are not all null),
else 0 with null values and a null avail. Every read goes through `spec.read_year` (holdout days
unread). A repeated join key in a source year is a ValueError. D21: JRDB stays private.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.countries.japan.frame.rules import avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, read_year
from horsetrack.countries.japan.handicap.workouts import published_at

SOURCE = "jra"
PRE, WORKOUTS, POST = "jrdb_pre_race", "jrdb_workouts", "jrdb_post_race"
RACES, MEETINGS = "jrdb_races", "jrdb_meetings"  # BAC and KAB (#910)
ODDS = ("jrdb_quinella_odds", "jrdb_wide_odds", "jrdb_exacta_odds")  # OZ's, OW's, OU's (#924)
ODDS_KEYS = ("jurisdiction", "race_id", "race_date", "race_key")
JOIN = ("race_id", "horse_no")
WORKOUT_KEYS = ("jurisdiction", "race_id", "race_date", "horse_no", "horse_id")
TYB_FETCHED = "tyb_fetched_utc"  # the delivery's fetch time, not a value TYB printed
_UTC = "datetime64[us, UTC]"
_NULLABLE = {pa.int64(): pd.Int64Dtype()}.get


@dataclass(frozen=True)
class _Family:
    """A JRDB family: its block, source table, the table columns it takes and their renaming."""

    block: str
    table: str
    takes: Callable[[str], bool]
    prefix: str  # prepended to the table column
    kind: str  # "feature" or "label"
    flag: str
    avail: str | None  # the avail column, None for a label block
    rule_text: str
    join: tuple[str, ...] = JOIN  # the spine's columns the source rows are matched on
    printed: str = "the runner"  # what one source row describes, for the has_ note


def _table_path(table: str) -> Path:
    return paths.processed_dir(SOURCE) / f"{table}.parquet"


def _schema(table: str) -> pa.Schema | None:
    """The source file's schema (its footer), None without the file."""
    path = _table_path(table)
    return pq.read_schema(path) if path.exists() else None


def _value_fields(family: _Family) -> list[pa.Field]:
    schema = _schema(family.table)
    return [] if schema is None else [f for f in schema if family.takes(f.name)]


def _columns(family: _Family) -> list[Column]:
    joined_on = f"the spine's rows (joined on {', '.join(family.join)})"
    keys = [Column(k, "key", "string", "spine", joined_on) for k in KEYS]
    values = [
        Column(
            family.prefix + f.name,
            family.kind,
            str(f.type),
            f"jrdb/{family.table}.{f.name}",
            family.rule_text,
        )
        for f in _value_fields(family)
    ]
    flags = []
    if family.avail is not None:
        flags.append(
            Column(family.avail, "avail", "timestamp[us, UTC]", family.block, family.rule_text)
        )
    flags.append(
        Column(
            family.flag,
            "has",
            "int8",
            f"jrdb/{family.table}",
            family.rule_text,
            note=f"1 when the family printed {family.printed} (its columns not all null), else 0",
        )
    )
    return [*keys, *values, *flags]


def _join_keys(frame: pd.DataFrame, join: list[str]) -> pd.DataFrame:
    """`frame`'s join columns in one form on both sides: horse_no an Int64, race_date its ISO
    day, any other an object column; on a fresh index."""
    out = {}
    for key in join:
        values = frame[key]
        if key == "horse_no":
            out[key] = pd.to_numeric(values, errors="coerce").astype("Int64")
        elif key == "race_date":
            out[key] = pd.to_datetime(values).dt.strftime("%Y-%m-%d").astype(object)
        else:
            out[key] = values.astype(object)
    return pd.DataFrame(out).reset_index(drop=True)


def _joined(family: _Family, year: int, spine: pd.DataFrame) -> tuple[pa.Table, pd.Series]:
    """The family's value columns of the source aligned to the spine's rows (null where the
    source lacks the runner), and has_ (int8) on the spine's index."""
    if not _table_path(family.table).exists():
        raise FileNotFoundError(f"block {family.block!r}: no {_table_path(family.table)}")
    join = list(family.join)
    names = [f.name for f in _value_fields(family)]
    source = read_year(family.table, columns=[*join, *names], year=year, source=SOURCE)
    keys = _join_keys(source.select(join).to_pandas(types_mapper=_NULLABLE), join)
    keys["_row"] = range(len(keys))
    keys = keys.loc[keys[join].notna().all(axis=1)]
    repeated = keys.duplicated(join, keep=False)
    if repeated.any():
        some = keys.loc[repeated, join].head(3).to_dict("records")
        raise ValueError(
            f"block {family.block!r}: {family.table} of {year} repeats a ({', '.join(join)}) "
            f"in {int(repeated.sum())} rows, such as {some}"
        )
    want = _join_keys(spine, join)
    rows = want.merge(keys, how="left", on=join, validate="many_to_one")["_row"]
    taken = source.select(names).take(pa.array(rows, from_pandas=True).cast(pa.int64()))
    present = np.zeros(taken.num_rows, dtype=bool)
    for name in names:
        if name != TYB_FETCHED:
            present |= np.asarray(pc.is_valid(taken.column(name)))
    has = pd.Series(present, index=spine.index).astype("int8")
    return taken, has


def _frame(
    family: _Family, spine: pd.DataFrame, taken: pa.Table, has: pd.Series, avail: pd.Series | None
) -> pd.DataFrame:
    values = taken.to_pandas(types_mapper=pd.ArrowDtype)
    values.columns = [family.prefix + n for n in taken.column_names]
    values.index = spine.index
    out = pd.concat([spine.loc[:, list(KEYS)], values], axis=1)
    if family.avail is not None:
        assert avail is not None
        out[family.avail] = avail.astype(_UTC).where(has == 1)
    out[family.flag] = has
    return out


def _build_pre(family: _Family) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        taken, has = _joined(family, year, spine)
        return _frame(family, spine, taken, has, avail_utc(PRE, spine))

    return build


def _build_tyb(family: _Family) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        taken, has = _joined(family, year, spine)
        fetched = (
            taken.column(TYB_FETCHED).to_pandas().set_axis(spine.index)
            if TYB_FETCHED in taken.column_names
            else pd.Series(pd.NaT, index=spine.index)
        )
        fetched = pd.to_datetime(fetched, utc=True).astype(_UTC)
        post = pd.to_datetime(spine["post_utc"], utc=True).astype(_UTC)
        live = (fetched.notna() & post.notna() & (fetched < post)).astype(bool)
        return _frame(family, spine, taken, has, fetched.where(live))

    return build


def _build_cha(family: _Family) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        taken, has = _joined(family, year, spine)
        days = pd.to_datetime(spine["race_date"]).dt.date
        published = pd.to_datetime([published_at(d) for d in days], utc=True)
        avail = pd.Series(published, index=spine.index).astype(_UTC)
        return _frame(family, spine, taken, has, avail)

    return build


def _build_label(family: _Family) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        taken, has = _joined(family, year, spine)
        return _frame(family, spine, taken, has, None)

    return build


def _build_keyed(rule: str) -> Callable[[_Family], Callable[[int, pd.DataFrame], pd.DataFrame]]:
    """A block on its table's rule (#910, #924): avail from the rule when the table has one, else
    null."""

    def factory(family: _Family) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
        def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
            taken, has = _joined(family, year, spine)
            if rule == "avail":
                avail = avail_utc(family.table, spine)
            else:  # pending: no availability time yet
                avail = pd.Series(pd.NaT, index=spine.index, dtype=_UTC)
            return _frame(family, spine, taken, has, avail)

        return build

    return factory


def _prefixed(family: str) -> Callable[[str], bool]:
    return lambda name: name.startswith(f"{family}_")


_PRE_TEXT = "jrdb_pre_race: from 00:00 JST of race_date (availability.yaml)"
_TYB_TEXT = (
    "pending: tyb_fetched_utc where strictly before post_utc, else null (owner's answer, #892)"
)
_CHA_TEXT = "jrdb_workouts: from (D-1) 20:00 JST (handicap.workouts.published_at)"
_POST_TEXT = "jrdb_post_race: label_only (availability.yaml)"


def _pre(family: str) -> _Family:
    block = f"jrdb_{family}"
    return _Family(
        block,
        PRE,
        _prefixed(family),
        "jrdb_",
        "feature",
        f"has_{block}",
        f"{block}_avail_utc",
        _TYB_TEXT if family == "tyb" else _PRE_TEXT,
    )


def _post(family: str) -> _Family:
    return _Family(
        f"y_jrdb_{family}",
        POST,
        _prefixed(family),
        "y_jrdb_",
        "label",
        f"y_has_jrdb_{family}",
        None,
        _POST_TEXT,
    )


_CHA = _Family(
    "jrdb_cha",
    WORKOUTS,
    lambda name: name not in WORKOUT_KEYS,
    "jrdb_cha_",
    "feature",
    "has_jrdb_cha",
    "jrdb_cha_avail_utc",
    _CHA_TEXT,
)


def _keyed(family: str, table: str, join: tuple[str, ...], printed: str, rule: str) -> _Family:
    block = f"jrdb_{family}"
    return _Family(
        block,
        table,
        _prefixed(family),
        "jrdb_",
        "feature",
        f"has_{block}",
        f"{block}_avail_utc",
        f"{table}: {rule} (availability.yaml)",
        join,
        printed,
    )


def _keyed_block(family: str, table: str, join: tuple[str, ...], printed: str, rule: str) -> Block:
    return _block(_keyed(family, table, join, printed, rule), rule, _build_keyed(rule))


def _odds_block(table: str) -> Block:
    """An odds table's block (#924), named after it: every non-key column renamed `jrdb_<column>`,
    the race's row on each of its runners, on the table's own rule."""
    rule = block_rule(table)
    text = f"{table}: {rule} (availability.yaml)"
    if rule == "pending":
        text = f"{table}: pending, no rule in availability.yaml yet (#988)"
    family = _Family(
        table,
        table,
        lambda name: name not in ODDS_KEYS,
        "jrdb_",
        "feature",
        f"has_{table}",
        f"{table}_avail_utc",
        text,
        ("race_id",),
        "the race",
    )
    return _block(family, rule, _build_keyed(rule))


def _block(family: _Family, rule: str, build: Callable) -> Block:
    return Block(
        name=family.block,
        panel="runners",
        rule=rule,  # type: ignore[arg-type]
        sources=(SOURCE,),
        build=build(family),
        columns=lambda: _columns(family),
    )


BLOCKS = (
    *(_block(_pre(f), block_rule(PRE), _build_pre) for f in ("kyi", "cyb", "joa")),
    _block(_pre("tyb"), "pending", _build_tyb),
    _block(_pre("kka"), block_rule(PRE), _build_pre),
    _block(_CHA, "avail", _build_cha),
    *(_block(_post(f), block_rule(POST), _build_label) for f in ("sed", "skb")),
    _keyed_block("bac", RACES, ("race_id",), "the race", block_rule(RACES)),
    _keyed_block("kab", MEETINGS, ("race_date", "venue"), "the meeting day", block_rule(MEETINGS)),
    _block(_pre("oz"), block_rule(PRE), _build_keyed(block_rule(PRE))),
    *(_odds_block(table) for table in ODDS),
)
