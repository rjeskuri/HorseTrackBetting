"""The form-history runs table (#907): the long block `runs`, one row per run of a horse, and
`load_runs`, its column-scoped reader.

Every JRA run comes from the jravan `runners` with its `races` row, and every NAR or overseas run
from the jravan form tables (`jravan.runners.FORM_RUNNERS` with `jravan.races.FORM_RACES`, #377),
all read through `spec.read_year` (`models.v0.store.read_store_table(..., source='jravan',
full_era=True)`) over the whole of a race year, so no holdout day's row group is read. The form
history starts long before the frame's rows, so the block starts in RUNS_FIRST_YEAR and builds a
year with only form runs too. A runner without a horse_id is dropped and counted
(`null_horse_id`), and so is one whose horse_id is JV-Data's all-zero "unset" code
(`unset_horse_id`: no horse to carry the run's form). A run whose race is missing keeps null race
attributes (`without_race`), and a repeated (horse_id, race_date, race_id) is a ValueError.

The race attributes come from the run's own race, the rest from the runner (its own
`finish_time_s`, not the race's winning time). A JRA run's `win_odds` is read in every era (a
price read, `touches_price=True` with `full_era`, D10 as amended); a form run's is null and never
scanned, as in `jravan.horse_runs`: a form run is never a price. `avail_utc` is the horse_runs rule
of availability.yaml (00:00 Asia/Tokyo of the day after race_date), through `rules.avail_utc`.
Rows are sorted by the key (horse_id, race_date, race_id) and written as an Arrow table in the
store's types.

Only derivations read this table (D20: the form tables feed form, never a row of the frame).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import date, datetime

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.frame import rules
from horsetrack.countries.japan.frame.spec import Block, Column, block_file, count, frame_dir
from horsetrack.countries.japan.frame.spec import read_year as _read_year
from horsetrack.countries.japan.jravan.races import FORM_RACES
from horsetrack.countries.japan.jravan.runners import FORM_RUNNERS

RUNS = "runs"
RULE_TABLE = "horse_runs"  # availability.yaml: a past run is known from 00:00 JST of the next day
RUNS_FIRST_YEAR = 1954  # the first race year of the jravan races
KEY = ("horse_id", "race_date", "race_id")
UNSET_HORSE_ID = "^0+$"  # JV-Data's all-zero code: no horse named (an unregistered foreign runner)
ID_COLUMNS = ("horse_id", "race_id", "race_date", "jurisdiction", "venue", "race_no")
RACE_COLUMNS = (
    "distance_m", "surface", "course_config", "going", "race_class", "race_class_raw",
    "weight_type", "prize", "field_size", "post_time_local", "status",
)  # fmt: skip
RUNNER_COLUMNS = (
    "horse_no", "bracket", "draw", "sex", "age", "jockey_code", "jockey_name", "trainer_code",
    "trainer_name", "actual_wt_kg", "horse_wt_kg", "horse_wt_change_kg", "is_scratched",
    "finish_pos", "placing_code", "dead_heat", "lbw_lengths", "running_positions", "finish_time_s",
    "last_3f_s", "win_odds", "win_fav_rank",
)  # fmt: skip
PRICE = "win_odds"
AVAIL = "avail_utc"
_UTC = pa.timestamp("us", tz="UTC")
# (races table, runners table, priced): the JRA pair, its win_odds read; the form pair, never
_PAIRS = (("races", "runners", True), (FORM_RACES, FORM_RUNNERS, False))
_YEAR_FILE = re.compile(r"[0-9]{4}\.parquet")
_NULLABLE = {pa.int64(): pd.Int64Dtype(), pa.bool_(): pd.BooleanDtype()}.get
_EARLIEST = date(RUNS_FIRST_YEAR, 1, 1)


def _schema() -> pa.Schema:
    races, runners = arrow_schema("races"), arrow_schema("runners")
    return pa.schema(
        [
            *(runners.field(c) for c in ID_COLUMNS),
            *(races.field(c) for c in RACE_COLUMNS),
            *(runners.field(c) for c in RUNNER_COLUMNS),
            pa.field(AVAIL, _UTC),
        ]
    )


SCHEMA = _schema()


def build_runs(year: int) -> pa.Table:
    """Every run of `year`'s development days, JRA and form, sorted by KEY."""
    parts = [_runs(year, *pair) for pair in _PAIRS]
    table = pa.concat_tables(parts)
    keys = table.select(list(KEY)).to_pandas()
    repeated = keys.duplicated(keep=False)
    if repeated.any():
        some = keys.loc[repeated].head(3).to_dict("records")
        raise ValueError(
            f"the runs of {year}: {int(repeated.sum())} runs repeat a (horse_id, race_date, "
            f"race_id), such as {some}"
        )
    return table.take(pc.sort_indices(table, [(k, "ascending") for k in KEY])).combine_chunks()


def _runs(year: int, races_table: str, runners_table: str, priced: bool) -> pa.Table:
    """The runs of one races and runners pair in `year`, in SCHEMA."""
    wanted = [*ID_COLUMNS, *(c for c in RUNNER_COLUMNS if priced or c != PRICE)]
    runners = _read(runners_table, wanted, year, touches_price=priced)
    if not priced:
        runners = runners.append_column(PRICE, pa.nulls(runners.num_rows, pa.float64()))
    named = runners.filter(pc.is_valid(runners["horse_id"]))
    count("null_horse_id", runners.num_rows - named.num_rows)
    unset = pc.match_substring_regex(named["horse_id"], UNSET_HORSE_ID)
    count("unset_horse_id", pc.sum(unset).as_py() or 0)
    named = named.filter(pc.invert(unset))
    count(f"runs_{runners_table}", named.num_rows)
    if not named.num_rows:
        return SCHEMA.empty_table()
    races = _read(races_table, ["race_id", *RACE_COLUMNS], year, touches_price=False)
    race_ids = races["race_id"].combine_chunks()
    if len(pc.unique(race_ids)) != len(race_ids):
        raise ValueError(f"{races_table} of {year}: a race_id repeats")
    at = pc.index_in(named["race_id"], value_set=race_ids)
    count("without_race", at.null_count)
    race = races.take(at)
    dates = pd.DataFrame({"race_date": named["race_date"].to_pandas()})
    avail = pa.array(rules.avail_utc(RULE_TABLE, dates), type=_UTC)
    picked = {AVAIL: avail, **{c: race[c] for c in RACE_COLUMNS}}
    picked.update({c: named[c] for c in SCHEMA.names if c not in picked})
    return pa.table({f.name: picked[f.name].cast(f.type) for f in SCHEMA}, schema=SCHEMA)


def _read(table: str, columns: Sequence[str], year: int, *, touches_price: bool) -> pa.Table:
    return _read_year(
        table,
        columns=columns,
        year=year,
        start=_EARLIEST,
        touches_price=touches_price,
        full_era=True,
    )


def load_runs(
    years: Iterable[int] | None = None,
    *,
    columns: Sequence[str] | None = None,
    horse_ids: Iterable[str] | None = None,
    before: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The built runs of `years` (None: every built year), with exactly `columns` in that order
    (None: every declared column), only `horse_ids`' runs, and only the runs known at `before`
    (`avail_utc <= before`, an aware time). Only the named columns and the filters' are decoded."""
    names = list(SCHEMA.names) if columns is None else list(columns)
    unknown = [c for c in names if c not in SCHEMA.names]
    if unknown:
        raise ValueError(f"the runs have no column(s) {unknown}: they are {SCHEMA.names}")
    folder = frame_dir() / block_file(BLOCKS[0], 0).parent
    if years is None:
        files = sorted(p for p in folder.glob("*.parquet") if _YEAR_FILE.fullmatch(p.name))
    else:
        files = [folder / block_file(BLOCKS[0], y).name for y in sorted(set(years))]
        files = [p for p in files if p.is_file()]
    keep = None
    if horse_ids is not None:
        ids = pa.array([str(h) for h in horse_ids], pa.string())
        keep = ds.field("horse_id").isin(ids)
    if before is not None:
        at = pd.Timestamp(before)
        if at.tzinfo is None:
            raise ValueError(f"before must be an aware time, got {before!r}")
        known = ds.field(AVAIL) <= pa.scalar(at.tz_convert("UTC").to_pydatetime(), _UTC)
        keep = known if keep is None else keep & known
    if not files:
        table = SCHEMA.empty_table().select(names)
    else:
        dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
        table = dataset.to_table(columns=names, filter=keep)
    return table.to_pandas(types_mapper=_NULLABLE)


def _columns() -> list[Column]:
    form = f"jravan/{FORM_RUNNERS}"
    form_race_table = f"jravan/{FORM_RACES}"
    after = f"{RULE_TABLE}: from 00:00 JST of the day after race_date (availability.yaml)"

    def column(name: str, kind: str, table: str, form_table: str, note: str = "") -> Column:
        dtype = str(SCHEMA.field(name).type)
        source = f"jravan/{table}.{name}; {form_table}.{name}"
        return Column(name, kind, dtype, source, after, note=note)  # type: ignore[arg-type]

    out = []
    for name in ID_COLUMNS:
        out.append(column(name, "key", "runners", form))
    for name in RACE_COLUMNS:
        out.append(column(name, "feature", "races", form_race_table, "null without the run's race"))
    for name in RUNNER_COLUMNS:
        if name == PRICE:
            out.append(
                Column(
                    PRICE,
                    "feature",
                    str(SCHEMA.field(PRICE).type),
                    "jravan/runners.win_odds",
                    after,
                    note="a JRA run's final Win odds in every era; null for a form run",
                )
            )
        else:
            out.append(column(name, "feature", "runners", form))
    out.append(
        Column(
            AVAIL,
            "avail",
            "timestamp[us, UTC]",
            "jravan/runners.race_date",
            f"{after}: rules.avail_utc('{RULE_TABLE}', ...)",
        )
    )
    return out


BLOCKS = (
    Block(
        name=RUNS,
        panel="long",
        rule=rules.block_rule(RULE_TABLE),
        sources=("jravan",),
        build=lambda year, _spine: build_runs(year),
        columns=_columns,
        key=KEY,
        first_year=RUNS_FIRST_YEAR,
        from_spine=False,
    ),
)
