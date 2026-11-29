"""The spine (#893): the frame's rows, one per JRA runner of every development race day from
FRAME_START, read from the jravan `runners` and `races` (`spec.read_year`, so no holdout day's
row group is read).

`build_spine(year)` returns `race_id, horse_id, race_date, venue, race_no, horse_no, post_utc,
era_pre_reform`, sorted by race_id, horse_no (nulls last), horse_id. `post_utc` is the races rule's
derived column (race_date at post_time_local, Asia/Tokyo; null without a valid post time) and
`era_pre_reform` comes from `models.v0.store.with_era` (D10 as amended, #805). A runner without a
horse_id is dropped and counted (`null_horse_id`); a repeated (race_id, horse_id) is a ValueError.
The spine's rule is the runners' (the card, from 00:00 JST of race_date): it holds every row of
the frame, so it carries no `has_` flag and no availability column.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

from horsetrack.countries.japan.frame.rules import block_rule, derived_utc
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.models.v0.store import with_era

SPINE = "spine"
COLUMNS = (*KEYS, "race_date", "venue", "race_no", "horse_no", "post_utc", "era_pre_reform")
_RUNNERS = [*KEYS, "race_date", "venue", "race_no", "horse_no"]
_RACES = ["race_id", "race_date", "post_time_local"]
_NULLABLE = {pa.int64(): pd.Int64Dtype()}.get  # integers stay integers with a null horse_no
_CARD = "runners: from 00:00 JST of race_date (availability.yaml)"


def build_spine(year: int) -> pd.DataFrame:
    """The spine rows of `year`'s development days on or after FRAME_START."""
    runners = read_year("runners", columns=_RUNNERS, year=year).to_pandas(types_mapper=_NULLABLE)
    races = read_year("races", columns=_RACES, year=year).to_pandas(types_mapper=_NULLABLE)
    unnamed = runners["horse_id"].isna()
    count("null_horse_id", int(unnamed.sum()))
    runners = runners.loc[~unnamed]
    repeated = runners.duplicated(list(KEYS), keep=False)
    if repeated.any():
        some = runners.loc[repeated, list(KEYS)].head(3).to_dict("records")
        raise ValueError(
            f"the spine of {year}: {int(repeated.sum())} runners repeat a (race_id, horse_id), "
            f"such as {some}"
        )
    posts = races[["race_id"]].assign(post_utc=derived_utc("races", races, "post_utc"))
    spine = runners.merge(posts, on="race_id", how="left", validate="many_to_one")
    spine = with_era(spine).sort_values(
        ["race_id", "horse_no", "horse_id"], na_position="last", ignore_index=True
    )
    return spine.loc[:, list(COLUMNS)]


def _columns() -> list[Column]:
    def card(name: str, kind: str, dtype: str, note: str = "") -> Column:
        return Column(name, kind, dtype, f"jravan/runners.{name}", _CARD, note=note)

    return [
        card("race_id", "key", "string"),
        card("horse_id", "key", "string", "a runner without one is dropped (null_horse_id)"),
        card("race_date", "feature", "date32"),
        card("venue", "feature", "string"),
        card("race_no", "feature", "int64"),
        card("horse_no", "feature", "int64", "null for an undrawn runner (#394)"),
        Column(
            "post_utc",
            "feature",
            "timestamp[us, UTC]",
            "jravan/races.race_date + post_time_local",
            "races: derived post_utc, Asia/Tokyo; from 00:00 JST of race_date (availability.yaml)",
            note="null without a valid post time",
        ),
        Column(
            "era_pre_reform",
            "feature",
            "int8",
            "jravan/runners.race_date (models.v0.store.with_era)",
            _CARD,
            note="1 before 2014-06-07, else 0 (D10 as amended, #805)",
        ),
    ]


BLOCKS = (
    Block(
        name=SPINE,
        panel="runners",
        rule=block_rule("runners"),
        sources=("jravan",),
        build=lambda year, _spine: build_spine(year),
        columns=_columns,
    ),
)
