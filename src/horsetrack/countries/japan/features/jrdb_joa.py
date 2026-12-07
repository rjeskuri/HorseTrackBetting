"""The JRDB JOA concept `jrdb_joa` (#1225; docs/feature-spec.md 1.1, 1.2, 1.3, 2.7).

Inputs: the frame block `jrdb_joa` (with `jrdb_joa_avail_utc` and `has_jrdb_joa`) and the built
`board_<cp>` blocks, read column-scoped and joined to the spine on (race_id, horse_id); and the JRDB
year-pack check's excluded-field list (`jrdb.yearpack`), without which it refuses to build.
Availability, the reasons of a missing item and the helpers are `jrdb`'s, with `FIRST_DAY` as the
start of coverage (#984).

- `INDICES`: frame columns kept as numbers (feature name = column name): the CID scores, the LS
  index and both BB marks with their rates (spec 2.7). A printed 0 is a value; no order of the mark
  codes is assumed.
- `CODES`: `ls_eval` and `em`, kept as native categorical strings (spec 1.3).
- `jrdb_joa_printed`: 1 where JOA printed the runner and it is available, 0 where it did not.
- `jrdb_joa_base_odds_log_ratio`: ln(JOA base odds / the win odds of the latest eligible board row).
- `jrdb_joa_ls_index_rank_gap`, `jrdb_joa_cid_rank_gap`: the index's rank in the race (1 = highest)
  minus the price rank (1 = lowest eligible board odds), over the race's runners with both.
- The raw base odds, base place odds and horse name are not features.

No live builder yet: the frame holds no race-day JRDB rows. D21: every value built here stays under
the data dir.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from horsetrack.countries.japan.features import jrdb
from horsetrack.countries.japan.features.registry import Concept, Feature, Fill

NAME = "jrdb_joa"
FAMILY = "joa"
FIRST_DAY = date(2003, 10, 4)  # docs/feature-spec.md 2.7
INDICES = tuple(
    f"jrdb_joa_{f}"
    for f in (
        "cid_training_score",
        "cid_stable_score",
        "cid_score",
        "cid",
        "ls_index",
        "stable_bb_mark",
        "stable_bb_win_return",
        "stable_bb_top2_rate",
        "jockey_bb_mark",
        "jockey_bb_win_return",
        "jockey_bb_top2_rate",
    )
)
CODES = ("jrdb_joa_ls_eval", "jrdb_joa_em")
BASE_ODDS = "jrdb_joa_base_odds"
PRINTED = "jrdb_joa_printed"
RATIO = "jrdb_joa_base_odds_log_ratio"
RANK_GAPS = {
    "jrdb_joa_ls_index": "jrdb_joa_ls_index_rank_gap",
    "jrdb_joa_cid": "jrdb_joa_cid_rank_gap",
}
_ERA = "JRDB JOA from 2003-10-04 (#984)"


def _features() -> tuple[Feature, ...]:
    own = {"concept": NAME, "era_note": _ERA}
    return (
        *(jrdb._number_feature(column, **own) for column in INDICES),
        *(jrdb._code_feature(column, **own) for column in CODES),
        *jrdb._market_features(FAMILY, PRINTED, BASE_ODDS, RATIO, RANK_GAPS, **own),
    )


def build(rows: pd.DataFrame, decision: str, year: int) -> pd.DataFrame:
    """Every feature of the concept for `rows` (keys, race_date, post_utc) of `year`."""
    sp = jrdb._spine(rows, decision)
    excluded = jrdb._excluded_columns()
    columns = [*INDICES, *CODES, BASE_ODDS]
    src = jrdb._source(FAMILY, year, columns, sp.index, sp.at, sp.day, excluded, FIRST_DAY)
    jrdb._put_columns(sp, {FAMILY: src}, INDICES, CODES)
    jrdb._put_market(sp, src, year, PRINTED, BASE_ODDS, RATIO, RANK_GAPS)
    return pd.DataFrame(sp.out)


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


FEATURES = _features()
# fill: the owner's wave-3 rule (2026-12-07, #1287), fold mean by declaration
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=None, fill=Fill.FOLD_MEAN)
