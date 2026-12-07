"""The reference concept `debut` (#1211; docs/feature-spec.md 1.5): `is_debut` and `first_jra_run`.

A run is a row of the frame's long block `runs` (JRA-VAN: JRA, NAR and overseas runs from 1954)
that is not scratched (`is_scratched`, as `research/debut_mining.py`): a scratched entry never ran.
It is prior once known: its `avail_utc` (the horse_runs rule, 00:00 JST of the day after its
race_date) at or before the decision time, post_utc minus 3 or 10 minutes, so a run on the same
day never is; a row without a post time is decided at 00:00 JST of its race day, which selects the
same runs, since a run becomes known on a day boundary. Holdout days' runs are dropped in the scan.

- `is_debut` = 1 when the horse has no prior run in any jurisdiction, else 0.
- `first_jra_run` = 1 when it has a prior run (NAR or overseas) but no prior JRA run, else 0; a true
  debut is 0, so the two flags never both hold (spec 1.5: a NAR or overseas horse's first JRA run).
- A runner under JV-Data's unset horse_id (all zeros: an unregistered foreign horse, no run of it
  in `runs`) has neither: NaN with the reason `history_absent`.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`), and it reads the runs files up to the rows'
last year, column-scoped and narrowed to the rows' horses in the scan.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    decision_utc,
    development_days,
    year_files,
)
from horsetrack.countries.japan.frame.blocks.runs import (
    BLOCKS as RUNS_BLOCKS,
)
from horsetrack.countries.japan.frame.blocks.runs import (
    RUNS_FIRST_YEAR,
    SCHEMA,
    UNSET_HORSE_ID,
)
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, frame_dir

NAME = "debut"
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
TOKYO = "Asia/Tokyo"
_KNOWN = (
    "known once its avail_utc (00:00 JST of the day after its race_date) is at or before the "
    "decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a post time)"
)
_COMMON = {
    "concept": NAME,
    "inputs": ("frame:spine", "frame:runs"),
    "availability": (
        "block: runs (horse_runs: a run is known from 00:00 JST of the day after its race_date, "
        "availability.yaml) at or before the decision time post_utc - 3 or 10 minutes; the row "
        "itself the spine's (runners: from 00:00 JST of race_date)"
    ),
    "reasons": frozenset({Reason.HISTORY_ABSENT}),
    "transform": "none: 0 or 1",
    "era_note": (
        "the runs block holds JRA-VAN runs of every jurisdiction from 1954; a NAR or overseas "
        "start missing from JRA-VAN's form tables is not seen, so its horse reads as a debut; NaN "
        "(history_absent) for an unset horse_id"
    ),
}
IS_DEBUT = Feature(
    name="is_debut",
    formula=(
        "1 when the horse has no run in any jurisdiction (JRA, NAR or overseas; a scratched entry "
        f"is no run) {_KNOWN}, else 0"
    ),
    **_COMMON,
)
FIRST_JRA_RUN = Feature(
    name="first_jra_run",
    formula=(
        "1 when the horse has a NAR or overseas run but no JRA run, each "
        f"{_KNOWN}, else 0; a true debut (no run anywhere) is 0, so is_debut and first_jra_run "
        "never both hold (#1211 ruling)"
    ),
    **_COMMON,
)


def _first_known(horse_ids: Iterable[str], last_year: int) -> tuple[pd.Series, pd.Series]:
    """Per horse, when its first run of any jurisdiction and its first JRA run become known (the
    earliest avail_utc), over the runs files up to `last_year` without holdout days."""
    ids = sorted(set(horse_ids))
    folder = frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent
    files = year_files(folder, last_year)
    empty = pd.Series([], dtype="datetime64[us, UTC]")
    if not ids or not files:
        return empty, empty
    for path in files:
        add_input(path)
    scratched = ds.field("is_scratched")
    keep = (
        development_days(date(RUNS_FIRST_YEAR, 1, 1), date(last_year, 12, 31))
        & ds.field("horse_id").isin(pa.array(ids, pa.string()))
        & (scratched.is_null() | ~scratched)
    )
    dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
    runs = dataset.to_table(columns=["horse_id", "jurisdiction", "avail_utc"], filter=keep)
    runs = runs.to_pandas()
    first_any = runs.groupby("horse_id")["avail_utc"].min()
    first_jra = runs.loc[runs["jurisdiction"] == "jra"].groupby("horse_id")["avail_utc"].min()
    return first_any, first_jra


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """`is_debut` and `first_jra_run` of `rows` (keys, race_date, post_utc) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the debut rows need the columns {missing}")
    horse = rows["horse_id"].astype(str).reset_index(drop=True)
    at = decision_utc(rows, decision).reset_index(drop=True)
    day_start = pd.to_datetime(rows["race_date"].reset_index(drop=True)).dt.tz_localize(TOKYO)
    at = at.where(at.notna(), day_start.dt.tz_convert("UTC"))
    unset = horse.str.contains(UNSET_HORSE_ID, regex=True).to_numpy()
    first_any, first_jra = _first_known(horse[~unset], last_year)
    # reindex, not map: an empty tz-aware mapper breaks Series.map under pandas 3
    prior = (first_any.reindex(horse).set_axis(horse.index) <= at).to_numpy()
    prior_jra = (first_jra.reindex(horse).set_axis(horse.index) <= at).to_numpy()
    is_debut = np.where(unset, np.nan, np.where(prior, 0.0, 1.0))
    first_jra_run = np.where(unset, np.nan, np.where(prior & ~prior_jra, 1.0, 0.0))
    reason = pd.Series(np.where(unset, Reason.HISTORY_ABSENT.value, None), dtype=object)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str).reset_index(drop=True),
            "horse_id": horse,
            IS_DEBUT.name: is_debut,
            IS_DEBUT.name + REASON_SUFFIX: reason,
            FIRST_JRA_RUN.name: first_jra_run,
            FIRST_JRA_RUN.name + REASON_SUFFIX: reason.copy(),
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the runs known
    at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the debut live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: the owner's wave-3 rule (2026-12-07, #1287), fold mean by declaration
CONCEPT = Concept(
    name=NAME,
    features=(IS_DEBUT, FIRST_JRA_RUN),
    history=history,
    live=live,
    fill=Fill.FOLD_MEAN,
)
