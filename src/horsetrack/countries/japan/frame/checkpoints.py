"""The JRA-VAN history captures the frame keeps and its named board checkpoints (#899,
docs/specs/frame.md, "The capture panel"), on a day file of `processed/jravan/odds_timeseries/`
(`logger.compact.SCHEMA` columns) under #792's rule (docs/specs/board-at-t.md, "JRA-VAN history:
stamp plus lag").

- A capture is the rows of a race sharing a `snapshot_utc` (its stamp); the post is the row's
  `post_utc`, the race date the date in its race_id. A row stamped fewer than `post_close_min`
  minutes before its post is post-close and never kept; a row without a post is never kept.
- `kept_captures(day, lag=)`: every row of the kept captures with its `kind`: 'eve' (each race's
  latest capture stamped before 00:00 JST of its race date), 'morning' (its first capture stamped
  at or after 07:00 JST) and 'window' (every capture stamped from post - 60 min to post -
  post_close_min, both ends included). A capture keeps one kind, eve before morning before window.
- `checkpoint_rows(day, checkpoint=, lag=)`: one row per (race_id, pool, combination), `__pool__`
  totals included: the latest row of that kind for 'eve' and 'morning'; for 't<k>' the latest
  non-post-close row of the whole day stamped at or before post - k min, so at t11 and t6 the board
  those rows make is `board.snapshot.history_checkpoint`. A `__pool__` row without an investment
  is no total and is skipped, as the board skips it. At one stamp the later row wins.
- `is_scratch(status)`: true where a WIN or PLACE row's status_raw, stripped of padding, is one of
  `SCRATCH_TEXTS`: 'SCR' (our logs) or JRA-VAN's '****' (cancelled after sale) and '----'
  (cancelled before sale); '0000' (no votes) is no scratch (docs/specs/jravan.md).

The history rows carry no fetch time, so stamps alone decide; availability is stamp + lag_s.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from horsetrack.countries.japan.board.snapshot import SCRATCHED, BoardLag
from horsetrack.countries.japan.odds_log import POOL_TOTAL

CHECKPOINTS = ("eve", "morning", "t60", "t30", "t20", "t11", "t6")
MINUTES = {"t60": 60, "t30": 30, "t20": 20, "t11": 11, "t6": 6}
WINDOW_MIN = 60  # the window opens at post - 60 min
MORNING_JST = timedelta(hours=7)  # the morning capture: the first at or after 07:00 JST
# a WIN or PLACE status_raw (stripped) that scratches the runner: ours, and JRA-VAN's cancel texts
# (docs/specs/jravan.md); '0000' (no votes) is not one
SCRATCH_TEXTS = (SCRATCHED, "****", "----")
_KEY = ["race_id", "pool", "combination"]
_ORDER = "__row_order__"


def kept_captures(day: pd.DataFrame, *, lag: BoardLag) -> pd.DataFrame:
    """The rows of `day`'s kept captures, its columns plus `kind`, in `day`'s order."""
    stamp, post = day["snapshot_utc"], day["post_utc"]
    on_board = post.notna() & (stamp <= post - pd.Timedelta(minutes=lag.post_close_min))
    midnight = _race_midnight_utc(day["race_id"])
    races = day["race_id"]
    eve = _per_race(stamp.where(on_board & (stamp < midnight)), races, "max")
    morning = _per_race(stamp.where(on_board & (stamp >= midnight + MORNING_JST)), races, "min")
    window = on_board & (stamp >= post - pd.Timedelta(minutes=WINDOW_MIN))
    kind = pd.Series(
        np.select(
            [stamp.eq(eve).to_numpy(bool), stamp.eq(morning).to_numpy(bool), window.to_numpy(bool)],
            ["eve", "morning", "window"],
            default="",
        ),
        index=day.index,
    )
    kept = day.loc[kind != ""].copy()
    kept["kind"] = kind.loc[kept.index].astype(object)
    return kept


def checkpoint_rows(day: pd.DataFrame, *, checkpoint: str, lag: BoardLag) -> pd.DataFrame:
    """The rows of `day` on the board named `checkpoint`, one per (race_id, pool, combination),
    in `day`'s columns."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"no checkpoint {checkpoint!r} (have {CHECKPOINTS})")
    if checkpoint in MINUTES:
        stamp, post = day["snapshot_utc"], day["post_utc"]
        minutes = max(MINUTES[checkpoint], lag.post_close_min)
        rows = day.loc[post.notna() & (stamp <= post - pd.Timedelta(minutes=minutes))]
    else:
        kept = kept_captures(day, lag=lag)
        rows = kept.loc[kept["kind"] == checkpoint, list(day.columns)]
    total = rows["combination"] == POOL_TOTAL
    rows = rows.loc[~(total & rows["investment"].isna())]
    ordered = rows.assign(**{_ORDER: np.arange(len(rows))}).sort_values(
        [*_KEY, "snapshot_utc", _ORDER]
    )
    latest = ordered.drop_duplicates(_KEY, keep="last").sort_values(_ORDER)
    return latest.drop(columns=_ORDER)


def is_scratch(status: pd.Series) -> pd.Series:
    """True where a WIN or PLACE row's status_raw, stripped of padding, marks a scratch: 'SCR' (our
    logs) or JRA-VAN's '****' (cancelled after sale) and '----' (cancelled before sale)."""
    text = status.astype("string").str.strip()
    return text.isin(SCRATCH_TEXTS).fillna(False).astype(bool)


def _race_midnight_utc(race_ids: pd.Series) -> pd.Series:
    """00:00 JST of the date in each race_id (`jra:<YYYY-MM-DD>:<VENUE>:<NN>`), in UTC."""
    unique = pd.Series(race_ids.dropna().unique())
    dates = pd.to_datetime(unique.str.split(":").str[1], format="%Y-%m-%d")
    midnights = dates.dt.tz_localize("Asia/Tokyo").dt.tz_convert("UTC")
    return race_ids.map(dict(zip(unique, midnights, strict=True)))


def _per_race(values: pd.Series, races: pd.Series, how: str) -> pd.Series:
    """`how` ('max' or 'min') of `values` per race, on each row; NaT where a race has none."""
    return values.groupby(races, sort=False).transform(how)
