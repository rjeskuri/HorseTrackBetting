"""The JRA-VAN history captures the frame keeps and its named board checkpoints (#899, #1199;
docs/specs/frame.md, "The capture panel" and "The board checkpoint blocks"), on a day file of
`processed/jravan/odds_timeseries/` (`logger.compact.SCHEMA` columns) under #792's rule
(docs/specs/board-at-t.md, "JRA-VAN history: stamp plus lag").

- The grid, declared here once (#1199) and used by the JRA-VAN board and pair blocks and the
  Team-Nave late-board blocks: `GRID` ('open', 'eve', 'morning', 't60' to 't10' every 5 minutes,
  then 't5' to 't1'), `LEGACY` ('t11', 't6', kept until nothing reads them) and
  `CHECKPOINTS = GRID + LEGACY`, every name `checkpoint_rows` accepts. `MINUTES` gives each
  t-name's minutes before the post.
- A capture is the rows of a race sharing a `snapshot_utc` (its stamp); the post is the row's
  `post_utc`, the race date the date in its race_id. A row stamped fewer than `post_close_min`
  minutes before its post is post-close and never kept; a row without a post is never kept.
- `kept_captures(day, lag=)`: every row of the kept captures with its `kind`: 'eve' (each race's
  latest capture stamped before 00:00 JST of its race date), 'morning' (its first capture stamped
  at or after 07:00 JST, `PANEL_MORNING_JST`; not the 09:00 JST morning checkpoint) and 'window'
  (every capture stamped from post - 60 min to post - post_close_min, both ends included). A
  capture keeps one kind, eve before morning before window.
- `checkpoint_rows(day, checkpoint=, lag=)`: one row per (race_id, pool, combination), `__pool__`
  totals included, each checkpoint computed from the day file alone:
  - 'open': the race's first board of each pool: every row of the pool at the earliest stamp of
    the race's rows of that pool with a post and stamped at or before post - post_close_min (a
    combination that capture lacks is not taken from a later one). Taken per pool because a
    race's first capture may hold one pool only (a QUINELLA-only first capture), which would
    leave the other pools without an open board;
  - 'eve': the rows of the kept eve capture;
  - 'morning': the as-of board at 09:00 JST of the race date (`MORNING_CHECKPOINT_JST`): the
    latest non-post-close row of each (pool, combination) stamped at or before then, so a race
    with no race-day capture by 09:00 JST gets its eve rows and a race with no row by then has
    none;
  - 't<k>': the latest non-post-close row of the whole day stamped at or before
    post - max(k, post_close_min) min, so at t11 and t6 the board those rows make is
    `board.snapshot.history_checkpoint`.
  A `__pool__` row without an investment is no total and is skipped, as the board skips it. At one
  stamp the later row wins.
- `checkpoint_utc(checkpoint, race_ids, posts, stamps)`: when a board at the checkpoint is read,
  per row: post - k min at 't<k>', 00:00 JST of the race date at 'eve', 09:00 JST at 'morning'
  and the row's own stamp at 'open'. A board's age at its checkpoint is that time - its stamp.
- `is_scratch(status)`: true where a WIN or PLACE row's status_raw, stripped of padding, is one of
  `SCRATCH_TEXTS`: 'SCR' (our logs) or JRA-VAN's '****' (cancelled after sale) and '----'
  (cancelled before sale); '0000' (no votes) is no scratch (docs/specs/jravan.md).

The history rows carry no fetch time, so stamps alone decide; availability is stamp + lag_s.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from horsetrack.countries.japan.board.snapshot import SCRATCH_TEXTS, BoardLag
from horsetrack.countries.japan.odds_log import POOL_TOTAL

GRID = (
    "open",
    "eve",
    "morning",
    "t60",
    "t55",
    "t50",
    "t45",
    "t40",
    "t35",
    "t30",
    "t25",
    "t20",
    "t15",
    "t10",
    "t5",
    "t4",
    "t3",
    "t2",
    "t1",
)
LEGACY = ("t11", "t6")  # #900's, kept until nothing reads them; no new consumer uses them
CHECKPOINTS = GRID + LEGACY
_NAMED = ("open", "eve", "morning")  # the checkpoints not set by minutes before the post
MINUTES = {cp: int(cp.removeprefix("t")) for cp in CHECKPOINTS if cp not in _NAMED}
WINDOW_MIN = 60  # the window opens at post - 60 min
PANEL_MORNING_JST = timedelta(hours=7)  # the panel's morning kind: the first at or after 07:00
MORNING_CHECKPOINT_JST = timedelta(hours=9)  # the morning checkpoint: the board at 09:00 JST
_KEY = ["race_id", "pool", "combination"]
_ORDER = "__row_order__"


def kept_captures(day: pd.DataFrame, *, lag: BoardLag) -> pd.DataFrame:
    """The rows of `day`'s kept captures, its columns plus `kind`, in `day`'s order."""
    stamp, post = day["snapshot_utc"], day["post_utc"]
    on_board = post.notna() & (stamp <= post - pd.Timedelta(minutes=lag.post_close_min))
    midnight = _race_midnight_utc(day["race_id"])
    races = day["race_id"]
    eve = _per_race(stamp.where(on_board & (stamp < midnight)), races, "max")
    morning = _per_race(
        stamp.where(on_board & (stamp >= midnight + PANEL_MORNING_JST)), races, "min"
    )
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
    stamp, post = day["snapshot_utc"], day["post_utc"]
    if checkpoint in MINUTES:
        minutes = max(MINUTES[checkpoint], lag.post_close_min)
        rows = day.loc[post.notna() & (stamp <= post - pd.Timedelta(minutes=minutes))]
    elif checkpoint == "eve":
        kept = kept_captures(day, lag=lag)
        rows = kept.loc[kept["kind"] == checkpoint, list(day.columns)]
    else:
        on_board = post.notna() & (stamp <= post - pd.Timedelta(minutes=lag.post_close_min))
        if checkpoint == "open":  # each pool's first board: a pool may open on its own stamp
            first = stamp.where(on_board).groupby([day["race_id"], day["pool"]], sort=False)
            rows = day.loc[stamp.eq(first.transform("min")).to_numpy(bool)]
        else:  # morning
            nine = _race_midnight_utc(day["race_id"]) + MORNING_CHECKPOINT_JST
            rows = day.loc[(on_board & (stamp <= nine)).to_numpy(bool)]
    total = rows["combination"] == POOL_TOTAL
    rows = rows.loc[~(total & rows["investment"].isna())]
    ordered = rows.assign(**{_ORDER: np.arange(len(rows))}).sort_values(
        [*_KEY, "snapshot_utc", _ORDER]
    )
    latest = ordered.drop_duplicates(_KEY, keep="last").sort_values(_ORDER)
    return latest.drop(columns=_ORDER)


def checkpoint_utc(
    checkpoint: str, race_ids: pd.Series, posts: pd.Series, stamps: pd.Series
) -> pd.Series:
    """When a board at `checkpoint` is read, per row of three columns of one frame (UTC): post -
    k min at t<k>, 00:00 JST of the race date at eve, 09:00 JST at morning, the row's stamp at
    open."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"no checkpoint {checkpoint!r} (have {CHECKPOINTS})")
    if checkpoint in MINUTES:
        return pd.to_datetime(posts, utc=True) - pd.Timedelta(minutes=MINUTES[checkpoint])
    if checkpoint == "open":
        return pd.to_datetime(stamps, utc=True)
    midnight = pd.to_datetime(_race_midnight_utc(race_ids), utc=True)
    return midnight + (MORNING_CHECKPOINT_JST if checkpoint == "morning" else timedelta(0))


def checkpoint_time_text(checkpoint: str) -> str:
    """`checkpoint_utc`'s time at `checkpoint` in words, for the column notes."""
    if checkpoint in MINUTES:
        return f"post - {MINUTES[checkpoint]} min"
    return {
        "open": "the stamp itself (0)",
        "eve": "00:00 JST of the race date",
        "morning": "09:00 JST of the race date",
    }[checkpoint]


def is_scratch(status: pd.Series) -> pd.Series:
    """True where a WIN or PLACE row's status_raw, stripped of padding, marks a scratch: 'SCR' (our
    logs) or JRA-VAN's '****' (cancelled after sale) and '----' (cancelled before sale)."""
    text = status.astype("string").str.strip()
    return text.isin(SCRATCH_TEXTS).fillna(False).astype(bool)


def _race_midnight_utc(race_ids: pd.Series) -> pd.Series:
    """00:00 JST of the date in each race_id (`jra:<YYYY-MM-DD>:<VENUE>:<NN>`), in UTC, on
    `race_ids`' index (a timestamp dtype even when empty, so an empty day compares)."""
    unique = pd.Series(race_ids.dropna().unique(), dtype=object)
    dates = pd.to_datetime(unique.str.split(":").str[1], format="%Y-%m-%d")
    midnights = dates.dt.tz_localize("Asia/Tokyo").dt.tz_convert("UTC").set_axis(unique.to_numpy())
    return midnights.reindex(race_ids.to_numpy(object)).set_axis(race_ids.index)


def _per_race(values: pd.Series, races: pd.Series, how: str) -> pd.Series:
    """`how` ('max' or 'min') of `values` per race, on each row; NaT where a race has none."""
    return values.groupby(races, sort=False).transform(how)
