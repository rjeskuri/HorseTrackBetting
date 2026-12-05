"""The WIN and PLACE board checkpoint blocks (#900, #1199; docs/specs/frame.md, "The board
checkpoint blocks"): `board_<cp>` for each cp in `frame.checkpoints.CHECKPOINTS` (the grid and
the legacy t11 and t6), one row per spine runner holding the race's board at that checkpoint.

- The board of a race at cp is `checkpoint_rows(day, checkpoint=cp, lag=)` applied to each of the
  year's JRA-VAN history day files, read as the capture panel reads them (`captures.read_days`:
  one day at a time, column-scoped, no holdout day opened, under `captures.board_lag()`). So open
  is each pool's first board, eve the kept eve capture, morning the as-of board at 09:00 JST and
  t60 to t1 the latest non-post-close row of each (pool, combination) stamped at or before
  post - max(k, post_close_min) min, whether or not the panel keeps that capture: t11 and t6 are
  `board.snapshot.history_checkpoint`. For every checkpoint but eve and open (capture rules, read
  on the whole day file) only the WIN and PLACE rows and the four pool totals are read (each
  (pool, combination) is taken on its own).
- Per runner (the spine's horse_no): `stamp_utc`, the stamp of its WIN row used (its PLACE row's
  without one); `age_s`, the board's age at its checkpoint in seconds, the checkpoint's time
  (`checkpoints.checkpoint_utc`: post - k min at t<k>, 00:00 JST of the race date at eve, 09:00
  JST at morning, the stamp itself at open) - that stamp; `win_odds`, `place_lo`, `place_hi`
  (null where unpriced or scratched); `scratched` (the WIN or PLACE row used is 'SCR', '****' or
  '----'); the race's `__pool__` investments of WIN, PLACE, BRACKET_QUINELLA and QUINELLA on that
  board; `avail_utc`, the latest stamp + lag_s among the race's WIN, PLACE and pool-total rows
  used; and `has_board_<cp>` (1 when the runner has a WIN or PLACE row at cp, else 0 with every
  other column null). Counted: `rows_without_board_<cp>`.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pyarrow as pa

from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame.blocks import captures
from horsetrack.countries.japan.frame.checkpoints import (
    CHECKPOINTS,
    MINUTES,
    checkpoint_rows,
    checkpoint_time_text,
    checkpoint_utc,
    is_scratch,
)
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count
from horsetrack.countries.japan.odds_log import POOL_TOTAL

TABLE = "odds_timeseries"
POOL_COLUMNS = captures.POOL_COLUMNS
_HORSE_POOLS = ["WIN", "PLACE"]
# the rows a checkpoint other than eve and open reads: WIN and PLACE prices and the four pool
# totals (DNF: either term)
_FILTERS = [
    [("pool", "in", _HORSE_POOLS), ("combination", "!=", POOL_TOTAL)],
    [("pool", "in", list(POOL_COLUMNS)), ("combination", "==", POOL_TOTAL)],
]
_CAPTURE_RULES = ("eve", "open")  # whole captures: read on every row of the day file
_SOURCE = f"jravan/{TABLE}"
_UTC = "datetime64[us, UTC]"
_SUFFIX_TYPES = {
    "stamp_utc": pa.timestamp("us", "UTC"),
    "age_s": pa.float64(),
    "win_odds": pa.float32(),
    "place_lo": pa.float32(),
    "place_hi": pa.float32(),
    "scratched": pa.bool_(),
    **dict.fromkeys(POOL_COLUMNS.values(), pa.float64()),
    "avail_utc": pa.timestamp("us", "UTC"),
}
_DTYPE_NAMES = {
    pa.timestamp("us", "UTC"): "timestamp[us, UTC]",
    pa.float64(): "float64",
    pa.float32(): "float32",
    pa.bool_(): "bool",
}


def _rule(cp: str) -> str:
    if cp in MINUTES:
        where = f"the latest row of each (pool, combination) at or before post - {MINUTES[cp]} min"
    elif cp == "eve":
        where = "the kept eve capture (frame.checkpoints.kept_captures)"
    elif cp == "open":
        where = "each pool's first board (its earliest non-post-close stamp)"
    else:
        where = "the latest row of each (pool, combination) at or before 09:00 JST"
    return (
        f"{block_rule(TABLE)}: snapshot_utc + lag_s, no post-close row (#792, availability.yaml); "
        f"{where}"
    )


def _columns(cp: str) -> list[Column]:
    name, rule = f"board_{cp}", _rule(cp)

    def feature(suffix: str, source: str, note: str) -> Column:
        dtype = _DTYPE_NAMES[_SUFFIX_TYPES[suffix]]
        return Column(f"{name}_{suffix}", "feature", dtype, source, rule, note=note)

    pools = [
        feature(
            column,
            f"{_SOURCE}.investment ({pool} {POOL_TOTAL})",
            "the race's pool total on the board; null where it has none",
        )
        for pool, column in POOL_COLUMNS.items()
    ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", rule, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", rule, note="the spine's key"
        ),
        feature(
            "stamp_utc",
            f"{_SOURCE}.snapshot_utc (WIN, else PLACE)",
            "the stamp of the runner's WIN row on the board (its PLACE row's without one)",
        ),
        feature(
            "age_s",
            f"{_SOURCE}.post_utc, snapshot_utc",
            f"the board's age at {cp}: seconds from stamp_utc to {checkpoint_time_text(cp)}",
        ),
        feature("win_odds", f"{_SOURCE}.odds (WIN)", "null where unpriced or scratched"),
        feature("place_lo", f"{_SOURCE}.odds (PLACE)", "null where unpriced or scratched"),
        feature("place_hi", f"{_SOURCE}.odds_hi (PLACE)", "null where unpriced or scratched"),
        feature(
            "scratched",
            f"{_SOURCE}.status_raw (WIN, PLACE)",
            "true where the WIN or PLACE row used is 'SCR' (ours) or JRA-VAN's '****' or '----'",
        ),
        *pools,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.snapshot_utc",
            rule,
            note="the latest stamp + lag_s among the race's WIN, PLACE and pool-total rows used",
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} (WIN, PLACE)",
            rule,
            note="1 when the runner has a WIN or PLACE row on the board, else 0",
        ),
    ]


def _runner_rows(rows: pd.DataFrame, lag: BoardLag) -> pd.DataFrame:
    """One row per (race_id, horse_no) of a day's checkpoint rows, with the block's suffixes but
    `age_s` (`_aged` adds it) and `post_utc`, the post of the row used."""
    horses = rows.loc[rows["pool"].isin(_HORSE_POOLS) & (rows["combination"] != POOL_TOTAL)]
    totals = rows.loc[rows["pool"].isin(list(POOL_COLUMNS)) & (rows["combination"] == POOL_TOTAL)]
    used = pd.concat([horses[["race_id", "snapshot_utc"]], totals[["race_id", "snapshot_utc"]]])
    avail = used.groupby("race_id")["snapshot_utc"].max() + timedelta(seconds=lag.lag_s)
    horses = horses.assign(
        horse_no=pd.to_numeric(horses["combination"], errors="coerce"),
        scr=is_scratch(horses["status_raw"]),
    )
    count("unreadable_horse_no", int(horses["horse_no"].isna().sum()))
    horses = horses.loc[horses["horse_no"].notna()].astype({"horse_no": "int64"})
    each = ["race_id", "horse_no"]

    def pool(name: str, prefix: str) -> pd.DataFrame:
        # one row per horse: two spellings of one horse_no keep the later stamp
        taken = horses.loc[horses["pool"] == name].sort_values("snapshot_utc", kind="stable")
        taken = taken.drop_duplicates(each, keep="last")
        return taken[[*each, "snapshot_utc", "post_utc", "odds", "odds_hi", "scr"]].rename(
            columns=lambda c: c if c in each else f"{prefix}{c}"
        )

    out = pool("WIN", "w_").merge(pool("PLACE", "p_"), on=each, how="outer")
    scratched = out["w_scr"].astype("boolean").fillna(False) | out["p_scr"].astype(
        "boolean"
    ).fillna(False)
    stamp = out["w_snapshot_utc"].astype(_UTC).fillna(out["p_snapshot_utc"].astype(_UTC))
    post = out["w_post_utc"].astype(_UTC).fillna(out["p_post_utc"].astype(_UTC))
    priced = ~scratched.astype(bool)
    frame = pd.DataFrame(
        {
            "race_id": out["race_id"],
            "horse_no": out["horse_no"],
            "stamp_utc": stamp,
            "post_utc": post,
            "win_odds": out["w_odds"].astype("float64").where(priced),
            "place_lo": out["p_odds"].astype("float64").where(priced),
            "place_hi": out["p_odds_hi"].astype("float64").where(priced),
            "scratched": scratched.astype(bool),
        }
    )
    pools = totals.drop_duplicates(["race_id", "pool"], keep="last").pivot(
        index="race_id", columns="pool", values="investment"
    )
    pools = pools.reindex(columns=list(POOL_COLUMNS)).rename(columns=POOL_COLUMNS)
    frame = frame.merge(pools, left_on="race_id", right_index=True, how="left")
    return frame.assign(avail_utc=frame["race_id"].map(avail).astype(_UTC))


def _aged(frame: pd.DataFrame, cp: str) -> pd.DataFrame:
    """`frame` (`_runner_rows`') with `age_s`, the board's age at `cp` in seconds."""
    at = checkpoint_utc(cp, frame["race_id"], frame["post_utc"], frame["stamp_utc"])
    return frame.assign(age_s=(at - frame["stamp_utc"]).dt.total_seconds()).drop(columns="post_utc")


def _build(cp: str, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    name = f"board_{cp}"
    lag = captures.board_lag()  # BoardLagUnknown stops the build before any day is read
    runners = captures.spine_runners(spine)
    filters = None if cp in _CAPTURE_RULES else _FILTERS
    parts = [
        _aged(_runner_rows(checkpoint_rows(day, checkpoint=cp, lag=lag), lag), cp)
        for day in captures.read_days(year, spine, runners, filters=filters)
        if not day.empty
    ]
    parts = [p for p in parts if not p.empty]
    keys = spine[["race_id", "horse_no"]].reset_index(drop=True)
    keys = keys.assign(horse_no=keys["horse_no"].astype("Float64"))
    if parts:
        board = pd.concat(parts, ignore_index=True)
        board = board.assign(horse_no=board["horse_no"].astype("Float64"))
        # a null horse_no matches no board row (the board has none)
        joined = keys.merge(board, on=["race_id", "horse_no"], how="left", validate="many_to_one")
    else:
        joined = keys.assign(**{s: None for s in _SUFFIX_TYPES})
    has = joined["stamp_utc"].notna() & keys["horse_no"].notna().to_numpy()
    count(f"rows_without_{name}", int((~has).sum()))
    arrays = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for suffix, kind in _SUFFIX_TYPES.items():
        values = joined[suffix].where(has.to_numpy(), None)
        arrays[f"{name}_{suffix}"] = pa.Array.from_pandas(_plain(values, kind), type=kind)
    arrays[f"has_{name}"] = pa.array(has.to_numpy(dtype="int8"), type=pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _columns(cp)})
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _plain(values: pd.Series, kind: pa.DataType) -> pd.Series:
    """`values` in a pandas dtype Arrow converts to `kind` with nulls kept."""
    if pa.types.is_timestamp(kind):
        return pd.to_datetime(values, utc=True).astype(_UTC)
    if pa.types.is_boolean(kind):
        return values.astype("boolean")
    return pd.to_numeric(values).astype("Float64")


def _block(cp: str) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(cp, year, spine)

    return Block(
        name=f"board_{cp}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=build,
        columns=lambda: _columns(cp),
    )


BLOCKS = tuple(_block(cp) for cp in CHECKPOINTS)
