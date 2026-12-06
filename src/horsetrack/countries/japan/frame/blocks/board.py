"""The WIN and PLACE board checkpoint blocks (#900, #1199, #1258; docs/specs/frame.md, "The board
checkpoint blocks"): `board_<cp>` for each cp in `frame.checkpoints.CHECKPOINTS` (the grid and
the legacy t11 and t6), one row per spine runner holding the race's board at that checkpoint.
`block(cp, rule=...)` builds it under one of RULES; `BLOCKS` (the registry's) are rule 2's.

Both rules read each of the year's JRA-VAN history day files as the capture panel reads them
(`captures.read_days`: one day at a time, column-scoped, no holdout day opened). At open (both
rules) and eve (rule 1), capture rules, the whole day file is read; at every other checkpoint
only the WIN and PLACE rows and the four pool totals. `has_board_<cp>` is 1 when the runner has a
WIN or PLACE row at cp, else 0 with every other column null. Counted: `rows_without_board_<cp>`.

Rule 2 (#1258, the latest coherent pool board available at the decision):
- The lag is the logger lag model (`captures.pool_lags`: `board.snapshot.load_board_lag()`,
  `reports/logger-board-lag.json` when it exists, an input of the build), each pool's its own
  (`load_board_lag(pool=P)`: the file's `pools[P]`, else its top level).
- The board of each pool of a race at cp is `DayCheckpoints(day, rule=2, pool_lags=)`'s: at the
  checkpoint's fixed decision time d (post - k min at t<k>, 00:00 JST of the race date at eve,
  09:00 JST at morning, never moved by the lag), the latest stamp of the pool out by d (stamp +
  the pool's lag_s <= d) and not post-close, with a price (a page without one passed over, the
  runners it names 'SCR' staying scratched), taken whole: a runner the board lacks has no price
  there, never one from an older stamp; a pool total comes from its own pool's board only (the
  Quinella and bracket pools, read for their totals alone, have boards of their totals). Open is
  each pool's first board.
- Per runner (the spine's horse_no): `stamp_utc` and `age_s` (d - stamp, seconds; 0 at open) are
  the race's Win board's (null for a race without one), every runner of the race alike, so a
  runner the Win board lacks keeps its stamp with a null price; `win_odds` from the Win board,
  `place_lo`, `place_hi` from the Place board (null where unpriced or scratched); `scratched`
  (the runner's WIN or PLACE row is 'SCR', '****' or '----', or a page passed over names it
  'SCR'); the race's four `__pool__` investments; `win_avail_utc` (the Win stamp + the WIN lag),
  `place_stamp_utc`, `place_age_s`, `place_avail_utc` (the Place stamp + the PLACE lag);
  `avail_utc`, the latest availability among the boards used (Win, Place and the four totals),
  so at or before d at every checkpoint but open. A runner on the Place board only (or named
  only by a page passed over) is on the board (`has_board_<cp>` 1).

Rule 1 (#900, #1199, kept for frozen studies): the JRA-VAN lag file (`captures.board_lag()`) and
`checkpoint_rows(day, checkpoint=cp, lag=)`'s rule 1: open each pool's first board, eve the kept
eve capture, morning the as-of board at 09:00 JST and t60 to t1 the latest non-post-close row of
each (pool, combination) stamped at or before post - max(k, post_close_min) min, whether or not
the panel keeps that capture (t11 and t6 are `board.snapshot.history_checkpoint`), each (pool,
combination) taken on its own. Per runner: `stamp_utc`, the stamp of its WIN row used (its PLACE
row's without one); `age_s`, the checkpoint's time (`checkpoints.checkpoint_utc`) - that stamp;
`win_odds`, `place_lo`, `place_hi`, `scratched` and the four pool totals as rule 2; `avail_utc`,
the latest stamp + lag_s among the race's WIN, PLACE and pool-total rows used. Its columns are
rule 2's less the four Win and Place availability columns.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta

import pandas as pd
import pyarrow as pa

from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame.blocks import captures
from horsetrack.countries.japan.frame.checkpoints import (
    CHECKPOINTS,
    MINUTES,
    DayCheckpoints,
    checkpoint_rows,
    checkpoint_time_text,
    checkpoint_utc,
    is_scratch,
)
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count
from horsetrack.countries.japan.odds_log import POOL_TOTAL

TABLE = "odds_timeseries"
RULES = (1, 2)  # 1: #900/#1199 as frozen; 2: #1258, each pool's latest board out by the decision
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
_NEW_TYPES = {  # rule 2's columns beyond rule 1's: each pool's own stamp, age and availability
    "win_avail_utc": pa.timestamp("us", "UTC"),
    "place_stamp_utc": pa.timestamp("us", "UTC"),
    "place_age_s": pa.float64(),
    "place_avail_utc": pa.timestamp("us", "UTC"),
}
_SUFFIX_TYPES_2 = {**_SUFFIX_TYPES, **_NEW_TYPES}
_ON = "_on_board"  # rule 2's marker of a runner on the board, never a column of the block
_DTYPE_NAMES = {
    pa.timestamp("us", "UTC"): "timestamp[us, UTC]",
    pa.float64(): "float64",
    pa.float32(): "float32",
    pa.bool_(): "bool",
}


def _check(rule: int) -> None:
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")


def _rule(cp: str, rule: int = 2) -> str:
    if rule == 2:
        if cp == "open":
            where = "each pool's first board (its earliest non-post-close stamp)"
        else:
            where = (
                f"each pool's latest priced board out by {checkpoint_time_text(cp)} and not "
                "post-close, taken whole (one stamp a pool, never stitched)"
            )
        return (
            f"{block_rule(TABLE)}, rule 2 (#1258): snapshot_utc + the pool's lag_s of the logger "
            "lag model (reports/logger-board-lag.json, japan-logger-lag-v1), no post-close row "
            f"(#792, availability.yaml); {where}"
        )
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


def _columns(cp: str, rule: int = 2) -> list[Column]:
    name, text = f"board_{cp}", _rule(cp, rule)
    types = _SUFFIX_TYPES if rule == 1 else _SUFFIX_TYPES_2
    at = checkpoint_time_text(cp)

    def feature(suffix: str, source: str, note: str) -> Column:
        dtype = _DTYPE_NAMES[types[suffix]]
        return Column(f"{name}_{suffix}", "feature", dtype, source, text, note=note)

    pools = [
        feature(
            column,
            f"{_SOURCE}.investment ({pool} {POOL_TOTAL})",
            "the race's pool total on the board; null where it has none",
        )
        for pool, column in POOL_COLUMNS.items()
    ]
    if rule == 1:
        stamp_note = "the stamp of the runner's WIN row on the board (its PLACE row's without one)"
        scratch_note = (
            "true where the WIN or PLACE row used is 'SCR' (ours) or JRA-VAN's '****' or '----'"
        )
        avail_note = "the latest stamp + lag_s among the race's WIN, PLACE and pool-total rows used"
        new: list[Column] = []
    else:
        stamp_note = "the stamp of the race's Win board, every runner alike; null without one"
        scratch_note = (
            "true where the runner's WIN or PLACE row is 'SCR' (ours) or JRA-VAN's '****' or "
            "'----', or a page passed over names it 'SCR'"
        )
        avail_note = (
            "the latest availability (stamp + the pool's lag_s) among the race's Win, Place and "
            "pool-total boards used"
        )
        new = [
            feature(
                "win_avail_utc", f"{_SOURCE}.snapshot_utc (WIN)", "the Win stamp + the WIN lag_s"
            ),
            feature(
                "place_stamp_utc",
                f"{_SOURCE}.snapshot_utc (PLACE)",
                "the stamp of the race's Place board",
            ),
            feature(
                "place_age_s",
                f"{_SOURCE}.post_utc, snapshot_utc (PLACE)",
                f"the Place board's age at {cp}: seconds from place_stamp_utc to {at}",
            ),
            feature(
                "place_avail_utc",
                f"{_SOURCE}.snapshot_utc (PLACE)",
                "the Place stamp + the PLACE lag_s",
            ),
        ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", text, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", text, note="the spine's key"
        ),
        feature("stamp_utc", f"{_SOURCE}.snapshot_utc (WIN, else PLACE)", stamp_note),
        feature(
            "age_s",
            f"{_SOURCE}.post_utc, snapshot_utc",
            f"the board's age at {cp}: seconds from stamp_utc to {at}",
        ),
        feature("win_odds", f"{_SOURCE}.odds (WIN)", "null where unpriced or scratched"),
        feature("place_lo", f"{_SOURCE}.odds (PLACE)", "null where unpriced or scratched"),
        feature("place_hi", f"{_SOURCE}.odds_hi (PLACE)", "null where unpriced or scratched"),
        feature("scratched", f"{_SOURCE}.status_raw (WIN, PLACE)", scratch_note),
        *pools,
        *new,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.snapshot_utc",
            text,
            note=avail_note,
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} (WIN, PLACE)",
            text,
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


def _runner_rows_2(
    rows: pd.DataFrame, scratches: pd.DataFrame, cp: str, lags: Mapping[str, BoardLag]
) -> pd.DataFrame:
    """Rule 2: one row per (race_id, horse_no) of a day's checkpoint rows (each pool's board, one
    stamp a pool) and the rows pages passed over name 'SCR' (`scratches`), with the block's
    suffixes; the stamp, age and availability columns the race's Win and Place boards'."""
    each = ["race_id", "horse_no"]
    total = rows["combination"] == POOL_TOTAL
    horses = rows.loc[rows["pool"].isin(_HORSE_POOLS) & ~total]
    horses = horses.assign(
        horse_no=pd.to_numeric(horses["combination"], errors="coerce"),
        scr=is_scratch(horses["status_raw"]),
    )
    count("unreadable_horse_no", int(horses["horse_no"].isna().sum()))
    horses = horses.loc[horses["horse_no"].notna()].astype({"horse_no": "int64"})
    if horses.empty:
        return pd.DataFrame(columns=[*each, *_SUFFIX_TYPES_2, _ON])
    # each pool's board of each race: its one stamp, its post and its availability
    pooled = rows.loc[rows["pool"].isin(list(POOL_COLUMNS))]
    boards = pooled.groupby(["race_id", "pool"], sort=False, as_index=False).agg(
        stamp=("snapshot_utc", "max"), post=("post_utc", "first")
    )
    shift = boards["pool"].map({pool: float(lags[pool].lag_s) for pool in POOL_COLUMNS})
    boards["stamp"] = boards["stamp"].astype(_UTC)
    boards["avail"] = boards["stamp"] + pd.to_timedelta(shift.to_numpy(), unit="s")
    race = pd.DataFrame(
        {
            "post": boards.groupby("race_id")["post"].first().astype(_UTC),
            "avail_utc": boards.groupby("race_id")["avail"].max(),
        }
    )
    for pool, prefix in (("WIN", "w_"), ("PLACE", "p_")):
        mine = boards.loc[boards["pool"] == pool].set_index("race_id")
        race[f"{prefix}stamp"] = mine["stamp"].reindex(race.index)
        race[f"{prefix}avail"] = mine["avail"].reindex(race.index)

    def pool(name: str, prefix: str) -> pd.DataFrame:
        # one row per horse: two spellings of one horse_no keep the later row
        taken = horses.loc[horses["pool"] == name].drop_duplicates(each, keep="last")
        return taken[[*each, "odds", "odds_hi", "scr"]].rename(
            columns=lambda c: c if c in each else f"{prefix}{c}"
        )

    named = scratches.loc[scratches["pool"].isin(_HORSE_POOLS)]
    gone = pd.DataFrame(
        {
            "race_id": named["race_id"].to_numpy(object),
            "horse_no": pd.to_numeric(named["combination"], errors="coerce").to_numpy(),
        }
    )
    gone = gone.dropna().astype({"horse_no": "int64"}).drop_duplicates().assign(gone=True)
    keys = {"race_id": object, "horse_no": "int64"}
    out = (
        pool("WIN", "w_").astype(keys).merge(pool("PLACE", "p_").astype(keys), on=each, how="outer")
    )
    out = out.merge(gone.astype(keys), on=each, how="outer")
    out = out.merge(race, left_on="race_id", right_index=True, how="left")
    scratched = (
        out["w_scr"].astype("boolean").fillna(False)
        | out["p_scr"].astype("boolean").fillna(False)
        | out["gone"].astype("boolean").fillna(False)
    ).astype(bool)
    priced = ~scratched
    stamp, p_stamp = out["w_stamp"].astype(_UTC), out["p_stamp"].astype(_UTC)
    post = out["post"].astype(_UTC)

    def age(at: pd.Series) -> pd.Series:
        return (checkpoint_utc(cp, out["race_id"], post, at) - at).dt.total_seconds()

    pools = rows.loc[total & rows["pool"].isin(list(POOL_COLUMNS))]
    pools = pools.drop_duplicates(["race_id", "pool"], keep="last").pivot(
        index="race_id", columns="pool", values="investment"
    )
    pools = pools.reindex(columns=list(POOL_COLUMNS)).rename(columns=POOL_COLUMNS)
    frame = pd.DataFrame(
        {
            "race_id": out["race_id"],
            "horse_no": out["horse_no"],
            "stamp_utc": stamp,
            "age_s": age(stamp),
            "win_odds": out["w_odds"].astype("float64").where(priced),
            "place_lo": out["p_odds"].astype("float64").where(priced),
            "place_hi": out["p_odds_hi"].astype("float64").where(priced),
            "scratched": scratched,
            "win_avail_utc": out["w_avail"].astype(_UTC),
            "place_stamp_utc": p_stamp,
            "place_age_s": age(p_stamp),
            "place_avail_utc": out["p_avail"].astype(_UTC),
            "avail_utc": out["avail_utc"].astype(_UTC),
            _ON: True,  # the runner is on the board (its stamp is null without a Win board)
        }
    )
    return frame.merge(pools, left_on="race_id", right_index=True, how="left")


def _build(cp: str, year: int, spine: pd.DataFrame, rule: int = 2) -> pd.DataFrame:
    name = f"board_{cp}"
    types = _SUFFIX_TYPES if rule == 1 else _SUFFIX_TYPES_2
    # a missing lag file (BoardLagUnknown) stops the build before any day is read
    if rule == 1:
        lag = captures.board_lag()
        filters = None if cp in _CAPTURE_RULES else _FILTERS

        def board_of(day: pd.DataFrame) -> pd.DataFrame:
            return _aged(_runner_rows(checkpoint_rows(day, checkpoint=cp, lag=lag), lag), cp)

    else:
        top, lags = captures.pool_lags(POOL_COLUMNS)
        filters = None if cp == "open" else _FILTERS

        def board_of(day: pd.DataFrame) -> pd.DataFrame:
            points = DayCheckpoints(day, lag=top, rule=2, pool_lags=lags)
            return _runner_rows_2(points.rows(cp), points.scratches(cp), cp, lags)

    runners = captures.spine_runners(spine)
    parts = [
        board_of(day)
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
        joined = keys.assign(**{s: None for s in (*types, _ON)})
    present = joined["stamp_utc"] if rule == 1 else joined[_ON]
    has = present.notna() & keys["horse_no"].notna().to_numpy()
    count(f"rows_without_{name}", int((~has).sum()))
    arrays = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    for suffix, kind in types.items():
        values = joined[suffix].where(has.to_numpy(), None)
        arrays[f"{name}_{suffix}"] = pa.Array.from_pandas(_plain(values, kind), type=kind)
    arrays[f"has_{name}"] = pa.array(has.to_numpy(dtype="int8"), type=pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _columns(cp, rule)})
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _plain(values: pd.Series, kind: pa.DataType) -> pd.Series:
    """`values` in a pandas dtype Arrow converts to `kind` with nulls kept."""
    if pa.types.is_timestamp(kind):
        return pd.to_datetime(values, utc=True).astype(_UTC)
    if pa.types.is_boolean(kind):
        return values.astype("boolean")
    return pd.to_numeric(values).astype("Float64")


def block(cp: str, *, rule: int = 2) -> Block:
    """The block `board_<cp>` under `rule` (RULES; module docstring)."""
    _check(rule)
    if cp not in CHECKPOINTS:
        raise ValueError(f"no checkpoint {cp!r} (have {CHECKPOINTS})")

    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(cp, year, spine, rule)

    return Block(
        name=f"board_{cp}",
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=build,
        columns=lambda: _columns(cp, rule),
    )


BLOCKS = tuple(block(cp) for cp in CHECKPOINTS)
