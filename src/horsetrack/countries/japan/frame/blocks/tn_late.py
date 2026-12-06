"""The Team-Nave late-board blocks (#1130, #1147, #1199, #1258; docs/specs/frame.md, "The
Team-Nave late-board blocks"): the runners blocks `tn_late_t<k>`, k in `KS`, each spine runner's
Win and Place board at post - k min, from the store table `teamnave_odds`. `KS` is the grid's
t-checkpoints of at most 15 minutes (`frame.checkpoints.GRID` and `MINUTES`: 15, 10, 5, 4, 3, 2,
1), so `tn_late_<cp>` and `board_<cp>` name one checkpoint, and the legacy 11, 9, 8, 7 and 6.
`block(k, rule=...)` builds a block under one of RULES; `BLOCKS` (the registry's) are rule 3's.

Every rule:
- Each of the year's spine days is read on its own through `spec.read_year`
  (`read_store_table` of `teamnave_odds/<KIND>/<YYYY>`, source `teamnave`), kinds TAN and FUKU,
  column-scoped, only the day's timed rows (stamp_utc not null: a `PRE-LAST-ODDS` or `LAST-ODDS`
  label snapshot is never read). A holdout day is never asked for (`is_holdout_day`, looked up at
  the call, whatever the spine names; counted `holdout_day`), and the store read drops it again.
  A missing kind file is counted (`missing_table_file`).
- A race in a vendor gap (`teamnave.gaps.vendor_gap`: `final_only` or `partial`) is missing at
  every k (counted `vendor_gap_races`); so is a race without a post time (`no_post_time_races`).
- Per runner (the spine's horse_no = the row's `combination`): `stamp_utc`, `age_s` ((post - k) -
  stamp_utc, in seconds), `win_odds`, `place_lo`, `place_hi` (null where scratched or unpriced),
  `scratched`, `prev_stamp_utc` and `prev_win_odds`, `n_snapshots_10m`, `post_close` (a flag, the
  board kept), `avail_utc` (the block's availability) and `has_tn_late_t<k>` (1 where the runner
  has a row on a picked board, else 0 with every other column null; counted
  `rows_without_tn_late_t<k>`).

Rule 3 (#1258, the latest board available at the fixed decision, the logger's lag):
- The lag is the logger lag model (`captures.pool_lags`: `board.snapshot.load_board_lag()`,
  `reports/logger-board-lag.json` when it exists, an input of the build), each pool its own
  (`load_board_lag(pool=)`, WIN for TAN and PLACE for FUKU); Team-Nave's calibrated lag and the
  JRA-VAN lag file are never read.
- The decision is the cutoff, post - k min, never moved by a lag: each pool's board is the one
  `board_available` names at decision = cutoff = post - k, a row out at its stamp + its pool's
  lag_s, so every board used is out by post - k. Everything else is rule 2's at that decision
  and those lags: the columns and their meaning, `prev_*` (cutoff one minute before the Win
  stamp) and `n_snapshots_10m` (the distinct priced Win boards out by post - k stamped in
  (post - k - 10 min, post - k]); but `post_close`, as no board out by post - k is out at the
  post, is rule 1's flag on the logger's post_close_min: post - stamp_utc is fewer than the named
  pool's post_close_min minutes (the board kept).

Rule 2 (#1147, the one availability rule with Team-Nave's own lag):
- The lag is Team-Nave's calibrated lag, `teamnave.parity.load_lag()` (the private
  `reports/teamnave-board-lag.json`, an input of the build), read first: a missing file stops the
  build (`TeamNaveLagUnknown`) before any day is read. The JRA-VAN lag file is never read.
- Each pool's board is the one `board.availability.board_available` names on the race's rows of
  that pool at the decision post - k + lag_s, cutoff post - k (a row out at its stamp + lag_s):
  the latest priced board stamped by the cutoff, repeated polls of one stamp one board (its last
  poll's prices), a page without a price passed over, the runners a passed-over page names
  scratched staying scratched. Win and Place are named apart: Place never moves a Win column.
- `stamp_utc`, `age_s`, `win_avail_utc` (its stamp + lag_s) are the Win board's (the Place one's
  stamp and age for a race with no Win board); `place_stamp_utc`, `place_age_s`,
  `place_avail_utc` the Place board's; `avail_utc` the later of the two availabilities.
  `scratched`: the runner is scratched on either named board or a newer page passed over.
  `prev_stamp_utc` and `prev_win_odds`: the Win board `board_available` names at the same
  decision with the cutoff one minute before the Win stamp (another stamp, never another poll).
  `n_snapshots_10m`: the race's distinct priced Win boards out by the decision stamped in
  (post - k - 10 min, post - k]. `post_close`: the named board is out (stamp + lag_s) at or after
  the post.

Rule 1 (#1130, #1141's interim, kept so frozen builds stay reproducible): the lag is the JRA-VAN
lag file's (`captures.board_lag()`, `board.snapshot.load_board_lag()`); each pool's board is its
latest snapshot stamped at or before post - k (`availability.pick_board` on the snapshot stamps
floored to the minute, out at stamp + lag_s by post - k + lag_s), the last snapshot of that stamp,
whatever its prices; `prev_*` the race's Win snapshot just before it by position; `n_snapshots_10m`
every Win snapshot stamped in (post - k - 10 min, post - k]; `post_close` post - stamp_utc is
fewer than post_close_min minutes; `avail_utc` the latest of the picked Win and Place stamps +
lag_s. Its columns are rule 2's less the four Win and Place availability columns.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.availability import (
    Board,
    board_available,
    eligible,
    minute_of,
    pick_board,
)
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame import checkpoints
from horsetrack.countries.japan.frame.blocks import captures
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, add_input, count, read_year
from horsetrack.countries.japan.teamnave import parity, tables
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
LATEST_MIN = 15  # Team-Nave's late boards run from T-15 to T-1
GRID_KS = tuple(
    checkpoints.MINUTES[cp]
    for cp in checkpoints.GRID
    if cp in checkpoints.MINUTES and checkpoints.MINUTES[cp] <= LATEST_MIN
)
LEGACY_KS = (11, 9, 8, 7, 6)  # #1130's minutes off the grid, kept registered
KS = tuple(sorted({*GRID_KS, *LEGACY_KS}, reverse=True))  # minutes before the post
RULES = (1, 2, 3)  # 1: #1130/#1141 frozen; 2: #1147, Team-Nave's lag; 3: #1258, the logger's
FIRST_YEAR = 2020  # Team-Nave's history starts 2020-09-26
WIN, PLACE = "TAN", "FUKU"
POOL = {WIN: "WIN", PLACE: "PLACE"}  # board_available's pool of each kind
WINDOW = timedelta(minutes=10)  # n_snapshots_10m's window
SEARCH = timedelta(minutes=30)  # rule 2 asks board_available on this much history first
_SOURCE = f"{tables.SOURCE}/{tables.TABLE}"
_READ = {
    WIN: ["race_id", "seq", "stamp_utc", "combination", "odds", "scratched"],
    PLACE: ["race_id", "seq", "stamp_utc", "combination", "odds", "odds_hi", "scratched"],
}
_EACH = ["race_id", "horse_no"]
_UTC = "datetime64[us, UTC]"
_TS = pa.timestamp("us", "UTC")
_SUFFIX_TYPES = {
    "stamp_utc": _TS,
    "age_s": pa.float64(),
    "win_odds": pa.float64(),
    "place_lo": pa.float64(),
    "place_hi": pa.float64(),
    "scratched": pa.bool_(),
    "prev_stamp_utc": _TS,
    "prev_win_odds": pa.float64(),
    "n_snapshots_10m": pa.int32(),
    "post_close": pa.bool_(),
    "avail_utc": _TS,
}
_SUFFIX_TYPES_2 = {
    **_SUFFIX_TYPES,
    "win_avail_utc": _TS,
    "place_stamp_utc": _TS,
    "place_age_s": pa.float64(),
    "place_avail_utc": _TS,
}
_DTYPE_NAMES = {
    _TS: "timestamp[us, UTC]",
    pa.float64(): "float64",
    pa.bool_(): "bool",
    pa.int32(): "int32",
}
_RULE = (
    "boards.teamnave_boards (availability.yaml): the pool's latest timed snapshot stamped at or "
    "before post - {k} min, available at stamp + lag_s (the JRA-VAN lag file); post-close boards "
    "kept and flagged (#1130)"
)
_RULE_2 = (
    "boards.teamnave_boards (availability.yaml): each pool's board board_available names at the "
    "decision post - {k} min + lag_s, cutoff post - {k} min, a row available at stamp + lag_s "
    "(Team-Nave's lag file, reports/teamnave-board-lag.json); post-close boards kept and flagged "
    "(#1147)"
)
_FEATURES = {
    "stamp_utc": (
        f"{_SOURCE}.stamp_utc ({WIN}, else {PLACE})",
        "the race's picked Win snapshot's stamp (the Place one's for a race with no Win board)",
    ),
    "age_s": (f"{_SOURCE}.stamp_utc", "(post - k min) - stamp_utc, in seconds"),
    "win_odds": (f"{_SOURCE}.odds ({WIN})", "null where scratched or unpriced"),
    "place_lo": (f"{_SOURCE}.odds ({PLACE})", "null where scratched or unpriced"),
    "place_hi": (f"{_SOURCE}.odds_hi ({PLACE})", "null where scratched or unpriced"),
    "scratched": (
        f"{_SOURCE}.scratched ({WIN}, {PLACE})",
        "the Win or Place row used is scratched",
    ),
    "prev_stamp_utc": (
        f"{_SOURCE}.stamp_utc ({WIN})",
        "the stamp of the race's timed Win snapshot just before the picked one; null without one",
    ),
    "prev_win_odds": (
        f"{_SOURCE}.odds ({WIN})",
        "the runner's Win odds on that snapshot; null without one, or scratched or unpriced on it",
    ),
    "n_snapshots_10m": (
        f"{_SOURCE}.stamp_utc ({WIN})",
        "the race's timed Win snapshots stamped in (post - k - 10 min, post - k]",
    ),
    "post_close": (
        f"{_SOURCE}.stamp_utc; reports/jravan-board-lag.json post_close_min",
        "post - stamp_utc is fewer than post_close_min minutes (the board is kept)",
    ),
}
_FEATURES_2 = {
    **_FEATURES,
    "stamp_utc": (
        f"{_SOURCE}.stamp_utc ({WIN}, else {PLACE})",
        "the stamp of the race's Win board board_available names (the Place board's for a race "
        "with no Win board)",
    ),
    "scratched": (
        f"{_SOURCE}.scratched ({WIN}, {PLACE})",
        "scratched on the named Win or Place board, or on a newer page without a price passed over",
    ),
    "prev_stamp_utc": (
        f"{_SOURCE}.stamp_utc ({WIN})",
        "the Win board board_available names at the same decision with the cutoff one minute "
        "before stamp_utc; null without one",
    ),
    "prev_win_odds": (
        f"{_SOURCE}.odds ({WIN})",
        "the runner's Win odds on that board; null without one, or scratched or unpriced there",
    ),
    "n_snapshots_10m": (
        f"{_SOURCE}.stamp_utc ({WIN})",
        "the race's distinct priced Win boards out by the decision stamped in "
        "(post - k - 10 min, post - k]",
    ),
    "post_close": (
        f"{_SOURCE}.stamp_utc; reports/teamnave-board-lag.json lag_s",
        "the named board is out (stamp_utc + lag_s) at or after the post (the board is kept)",
    ),
    "win_avail_utc": (f"{_SOURCE}.stamp_utc ({WIN})", "the Win board's stamp + lag_s"),
    "place_stamp_utc": (
        f"{_SOURCE}.stamp_utc ({PLACE})",
        "the stamp of the race's Place board board_available names",
    ),
    "place_age_s": (f"{_SOURCE}.stamp_utc ({PLACE})", "(post - k min) - place_stamp_utc, in s"),
    "place_avail_utc": (f"{_SOURCE}.stamp_utc ({PLACE})", "the Place board's stamp + lag_s"),
}
_RULE_3 = (
    "boards.teamnave_boards (availability.yaml), rule 3 (#1258): each pool's board "
    "board_available names at the decision post - {k} min (never moved by a lag), a row available "
    "at stamp + its pool's lag_s of the logger lag model (reports/logger-board-lag.json, "
    "japan-logger-lag-v1: WIN for TAN, PLACE for FUKU); post-close boards kept and flagged"
)
_LOGGER = "reports/logger-board-lag.json"
_FEATURES_3 = {
    **_FEATURES_2,
    "post_close": (
        f"{_SOURCE}.stamp_utc; {_LOGGER} post_close_min",
        "post - stamp_utc is fewer than the logger model's post_close_min minutes (the board is "
        "kept)",
    ),
    "win_avail_utc": (
        f"{_SOURCE}.stamp_utc ({WIN}); {_LOGGER}",
        "the Win board's stamp + the logger model's WIN lag_s",
    ),
    "place_avail_utc": (
        f"{_SOURCE}.stamp_utc ({PLACE}); {_LOGGER}",
        "the Place board's stamp + the logger model's PLACE lag_s",
    ),
}
_AVAIL_NOTE = {
    1: "the latest of the race's picked Win and Place stamps + lag_s",
    2: "the later of win_avail_utc and place_avail_utc",
    3: "the later of win_avail_utc and place_avail_utc, so at or before post - k min",
}


def _check(rule: int) -> None:
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")


def _suffix_types(rule: int) -> dict[str, pa.DataType]:
    return _SUFFIX_TYPES if rule == 1 else _SUFFIX_TYPES_2


def _columns(k: int, rule: int = 3) -> list[Column]:
    name, text = f"tn_late_t{k}", {1: _RULE, 2: _RULE_2, 3: _RULE_3}[rule].format(k=k)
    found = {1: _FEATURES, 2: _FEATURES_2, 3: _FEATURES_3}[rule]
    features = [
        Column(
            f"{name}_{suffix}",
            "feature",
            _DTYPE_NAMES[_suffix_types(rule)[suffix]],
            source,
            text,
            note=note,
        )  # fmt: skip
        for suffix, (source, note) in found.items()
    ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", text, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", text, note="the spine's key"
        ),
        *features,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.stamp_utc ({WIN}, {PLACE})",
            text,
            note=_AVAIL_NOTE[rule],
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} ({WIN}, {PLACE})",
            text,
            note="1 when the runner has a row on the picked Win or Place board, else 0",
        ),
    ]


def _races(spine: pd.DataFrame, year: int) -> pd.DataFrame:
    """The spine's races of `year` with a board to read: race_id, race_date (a date), post_utc;
    holdout days, vendor gaps and races without a post time left out and counted."""
    races = spine[["race_id", "race_date", "venue", "race_no", "post_utc"]].drop_duplicates(
        "race_id"
    )
    races = races.assign(race_date=pd.to_datetime(races["race_date"]).dt.date)
    races = races.loc[[d.year == year for d in races["race_date"]]]
    held = {d for d in set(races["race_date"]) if is_holdout_day(COUNTRY, d)}
    count("holdout_day", len(held))
    races = races.loc[~races["race_date"].isin(held)]
    gap = [
        pd.notna(n) and vendor_gap(d, str(v), int(n)) is not None
        for d, v, n in zip(races["race_date"], races["venue"], races["race_no"], strict=True)
    ]
    gap = pd.Series(gap, index=races.index, dtype=bool)
    count("vendor_gap_races", int(gap.sum()))
    races = races.loc[~gap]
    post = pd.to_datetime(races["post_utc"], utc=True).astype(_UTC)
    count("no_post_time_races", int(post.isna().sum()))
    races = races.assign(post_utc=post).loc[post.notna()]
    return races[["race_id", "race_date", "post_utc"]].reset_index(drop=True)


def _read_day(kind: str, year: int, day: date) -> pd.DataFrame:
    """`day`'s timed rows of `kind` (no label snapshot), horse_no from the combination."""
    where = ds.field("race_date") == pa.scalar(day, pa.date32())
    table = read_year(
        f"{tables.TABLE}/{kind}/{year:04d}",
        columns=_READ[kind],
        year=year,
        source=tables.SOURCE,
        touches_price=True,
        where=where & ds.field("stamp_utc").is_valid(),
    )
    rows = table.to_pandas()
    rows["stamp_utc"] = rows["stamp_utc"].astype(_UTC)
    rows["horse_no"] = pd.to_numeric(rows["combination"], errors="coerce")
    count(f"unreadable_horse_no_{kind}", int(rows["horse_no"].isna().sum()))
    return rows.loc[rows["horse_no"].notna()].astype({"horse_no": "int64"})


# --------------------------------------------------------------------------- rule 1 (frozen)


def _chosen(snaps: pd.DataFrame, k: int, lag: BoardLag) -> pd.Series:
    """#1141: per race the stamp (floored to the minute) of the board the one availability rule
    picks (`availability.pick_board`, `board_available`'s rule: the latest stamped at or before
    post - k and out, at stamp + lag_s, by the decision post - k + lag_s); races without one are
    left out."""
    shift = timedelta(seconds=lag.lag_s)
    out = {}
    for race_id, group in snaps.groupby("race_id", sort=False):
        cutoff = group["post_utc"].iloc[0] - timedelta(minutes=k)
        stamps = {s: s + shift for s in group["stamp_utc"].dt.floor("min")}
        picked = pick_board(stamps, decision_utc=cutoff + shift, cutoff_utc=cutoff)
        if picked is not None:
            out[race_id] = picked[0]
    return pd.Series(out, dtype=_UTC)


def _picks(rows: pd.DataFrame, races: pd.DataFrame, k: int, lag: BoardLag) -> pd.DataFrame:
    """Per race with a board at post - k (`_chosen`), indexed by race_id: the picked snapshot
    (`seq`, `stamp`; the last of its stamp), the one before it (`prev_seq`, `prev_stamp`, null
    without one) and the count of snapshots stamped in (post - k - 10 min, post - k] (`n10`)."""
    snaps = rows[["race_id", "seq", "stamp_utc"]].drop_duplicates(["race_id", "seq"])
    snaps = snaps.merge(races[["race_id", "post_utc"]], on="race_id", how="inner")
    snaps = snaps.sort_values(["race_id", "stamp_utc", "seq"], kind="stable", ignore_index=True)
    snaps["pos"] = snaps.groupby("race_id").cumcount()
    cut = snaps["post_utc"] - timedelta(minutes=k)
    eligible = snaps.loc[snaps["stamp_utc"] <= cut]
    # reindex, not Series.map: pandas 3 casts an empty mapper (no race with a board) to float64
    chosen = _chosen(snaps, k, lag).reindex(snaps["race_id"]).set_axis(snaps.index)
    on = snaps.loc[(snaps["stamp_utc"].dt.floor("min") == chosen).to_numpy(dtype=bool)]
    picked = on.groupby("race_id").tail(1)[["race_id", "seq", "stamp_utc", "pos"]]
    window = eligible.loc[eligible["stamp_utc"] > cut.loc[eligible.index] - WINDOW]
    n10 = window.groupby("race_id").size().rename("n10")
    prev = snaps[["race_id", "seq", "stamp_utc", "pos"]]
    prev = prev.assign(pos=prev["pos"] + 1).rename(
        columns={"seq": "prev_seq", "stamp_utc": "prev_stamp"}
    )
    out = picked.rename(columns={"stamp_utc": "stamp"})
    out = out.merge(prev, on=["race_id", "pos"], how="left").set_index("race_id")
    out["n10"] = n10.reindex(out.index).fillna(0).astype("int64")
    return out.drop(columns="pos")


def _on(rows: pd.DataFrame, picks: pd.DataFrame, seq: str) -> pd.DataFrame:
    """`rows` on the snapshot `picks[seq]` of each race, one per (race_id, horse_no)."""
    keys = picks[[seq]].dropna().reset_index().rename(columns={seq: "seq"})
    keys = keys.astype({"seq": rows["seq"].dtype})
    taken = rows.merge(keys, on=["race_id", "seq"], how="inner")
    return taken.drop_duplicates(_EACH, keep="last")


def _day_rows(
    year: int, day: date, races: pd.DataFrame, k: int, lag: BoardLag, kinds: list[str]
) -> pd.DataFrame | None:
    """Rule 1: one day's boards at post - k: one row per (race_id, horse_no) on a picked board."""
    rows = {kind: _read_day(kind, year, day) for kind in kinds}
    picks = {kind: _picks(found, races, k, lag) for kind, found in rows.items() if not found.empty}
    if not picks:
        return None
    win = pd.DataFrame({c: [] for c in [*_EACH, "w_odds", "w_scr", "prev_odds", "prev_scr"]})
    place = pd.DataFrame({c: [] for c in [*_EACH, "p_lo", "p_hi", "p_scr"]})
    if WIN in picks:
        on = _on(rows[WIN], picks[WIN], "seq")[[*_EACH, "odds", "scratched"]]
        before = _on(rows[WIN], picks[WIN], "prev_seq")[[*_EACH, "odds", "scratched"]]
        win = on.merge(before, on=_EACH, how="left", suffixes=("", "_prev")).rename(
            columns={
                "odds": "w_odds",
                "scratched": "w_scr",
                "odds_prev": "prev_odds",
                "scratched_prev": "prev_scr",
            }
        )
    if PLACE in picks:
        place = _on(rows[PLACE], picks[PLACE], "seq")[[*_EACH, "odds", "odds_hi", "scratched"]]
        place = place.rename(columns={"odds": "p_lo", "odds_hi": "p_hi", "scratched": "p_scr"})
    keys = {"race_id": object, "horse_no": "int64"}  # object keys: pandas 3 merges empty str keys
    board = win.astype(keys).merge(place.astype(keys), on=_EACH, how="outer")
    if board.empty:
        return None
    # the race's boards: its Win pick (the Place pick for a race without a Win board at k)
    race = races[["race_id", "post_utc"]].set_index("race_id")
    none = pd.Series(pd.NaT, index=race.index, dtype=_UTC)
    w_pick, p_pick = picks.get(WIN), picks.get(PLACE)
    w_stamp = none if w_pick is None else w_pick["stamp"].astype(_UTC).reindex(race.index)
    p_stamp = none if p_pick is None else p_pick["stamp"].astype(_UTC).reindex(race.index)
    race["stamp"] = w_stamp.where(w_stamp.notna(), p_stamp)
    race["avail"] = pd.concat([w_stamp, p_stamp], axis=1).max(axis=1).astype(_UTC) + timedelta(
        seconds=lag.lag_s
    )
    if w_pick is None:
        race["prev_stamp"], race["n10"] = none, pd.Series(0, index=race.index, dtype="int64")
    else:
        race["prev_stamp"] = w_pick["prev_stamp"].astype(_UTC).reindex(race.index)
        race["n10"] = w_pick["n10"].reindex(race.index).fillna(0).astype("int64")
    board = board.merge(race, left_on="race_id", right_index=True, how="inner")
    scratched = (
        board["w_scr"].astype("boolean").fillna(False)
        | board["p_scr"].astype("boolean").fillna(False)
    ).astype(bool)
    prev_scratched = board["prev_scr"].astype("boolean").fillna(False).astype(bool)
    stamp, post = board["stamp"].astype(_UTC), board["post_utc"].astype(_UTC)
    return pd.DataFrame(
        {
            "race_id": board["race_id"],
            "horse_no": board["horse_no"],
            "stamp_utc": stamp,
            "age_s": (post - timedelta(minutes=k) - stamp).dt.total_seconds(),
            "win_odds": board["w_odds"].astype("Float64").where(~scratched),
            "place_lo": board["p_lo"].astype("Float64").where(~scratched),
            "place_hi": board["p_hi"].astype("Float64").where(~scratched),
            "scratched": scratched,
            "prev_stamp_utc": board["prev_stamp"].astype(_UTC),
            "prev_win_odds": board["prev_odds"].astype("Float64").where(~prev_scratched),
            "n_snapshots_10m": board["n10"].astype("int64"),
            "post_close": (post - stamp) < timedelta(minutes=lag.post_close_min),
            "avail_utc": board["avail"].astype(_UTC),
        }
    )


# --------------------------------------------------------------------------- rule 2 (#1147)

_Rows = tuple[list[dict[str, Any]], list[datetime]]  # a race's board rows and their stamps


def _missing(value: Any) -> bool:
    return value is None or (not isinstance(value, str) and bool(pd.isna(value)))


def _board_rows(rows: pd.DataFrame, kind: str) -> dict[str, _Rows]:
    """Per race, `rows` (one day's of `kind`) as `board_available` reads them, in (stamp, seq)
    order: a page clock (`source_update_utc`) the stamp, no fetch time (out at stamp + lag_s), a
    scratched row "SCR", a missing price None; beside them each row's stamp to the minute."""
    rows = rows.sort_values(["race_id", "stamp_utc", "seq"], kind="stable")
    n = len(rows)
    high = rows["odds_hi"] if "odds_hi" in rows.columns else [None] * n
    out: dict[str, _Rows] = {}
    for race_id, horse, odds, hi, scratched, stamp in zip(
        rows["race_id"], rows["horse_no"], rows["odds"], high, rows["scratched"],
        rows["stamp_utc"], strict=True,
    ):  # fmt: skip
        at = stamp.to_pydatetime()
        found = out.setdefault(str(race_id), ([], []))
        found[0].append(
            {
                "race_id": str(race_id),
                "pool": POOL[kind],
                "combination": str(int(horse)),
                "odds": None if _missing(odds) else float(odds),
                "odds_hi": None if _missing(hi) else float(hi),
                "status_raw": "SCR"
                if isinstance(scratched, bool | np.bool_) and scratched
                else None,
                "source_update_utc": at,
            }
        )
        found[1].append(minute_of(at))
    return out


def _named(
    found: _Rows | None,
    race_id: str,
    kind: str,
    decision: datetime,
    lag_s: float,
    cutoff: datetime,
) -> Board | None:
    """`board_available`'s board of the race's `kind` (None without one) on its rows stamped by
    `cutoff`: first those stamped within SEARCH of it, then, without a board there, all of them
    (rows stamped before the board it names never change its answer)."""
    if found is None:
        return None
    rows, stamps = found
    end, start = bisect_right(stamps, cutoff), bisect_left(stamps, cutoff - SEARCH)
    pool = POOL[kind]
    board = board_available(rows[start:end], race_id, pool, decision, lag_s=lag_s,
                            cutoff_utc=cutoff)  # fmt: skip
    if board.skip_reason is not None and start > 0:
        board = board_available(rows[:end], race_id, pool, decision, lag_s=lag_s,
                                cutoff_utc=cutoff)  # fmt: skip
    return None if board.skip_reason is not None else board


def _path(found: _Rows | None, decision: datetime, lag_s: float, cutoff: datetime) -> int:
    """The race's distinct priced Win boards out by `decision` stamped in (cutoff - WINDOW,
    cutoff]: a board priced as `board_available` prices it (per combination its last row, one
    with a price and not scratched), out at stamp + lag_s (`availability.eligible`)."""
    if found is None:
        return 0
    rows, stamps = found
    start, end = bisect_right(stamps, cutoff - WINDOW), bisect_right(stamps, cutoff)
    boards: dict[datetime, dict[str, dict[str, Any]]] = {}
    for row, stamp in zip(rows[start:end], stamps[start:end], strict=True):
        boards.setdefault(stamp, {})[row["combination"]] = row
    shift = timedelta(seconds=lag_s)
    priced = {
        stamp: stamp + shift
        for stamp, board in boards.items()
        if any(r["odds"] is not None and r["status_raw"] != "SCR" for r in board.values())
    }
    return len(eligible(priced, decision_utc=decision, cutoff_utc=cutoff))


def _runners(board: Board | None) -> dict[str, dict[str, Any]]:
    """The rows `board` names per combination (its own rows first, then the newer scratches)."""
    out: dict[str, dict[str, Any]] = {}
    for _, row in () if board is None else board.rows:
        out.setdefault(str(row["combination"]), row)
    return out


def _gone(board: Board | None) -> set[str]:
    """The combinations `board` names scratched, on it or on a newer page passed over."""
    rows = () if board is None else board.rows
    return {str(row["combination"]) for _, row in rows if row.get("status_raw") == "SCR"}


def _day_rows_2(
    year: int,
    day: date,
    races: pd.DataFrame,
    k: int,
    lag: parity.TeamNaveLag | dict[str, BoardLag],
    kinds: list[str],
) -> pd.DataFrame | None:
    """Rules 2 and 3: one day's boards at post - k: one row per (race_id, horse_no) on a named
    board. `lag` is Team-Nave's (rule 2: one lag, decided at post - k + lag_s) or each kind's
    logger lag (rule 3, a mapping: decided at post - k)."""
    rows = {kind: _board_rows(_read_day(kind, year, day), kind) for kind in kinds}
    if isinstance(lag, parity.TeamNaveLag):
        lag_s = dict.fromkeys((WIN, PLACE), lag.lag_s)
        shift = timedelta(seconds=lag.lag_s)
    else:
        lag_s = {kind: lag[kind].lag_s for kind in (WIN, PLACE)}
        shift = timedelta(0)
    out = []
    for race_id, post_utc in zip(races["race_id"], races["post_utc"], strict=True):
        race_id, post = str(race_id), post_utc.to_pydatetime()
        cutoff = post - timedelta(minutes=k)
        decision = cutoff + shift
        win_rows = rows.get(WIN, {}).get(race_id)
        win = _named(win_rows, race_id, WIN, decision, lag_s[WIN], cutoff)
        place = _named(rows.get(PLACE, {}).get(race_id), race_id, PLACE, decision, lag_s[PLACE],
                       cutoff)  # fmt: skip
        if win is None and place is None:
            continue
        named = win if win is not None else place
        if isinstance(lag, parity.TeamNaveLag):
            post_close = named.avail_utc >= post
        else:  # rule 3: out by post - k, so flagged by the stamp (rule 1's flag, the logger's)
            closes = lag[WIN if win is not None else PLACE].post_close_min
            post_close = post - named.stamp_utc < timedelta(minutes=closes)
        prev = None
        if win is not None:
            before = win.stamp_utc - timedelta(minutes=1)
            prev = _named(win_rows, race_id, WIN, decision, lag_s[WIN], before)
        n10 = _path(win_rows, decision, lag_s[WIN], cutoff)
        gone = _gone(win) | _gone(place)
        on_place = _runners(place)
        avail = max(b.avail_utc for b in (win, place) if b is not None)
        for horse in sorted({*_runners(win), *on_place}, key=int):
            scratched = horse in gone
            priced = not scratched and place is not None and horse in place.odds
            out.append(
                {
                    "race_id": race_id,
                    "horse_no": int(horse),
                    "stamp_utc": named.stamp_utc,
                    "age_s": named.age_s,
                    "win_odds": None if scratched or win is None else win.odds.get(horse),
                    "place_lo": place.odds[horse] if priced else None,
                    "place_hi": on_place[horse].get("odds_hi") if priced else None,
                    "scratched": scratched,
                    "prev_stamp_utc": None if prev is None else prev.stamp_utc,
                    "prev_win_odds": None if prev is None else prev.odds.get(horse),
                    "n_snapshots_10m": n10,
                    "post_close": post_close,
                    "avail_utc": avail,
                    "win_avail_utc": None if win is None else win.avail_utc,
                    "place_stamp_utc": None if place is None else place.stamp_utc,
                    "place_age_s": None if place is None else place.age_s,
                    "place_avail_utc": None if place is None else place.avail_utc,
                }
            )
    if not out:
        return None
    frame = pd.DataFrame(out, columns=[*_EACH, *_SUFFIX_TYPES_2])
    frame = frame.astype({"race_id": object, "horse_no": "int64"})
    for suffix, kind in _SUFFIX_TYPES_2.items():
        frame[suffix] = _plain(frame[suffix], kind)
    return frame


# --------------------------------------------------------------------------- the block


def _teamnave_lag() -> parity.TeamNaveLag:
    """Team-Nave's lag (`parity.load_lag()`, TeamNaveLagUnknown without it), its file made an
    input of the build."""
    lag = parity.load_lag()
    add_input(parity.lag_path())
    return lag


def _build(k: int, year: int, spine: pd.DataFrame, rule: int = 3) -> pd.DataFrame:
    name = f"tn_late_t{k}"
    # a missing lag file (BoardLagUnknown, TeamNaveLagUnknown) stops the build before any day
    lag: BoardLag | parity.TeamNaveLag | dict[str, BoardLag]
    if rule == 1:
        lag = captures.board_lag()
    elif rule == 2:
        lag = _teamnave_lag()
    else:
        _, pools = captures.pool_lags(POOL.values())
        lag = {kind: pools[pool] for kind, pool in POOL.items()}
    day_rows = _day_rows if rule == 1 else _day_rows_2
    types = _suffix_types(rule)
    races = _races(spine, year)
    kinds = [kind for kind in (WIN, PLACE) if tables.table_path(kind, year).is_file()]
    count("missing_table_file", 2 - len(kinds))
    parts = []
    if kinds:
        for day in sorted(set(races["race_date"])):
            found = day_rows(year, day, races.loc[races["race_date"] == day], k, lag, kinds)
            if found is not None:
                parts.append(found)
    keys = spine[["race_id", "horse_no"]].reset_index(drop=True)
    keys = keys.assign(horse_no=keys["horse_no"].astype("Float64"))
    if parts:
        board = pd.concat(parts, ignore_index=True)
        board = board.assign(horse_no=board["horse_no"].astype("Float64"))
        # a null horse_no matches no board row
        joined = keys.merge(board, on=_EACH, how="left", validate="many_to_one")
    else:
        joined = keys.assign(**{s: None for s in types})
    has = (joined["stamp_utc"].notna() & keys["horse_no"].notna()).to_numpy()
    count(f"rows_without_{name}", int((~has).sum()))
    # the keys as the spine's file holds them (string, or large_string under pandas 3)
    spine_keys = pa.Table.from_pandas(
        spine[list(KEYS)].reset_index(drop=True), preserve_index=False
    )
    arrays = {key: spine_keys.column(key).combine_chunks() for key in KEYS}
    for suffix, kind in types.items():
        values = joined[suffix].where(has, None)
        arrays[f"{name}_{suffix}"] = pa.Array.from_pandas(_plain(values, kind), type=kind)
    arrays[f"has_{name}"] = pa.array(has.astype("int8"), type=pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _columns(k, rule)})
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _plain(values: pd.Series, kind: pa.DataType) -> pd.Series:
    """`values` in a pandas dtype Arrow converts to `kind` with nulls kept."""
    if pa.types.is_timestamp(kind):
        return pd.to_datetime(values, utc=True).astype(_UTC)
    if pa.types.is_boolean(kind):
        return values.astype("boolean")
    if pa.types.is_integer(kind):
        return pd.to_numeric(values).astype("Int64")
    return pd.to_numeric(values).astype("Float64")


def block(k: int, *, rule: int = 3) -> Block:
    """The block `tn_late_t<k>` under `rule` (RULES; module docstring; 3 the registry's)."""
    _check(rule)

    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(k, year, spine, rule)

    return Block(
        name=f"tn_late_t{k}",
        panel="runners",
        rule="avail",
        sources=(tables.SOURCE,),
        build=build,
        columns=lambda: _columns(k, rule),
        first_year=FIRST_YEAR,
    )


BLOCKS = tuple(block(k) for k in KS)
