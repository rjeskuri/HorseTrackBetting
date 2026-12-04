"""The Team-Nave late-board blocks (#1130, docs/specs/frame.md, "The Team-Nave late-board blocks"):
the runners blocks `tn_late_t<k>`, k in `KS` (15, 11, 10 down to 1), each spine runner's Win and
Place board stamped at or before post - k min, from the store table `teamnave_odds`.

- The lag is `captures.board_lag()` (`board.snapshot.load_board_lag()`, an input of the build),
  read first: a missing lag file stops the build before any day is read.
- Each of the year's spine days is read on its own through `spec.read_year`
  (`read_store_table` of `teamnave_odds/<KIND>/<YYYY>`, source `teamnave`), kinds TAN and FUKU,
  column-scoped, only the day's timed rows (stamp_utc not null: a `PRE-LAST-ODDS` or `LAST-ODDS`
  label snapshot is never read). A holdout day is never asked for (`is_holdout_day`, looked up at
  the call, whatever the spine names; counted `holdout_day`), and the store read drops it again.
  A missing kind file is counted (`missing_table_file`).
- A race in a vendor gap (`teamnave.gaps.vendor_gap`: `final_only` or `partial`) is missing at
  every k (counted `vendor_gap_races`); so is a race without a post time (`no_post_time_races`).
- A snapshot is a (race_id, seq) of one kind, ordered by (stamp_utc, seq). Each pool's board at k
  is its latest snapshot stamped at or before post - k; Win and Place are picked independently.
  #1141: the pick is the one availability rule's (`board.availability.pick_board`, as
  `board_available` reads it: the latest board stamped, floored to the minute, at or before
  post - k and out at stamp + lag_s by the decision post - k + lag_s), the last snapshot of that
  stamp; the lag stays the JRA-VAN lag file's.
- Per runner (the spine's horse_no = the row's `combination`): `stamp_utc` (the race's picked Win
  snapshot's stamp; the Place one's for a race with no Win board at k), `age_s` ((post - k) -
  stamp_utc, in seconds), `win_odds`, `place_lo`, `place_hi` (null where scratched or unpriced),
  `scratched` (the Win or Place row used is scratched), `prev_stamp_utc` and `prev_win_odds` (the
  race's Win snapshot just before the picked one: its stamp, and the runner's odds on it, null
  where scratched or unpriced there), `n_snapshots_10m` (the race's Win snapshots stamped in
  (post - k - 10 min, post - k]), `post_close` (post - stamp_utc is fewer than post_close_min
  minutes: a flag, the board kept), `avail_utc` (the latest of the race's picked Win and Place
  stamps + lag_s) and `has_tn_late_t<k>` (1 where the runner has a row on the picked Win or Place
  board, else 0 with every other column null; counted `rows_without_tn_late_t<k>`).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.availability import pick_board
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.frame.blocks import captures
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_year
from horsetrack.countries.japan.teamnave import tables
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

COUNTRY = "japan"
KS = (15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)  # minutes before the post
FIRST_YEAR = 2020  # Team-Nave's history starts 2020-09-26
WIN, PLACE = "TAN", "FUKU"
WINDOW = timedelta(minutes=10)  # n_snapshots_10m's window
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


def _columns(k: int) -> list[Column]:
    name, rule = f"tn_late_t{k}", _RULE.format(k=k)
    features = [
        Column(
            f"{name}_{suffix}",
            "feature",
            _DTYPE_NAMES[_SUFFIX_TYPES[suffix]],
            source,
            rule,
            note=note,
        )  # fmt: skip
        for suffix, (source, note) in _FEATURES.items()
    ]
    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", rule, note="the spine's key"),
        Column(
            "horse_id", "key", "string", "jravan/runners.horse_id", rule, note="the spine's key"
        ),
        *features,
        Column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            f"{_SOURCE}.stamp_utc ({WIN}, {PLACE})",
            rule,
            note="the latest of the race's picked Win and Place stamps + lag_s",
        ),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{_SOURCE} ({WIN}, {PLACE})",
            rule,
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
    """One day's boards at post - k: one row per (race_id, horse_no) on a picked board."""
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


def _build(k: int, year: int, spine: pd.DataFrame) -> pd.DataFrame:
    name = f"tn_late_t{k}"
    lag = captures.board_lag()  # BoardLagUnknown stops the build before any day is read
    races = _races(spine, year)
    kinds = [kind for kind in (WIN, PLACE) if tables.table_path(kind, year).is_file()]
    count("missing_table_file", 2 - len(kinds))
    parts = []
    if kinds:
        for day in sorted(set(races["race_date"])):
            found = _day_rows(year, day, races.loc[races["race_date"] == day], k, lag, kinds)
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
        joined = keys.assign(**{s: None for s in _SUFFIX_TYPES})
    has = (joined["stamp_utc"].notna() & keys["horse_no"].notna()).to_numpy()
    count(f"rows_without_{name}", int((~has).sum()))
    # the keys as the spine's file holds them (string, or large_string under pandas 3)
    spine_keys = pa.Table.from_pandas(
        spine[list(KEYS)].reset_index(drop=True), preserve_index=False
    )
    arrays = {key: spine_keys.column(key).combine_chunks() for key in KEYS}
    for suffix, kind in _SUFFIX_TYPES.items():
        values = joined[suffix].where(has, None)
        arrays[f"{name}_{suffix}"] = pa.Array.from_pandas(_plain(values, kind), type=kind)
    arrays[f"has_{name}"] = pa.array(has.astype("int8"), type=pa.int8())
    table = pa.Table.from_pydict({c.name: arrays[c.name] for c in _columns(k)})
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


def _block(k: int) -> Block:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return _build(k, year, spine)

    return Block(
        name=f"tn_late_t{k}",
        panel="runners",
        rule="avail",
        sources=(tables.SOURCE,),
        build=build,
        columns=lambda: _columns(k),
        first_year=FIRST_YEAR,
    )


BLOCKS = tuple(_block(k) for k in KS)
