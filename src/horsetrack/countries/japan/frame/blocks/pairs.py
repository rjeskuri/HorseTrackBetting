"""The Quinella and bracket pair panel `pairs_board` and the per-horse summaries `pairs_<cp>`
(#901, #1199, #1258; docs/specs/frame.md, "The pair panel"; docs/specs/board-at-t.md,
"Quinella and bracket"), at the checkpoints `PAIR_CHECKPOINTS` (every name of
`frame.checkpoints.CHECKPOINTS`). `blocks(rule=...)` gives them under one of RULES; `BLOCKS`
(the registry's) are rule 2's.

- The lag, read first (a missing lag file is `BoardLagUnknown`) and an input of the build record:
  rule 2 (#1258) the logger lag model (`captures.pool_lags`: `board.snapshot.load_board_lag()`,
  `reports/logger-board-lag.json` when it exists), each of QUINELLA, BRACKET_QUINELLA, WIN and
  PLACE its own lag (`load_board_lag(pool=P)`: the file's `pools[P]`, else its top level); rule 1
  (#901, #1199, kept for frozen studies) the JRA-VAN lag file `reports/jravan-board-lag.json`.
- Each spine day's `processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet` is read one day at a
  time, column-scoped and kept to the WIN, PLACE, QUINELLA and BRACKET_QUINELLA rows, and never
  opened for a holdout day (`is_holdout_day` on the file name's date, looked up at the call,
  whatever the spine handed in names; counted `holdout_day`). A missing day file is counted
  (`missing_day_file`). Only the spine's races are kept. Each checkpoint's rows are
  `frame.checkpoints.checkpoint_rows` of the rule (one `DayCheckpoints` per day serves every
  checkpoint). Rule 2: at t<k>, eve and morning each pool's board is its own latest stamp out by
  the checkpoint's fixed decision time (stamp + that pool's lag_s <= post - k min, 00:00 or 09:00
  JST), not post-close and priced (a page without a price passed over, the runners it names 'SCR'
  staying scratched), taken whole; open each pool's first board. Rule 1: per (pool, combination)
  the latest row stamped by post - k min (`checkpoint_rows`' rule 1).
- The pair blocks of one rule named one after another in one build call share the year's boards
  (`spec.shared`, #1199): each checkpoint's boards are computed once, by whichever block needs
  them first, and every block that uses them records the day files, the lag file and the counts
  that computation read, as when it computes them alone. Naming `pairs_board` with the
  `pairs_<cp>` blocks builds the summaries from the panel's boards.
- `pairs_board` (key race_id, pool, pair, checkpoint): one row per QUINELLA and BRACKET_QUINELLA
  pair of a race at each checkpoint where its board has the pair. `pair` is 'a,b' with a < b
  (QUINELLA) or 'x,y' with x <= y (BRACKET_QUINELLA, '1,1' a same-bracket pair); a combination
  that is not two positive numbers (or a QUINELLA naming one horse twice) is dropped, counted
  `unreadable_pair`. `odds` is null when a QUINELLA pair names a runner scratched on the race's
  WIN or PLACE board at cp (its status_raw, stripped, 'SCR', '****' or '----'; `SCRATCH_TEXTS`;
  rule 2: or named 'SCR' on a page passed over); bracket pairs keep theirs. `stamp_utc` is the
  pair row's stamp (rule 2: its pool's board's) and `avail_utc` that stamp + lag_s (rule 2: its
  pool's lag_s). `pool_yen` is the pool's `__pool__` investment on that board. `age_s` is the
  board's age at its checkpoint, (`checkpoints.checkpoint_utc` - stamp) in seconds: post - k min
  at t<k>, 00:00 JST of the race date at eve, 09:00 JST at morning, the stamp itself at open. The
  labels `y_final_odds`, `y_final_votes`, `y_dividend` (null on a refund row or without a paid
  row) and `y_refund` come from jravan final_odds, pool_votes and dividends by (race_id, pool,
  pair).
- `pairs_<cp>`, a runners block per checkpoint, raw transforms of the race's board at cp: the qn
  share of h (sum of 1/odds over the priced QUINELLA pairs holding h, over that sum over every
  priced pair, so the shares sum to 2), its rank (1 for the largest, ties the lowest rank, over
  the race's unscratched runners), its shortest priced pair, and the same share and rank over the
  bracket pairs holding h's bracket (`runners.bracket`; a same-bracket pair counted once). A
  runner scratched on that board has null values; `has_pairs_<cp>` is 1 where the race has the
  board and the runner a horse_no, and `pairs_<cp>_avail_utc` is then the latest availability of
  the race's QUINELLA, BRACKET_QUINELLA, WIN and PLACE rows used (each its stamp + its pool's
  lag_s; rule 1: the board's latest stamp + lag_s), so at or before post - k under rule 2.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.board.snapshot import LAG_FILE, BoardLag, load_board_lag
from horsetrack.countries.japan.frame.blocks import captures
from horsetrack.countries.japan.frame.checkpoints import (
    CHECKPOINTS,
    DayCheckpoints,
    checkpoint_rows,
    checkpoint_utc,
    is_scratch,
)
from horsetrack.countries.japan.frame.checkpoints import SCRATCH_TEXTS as SCRATCH_TEXTS
from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import (
    KEYS,
    Block,
    Collected,
    Column,
    add_input,
    collecting,
    count,
    read_dividends,
    read_year,
    replay,
    shared,
)
from horsetrack.countries.japan.odds_log import POOL_TOTAL

PAIRS = "pairs_board"
PAIR_CHECKPOINTS = CHECKPOINTS  # the pair panel's checkpoints and pairs_<cp> blocks (#1199)
COUNTRY = "japan"
QN, BQ = "QUINELLA", "BRACKET_QUINELLA"
PAIR_POOLS = (QN, BQ)
RUNNER_POOLS = ("WIN", "PLACE")
KEY = ("race_id", "pool", "pair", "checkpoint")
DAY_DIR = "odds_timeseries"  # under processed/jravan
_DAY_COLUMNS = [
    "race_id",
    "pool",
    "combination",
    "snapshot_utc",
    "post_utc",
    "odds",
    "investment",
    "status_raw",
]
_UTC = "datetime64[us, UTC]"
_TIMES = "jravan/odds_timeseries.snapshot_utc"
_RULE = "boards.jravan_boards (availability.yaml): snapshot_utc + lag_s, no post-close row (#792)"
_RULE_2 = (
    "boards.jravan_boards (availability.yaml), rule 2 (#1258): snapshot_utc + the pool's lag_s of "
    "the logger lag model (reports/logger-board-lag.json, japan-logger-lag-v1), no post-close row "
    "(#792); each pool's latest priced board out by the checkpoint's decision time, taken whole"
)
RULES = (1, 2)  # 1: #901/#1199 as frozen; 2: #1258, each pool's latest board out by the decision
_PAIR_AVAIL = {1: "stamp_utc + lag_s", 2: "stamp_utc + the pool's lag_s"}
_SUMMARY_AVAIL = {
    1: "the board's latest stamp + lag_s; null without the board",
    2: "the latest availability (stamp + the pool's lag_s) of the race's QUINELLA, "
    "BRACKET_QUINELLA, WIN and PLACE boards; null without the board",
}
_LABEL = "label_only (availability.yaml): a label, never known at t"
_PAID = "dividends: post_utc + 30 min (availability.yaml); in the frame a label"
_NULLABLE = {
    pa.int64(): pd.Int64Dtype(),
    pa.float64(): pd.Float64Dtype(),
    pa.bool_(): pd.BooleanDtype(),
}.get
_DTYPES = {
    "race_id": "string",
    "pool": "string",
    "pair": "string",
    "checkpoint": "string",
    "stamp_utc": _UTC,
    "avail_utc": _UTC,
    "age_s": "float64",
    "odds": "float64",
    "pool_yen": "float64",
    "y_final_odds": "float64",
    "y_final_votes": "Int64",
    "y_dividend": "float64",
    "y_refund": "boolean",
}
_JOIN = ["race_id", "pool", "pair"]


def day_file(day: date) -> Path:
    """The JRA-VAN history day file of `day`."""
    return paths.processed_dir("jravan") / DAY_DIR / f"{day.isoformat()}.parquet"


# ---------------------------------------------------------------------------------------------
# The boards
# ---------------------------------------------------------------------------------------------


def _lag() -> BoardLag:
    path = paths.reports_dir() / LAG_FILE
    lag = load_board_lag(path)  # BoardLagUnknown stops the build before any day is read
    add_input(path)
    return lag


def _days(year: int, spine: pd.DataFrame) -> Iterator[pd.DataFrame]:
    """Each development day file of `spine`'s days of `year`, its spine races' rows of the read
    pools; a holdout day's file is never opened."""
    races = set(spine["race_id"].dropna())
    for day in sorted({d for d in pd.to_datetime(spine["race_date"]).dt.date if d.year == year}):
        if is_holdout_day(COUNTRY, day):
            count("holdout_day", 1)
            continue
        path = day_file(day)
        if not path.is_file():
            count("missing_day_file", 1)
            continue
        add_input(path)
        pools = [*RUNNER_POOLS, *PAIR_POOLS]
        frame = pq.read_table(path, columns=_DAY_COLUMNS, filters=[("pool", "in", pools)])
        frame = frame.to_pandas()
        yield frame.loc[frame["race_id"].isin(races)].reset_index(drop=True)


def _legs(pool: str, text: object) -> tuple[int, int] | None:
    """The pair's two numbers in order, or None when `text` is not a pair of `pool`."""
    parts = str(text).split(",")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        return None
    a, b = sorted(int(p) for p in parts)
    if a < 1 or (pool == QN and a == b):
        return None
    return a, b


def _board(
    rows: pd.DataFrame,
    cp: str,
    lag: BoardLag,
    pool_lags: Mapping[str, BoardLag] | None = None,
    passed: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, ...]:
    """The board of a day's checkpoint `rows` at `cp`: its pair rows (with `a`, `b`), its
    scratched runners (race_id, horse_no; with rule 2's `passed`, the rows pages passed over name
    'SCR', theirs too) and each race's latest stamp and availability (race_id, board_utc,
    avail_utc). A row is out at its stamp + its pool's lag_s (`pool_lags`, else `lag`)."""
    total = rows["combination"] == POOL_TOTAL
    horse = rows["pool"].isin(list(RUNNER_POOLS)) & ~total
    scr = horse & is_scratch(rows["status_raw"])
    named = rows.loc[scr, ["race_id", "combination"]]
    if passed is not None:
        named = pd.concat(
            [named, passed.loc[passed["pool"].isin(list(RUNNER_POOLS)), ["race_id", "combination"]]]
        )
    scratches = pd.DataFrame(
        {
            "race_id": named["race_id"].astype(object).to_numpy(),
            "horse_no": pd.to_numeric(named["combination"], errors="coerce").to_numpy(),
        }
    )
    scratches = scratches.dropna().astype({"horse_no": "int64"}).drop_duplicates()
    lags = dict(pool_lags or {})

    def out_at(found: pd.DataFrame) -> pd.Series:
        """Each of `found`'s rows' availability: its stamp + its pool's lag_s."""
        lag_s = found["pool"].map(lambda pool: lags.get(pool, lag).lag_s).astype("float64")
        return found["snapshot_utc"].astype(_UTC) + pd.to_timedelta(lag_s.to_numpy(), unit="s")

    pairs = rows.loc[rows["pool"].isin(list(PAIR_POOLS)) & ~total].reset_index(drop=True)
    cache: dict[tuple[str, object], tuple[int, int] | None] = {}
    legs = []
    for pool, text in zip(pairs["pool"].tolist(), pairs["combination"].tolist(), strict=True):
        if (pool, text) not in cache:
            cache[(pool, text)] = _legs(pool, text)
        legs.append(cache[(pool, text)])
    ok = np.array([g is not None for g in legs], dtype=bool)
    count("unreadable_pair", int((~ok).sum()))
    pairs = pairs.loc[ok].reset_index(drop=True)
    kept = [g for g in legs if g is not None]
    a = np.array([g[0] for g in kept], dtype="int64")
    b = np.array([g[1] for g in kept], dtype="int64")
    race_ids = pairs["race_id"].astype(object).to_numpy()
    pools = pairs["pool"].astype(object).to_numpy()
    out = pd.DataFrame(
        {
            "race_id": race_ids,
            "pool": pools,
            "pair": np.array([f"{x},{y}" for x, y in kept], dtype=object),
            "checkpoint": np.full(len(pairs), cp, dtype=object),
            "a": a,
            "b": b,
        }
    )
    stamp = pairs["snapshot_utc"].astype(_UTC)
    out["stamp_utc"] = stamp
    out["avail_utc"] = out_at(pairs)
    at = checkpoint_utc(cp, pairs["race_id"], pairs["post_utc"].astype(_UTC), stamp)
    out["age_s"] = (at - stamp).dt.total_seconds()
    gone = set(zip(scratches["race_id"], scratches["horse_no"], strict=True))
    named = np.array(
        [
            pool == QN and ((r, x) in gone or (r, y) in gone)
            for r, pool, x, y in zip(race_ids, pools, a, b, strict=True)
        ],
        dtype=bool,
    )
    out["odds"] = pairs["odds"].astype("float64").mask(named)
    totals = rows.loc[total & rows["pool"].isin(list(PAIR_POOLS))]
    totals = pd.DataFrame(
        {
            "race_id": totals["race_id"].astype(object).to_numpy(),
            "pool": totals["pool"].astype(object).to_numpy(),
            "pool_yen": totals["investment"].astype("float64").to_numpy(),
        }
    )
    out = out.merge(totals, on=["race_id", "pool"], how="left", validate="many_to_one")

    used = rows.loc[(horse | rows["pool"].isin(list(PAIR_POOLS))) & ~total]
    race = used["race_id"].astype(object)
    stamps = pd.DataFrame(
        {
            "board_utc": used["snapshot_utc"].astype(_UTC).groupby(race).max(),
            "avail_utc": out_at(used).groupby(race).max(),
        }
    )
    stamps = stamps.rename_axis("race_id").reset_index()
    stamps = stamps.loc[stamps["race_id"].isin(set(race_ids))].reset_index(drop=True)
    return out, scratches, stamps


@dataclass
class _YearBoards:
    """A year's boards computed so far in one build (`spec.shared`), each with what computing it
    counted, and what reading the year's day files read and counted."""

    days: Collected | None = None
    boards: dict[str, tuple[tuple[pd.DataFrame, ...], Collected]] = field(default_factory=dict)


def _boards(
    year: int, spine: pd.DataFrame, checkpoints: tuple[str, ...], rule: int = 2
) -> dict[str, tuple[pd.DataFrame, ...]]:
    """Per checkpoint, the year's boards under `rule` concatenated over its days. Inside one
    build the pair blocks of one rule share them: a checkpoint's boards are computed once, the day
    files read once for every checkpoint not yet computed, and each block records the inputs and
    counts as if it had computed them itself."""
    if rule == 1:
        lag, lags = _lag(), None
    else:
        lag, lags = captures.pool_lags((*RUNNER_POOLS, *PAIR_POOLS))
    races = frozenset(spine["race_id"].dropna())
    dates = frozenset(pd.to_datetime(spine["race_date"]).dt.date)
    each = None if lags is None else tuple(sorted(lags.items()))
    kept = shared((PAIRS, year, rule, lag, each, races, dates), _YearBoards)
    pending = [cp for cp in checkpoints if cp not in kept.boards]
    if pending:
        days, counted = Collected(), {cp: Collected() for cp in pending}
        parts: dict[str, list[tuple[pd.DataFrame, ...]]] = {cp: [] for cp in pending}
        with collecting(days):
            for day in _days(year, spine):
                points = DayCheckpoints(day, lag=lag, rule=rule, pool_lags=lags)
                for cp in pending:
                    with collecting(counted[cp]):
                        board = _board(points.rows(cp), cp, lag, lags, points.scratches(cp))
                        parts[cp].append(board)
        for cp in pending:
            with collecting(counted[cp]):
                if parts[cp]:
                    board = tuple(
                        pd.concat([p[i] for p in parts[cp]], ignore_index=True) for i in range(3)
                    )
                else:
                    empty = checkpoint_rows(
                        _empty_day(), checkpoint=cp, lag=lag, rule=rule, pool_lags=lags
                    )
                    board = _board(empty, cp, lag, lags)
            kept.boards[cp] = (board, counted[cp])
        if kept.days is None:
            kept.days = days
    if kept.days is not None:
        replay(kept.days)
    for cp in checkpoints:
        replay(kept.boards[cp][1])
    return {cp: kept.boards[cp][0] for cp in checkpoints}


def _empty_day() -> pd.DataFrame:
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("pool", pa.string()),
            ("combination", pa.string()),
            ("snapshot_utc", pa.timestamp("us", tz="UTC")),
            ("post_utc", pa.timestamp("us", tz="UTC")),
            ("odds", pa.float64()),
            ("investment", pa.float64()),
            ("status_raw", pa.string()),
        ]
    )
    return schema.empty_table().to_pandas()


# ---------------------------------------------------------------------------------------------
# pairs_board
# ---------------------------------------------------------------------------------------------


def build_pairs(year: int, spine: pd.DataFrame, rule: int = 2) -> pd.DataFrame:
    """The pair panel rows of `spine`'s development days of `year` under `rule`, by key."""
    boards = _boards(year, spine, PAIR_CHECKPOINTS, rule)
    panel = pd.concat([boards[cp][0] for cp in PAIR_CHECKPOINTS], ignore_index=True)
    panel = panel.drop(columns=["a", "b"])
    panel = panel.merge(_labels(year, spine), on=_JOIN, how="left", validate="many_to_one")
    refund = panel["y_refund"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    panel["y_dividend"] = (
        panel["y_dividend"].astype("float64").mask(refund)
    )  # a refund pays nothing
    return _typed(panel.sort_values(list(KEY), ignore_index=True))


def _labels(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """(race_id, pool, pair) -> y_final_odds, y_final_votes, y_dividend, y_refund."""
    near = ds.field("pool").isin(list(PAIR_POOLS)) & (ds.field("combination") != POOL_TOTAL)
    odds = _keyed(_read("final_odds", "odds", year, near), "odds", "final_odds")
    votes = _keyed(_read("pool_votes", "votes", year, near), "votes", "pool_votes")
    paid = read_dividends(
        pd.to_datetime(spine["race_date"]).dt.date.unique().tolist(),
        columns=["race_id", "pool", "combination", "dividend", "is_refund"],
    )
    race_ids = pa.array(spine["race_id"].dropna().unique().tolist(), pa.string())
    paid = paid.filter(
        pc.and_(
            pc.is_in(paid["race_id"], value_set=race_ids),
            pc.is_in(paid["pool"], value_set=pa.array(list(PAIR_POOLS), pa.string())),
        )
    )
    paid = _keyed(paid.to_pandas(types_mapper=_NULLABLE), ["dividend", "is_refund"], "dividends")
    out = odds.merge(votes, on=_JOIN, how="outer").merge(paid, on=_JOIN, how="outer")
    return out.rename(
        columns={
            "odds": "y_final_odds",
            "votes": "y_final_votes",
            "dividend": "y_dividend",
            "is_refund": "y_refund",
        }
    )


def _read(table: str, column: str, year: int, where: ds.Expression) -> pd.DataFrame:
    read = read_year(
        table,
        columns=["race_id", "pool", "combination", column],
        year=year,
        touches_price=True,
        full_era=True,
        where=where,
    )
    return read.to_pandas(types_mapper=_NULLABLE)


def _keyed(rows: pd.DataFrame, columns: str | list[str], table: str) -> pd.DataFrame:
    """`rows`' `columns` by (race_id, pool, pair); ValueError on a pair held twice."""
    columns = [columns] if isinstance(columns, str) else columns
    legs = [_legs(p, c) for p, c in zip(rows["pool"], rows["combination"], strict=True)]
    ok = np.array([g is not None for g in legs], dtype=bool)
    out = pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(object).to_numpy()[ok],
            "pool": rows["pool"].astype(object).to_numpy()[ok],
            "pair": np.array([f"{g[0]},{g[1]}" for g in legs if g is not None], dtype=object),
            **{c: rows[c].array[ok] for c in columns},
        }
    )
    if out.duplicated(_JOIN).any():
        raise ValueError(f"{PAIRS}: {table} holds a race's pair twice")
    return out


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame`'s declared columns, in order, with their dtypes."""
    out = frame.loc[:, list(_DTYPES)].copy()
    for name, dtype in _DTYPES.items():
        if dtype == "string":
            out[name] = out[name].astype(object).where(out[name].notna(), None)
        else:
            out[name] = out[name].astype(dtype)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# pairs_<cp>
# ---------------------------------------------------------------------------------------------


def _summary_builder(cp: str, rule: int) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        boards = _boards(year, spine, (cp,), rule)
        return build_summary(cp, year, spine, boards[cp])

    return build


def _brackets(year: int, spine: pd.DataFrame) -> pd.Series:
    """Each spine runner's `runners.bracket`, as int64 (-1 where none), on the spine's index."""
    read = read_year("runners", columns=[*KEYS, "bracket"], year=year, full_era=True).to_pandas(
        types_mapper=_NULLABLE
    )
    read = read.dropna(subset=list(KEYS))
    side = pd.DataFrame(
        {
            "race_id": read["race_id"].astype(object).to_numpy(),
            "horse_id": read["horse_id"].astype(object).to_numpy(),
            "bracket": read["bracket"].astype("Int64").fillna(-1).astype("int64").to_numpy(),
        }
    ).drop_duplicates(list(KEYS))
    keys = pd.DataFrame({k: spine[k].astype(object).to_numpy() for k in KEYS})
    joined = keys.merge(side, on=list(KEYS), how="left", validate="many_to_one")
    return pd.Series(joined["bracket"].fillna(-1).astype("int64").to_numpy(), index=spine.index)


def build_summary(
    cp: str, year: int, spine: pd.DataFrame, board: tuple[pd.DataFrame, ...]
) -> pd.DataFrame:
    """The pairs_<cp> rows of `spine`, in its order, from the year's boards at `cp`."""
    pairs, scratches, stamps = board
    runners = pd.DataFrame(
        {
            "race_id": spine["race_id"].astype(object).to_numpy(),
            "horse_no": spine["horse_no"].astype("Int64").fillna(-1).astype("int64").to_numpy(),
            "bracket": _brackets(year, spine).to_numpy(),
        }
    )
    found = runners[["race_id"]].merge(stamps, on="race_id", how="left", validate="many_to_one")
    board_utc = found["board_utc"].astype(_UTC)
    drawn = runners["horse_no"].to_numpy() > 0
    has = board_utc.notna().to_numpy() & drawn
    gone = runners.merge(
        scratches.assign(scr=True), on=["race_id", "horse_no"], how="left", validate="many_to_one"
    )["scr"]
    live = has & gone.isna().to_numpy()  # scr is True on a scratched runner's row, else NaN

    priced = pairs.loc[pairs["odds"].gt(0).fillna(False).astype(bool)]
    priced = priced.assign(inv=1.0 / priced["odds"])
    qn = priced.loc[priced["pool"] == QN]
    legs = pd.concat(
        [
            qn[["race_id", "a", "inv", "odds"]].rename(columns={"a": "horse_no"}),
            qn[["race_id", "b", "inv", "odds"]].rename(columns={"b": "horse_no"}),
        ],
        ignore_index=True,
    )
    per = legs.groupby(["race_id", "horse_no"], as_index=False).agg(
        inv=("inv", "sum"), min_odds=("odds", "min")
    )
    per = runners.merge(per, on=["race_id", "horse_no"], how="left", validate="many_to_one")
    qn_total = runners["race_id"].map(qn.groupby("race_id")["inv"].sum()).astype("float64")
    qn_share = per["inv"].fillna(0.0) / qn_total

    bq = priced.loc[priced["pool"] == BQ]
    bracket_legs = pd.concat(
        [
            bq[["race_id", "a", "inv"]].rename(columns={"a": "bracket"}),
            bq.loc[bq["a"] != bq["b"], ["race_id", "b", "inv"]].rename(columns={"b": "bracket"}),
        ],
        ignore_index=True,
    )
    per_bracket = bracket_legs.groupby(["race_id", "bracket"], as_index=False)["inv"].sum()
    per_bracket = runners.merge(
        per_bracket, on=["race_id", "bracket"], how="left", validate="many_to_one"
    )
    bq_total = runners["race_id"].map(bq.groupby("race_id")["inv"].sum()).astype("float64")
    bq_share = (per_bracket["inv"].fillna(0.0) / bq_total).where(runners["bracket"] > 0)

    qn_share = qn_share.where(live)
    bq_share = bq_share.where(live)
    values: dict[str, object] = {k: spine[k].array for k in KEYS}
    values[f"qn_{cp}_share"] = qn_share.to_numpy(dtype="float64")
    values[f"qn_{cp}_rank"] = _rank(qn_share, runners["race_id"])
    values[f"qn_{cp}_min_odds"] = per["min_odds"].astype("float64").where(live).to_numpy()
    values[f"bq_{cp}_share"] = bq_share.to_numpy(dtype="float64")
    values[f"bq_{cp}_rank"] = _rank(bq_share, runners["race_id"])
    avail = found["avail_utc"].astype(_UTC).where(has)
    values[f"pairs_{cp}_avail_utc"] = avail.astype(_UTC).array
    values[f"has_pairs_{cp}"] = has.astype("int8")
    return pd.DataFrame(values, index=spine.index)


def _rank(share: pd.Series, races: pd.Series) -> pd.api.extensions.ExtensionArray:
    """1 for a race's largest share, ties taking the lowest rank (shares equal to 12 decimals
    tie); null where the share is."""
    ranks = share.round(12).groupby(races.to_numpy()).rank(method="min", ascending=False)
    return ranks.astype("Int64").array


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------


def _pair_columns(rule: int = 2) -> list[Column]:
    text = _RULE if rule == 1 else _RULE_2

    def board(name: str, kind: str, dtype: str, source: str, note: str = "") -> Column:
        return Column(name, kind, dtype, source, text, note=note)

    def label(name: str, dtype: str, table: str, column: str, note: str) -> Column:
        rule = _PAID if table == "dividends" else f"{table}: {_LABEL}"
        source = f"jravan/{table}.{column} (the pair's QUINELLA or BRACKET_QUINELLA row)"
        return Column(name, "label", dtype, source, rule, note=note)

    return [
        board("race_id", "key", "string", "jravan/odds_timeseries.race_id"),
        board("pool", "key", "string", "jravan/odds_timeseries.pool", f"{QN} or {BQ}"),
        board(
            "pair",
            "key",
            "string",
            "jravan/odds_timeseries.combination",
            "'a,b' with a < b (QUINELLA), 'x,y' with x <= y (BRACKET_QUINELLA, brackets)",
        ),
        board("checkpoint", "key", "string", _TIMES, f"one of {', '.join(PAIR_CHECKPOINTS)}"),
        board("stamp_utc", "feature", "timestamp[us, UTC]", _TIMES, "the pair row's stamp"),
        board("avail_utc", "avail", "timestamp[us, UTC]", _TIMES, _PAIR_AVAIL[rule]),
        board(
            "age_s",
            "feature",
            "float64",
            "jravan/odds_timeseries.post_utc, snapshot_utc",
            "the board's age at its checkpoint: seconds from stamp_utc to post - k min at t<k>, "
            "00:00 JST of the race date at eve, 09:00 JST at morning, the stamp itself at open",
        ),
        board(
            "odds",
            "feature",
            "float64",
            "jravan/odds_timeseries.odds",
            "null where unpriced or, for QUINELLA, naming a runner scratched on that board",
        ),
        board(
            "pool_yen",
            "feature",
            "float64",
            f"jravan/odds_timeseries.investment (the pool's {POOL_TOTAL} row)",
            "the pool's total on that board; null where it has none",
        ),
        label(
            "y_final_odds",
            "float64",
            "final_odds",
            "odds",
            "null when the price is not a number or without a row",
        ),
        label("y_final_votes", "int64", "pool_votes", "votes", "null without a row"),
        label(
            "y_dividend",
            "float64",
            "dividends",
            "dividend",
            "yen per 100 as printed; null on a refund row or without a paid row",
        ),
        label(
            "y_refund",
            "bool",
            "dividends",
            "is_refund",
            "true on a refund row, false on a paid row, null without a row",
        ),
    ]


def _summary_columns(cp: str, rule: int = 2) -> Callable[[], list[Column]]:
    text = _RULE if rule == 1 else _RULE_2
    source = f"pairs_board at {cp} (jravan/odds_timeseries QUINELLA, BRACKET_QUINELLA)"

    def columns() -> list[Column]:
        def value(name: str, dtype: str, note: str, src: str = source) -> Column:
            return Column(name, "feature", dtype, src, text, note=note)

        def key(name: str) -> Column:
            spine = f"jravan/runners.{name} (the spine)"
            return Column(name, "key", "string", spine, "the spine's")

        bracket = f"{source}; jravan/runners.bracket"
        return [
            key("race_id"),
            key("horse_id"),
            value(
                f"qn_{cp}_share",
                "float64",
                "sum of 1/odds over the priced pairs holding the horse over all priced pairs "
                "(sums to 2 over a race); null when scratched",
            ),
            value(
                f"qn_{cp}_rank",
                "int64",
                "1 for the largest share, ties the lowest rank, over the unscratched runners",
            ),
            value(f"qn_{cp}_min_odds", "float64", "the shortest priced pair holding the horse"),
            value(
                f"bq_{cp}_share",
                "float64",
                "the qn share over the bracket pairs holding the horse's bracket, a "
                "same-bracket pair once",
                bracket,
            ),
            value(
                f"bq_{cp}_rank",
                "int64",
                "1 for the largest bracket share, over the unscratched runners (a bracket ties)",
                bracket,
            ),
            Column(
                f"pairs_{cp}_avail_utc",
                "avail",
                "timestamp[us, UTC]",
                _TIMES,
                text,
                note=_SUMMARY_AVAIL[rule],
            ),
            Column(
                f"has_pairs_{cp}",
                "has",
                "int8",
                source,
                text,
                note="1 where the race has the board and the runner a horse_no, else 0",
            ),
        ]

    return columns


def blocks(*, rule: int = 2) -> tuple[Block, ...]:
    """`pairs_board` and every `pairs_<cp>` under `rule` (RULES; module docstring)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")

    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        return build_pairs(year, spine, rule)

    return (
        Block(
            name=PAIRS,
            panel="pairs",
            rule=block_rule("odds_timeseries"),
            sources=("jravan",),
            build=build,
            columns=lambda: _pair_columns(rule),
            key=KEY,
        ),
        *(
            Block(
                name=f"pairs_{cp}",
                panel="runners",
                rule=block_rule("odds_timeseries"),
                sources=("jravan",),
                build=_summary_builder(cp, rule),
                columns=_summary_columns(cp, rule),
            )
            for cp in PAIR_CHECKPOINTS
        ),
    )


BLOCKS = blocks(rule=2)
