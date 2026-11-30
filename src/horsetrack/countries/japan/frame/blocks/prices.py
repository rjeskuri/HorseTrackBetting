"""The final odds, votes and dividends label block `y_price` (#897, docs/specs/frame.md).

Sources: the jravan `final_odds` and `pool_votes` (`spec.read_year` with `touches_price=True,
full_era=True`, D10 as amended, #805, so pre-2014 years build; only their WIN and PLACE slots and
`__pool__` rows are read) and the jravan `dividends` (no race_date: `spec.read_dividends` over
the spine's race days, so no byte of a holdout day's row group is read, #908, kept to the spine's
race ids). The rows are taken as the tables keep them, whatever their `data_kubun`.

- Per runner, matched on its horse_no as the WIN or PLACE combination (a runner without one
  matches nothing): the final WIN odds and favourite rank, the PLACE odds range and rank, the WIN
  and PLACE votes, and the WIN and PLACE dividend (null on a refund row or without a paid row)
  with its refund flag (true on a refund row, false on a paid row, null without a row).
- Per race, repeated on each runner row: `y_pool_yen_<pool>`, the pool total in yen (final_odds'
  `__pool__` investment, else pool_votes' `__pool__` votes x 100, else null), and for each
  dividends pool the parallel lists `y_div_<pool>_combinations`, `_yen` and `_refund` of the
  race's rows in table order (refund rows included, their yen null; null without a row).
- `y_has_price` (int8): 1 when any of the three tables has a WIN or PLACE row of the runner.
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, read_dividends, read_year

BLOCK = "y_price"
FLAG = "y_has_price"
# The pool codes of the jravan tables (docs/specs/jravan.md, HR, O1-O6, H1/H6), in that order.
POOLS = (
    "WIN",
    "PLACE",
    "BRACKET_QUINELLA",
    "QUINELLA",
    "QUINELLA_PLACE",
    "FORECAST",
    "TRIO",
    "TIERCE",
)
RUNNER_POOLS = ("WIN", "PLACE")
POOL_ROW = "__pool__"
UNIT = 100  # yen per ticket: pool_votes counts 100-yen tickets
_ON = ["race_id", "horse_no"]
_KEYS = {"race_id": object, "pool": object}
_NULLABLE = {
    pa.int64(): pd.Int64Dtype(),
    pa.float64(): pd.Float64Dtype(),
    pa.bool_(): pd.BooleanDtype(),
}.get
_PARTS = {"combinations": pa.string(), "yen": pa.int64(), "refund": pa.bool_()}
_LABEL = "label_only (availability.yaml): a label, never known at t"
_PAID = "dividends: post_utc + 30 min (availability.yaml); in the frame a label"

# (column, table, pool, source column, dtype), the per-runner labels in the order written
_RUNNER = (
    ("y_final_win_odds", "final_odds", "WIN", "odds", "float64"),
    ("y_final_win_fav_rank", "final_odds", "WIN", "fav_rank", "int64"),
    ("y_final_place_odds_lo", "final_odds", "PLACE", "odds", "float64"),
    ("y_final_place_odds_hi", "final_odds", "PLACE", "odds_hi", "float64"),
    ("y_final_place_fav_rank", "final_odds", "PLACE", "fav_rank", "int64"),
    ("y_win_votes", "pool_votes", "WIN", "votes", "int64"),
    ("y_place_votes", "pool_votes", "PLACE", "votes", "int64"),
    ("y_win_dividend", "dividends", "WIN", "dividend", "float64"),
    ("y_win_refund", "dividends", "WIN", "is_refund", "bool"),
    ("y_place_dividend", "dividends", "PLACE", "dividend", "float64"),
    ("y_place_refund", "dividends", "PLACE", "is_refund", "bool"),
)
_PANDAS = {"float64": "Float64", "int64": "Int64", "bool": "boolean"}


def build_prices(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """The y_price rows of `year`: one per spine runner, in the spine's order."""
    near = ds.field("pool").isin(list(RUNNER_POOLS)) | (ds.field("combination") == POOL_ROW)
    tables = {
        "final_odds": _read(
            "final_odds", ["odds", "odds_hi", "fav_rank", "investment"], year, near
        ),
        "pool_votes": _read("pool_votes", ["votes"], year, near),
    }
    paid = read_dividends(
        pd.to_datetime(spine["race_date"]).dt.date.unique().tolist(),
        columns=["race_id", "pool", "combination", "dividend", "is_refund"],
    )
    race_ids = pa.array(spine["race_id"].unique().tolist(), pa.string())
    paid = paid.filter(pc.is_in(paid["race_id"], value_set=race_ids))  # the spine's races only
    tables["dividends"] = paid.to_pandas(types_mapper=_NULLABLE)

    runners = pd.DataFrame(
        {
            "race_id": spine["race_id"].to_numpy(dtype=object),
            "horse_no": spine["horse_no"].astype("Int64").array,
        }
    )
    values: dict[str, object] = {k: spine[k].array for k in KEYS}
    seen = pd.Series(False, index=runners.index)
    for name, table, pool, column, dtype in _RUNNER:
        matched = _match(runners, tables[table], pool, column)
        seen |= matched["_row"].notna().to_numpy()
        got = matched[column].astype(_PANDAS[dtype])
        if column == "dividend":  # a refund row pays nothing
            got = got.mask(matched["is_refund"].fillna(False).astype(bool).to_numpy())
        values[name] = got.array
    totals = _pool_yen(tables["final_odds"], tables["pool_votes"])
    for pool in POOLS:
        values[f"y_pool_yen_{pool.lower()}"] = (
            spine["race_id"].map(totals.get(pool, {})).astype("Float64").array
        )
    values.update(_div_lists(paid, spine["race_id"]))
    values[FLAG] = pd.array(seen.to_numpy().astype("int8"), dtype="Int8")
    return pd.DataFrame(values, index=spine.index).loc[:, [c.name for c in _columns()]]


def _read(table: str, columns: list[str], year: int, where: ds.Expression) -> pd.DataFrame:
    read = read_year(
        table,
        columns=["race_id", "pool", "combination", *columns],
        year=year,
        touches_price=True,
        full_era=True,
        where=where,
    )
    return read.to_pandas(types_mapper=_NULLABLE)


def _match(runners: pd.DataFrame, rows: pd.DataFrame, pool: str, column: str) -> pd.DataFrame:
    """`runners` (race_id, horse_no) with `column` of their `pool` row in `rows` (and its
    `is_refund` for a dividend), `_row` true where one matched; ValueError on a repeated row."""
    mine = rows.loc[(rows["pool"] == pool) & (rows["combination"] != POOL_ROW)]
    keep = [column, "is_refund"] if column == "dividend" else [column]
    side = pd.DataFrame(
        {
            "race_id": mine["race_id"].to_numpy(dtype=object),
            "horse_no": pd.to_numeric(mine["combination"]).astype("Int64").array,
            **{k: mine[k].array for k in dict.fromkeys(keep)},
            "_row": True,
        }
    )
    try:
        return runners.merge(side, on=_ON, how="left", validate="many_to_one")
    except pd.errors.MergeError as exc:
        raise ValueError(f"y_price: a race holds a {pool} combination twice") from exc


def _pool_yen(odds: pd.DataFrame, votes: pd.DataFrame) -> dict[str, dict[str, float]]:
    """pool -> race_id -> the pool total in yen: the investment, else the votes total x UNIT."""
    on = ["race_id", "pool"]
    # object keys: an outer merge of empty Arrow-backed string keys fails under pandas 3
    invested = odds.loc[odds["combination"] == POOL_ROW, [*on, "investment"]].astype(_KEYS)
    counted = votes.loc[votes["combination"] == POOL_ROW, [*on, "votes"]].astype(_KEYS)
    try:
        both = invested.merge(counted, on=on, how="outer", validate="one_to_one")
    except pd.errors.MergeError as exc:
        raise ValueError("y_price: a race holds a pool's __pool__ row twice") from exc
    yen = both["investment"].astype("Float64").fillna(both["votes"].astype("Float64") * UNIT)
    both = both.assign(yen=yen).dropna(subset=["yen"])
    return {
        pool: dict(zip(group["race_id"], group["yen"].astype(float), strict=True))
        for pool, group in both.groupby("pool", sort=False)
    }


def _div_lists(paid: pa.Table, race_ids: pd.Series) -> dict[str, pd.api.extensions.ExtensionArray]:
    """Per dividends pool, the race's combinations, yen and refund flags as parallel lists in
    table order, aligned to `race_ids` (null for a race without a row of the pool)."""
    out: dict[str, pd.api.extensions.ExtensionArray] = {}
    for pool in POOLS:
        rows = paid.filter(pc.equal(paid["pool"], pool))
        # use_threads=False keeps each group's rows in table order
        lists = rows.group_by("race_id", use_threads=False).aggregate(
            [("combination", "list"), ("dividend", "list"), ("is_refund", "list")]
        )
        where = pd.Index(lists["race_id"].to_pylist()).get_indexer(race_ids)
        take = pa.array(where, type=pa.int64(), mask=where < 0)
        parts = {
            "combinations": lists["combination_list"],
            "yen": lists["dividend_list"],  # yen per 100 as printed: whole numbers
            "refund": lists["is_refund_list"],
        }
        for part, kind in _PARTS.items():
            column = pc.cast(parts[part], pa.list_(kind)).take(take)
            out[f"y_div_{pool.lower()}_{part}"] = pd.arrays.ArrowExtensionArray(column)
    return out


def _columns() -> list[Column]:
    def key(name: str) -> Column:
        return Column(name, "key", "string", f"jravan/runners.{name} (the spine)", "the spine's")

    runner = [
        Column(
            name,
            "label",
            dtype,
            f"jravan/{table}.{column} ({pool} row of the runner's horse_no)",
            _PAID if table == "dividends" else f"{table}: {_LABEL}",
            note=_RUNNER_NOTES.get(column, ""),
        )
        for name, table, pool, column, dtype in _RUNNER
    ]
    pool_yen = [
        Column(
            f"y_pool_yen_{pool.lower()}",
            "label",
            "float64",
            f"jravan/final_odds.investment ({pool} {POOL_ROW} row), "
            f"else jravan/pool_votes.votes x {UNIT}",
            f"final_odds, pool_votes: {_LABEL}",
            note="the race's pool total in yen, refunded votes included; null where neither has it",
        )
        for pool in POOLS
    ]
    lists = [
        Column(
            f"y_div_{pool.lower()}_{part}",
            "label",
            f"list<{kind}>",
            f"jravan/dividends.{_DIV_SOURCE[part]} ({pool} rows of the race, table order)",
            _PAID,
            note="refund rows included (yen null); null without a row of the pool",
        )
        for pool in POOLS
        for part, kind in _PARTS.items()
    ]
    flag = Column(
        FLAG,
        "has",
        "int8",
        "jravan/final_odds, pool_votes, dividends (WIN or PLACE row of the runner's horse_no)",
        f"final_odds: {_LABEL}",
        note="1 when any of the three tables has a WIN or PLACE row of the runner, else 0",
    )
    return [key(k) for k in KEYS] + runner + pool_yen + lists + [flag]


_RUNNER_NOTES = {
    "odds": "null when the price is not a number ('****' scratched after sales, '----', blank)",
    "dividend": "yen per 100 as printed; null on a refund row or without a paid row",
    "is_refund": "true on a refund row, false on a paid row, null without a row",
}
_DIV_SOURCE = {"combinations": "combination", "yen": "dividend", "refund": "is_refund"}

BLOCKS = (
    Block(
        name=BLOCK,
        panel="runners",
        rule=block_rule("final_odds"),
        sources=("jravan",),
        build=build_prices,
        columns=_columns,
    ),
)
