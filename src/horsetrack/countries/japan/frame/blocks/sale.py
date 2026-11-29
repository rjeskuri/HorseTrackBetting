"""The sale block (#914, docs/specs/frame.md): each runner's latest HOSN market sale known before
its race, from the jravan `sales` table (`jravan.sales`, one row per sale).

A sale counts for a runner when its `available_utc` (00:00 Asia/Tokyo of the day after the sale's
last day) is at or before 00:00 Asia/Tokyo of the race date. Of the counting sales of the runner's
horse, the latest by `available_utc` (a tie going to the later of `sales`' content order) gives
`sale_price_yen`, `sale_date` (its `sale_end`), `sale_name`, `sale_code`, `sale_age` and
`sale_avail_utc`; `sale_count_before` is the number of counting sales (0 for none) and `has_sale`
is 1 when there is one, else 0 with the other sale_ columns null.

`sales` has no availability rule yet, so the block's rule is `pending` (`block_rule('sales')`)
until the rules task (#916) gives it one. Unlike the convention for a `pending` block,
`sale_avail_utc` is filled (the ticket's meaning: the time the chosen sale is known). The price is
the nominal yen as sold: normalising it across years or markets is a modeling-time derivation, not
a frame column. `sales` is read by the spine's horses only, column-scoped, and the match is done in
numpy over the sorted sales (a binary search per runner), so the spine's order holds.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from horsetrack.countries.japan.frame.rules import block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, count, read_static

BLOCK, FLAG, TABLE = "sale", "has_sale", "sales"
TOKYO = ZoneInfo("Asia/Tokyo")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_US = timedelta(microseconds=1)
_ARROW = {
    "string": pa.string(),
    "date32": pa.date32(),
    "int64": pa.int64(),
    "int8": pa.int8(),
    "timestamp[us, UTC]": pa.timestamp("us", tz="UTC"),
}
# column -> (sales column, dtype, kind)
_SALE = {
    "sale_price_yen": ("price_yen", "int64", "feature"),
    "sale_date": ("sale_end", "date32", "feature"),
    "sale_name": ("sale_name", "string", "feature"),
    "sale_code": ("sale_code", "string", "feature"),
    "sale_age": ("age_at_sale", "int64", "feature"),
}
_READ = ["horse_id", "available_utc", "sale_start", *(source for source, _, _ in _SALE.values())]
_ORDER = ["horse_id", "available_utc", "sale_start", "sale_code", "sale_name", "sale_end"]
_ORDER += ["age_at_sale", "price_yen"]
_RULE = (
    "pending: sales has no availability rule yet (availability.yaml); a sale counts from its "
    "available_utc (00:00 JST of the day after sale_end) at or before 00:00 JST of race_date"
)
_NOTES = {
    "sale_price_yen": (
        "nominal yen as sold (取引価格); normalising across years or markets is a "
        "modeling-time derivation, not in the frame"
    ),
    "sale_date": "the sale's last day (sale_end)",
}


def _columns() -> list[Column]:
    columns = [
        Column(k, "key", "string", f"jravan/runners.{k} (the spine)", "the spine's") for k in KEYS
    ]
    for name, (source, dtype, kind) in _SALE.items():
        columns.append(
            Column(
                name,
                kind,
                dtype,
                f"jravan/sales.{source} (the latest counting sale)",
                _RULE,
                note=_NOTES.get(name, ""),
            )
        )
    columns += [
        Column(
            "sale_count_before",
            "feature",
            "int64",
            "jravan/sales.available_utc (the horse's counting sales)",
            _RULE,
            note="the number of the horse's sales known by 00:00 JST of race_date; 0 for none",
        ),
        Column(
            "sale_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            "jravan/sales.available_utc (the latest counting sale)",
            _RULE,
            note="filled although the block is pending: when the chosen sale is known",
        ),
        Column(
            FLAG,
            "has",
            "int8",
            "jravan/sales.horse_id",
            _RULE,
            note="1 when the horse has a sale known by 00:00 JST of race_date, else 0",
        ),
    ]
    return columns


def _midnights(days: pd.Series) -> np.ndarray:
    """00:00 Asia/Tokyo of each race date, as UTC microseconds since the epoch."""
    dates = list(pd.to_datetime(days).dt.date)
    found: dict[date, int] = {}
    for d in set(dates):
        local = datetime(d.year, d.month, d.day, tzinfo=TOKYO)
        found[d] = (local.astimezone(timezone.utc) - _EPOCH) // _US
    return np.array([found[d] for d in dates], dtype=np.int64)


def build_sale(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    """`sale` over the spine's rows."""
    keys = {k: pa.array(spine[k].to_numpy(dtype=object), type=pa.string()) for k in KEYS}
    horses = keys["horse_id"].to_pylist()
    sales = read_static(TABLE, columns=_READ, key="horse_id", values=sorted(set(horses)))
    unknown = pc.is_null(sales["available_utc"])
    count("sales_without_available_utc", pc.sum(unknown).as_py() or 0)
    sales = sales.filter(pc.invert(unknown)).sort_by([(c, "ascending") for c in _ORDER])

    # each sale and each runner as (horse code, time rank), compared as one int64
    ids = {h: i for i, h in enumerate(sorted(set(sales["horse_id"].to_pylist())))}
    s_code = np.array([ids[h] for h in sales["horse_id"].to_pylist()], dtype=np.int64)
    q_code = np.array([ids.get(h, -1) for h in horses], dtype=np.int64)
    s_time = pc.cast(sales["available_utc"], pa.int64()).to_numpy()
    q_time = _midnights(spine["race_date"])
    times, ranks = np.unique(np.concatenate([s_time, q_time]), return_inverse=True)
    width = len(times) + 1
    s_rank, q_rank = ranks[: len(s_time)], ranks[len(s_time) :]
    order = np.argsort(s_code * width + s_rank, kind="stable")
    ordered = (s_code * width + s_rank)[order]
    upto = np.searchsorted(ordered, q_code * width + q_rank, side="right")
    first = np.searchsorted(ordered, q_code * width, side="left")
    counts = np.where(q_code >= 0, upto - first, 0)
    found = counts > 0
    latest = order[np.maximum(upto - 1, 0)] if len(order) else np.zeros(len(upto), np.int64)
    row = pa.array(latest, type=pa.int64(), mask=~found)

    values: dict[str, pa.Array] = dict(keys)
    for name, (source, _, _) in _SALE.items():
        values[name] = pc.take(sales[source].combine_chunks(), row)
    values["sale_count_before"] = pa.array(counts, type=pa.int64())
    values["sale_avail_utc"] = pc.take(sales["available_utc"].combine_chunks(), row)
    values[FLAG] = pa.array(found.astype(np.int8), type=pa.int8())
    count("rows_without_sale", int((~found).sum()))
    columns = _columns()
    arrays = [pc.cast(values[c.name], _ARROW[c.dtype]) for c in columns]
    table = pa.Table.from_arrays(arrays, names=[c.name for c in columns])
    return table.to_pandas(types_mapper=pd.ArrowDtype)


BLOCKS = (
    Block(
        name=BLOCK,
        panel="runners",
        rule=block_rule(TABLE),
        sources=("jravan",),
        build=build_sale,
        columns=_columns,
    ),
)
