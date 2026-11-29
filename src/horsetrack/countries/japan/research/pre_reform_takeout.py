"""Measured payout rates before 2014-06-07 (#805; D10 as amended 2026-11-29, owner decision 3d).

Before the 2014-06-07 reform no single takeout applied: each race x pool paid its own rate. Under
the amended D10 pre-2014 returns are measured at that rate, which `pre_reform_payout_rates`
measures from the jravan store:

- `processed/jravan/pool_votes.parquet`: each combination's votes and the pool's `__pool__` row
  (its votes total and refund_votes), all in 100-yen tickets; only the final records are kept
  (`data_kubun` 4 and 5, `pool_depth.CONFIRMED`): a race whose kept record is the day before's has
  no final pool and no rate.
- `processed/jravan/dividends.parquet`: the dividend per 100 yen of each paid combination; refund
  rows (`is_refund`) pay nothing.

pool_net_yen = (`__pool__` votes - refund_votes) x 100 (refunds come out of the pool), and
payout_rate = sum over the paid combinations of dividend / 100 x votes x 100, over pool_net_yen
(`takeout.effective_payout_rate`; a dead heat sums every paid combination). A paid combination
with no votes row leaves the rate NaN (the row stays, nothing is guessed).

D14: `pool_votes` is read through `models.v0.store.read_store_table` (a full-era price read), which
never decodes a holdout day's row group; `dividends` has no day column and is read for the
development race ids of that read only. The holdout is never opened.

`horsetrack japan payout-rates build --from --to` writes each year's rows of the span to
`$HORSETRACK_DATA_DIR/features/japan/payout_rates/<year>.parquet` (D21: JRA-VAN-derived, never in
the repository; no figure is printed). The builder is for pre-reform races only: a span reaching
2014-06-07 is refused.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START, read_store_table
from horsetrack.countries.japan.research.pool_depth import CONFIRMED

SOURCE = "jravan"
POOL_ROW = "__pool__"
UNIT = 100  # yen per vote
KEYS = ["race_id", "pool", "combination"]
COLUMNS = ["race_id", "race_date", "pool", "payout_rate", "pool_net_yen"]


def _check_span(start: date, end: date) -> None:
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    if end >= PRICE_ERA_START:
        raise ValueError(
            f"the measured rates are for races before {PRICE_ERA_START.isoformat()}; "
            f"got end {end.isoformat()} (from then on use takeout.race_takeout)"
        )


def _votes(start: date, end: date, where: ds.Expression, columns: list[str]) -> pd.DataFrame:
    keep = ds.field("data_kubun").isin(list(CONFIRMED)) & where
    table = read_store_table(
        "pool_votes",
        columns=columns,
        start=start,
        end=end,
        touches_price=True,
        full_era=True,
        where=keep,
        source=SOURCE,
    )
    return table.to_pandas()


def pre_reform_payout_rates(start: date, end: date) -> pd.DataFrame:
    """One row per development race x pool with a final pool and a paid dividend, start <=
    race_date <= end (inclusive, before 2014-06-07): race_id, race_date, pool, payout_rate,
    pool_net_yen."""
    _check_span(start, end)
    totals = _votes(
        start,
        end,
        ds.field("combination") == POOL_ROW,
        ["race_id", "race_date", "pool", "votes", "refund_votes"],
    )
    if totals.duplicated(["race_id", "pool"]).any():
        raise ValueError("pool_votes holds a race's __pool__ row twice")
    refunds = pd.to_numeric(totals["refund_votes"]).fillna(0).to_numpy(dtype=float)
    totals["pool_net_yen"] = UNIT * (pd.to_numeric(totals["votes"]).to_numpy(dtype=float) - refunds)
    totals = totals[["race_id", "race_date", "pool", "pool_net_yen"]]
    races = sorted(set(totals["race_id"]))
    if not races:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})

    paid = pq.read_table(
        paths.processed_dir(SOURCE) / "dividends.parquet",
        columns=[*KEYS, "dividend", "is_refund"],
        filters=ds.field("race_id").isin(races) & ~ds.field("is_refund"),
    ).to_pandas()
    paid = paid[paid["dividend"].notna()]
    combos = _votes(
        start,
        end,
        ds.field("race_id").isin(sorted(set(paid["race_id"])))
        & ds.field("combination").isin(sorted(set(paid["combination"]))),
        [*KEYS, "votes"],
    )
    combos = combos[combos["combination"] != POOL_ROW]
    if combos.duplicated(KEYS).any():
        raise ValueError("pool_votes holds a combination twice in a race")

    money = paid.merge(combos, on=KEYS, how="left")
    # dividend / 100 x (votes x 100 yen): what the paid combination paid out, in yen
    money["paid_yen"] = money["dividend"].astype(float) / 100 * UNIT * money["votes"].astype(float)
    money["unmatched"] = money["votes"].isna()
    by_pool = money.groupby(["race_id", "pool"], as_index=False).agg(
        paid_yen=("paid_yen", "sum"), unmatched=("unmatched", "any")
    )
    rates = totals.merge(by_pool, on=["race_id", "pool"])
    net = rates["pool_net_yen"].to_numpy(dtype=float)
    paid_yen = rates["paid_yen"].to_numpy(dtype=float)
    measurable = (net > 0) & ~rates["unmatched"].to_numpy(dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates["payout_rate"] = np.where(measurable, paid_yen / net, np.nan)
    return rates[COLUMNS].sort_values(["race_id", "pool"], ignore_index=True)


def build_payout_rates(start: date, end: date) -> dict[int, Path]:
    """Write each year's rows of start..end to features/japan/payout_rates/<year>.parquet under
    the data directory (outside the repository), one year read at a time; a year's file holds the
    rows of the span built."""
    _check_span(start, end)
    out_dir = paths.data_dir() / "features" / "japan" / "payout_rates"
    written: dict[int, Path] = {}
    for year in range(start.year, end.year + 1):
        rows = pre_reform_payout_rates(max(start, date(year, 1, 1)), min(end, date(year, 12, 31)))
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{year}.parquet"
        tmp = path.with_name(path.name + ".tmp")
        rows.to_parquet(tmp, index=False)
        tmp.replace(path)
        written[year] = path
    return written


# --------------------------------------------------------------------------- the command

payout_rates_app = typer.Typer(
    no_args_is_help=True, help="#805: measured payout rates of the races before 2014-06-07."
)


def _parse_day(value: str, hint: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a YYYY-MM-DD date", param_hint=hint) from exc


@payout_rates_app.command("build")
def build_command(
    date_from: Annotated[str, typer.Option("--from", help="First race day, YYYY-MM-DD.")],
    date_to: Annotated[str, typer.Option("--to", help="Last race day, YYYY-MM-DD (inclusive).")],
) -> None:
    """Measure each development race x pool's payout rate from the jravan votes and dividends and
    write features/japan/payout_rates/<year>.parquet under the data directory. D21: no figure is
    printed."""
    start, end = _parse_day(date_from, "--from"), _parse_day(date_to, "--to")
    try:
        written = build_payout_rates(start, end)
    except ValueError as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    for path in written.values():
        typer.echo(f"wrote {path}")
