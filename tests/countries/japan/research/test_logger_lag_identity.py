"""Ticket #1257: the carrier identity check (JRA-VAN and Team-Nave boards against our logged
boards), on synthetic data only.

Contract pinned here for `horsetrack.countries.japan.research.logger_lag.carrier_identity`:

- `carrier_identity(carrier, logged, *, source) -> pd.DataFrame`: `source` "jravan" (`carrier` in
  `logger.compact.SCHEMA`'s columns: the stamp is `snapshot_utc`, "****"/"----" a scratch, odds
  null otherwise unpriced) or "teamnave" (`teamnave.tables.SCHEMA`'s columns: the stamp is
  `stamp_utc`, `kind` mapped to our pools as `teamnave.parity.POOLS`, `scratched`); `logged` the
  raw venue-log rows, boards as `logged_boards` makes them (the stamp the page clock floored to
  the minute; the final board, without one, is no board).
- One row per board (race_id, pool, stamp_utc) of either side, in the pools the carrier carries
  (a logged pool the carrier never carries is not compared): `status` "agree", "conflict",
  "carrier_only" (missed by the logger: coverage, never a delay) or "logged_only" (coverage);
  `causes` a sorted tuple of cause codes, empty unless a conflict: "membership" (a combination
  on one side only), "odds" (a combination priced on both sides at different odds), "odds_hi"
  (a range end differs), "scratch" (scratched on one side only), "unpriced" (priced on one side,
  unpriced and not scratched on the other); `delay_s` the logger's first fetch of the same stamp
  minus the stamp (NaN without a logged board). Boards pair by stamp, never by price.
- Ordered pools (FORECAST, TIERCE) compare combinations in order (1,2 is not 2,1); the others
  compare them sorted.

Expected values are worked out by hand; every number is made up (D21).
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import math
from datetime import date, timedelta

import pandas as pd
import pytest

from horsetrack.countries.japan.research.logger_lag import carrier_identity

from logger_lag_support import at, capture, jravan_rows, logged_frame, teamnave_rows, ts

D = date(2026, 11, 28)
R = "jra:2026-11-28:TOK:01"
POST = at(D, 1, 10)
S1, S2, S3 = at(D, 0, 58), at(D, 1, 2), at(D, 1, 5)
KIND = {"WIN": "TAN", "PLACE": "FUKU", "QUINELLA": "UMAFUKU", "FORECAST": "UMATAN"}
WIN = {"1": 3.2, "2": 5.4, "3": 8.0, "4": 12.5}
PLACE = {"1": (1.2, 1.5), "2": (1.6, 2.1), "3": (2.0, 2.8), "4": (3.0, 4.4)}


def s(seconds: float) -> timedelta:
    return timedelta(seconds=seconds)


def carrier_frame(source: str, boards) -> pd.DataFrame:
    """`boards`: [(pool, stamp, prices)] as the carrier `source` writes them."""
    rows = []
    for pool, stamp, prices in boards:
        if source == "jravan":
            rows += jravan_rows(R, pool, stamp, prices, post=POST)
        else:
            rows += teamnave_rows(R, KIND[pool], stamp, prices)
    return pd.DataFrame(rows)


def by_board(out: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], dict]:
    rows: dict[tuple[str, pd.Timestamp], dict] = {}
    for row in out.to_dict("records"):
        assert str(row["race_id"]) == R
        key = (str(row["pool"]), ts(row["stamp_utc"]))
        assert key not in rows, f"board {key} appears twice"
        rows[key] = row
    return rows


def causes(row: dict) -> tuple[str, ...]:
    return tuple(row["causes"])


def drop(prices: dict, key: str) -> dict:
    return {k: v for k, v in prices.items() if k != key}


SOURCES = ["jravan", "teamnave"]
# (id, pool, logged prices of that pool, carrier prices of that pool, status, causes)
CASES = [
    ("agree", "WIN", WIN, WIN, "agree", ()),
    ("odds", "WIN", WIN, {**WIN, "2": 5.5}, "conflict", ("odds",)),
    ("missing combination", "WIN", WIN, drop(WIN, "4"), "conflict", ("membership",)),
    ("extra combination", "WIN", WIN, {**WIN, "5": 30.0}, "conflict", ("membership",)),
    ("range end", "PLACE", PLACE, {**PLACE, "1": (1.2, 1.6)}, "conflict", ("odds_hi",)),
    ("carrier scratch", "WIN", WIN, {**WIN, "3": "SCR"}, "conflict", ("scratch",)),
    ("logger scratch", "WIN", {**WIN, "3": "SCR"}, WIN, "conflict", ("scratch",)),
    ("carrier unpriced", "WIN", WIN, {**WIN, "3": None}, "conflict", ("unpriced",)),
    ("two causes", "WIN", WIN, drop({**WIN, "2": 5.5}, "4"), "conflict", ("membership", "odds")),
]


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    ("pool", "logged_prices", "carrier_prices", "status", "expected"),
    [pytest.param(*case[1:], id=case[0]) for case in CASES],
)
def test_each_board_agrees_or_conflicts_with_its_cause(
    source, pool, logged_prices, carrier_prices, status, expected
):
    """The case's pool carries the difference; the other pool of the same stamp agrees, so a
    conflict is a board's, not the race's."""
    base = {"WIN": WIN, "PLACE": PLACE}
    logged = logged_frame(
        [row for p in base for row in
         capture(R, p, S1, S1 + s(30), logged_prices if p == pool else base[p])]
    )  # fmt: skip
    carrier = carrier_frame(
        source, [(p, S1, carrier_prices if p == pool else base[p]) for p in base]
    )

    out = by_board(carrier_identity(carrier, logged, source=source))

    assert set(out) == {("WIN", ts(S1)), ("PLACE", ts(S1))}
    row = out[(pool, ts(S1))]
    assert row["status"] == status
    assert causes(row) == expected
    assert row["delay_s"] == pytest.approx(30.0)
    other = out[("PLACE" if pool == "WIN" else "WIN", ts(S1))]
    assert other["status"] == "agree" and causes(other) == ()


@pytest.mark.parametrize("source", SOURCES)
def test_identical_prices_at_two_stamps_pair_by_stamp_never_by_price(source):
    """Astra's finding 3, mirrored: the carrier's boards stamped S1 and S2 carry the same prices.
    Each pairs with the logged board of its own stamp (delays 30 and 40 s), and when the logger
    never fetched S2, S2 is a missed board, never paired with S1's capture (a delay of -210 s)."""
    carrier = carrier_frame(source, [("WIN", S1, WIN), ("WIN", S2, WIN)])

    both = logged_frame(
        capture(R, "WIN", S1, S1 + s(30), WIN) + capture(R, "WIN", S2, S2 + s(40), WIN)
    )
    out = by_board(carrier_identity(carrier, both, source=source))
    assert set(out) == {("WIN", ts(S1)), ("WIN", ts(S2))}
    assert [out[("WIN", ts(t))]["status"] for t in (S1, S2)] == ["agree", "agree"]
    assert out[("WIN", ts(S1))]["delay_s"] == pytest.approx(30.0)
    assert out[("WIN", ts(S2))]["delay_s"] == pytest.approx(40.0)

    only_s1 = logged_frame(
        capture(R, "WIN", S1, S1 + s(30), WIN) + capture(R, "WIN", S1, S1 + s(60), WIN)
    )
    out = by_board(carrier_identity(carrier, only_s1, source=source))
    assert out[("WIN", ts(S1))]["status"] == "agree"
    assert out[("WIN", ts(S1))]["delay_s"] == pytest.approx(30.0)
    missed = out[("WIN", ts(S2))]
    assert missed["status"] == "carrier_only" and causes(missed) == ()
    assert math.isnan(float(missed["delay_s"])), "a missed board has no delay"


def test_ordered_pools_compare_ordered_combinations_and_the_others_sorted():
    forecast = {"1,2": 12.3, "2,1": 20.1, "1,3": 30.5}
    quinella = {"1,2": 7.7, "1,3": 15.0}
    logged = logged_frame(
        capture(R, "FORECAST", S1, S1 + s(30), forecast)
        + capture(R, "QUINELLA", S1, S1 + s(30), quinella)
    )

    same = carrier_frame("teamnave", [
        ("FORECAST", S1, forecast),
        ("QUINELLA", S1, {"2,1": 7.7, "3,1": 15.0}),  # an unordered pool, legs in another order
    ])  # fmt: skip
    out = by_board(carrier_identity(same, logged, source="teamnave"))
    assert out[("FORECAST", ts(S1))]["status"] == "agree"
    assert out[("QUINELLA", ts(S1))]["status"] == "agree"

    swapped = carrier_frame("teamnave", [
        ("FORECAST", S1, {"1,2": 20.1, "2,1": 12.3, "1,3": 30.5}),  # 1-2 and 2-1 exchanged
        ("QUINELLA", S1, quinella),
    ])  # fmt: skip
    out = by_board(carrier_identity(swapped, logged, source="teamnave"))
    assert out[("FORECAST", ts(S1))]["status"] == "conflict"
    assert causes(out[("FORECAST", ts(S1))]) == ("odds",)
    assert out[("QUINELLA", ts(S1))]["status"] == "agree"


def test_boards_on_one_side_only_are_coverage_not_conflicts():
    """The logger's S3 board the carrier lacks is logged_only; the carrier's S2 board the logger
    never fetched is carrier_only; the final board (no stamp) and a pool JRA-VAN never carries
    (FORECAST) are not compared."""
    logged = logged_frame(
        capture(R, "WIN", S1, S1 + s(30), WIN)
        + capture(R, "WIN", S3, S3 + s(20), {**WIN, "1": 3.0})
        + capture(R, "WIN", None, POST + s(90), {**WIN, "1": 2.8}, final=True)
        + capture(R, "FORECAST", S1, S1 + s(30), {"1,2": 12.3, "2,1": 20.1})
    )
    carrier = carrier_frame("jravan", [("WIN", S1, WIN), ("WIN", S2, {**WIN, "1": 3.1})])

    out = by_board(carrier_identity(carrier, logged, source="jravan"))

    assert set(out) == {("WIN", ts(S1)), ("WIN", ts(S2)), ("WIN", ts(S3))}
    statuses = {stamp: (row["status"], causes(row)) for (_, stamp), row in out.items()}
    assert statuses == {
        ts(S1): ("agree", ()),
        ts(S2): ("carrier_only", ()),
        ts(S3): ("logged_only", ()),
    }
    assert out[("WIN", ts(S3))]["delay_s"] == pytest.approx(20.0)
    assert math.isnan(float(out[("WIN", ts(S2))]["delay_s"]))
