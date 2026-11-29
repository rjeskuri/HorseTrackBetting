"""Measured payout rates before 2014-06-07 (ticket #805, the D10 amendment's takeout).

Contract pinned here (`horsetrack.countries.japan.research.pre_reform_takeout`):
- `pre_reform_payout_rates(start, end) -> pd.DataFrame` with columns `race_id, pool, payout_rate,
  pool_net_yen`, one row per race x pool that paid, for the development races with
  `start <= race_date <= end` (both inclusive). It reads the jravan store tables
  `processed/jravan/pool_votes.parquet` (`jravan.votes.POOL_VOTES_SCHEMA`: each combination's
  `votes` in 100-yen tickets, and the pool's `__pool__` row with its `votes` total and
  `refund_votes`) and `processed/jravan/dividends.parquet` (`schemas.TABLES['dividends']`:
  `race_id, pool, combination, dividend` per 100 yen, `is_refund`).
  - pool_net_yen = (`__pool__` votes - refund_votes) x 100: refunds come out of the pool.
  - payout_rate = sum over the pool's paid (not refund) dividend rows of dividend / 100 x (that
    combination's votes x 100), over pool_net_yen; a dead heat sums every paid combination.
- D14: no locked-holdout day is read or returned, and `LockedHoldout.open` is never called; a
  holdout day's `pool_votes` row group (one per day, as the jravan builders write it) is never
  decoded.
- `horsetrack japan payout-rates build --from YYYY-MM-DD --to YYYY-MM-DD` writes the rows of each
  year to `$HORSETRACK_DATA_DIR/features/japan/payout_rates/<year>.parquet` (D21: private).

Every vote and dividend here is invented; HORSETRACK_DATA_DIR points at tmp_path.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import hashlib
import random
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.store import schemas, tables
from horsetrack.countries.japan.jravan import records
from horsetrack.countries.japan.jravan import votes as jravan_votes
from horsetrack.countries.japan.research.pre_reform_takeout import pre_reform_payout_rates

DATA_VAR = "HORSETRACK_DATA_DIR"
POOL_ROW = "__pool__"
COLUMNS = ["race_id", "pool", "payout_rate", "pool_net_yen"]

# race_id -> pool -> (combination votes, `__pool__` votes, refund_votes, paid [(combination,
# dividend per 100)], refunded combinations). Votes are 100-yen tickets.
RACES = {
    "jra:2013-03-02:NAK:01": {
        "WIN": ({"1": 20_000, "2": 30_000, "3": 50_000}, 100_000, 0, [("1", 380)], []),
        "PLACE": (
            {"1": 10_000, "2": 20_000, "3": 30_000, "4": 40_000},
            100_000,
            0,
            [("1", 200), ("2", 130), ("3", 110)],
            [],
        ),
        "QUINELLA": (
            {"1,2": 5_000, "1,3": 8_000, "2,3": 12_000, "1,4": 25_000},
            50_000,
            0,
            [("1,2", 770)],
            [],
        ),
    },
    # a dead heat for the win: both winners paid
    "jra:2013-03-03:TOK:11": {
        "WIN": ({"4": 10_000, "5": 15_000, "6": 55_000}, 80_000, 0, [("4", 310), ("5", 200)], []),
    },
    # horse 9 refunded: its votes come out of the pool, its refund rows pay nothing
    "jra:2013-03-03:TOK:12": {
        "WIN": ({"7": 30_000, "8": 20_000, "9": 10_000}, 70_000, 10_000, [("7", 160)], ["9"]),
        "PLACE": (
            {"7": 20_000, "8": 15_000, "9": 5_000, "10": 10_000},
            50_000,
            5_000,
            [("7", 110), ("10", 120)],
            ["9"],
        ),
    },
    # another year
    "jra:2012-12-22:HSN:05": {
        "WIN": ({"1": 40_000, "2": 40_000, "3": 20_000}, 100_000, 0, [("2", 195)], []),
    },
    "jra:2013-03-09:NAK:02": {
        "WIN": ({"1": 10_000, "2": 10_000}, 20_000, 0, [("1", 150)], []),
    },
}

# (race_id, pool) -> (payout rate, net pool yen), worked by hand from RACES
HAND = {
    ("jra:2013-03-02:NAK:01", "WIN"): (7_600_000 / 10_000_000, 10_000_000),  # 0.76
    # 2.00 x 1,000,000 + 1.30 x 2,000,000 + 1.10 x 3,000,000 = 7,900,000
    ("jra:2013-03-02:NAK:01", "PLACE"): (7_900_000 / 10_000_000, 10_000_000),  # 0.79
    ("jra:2013-03-02:NAK:01", "QUINELLA"): (3_850_000 / 5_000_000, 5_000_000),  # 0.77
    # 3.10 x 1,000,000 + 2.00 x 1,500,000
    ("jra:2013-03-03:TOK:11", "WIN"): (6_100_000 / 8_000_000, 8_000_000),  # 0.7625
    # (70,000 - 10,000) x 100 = 6,000,000 net; 1.60 x 3,000,000 paid
    ("jra:2013-03-03:TOK:12", "WIN"): (4_800_000 / 6_000_000, 6_000_000),  # 0.80
    # (50,000 - 5,000) x 100 net; 1.10 x 2,000,000 + 1.20 x 1,000,000 paid
    ("jra:2013-03-03:TOK:12", "PLACE"): (3_400_000 / 4_500_000, 4_500_000),
    ("jra:2012-12-22:HSN:05", "WIN"): (7_800_000 / 10_000_000, 10_000_000),  # 0.78
    ("jra:2013-03-09:NAK:02", "WIN"): (1_500_000 / 2_000_000, 2_000_000),  # 0.75
}


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def vote_rows(race_id: str, pools: dict) -> list[dict]:
    _, day, venue, number = race_id.split(":")
    base = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": date.fromisoformat(day),
        "venue": venue,
        "race_no": int(number),
        "fav_rank": None,
        "data_kubun": "4",
    }
    rows = []
    for pool, (combos, total, refund, _, _) in pools.items():
        for combination, v in combos.items():
            rows.append(
                {**base, "pool": pool, "combination": combination, "votes": v, "refund_votes": None}
            )
        rows.append(
            {**base, "pool": pool, "combination": POOL_ROW, "votes": total, "refund_votes": refund}
        )
    return rows


def dividend_rows(race_id: str, pools: dict) -> list[dict]:
    base = {"jurisdiction": "jra", "race_id": race_id}
    rows = []
    for pool, (_, _, _, paid, refunded) in pools.items():
        for combination, dividend in paid:
            rows.append(
                {**base, "pool": pool, "combination": combination,
                 "dividend": float(dividend), "is_refund": False}
            )  # fmt: skip
        for combination in refunded:
            rows.append(
                {**base, "pool": pool, "combination": combination,
                 "dividend": None, "is_refund": True}
            )  # fmt: skip
    return rows


def dividends_schema() -> pa.Schema:
    columns = schemas.TABLES["dividends"].columns
    return pa.schema([(c, tables.ARROW_TYPES[kind]) for c, kind in columns.items()])


def write_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, races: dict) -> Path:
    """`processed/jravan/{pool_votes,dividends}.parquet` as the builders write them: pool_votes a
    row group per race day, dividends undated; holdout days included (only readers drop them)."""
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(DATA_VAR, str(data))
    folder = data / "processed" / "jravan"
    folder.mkdir(parents=True, exist_ok=True)
    shuffle = random.Random(805).shuffle  # nothing may rely on the rows' order within a day
    votes = [row for rid, pools in races.items() for row in vote_rows(rid, pools)]
    paid = [row for rid, pools in races.items() for row in dividend_rows(rid, pools)]
    shuffle(votes)
    shuffle(paid)
    votes_table = pa.Table.from_pylist(votes, schema=jravan_votes.POOL_VOTES_SCHEMA)
    records.write_parquet(
        votes_table.sort_by([("race_date", "ascending")]),
        folder / jravan_votes.FILENAME,
        by_day=True,
    )
    pq.write_table(
        pa.Table.from_pylist(paid, schema=dividends_schema()), folder / "dividends.parquet"
    )
    return data


def as_rates(frame: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
    assert set(COLUMNS) <= set(frame.columns), list(frame.columns)
    keys = list(zip(frame["race_id"], frame["pool"], strict=True))
    assert len(keys) == len(set(keys)), "one row per race x pool"
    return {
        (rid, pool): (float(rate), float(net))
        for rid, pool, rate, net in zip(
            frame["race_id"], frame["pool"], frame["payout_rate"], frame["pool_net_yen"],
            strict=True,
        )
    }  # fmt: skip


def assert_rates(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    for key, (rate, net) in want.items():
        assert got[key][1] == pytest.approx(net, rel=1e-12), key
        assert got[key][0] == pytest.approx(rate, rel=1e-12), key


def hand_within(start: date, end: date) -> dict:
    return {k: v for k, v in HAND.items() if start <= day_of(k[0]) <= end}


# --- the measured rates -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "start, end",
    [
        (date(2012, 12, 1), date(2013, 3, 31)),  # every race
        (date(2013, 3, 2), date(2013, 3, 3)),  # both bounds inclusive
        (date(2013, 3, 3), date(2013, 3, 3)),  # one day: the dead heat and the refunds
        (date(2012, 1, 1), date(2012, 12, 31)),  # the other year alone
    ],
)
def test_rates_from_votes_and_dividends_match_hand_values(tmp_path, monkeypatch, start, end):
    write_store(tmp_path, monkeypatch, RACES)
    want = hand_within(start, end)
    assert want  # every span holds a race
    got = as_rates(pre_reform_payout_rates(start, end))
    assert_rates(got, want)


def test_refunded_votes_come_out_of_the_pool(tmp_path, monkeypatch):
    """The same race with and without its refunds: the net pool and the rate move by the refund."""
    write_store(tmp_path, monkeypatch, RACES)
    day = date(2013, 3, 3)
    refunded = as_rates(pre_reform_payout_rates(day, day))[("jra:2013-03-03:TOK:12", "WIN")]
    assert refunded == pytest.approx((0.80, 6_000_000))
    combos, total, _, paid, _ = RACES["jra:2013-03-03:TOK:12"]["WIN"]
    unrefunded = {"jra:2013-03-03:TOK:12": {"WIN": (combos, total, 0, paid, [])}}
    write_store(tmp_path / "unrefunded", monkeypatch, unrefunded)
    plain = as_rates(pre_reform_payout_rates(day, day))[("jra:2013-03-03:TOK:12", "WIN")]
    assert plain == pytest.approx((4_800_000 / 7_000_000, 7_000_000))


# --- D14: the holdout ---------------------------------------------------------------------------

STAND_IN_START = date(2013, 1, 1)
STAND_IN_SEED = "test-805"
HOLDOUT_TEST_DAYS = [
    date(2013, 3, 2),
    date(2013, 3, 3),
    date(2013, 3, 9),
    date(2013, 3, 10),
    date(2013, 3, 16),
    date(2013, 3, 17),
    date(2013, 3, 23),
    date(2013, 3, 24),
]
POISON_VOTES = 7_700_000  # every holdout race's `__pool__` total; no development race's


def stand_in_rule(day: date) -> bool:
    """#71's rule under the stand-in definition, derived here."""
    digest = hashlib.sha256(f"{STAND_IN_SEED}:{day.isoformat()}".encode()).hexdigest()
    return day >= STAND_IN_START and int(digest, 16) % 2 == 0


@pytest.fixture
def stand_in_holdout(monkeypatch: pytest.MonkeyPatch) -> None:
    """`core.eval.holdout` answers from a stand-in definition whose holdout reaches 2013, however
    the module under test reaches it; `LockedHoldout.open` fails the test."""

    def definition(countries_dir, country):
        return STAND_IN_START, STAND_IN_SEED, ZoneInfo("Asia/Tokyo")

    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the rates never open the holdout")

    monkeypatch.setattr(holdout_module, "_load_definition", definition)
    monkeypatch.setattr(holdout_module.LockedHoldout, "open", never)
    for d in HOLDOUT_TEST_DAYS:
        assert holdout_module.is_holdout_day("japan", d) == stand_in_rule(d), d


def unreadable_day_groups(path: Path, days: set[date]) -> int:
    """Overwrite every column chunk but race_date of the row groups holding one of `days`, so
    decoding one fails; the footer stays. Returns the number of groups spoiled."""
    meta = pq.read_metadata(path)
    data = bytearray(path.read_bytes())
    spoiled = 0
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        names = [group.column(j).path_in_schema for j in range(group.num_columns)]
        stats = group.column(names.index("race_date")).statistics
        assert stats.min == stats.max, "one race day per row group"
        if stats.min not in days:
            continue
        spoiled += 1
        for j in range(group.num_columns):
            column = group.column(j)
            if column.path_in_schema == "race_date":
                continue
            start = (
                column.dictionary_page_offset
                if column.has_dictionary_page
                else column.data_page_offset
            )
            size = column.total_compressed_size
            data[start : start + size] = b"\xff" * size
    path.write_bytes(bytes(data))
    return spoiled


def holdout_races() -> tuple[dict, dict, set[date]]:
    """One Win race a day; a holdout day's race carries poison money. Returns the races, the
    development races' hand rates and the holdout days."""
    races, want, held = {}, {}, set()
    for k, day in enumerate(HOLDOUT_TEST_DAYS):
        rid = f"jra:{day.isoformat()}:NAK:{k + 1:02d}"
        winner = 1_000 * (k + 2)  # the winner's tickets
        other = 3 * winner + 1_000 * k
        dividend = 300 + 10 * k
        if stand_in_rule(day):
            held.add(day)
            races[rid] = {"WIN": ({"1": winner, "2": other}, POISON_VOTES, 0, [("1", 9_990)], [])}
            continue
        total = winner + other
        races[rid] = {"WIN": ({"1": winner, "2": other}, total, 0, [("1", dividend)], [])}
        # dividend / 100 x winner x 100 yen, over total x 100 yen
        want[(rid, "WIN")] = (dividend * winner / (100 * total), 100.0 * total)
    return races, want, held


def test_holdout_days_are_never_read(tmp_path, monkeypatch, stand_in_holdout):
    races, want, held = holdout_races()
    assert held and len(held) < len(HOLDOUT_TEST_DAYS)  # some days held out, some not
    data = write_store(tmp_path, monkeypatch, races)
    votes_path = data / "processed" / "jravan" / jravan_votes.FILENAME
    assert unreadable_day_groups(votes_path, held) == len(held)

    start, end = HOLDOUT_TEST_DAYS[0], HOLDOUT_TEST_DAYS[-1]
    frame = pre_reform_payout_rates(start, end)
    got = as_rates(frame)
    assert not {rid for rid, _ in got if day_of(rid) in held}, "a holdout race was returned"
    assert_rates(got, want)

    # the command writes the same development rows and nothing of a holdout day
    result = invoke("--from", start.isoformat(), "--to", end.isoformat())
    assert result.exit_code == 0, result.output
    written = pd.read_parquet(data / "features" / "japan" / "payout_rates" / "2013.parquet")
    assert not any(day_of(rid) in held for rid in written["race_id"])
    assert_rates(as_rates(written), want)


# --- the command --------------------------------------------------------------------------------


def invoke(*args: str):
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "payout-rates", "build", *args])


def test_the_build_command_writes_each_year_privately(tmp_path, monkeypatch):
    data = write_store(tmp_path, monkeypatch, RACES)
    start, end = date(2012, 12, 1), date(2013, 3, 3)
    result = invoke("--from", start.isoformat(), "--to", end.isoformat())
    assert result.exit_code == 0, result.output
    folder = data / "features" / "japan" / "payout_rates"
    assert sorted(p.name for p in folder.glob("*.parquet")) == ["2012.parquet", "2013.parquet"]
    for year in (2012, 2013):
        written = pd.read_parquet(folder / f"{year}.parquet")
        want = {k: v for k, v in hand_within(start, end).items() if day_of(k[0]).year == year}
        assert want
        assert_rates(as_rates(written), want)
