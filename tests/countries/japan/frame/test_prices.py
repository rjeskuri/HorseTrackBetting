"""Ticket #897: the frame's final odds, votes and dividends label block `y_price`.

Contract pinned here (the coder follows it):

- `frame/blocks/prices.py` declares the block `y_price` (`registry()["y_price"]`): panel
  "runners", rule "label" (`block_rule("final_odds")`, the jravan `label_only` rule), keyed by
  (race_id, horse_id). `build_year(year, blocks=["y_price"])` writes
  `<frame_dir>/runners/y_price/<YYYY>.parquet`, one row per spine runner in the spine's order.
- Its sources are the jravan `final_odds` and `pool_votes` (read with `full_era=True,
  touches_price=True`, D10 as amended, #805, so a year before 2014-06-07 builds) and the jravan
  `dividends` (no race_date; read for the year's race ids).
- Per runner, matched on the runner's horse_no as a combination ("4", "12": leading zeros
  dropped, the store's form), from the WIN and PLACE rows:
  `y_final_win_odds` (final_odds WIN `odds`), `y_final_win_fav_rank` (its `fav_rank`),
  `y_final_place_odds_lo` / `_hi` (final_odds PLACE `odds` / `odds_hi`),
  `y_final_place_fav_rank`, `y_win_votes` / `y_place_votes` (pool_votes `votes`),
  `y_win_dividend` / `y_place_dividend` (dividends `dividend`; null when the runner's combination
  paid nothing, a refund row included) and `y_win_refund` / `y_place_refund` (true on a refund
  row; false on a paid row). A runner without a horse_no matches nothing: its values are null.
- Per race, repeated on each runner row: `y_pool_yen_<pool>` for each of the eight pools, the
  final pool total in yen as the jravan tables carry it (final_odds' `__pool__` investment, or
  pool_votes' `__pool__` votes x 100 where the investment is blank), null where neither carries
  one; and, for each dividends pool, `y_div_<pool>_combinations` (list<string>),
  `y_div_<pool>_yen` (list<int64>) and `y_div_<pool>_refund` (list<bool>): parallel lists of the
  race's rows of that pool in table order, refund rows included (yen null). A race without a row
  of a pool has a null or empty list (not pinned).
- Every column other than the two keys starts with `y_` and is declared of kind "label" (or a
  `y_has_` flag of kind "has"); the block's `columns()` (the column dictionary #895's
  `dictionary()` reads) names every column of the built file, in order, with its dtype.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there), in the jravan
tables' own schemas. The holdout is never opened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.jravan.odds import FINAL_ODDS_SCHEMA
from horsetrack.countries.japan.jravan.votes import POOL_VOTES_SCHEMA

# isort: split
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

BLOCK = "y_price"
KEYS = ("race_id", "horse_id")
POOL_ROW = "__pool__"
# The dividends pools, in the ticket's order (docs/specs/jravan.md, HR).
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
RUNNER_COLUMNS = (
    "y_final_win_odds",
    "y_final_win_fav_rank",
    "y_final_place_odds_lo",
    "y_final_place_odds_hi",
    "y_final_place_fav_rank",
    "y_win_votes",
    "y_place_votes",
    "y_win_dividend",
    "y_win_refund",
    "y_place_dividend",
    "y_place_refund",
)
POOL_YEN_COLUMNS = tuple(f"y_pool_yen_{p.lower()}" for p in POOLS)
DIV_COLUMNS = tuple(
    f"y_div_{p.lower()}_{part}" for p in POOLS for part in ("combinations", "yen", "refund")
)
EXPECTED_COLUMNS = (*RUNNER_COLUMNS, *POOL_YEN_COLUMNS, *DIV_COLUMNS)


# ---------------------------------------------------------------------------------------------
# The synthetic jravan price tables
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    """One runner's final WIN and PLACE board and votes (None: blank in the export)."""

    no: int
    win: float | None
    win_rank: int | None
    place_lo: float | None
    place_hi: float | None
    place_rank: int | None
    win_votes: int | None
    place_votes: int | None
    status: str | None = None  # status_raw where the price is not a number


@dataclass(frozen=True)
class PricedRace:
    """A race's card and its jravan price rows: `pools` maps a sold pool to its `__pool__`
    (investment yen, votes, refund_votes); `slots` are further combination rows (pool,
    combination, odds, votes); `dividends` the race's dividends rows in table order (pool,
    combination, dividend, is_refund)."""

    race: Race
    runners: tuple[tuple[str, int | None], ...]  # (horse_id, horse_no)
    boards: tuple[Board, ...] = ()
    pools: dict[str, tuple[float | None, int | None, int | None]] = field(default_factory=dict)
    slots: tuple[tuple[str, str, float | None, int | None], ...] = ()
    dividends: tuple[tuple[str, str, float | None, bool], ...] = ()


def odds_row(race_id: str, pool: str, combination: str, **values) -> dict:
    row = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": fs.day_of(race_id),
        "venue": fs.venue_of(race_id),
        "race_no": fs.race_no_of(race_id),
        "pool": pool,
        "combination": combination,
        "odds": None,
        "odds_hi": None,
        "fav_rank": None,
        "investment": None,
        "status_raw": None,
        "published_utc": None,
        "data_kubun": "4",
    }
    row.update(values)
    return row


def votes_row(race_id: str, pool: str, combination: str, **values) -> dict:
    row = {
        "jurisdiction": "jra",
        "race_id": race_id,
        "race_date": fs.day_of(race_id),
        "venue": fs.venue_of(race_id),
        "race_no": fs.race_no_of(race_id),
        "pool": pool,
        "combination": combination,
        "votes": None,
        "refund_votes": None,
        "fav_rank": None,
        "data_kubun": "4",
    }
    row.update(values)
    return row


@dataclass
class PriceRows:
    odds: list[dict]
    votes: list[dict]
    dividends: list[dict]


def price_rows(races: tuple[PricedRace, ...], extra_dividends: tuple[dict, ...] = ()) -> PriceRows:
    """The jravan final_odds, pool_votes and dividends rows of `races`, as the builders write
    them (docs/specs/jravan.md)."""
    odds, votes, dividends = [], [], []
    for priced in races:
        rid = priced.race.race_id
        for b in priced.boards:
            combo = str(b.no)
            odds.append(
                odds_row(rid, "WIN", combo, odds=b.win, fav_rank=b.win_rank, status_raw=b.status)
            )
            odds.append(
                odds_row(
                    rid,
                    "PLACE",
                    combo,
                    odds=b.place_lo,
                    odds_hi=b.place_hi,
                    fav_rank=b.place_rank,
                    status_raw=b.status,
                )
            )
            votes.append(votes_row(rid, "WIN", combo, votes=b.win_votes, fav_rank=b.win_rank))
            votes.append(votes_row(rid, "PLACE", combo, votes=b.place_votes, fav_rank=b.place_rank))
        for pool, combo, price, count in priced.slots:
            odds.append(odds_row(rid, pool, combo, odds=price))
            votes.append(votes_row(rid, pool, combo, votes=count))
        for pool, (investment, total, refunded) in priced.pools.items():
            odds.append(odds_row(rid, pool, POOL_ROW, investment=investment))
            votes.append(votes_row(rid, pool, POOL_ROW, votes=total, refund_votes=refunded))
        for pool, combo, paid, refund in priced.dividends:
            dividends.append(
                {
                    "jurisdiction": "jra",
                    "race_id": rid,
                    "pool": pool,
                    "combination": combo,
                    "dividend": paid,
                    "is_refund": refund,
                }
            )
    dividends.extend(extra_dividends)
    key = lambda r: (r["race_id"], r["pool"], r["combination"])  # noqa: E731 (plain string order)
    odds.sort(key=key)
    votes.sort(key=key)
    dividends.sort(key=lambda r: r["race_id"])  # stable: table order within a race is kept
    return PriceRows(odds, votes, dividends)


def write_prices(root: Path, rows: PriceRows) -> None:
    """`root/processed/jravan/{final_odds,pool_votes,dividends}.parquet`: the first two one row
    group per race day (#502), dividends without a race_date in row groups that mix days."""
    folder = root / "processed" / "jravan"
    fs._write_days(folder / "final_odds.parquet", rows.odds, FINAL_ODDS_SCHEMA)
    fs._write_days(folder / "pool_votes.parquet", rows.votes, POOL_VOTES_SCHEMA)
    table = pa.Table.from_pylist(rows.dividends, schema=arrow_schema("dividends"))
    pq.write_table(table, folder / "dividends.parquet", row_group_size=5)


def write_all(root: Path, races: tuple[PricedRace, ...], **kwargs) -> PriceRows:
    cards = [p.race for p in races]
    runners = [Runner(p.race.race_id, hid, no) for p in races for hid, no in p.runners]
    fs.write_store(root, cards, runners)
    rows = price_rows(races, **kwargs)
    write_prices(root, rows)
    return rows


# ---------------------------------------------------------------------------------------------
# The expected values, worked out from the jravan rows alone
# ---------------------------------------------------------------------------------------------


def expected_runner(rows: PriceRows, race_id: str, horse_no: int | None) -> dict:
    """The per-runner values of the ticket's outline 2, read off the rows; the refund flags are
    True on a refund row, False on a paid row and None where the runner has no row (either
    False or null is accepted there)."""
    out = dict.fromkeys(RUNNER_COLUMNS)
    if horse_no is None:
        return out
    combo = str(horse_no)
    odds = {
        (r["pool"]): r for r in rows.odds if (r["race_id"], r["combination"]) == (race_id, combo)
    }
    votes = {
        (r["pool"]): r for r in rows.votes if (r["race_id"], r["combination"]) == (race_id, combo)
    }
    if "WIN" in odds:
        out["y_final_win_odds"] = odds["WIN"]["odds"]
        out["y_final_win_fav_rank"] = odds["WIN"]["fav_rank"]
    if "PLACE" in odds:
        out["y_final_place_odds_lo"] = odds["PLACE"]["odds"]
        out["y_final_place_odds_hi"] = odds["PLACE"]["odds_hi"]
        out["y_final_place_fav_rank"] = odds["PLACE"]["fav_rank"]
    if "WIN" in votes:
        out["y_win_votes"] = votes["WIN"]["votes"]
    if "PLACE" in votes:
        out["y_place_votes"] = votes["PLACE"]["votes"]
    for pool, name in (("WIN", "win"), ("PLACE", "place")):
        mine = [
            r
            for r in rows.dividends
            if (r["race_id"], r["pool"], r["combination"]) == (race_id, pool, combo)
        ]
        if mine:
            assert len(mine) == 1, mine
            out[f"y_{name}_dividend"] = None if mine[0]["is_refund"] else mine[0]["dividend"]
            out[f"y_{name}_refund"] = bool(mine[0]["is_refund"])
    return out


def expected_race(rows: PriceRows, race_id: str) -> dict:
    """The per-race values of the outline's item 3; a pool without a dividends row is None
    (a null or an empty list is accepted for it)."""
    out: dict = {}
    for pool in POOLS:
        name = pool.lower()
        investment = [
            r["investment"]
            for r in rows.odds
            if (r["race_id"], r["pool"], r["combination"]) == (race_id, pool, POOL_ROW)
        ]
        total = [
            r["votes"]
            for r in rows.votes
            if (r["race_id"], r["pool"], r["combination"]) == (race_id, pool, POOL_ROW)
        ]
        yen = None
        if investment and investment[0] is not None:
            yen = investment[0]
        elif total and total[0] is not None:
            yen = total[0] * 100
        out[f"y_pool_yen_{name}"] = yen
        mine = [r for r in rows.dividends if (r["race_id"], r["pool"]) == (race_id, pool)]
        if mine:
            out[f"y_div_{name}_combinations"] = [r["combination"] for r in mine]
            out[f"y_div_{name}_yen"] = [
                None if r["dividend"] is None else int(r["dividend"]) for r in mine
            ]
            out[f"y_div_{name}_refund"] = [bool(r["is_refund"]) for r in mine]
        else:
            for part in ("combinations", "yen", "refund"):
                out[f"y_div_{name}_{part}"] = None
    return out


def assert_runner(row: dict, expected: dict) -> None:
    where = (row["race_id"], row["horse_id"])
    for name, want in expected.items():
        got = row[name]
        if name.endswith("_refund"):
            if want is None:
                assert got in (None, False), (where, name, got)
            else:
                assert got is want, (where, name, got, want)
        elif want is None:
            assert got is None, (where, name, got)
        else:
            assert got == pytest.approx(want), (where, name, got, want)


def assert_race(row: dict, expected: dict) -> None:
    where = (row["race_id"], row["horse_id"])
    for name, want in expected.items():
        got = row[name]
        if name.startswith("y_div_") and want is None:
            assert got in (None, []), (where, name, got)
        elif want is None:
            assert got is None, (where, name, got)
        elif isinstance(want, list):
            assert list(got) == want, (where, name, got, want)
        else:
            assert got == pytest.approx(want), (where, name, got, want)


# ---------------------------------------------------------------------------------------------
# The races
# ---------------------------------------------------------------------------------------------

DAY = date(2015, 4, 5)
RACE_A = "jra:2015-04-05:TOK:11"  # 12 runners and one undrawn; 4 wins at 3.2, pays 320
RACE_B = "jra:2015-04-05:TOK:12"  # a dead heat for first between 2 and 5
RACE_C = "jra:2015-04-05:NAK:03"  # horse 3 scratched after sales: refunds
RACE_D = "jra:2015-04-05:NAK:04"  # no price row in any table
RACE_E = "jra:2015-04-12:HAN:01"  # the next race day

A_BOARDS = (
    Board(1, 6.8, 4, 1.9, 2.6, 4, 41200, 30100),
    Board(2, 15.3, 7, 3.4, 5.1, 8, 18300, 9400),
    Board(3, 4.5, 2, 1.6, 2.2, 2, 62300, 51200),
    Board(4, 3.2, 1, 1.4, 1.8, 1, 87600, 70300),
    Board(5, 48.9, 11, 9.1, 14.2, 11, 5700, 3100),
    Board(6, 9.7, 5, 2.5, 3.6, 5, 28900, 22800),
    Board(7, 120.4, 12, 21.5, 33.0, 12, 2300, 1400),
    Board(8, 22.1, 9, 4.8, 7.0, 9, 12700, 7900),
    Board(9, 5.9, 3, 1.8, 2.5, 3, 47500, 38600),
    Board(10, 31.6, 10, 6.2, 9.4, 10, 8900, 5100),
    Board(11, 18.8, 8, 3.9, 5.8, 7, 14900, 10200),
    Board(12, 11.2, 6, 2.9, 4.2, 6, 25000, 17700),
)
A_WIN_VOTES = sum(b.win_votes for b in A_BOARDS)
A_PLACE_VOTES = sum(b.place_votes for b in A_BOARDS)

PRICED_2015 = (
    PricedRace(
        Race(RACE_A, "15:40"),
        tuple((f"2012{no:06d}", no) for no in (7, 3, 12, 1, 9, 4, 11, 5, 2, 10, 6, 8))
        + (("2012999999", None),),
        A_BOARDS,
        {
            "WIN": (A_WIN_VOTES * 100.0, A_WIN_VOTES, None),
            "PLACE": (A_PLACE_VOTES * 100.0, A_PLACE_VOTES, None),
            "BRACKET_QUINELLA": (4_123_000.0, 41_230, None),
            "QUINELLA": (26_845_500.0, 268_455, None),
            "QUINELLA_PLACE": (19_087_200.0, 190_872, None),
            "FORECAST": (15_200_900.0, 152_009, None),
            "TRIO": (None, 401_337, None),  # a blank investment: the votes total carries it
            "TIERCE": (120_866_400.0, 1_208_664, None),
        },
        (
            ("QUINELLA", "3,4", 8.1, 33_120),
            ("QUINELLA", "4,12", 23.4, 11_470),
            ("FORECAST", "4,12", 41.2, 3_690),
            ("TRIO", "1,4,12", 55.6, 7_220),
        ),
        (
            ("WIN", "4", 320.0, False),
            ("PLACE", "4", 140.0, False),
            ("PLACE", "12", 380.0, False),
            ("PLACE", "1", 210.0, False),
            ("BRACKET_QUINELLA", "2,6", 1890.0, False),
            ("QUINELLA", "4,12", 2340.0, False),
            ("QUINELLA_PLACE", "4,12", 760.0, False),
            ("QUINELLA_PLACE", "1,4", 410.0, False),
            ("QUINELLA_PLACE", "1,12", 1130.0, False),
            ("FORECAST", "4,12", 4120.0, False),
            ("TRIO", "1,4,12", 5560.0, False),
            ("TIERCE", "4,12,1", 28870.0, False),
        ),
    ),
    PricedRace(
        Race(RACE_B, "16:20"),
        tuple((f"2011{no:06d}", no) for no in (1, 2, 3, 4, 5, 6)),
        (
            Board(1, 7.4, 4, 2.1, 3.0, 4, 30500, 24100),
            Board(2, 2.9, 1, 1.2, 1.6, 1, 77800, 66000),
            Board(3, 13.0, 5, 3.3, 4.9, 5, 17400, 12800),
            Board(4, 26.5, 6, 5.6, 8.3, 6, 8500, 6200),
            Board(5, 3.6, 2, 1.3, 1.9, 2, 62600, 54400),
            Board(6, 6.1, 3, 1.8, 2.7, 3, 37000, 29900),
        ),
        {
            "WIN": (23_380_000.0, 233_800, None),
            "PLACE": (19_340_000.0, 193_400, None),
            "BRACKET_QUINELLA": (1_022_000.0, 10_220, None),
            "QUINELLA": (9_870_100.0, 98_701, None),
            "QUINELLA_PLACE": (7_311_900.0, 73_119, None),
            "FORECAST": (8_008_800.0, 80_088, None),
            "TRIO": (14_500_300.0, 145_003, None),
            "TIERCE": (40_220_900.0, 402_209, None),
        },
        (),
        (
            ("WIN", "2", 190.0, False),
            ("WIN", "5", 210.0, False),
            ("PLACE", "5", 110.0, False),
            ("PLACE", "2", 120.0, False),
            ("PLACE", "6", 230.0, False),
            ("BRACKET_QUINELLA", "1,3", 470.0, False),
            ("QUINELLA", "2,5", 450.0, False),
            ("QUINELLA_PLACE", "2,5", 180.0, False),
            ("QUINELLA_PLACE", "5,6", 520.0, False),
            ("QUINELLA_PLACE", "2,6", 490.0, False),
            ("FORECAST", "5,2", 900.0, False),
            ("FORECAST", "2,5", 880.0, False),
            ("TRIO", "2,5,6", 1320.0, False),
            ("TIERCE", "5,2,6", 4410.0, False),
            ("TIERCE", "2,5,6", 4290.0, False),
        ),
    ),
    PricedRace(
        Race(RACE_C, "11:05"),
        tuple((f"2013{no:06d}", no) for no in (1, 2, 3, 4, 5)),
        (
            Board(1, 4.5, 2, 1.5, 2.0, 2, 51000, 40400),
            Board(2, 3.1, 1, 1.3, 1.7, 1, 70300, 61500),
            Board(3, None, None, None, None, None, 3100, 2200, status="****"),
            Board(4, 8.8, 3, 2.4, 3.5, 3, 25900, 19800),
            Board(5, 15.6, 4, 4.0, 6.1, 4, 14500, 10300),
        ),
        {
            "WIN": (16_480_000.0, 164_800, 3_100),
            "PLACE": (13_420_000.0, 134_200, 2_200),
            "QUINELLA": (6_604_400.0, 66_044, 1_980),
        },
        (),
        (
            ("WIN", "1", 450.0, False),
            ("WIN", "3", None, True),
            ("PLACE", "1", 150.0, False),
            ("PLACE", "2", 130.0, False),
            ("PLACE", "3", None, True),
            ("QUINELLA", "1,2", 700.0, False),
            ("QUINELLA", "1,3", None, True),
            ("QUINELLA", "2,3", None, True),
            ("QUINELLA", "3,4", None, True),
            ("QUINELLA", "3,5", None, True),
        ),
    ),
    PricedRace(Race(RACE_D, "11:35"), (("2014000001", 1), ("2014000002", 2), ("2014000003", 3))),
    PricedRace(
        Race(RACE_E, "10:10"),
        tuple((f"2012{no:06d}", no) for no in (1, 2, 3)) + (("2013000099", 4),),
        (
            Board(1, 2.4, 1, 1.1, 1.4, 1, 90100, 75500),
            Board(2, 9.9, 4, 2.6, 4.0, 4, 21800, 15000),
            Board(3, 5.6, 3, 1.7, 2.4, 3, 39400, 30300),
            Board(4, 4.2, 2, 1.4, 1.9, 2, 52700, 44100),
        ),
        {"WIN": (20_400_000.0, 204_000, None), "PLACE": (16_490_000.0, 164_900, None)},
        (),
        (
            ("WIN", "3", 560.0, False),
            ("PLACE", "3", 180.0, False),
            ("PLACE", "1", 140.0, False),
        ),
    ),
)
# Another year's dividends in the same file (a race of 2016, not in the store's races).
OTHER_YEAR = (
    {
        "jurisdiction": "jra",
        "race_id": "jra:2016-01-05:KYO:01",
        "pool": "WIN",
        "combination": "4",
        "dividend": 990.0,
        "is_refund": False,
    },
)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


def build_2015(data: Path) -> tuple[PriceRows, list[dict]]:
    """The 2015 store written and the y_price block of 2015 built; its rows."""
    rows = write_all(data, PRICED_2015, extra_dividends=OTHER_YEAR)
    build_year(2015, blocks=[BLOCK])
    return rows, read_block(data, 2015)


def block_path(data: Path, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / BLOCK / f"{year}.parquet"


def spine_path(data: Path, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / "spine" / f"{year}.parquet"


def read_block(data: Path, year: int) -> list[dict]:
    return pq.read_table(block_path(data, year)).to_pylist()


def horse_nos(races: tuple[PricedRace, ...]) -> dict[tuple[str, str], int | None]:
    return {(p.race.race_id, hid): no for p in races for hid, no in p.runners}


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["race_id"], r["horse_id"]): r for r in rows}


def runner_of(rows: list[dict], race_id: str, horse_no: int | None) -> dict:
    nos = horse_nos(PRICED_2015)
    found = [
        r for r in rows if r["race_id"] == race_id and nos[(race_id, r["horse_id"])] == horse_no
    ]
    assert len(found) == 1, (race_id, horse_no, found)
    return found[0]


# ---------------------------------------------------------------------------------------------
# DoD: values equal the jravan rows
# ---------------------------------------------------------------------------------------------


def test_win_and_place_final_odds_votes_and_dividends_match_hand_values(data: Path) -> None:
    rows, block = build_2015(data)

    # the ticket's example, by hand: runner 4 wins at a final 3.2 and pays 320
    four = runner_of(block, RACE_A, 4)
    assert four["y_final_win_odds"] == pytest.approx(3.2)
    assert four["y_win_dividend"] == pytest.approx(320)
    assert four["y_win_refund"] is False
    assert list(four["y_div_win_combinations"]) == ["4"]
    assert list(four["y_div_win_yen"]) == [320]
    assert list(four["y_div_win_refund"]) == [False]
    assert four["y_final_win_fav_rank"] == 1
    assert four["y_final_place_odds_lo"] == pytest.approx(1.4)
    assert four["y_final_place_odds_hi"] == pytest.approx(1.8)
    assert four["y_final_place_fav_rank"] == 1
    assert four["y_win_votes"] == 87600
    assert four["y_place_votes"] == 70300
    assert four["y_place_dividend"] == pytest.approx(140)

    # horse 12 (two digits) places at 380; horse 1 at 210; the race's lists in table order
    twelve = runner_of(block, RACE_A, 12)
    assert twelve["y_final_win_odds"] == pytest.approx(11.2)
    assert twelve["y_place_dividend"] == pytest.approx(380)
    assert twelve["y_win_dividend"] is None
    assert runner_of(block, RACE_A, 1)["y_place_dividend"] == pytest.approx(210)
    assert list(twelve["y_div_place_combinations"]) == ["4", "12", "1"]
    assert list(twelve["y_div_place_yen"]) == [140, 380, 210]
    assert list(twelve["y_div_quinella_place_combinations"]) == ["4,12", "1,4", "1,12"]
    assert list(twelve["y_div_tierce_combinations"]) == ["4,12,1"]
    assert list(twelve["y_div_tierce_yen"]) == [28870]
    assert list(twelve["y_div_bracket_quinella_yen"]) == [1890]

    # the race's pool totals in yen; TRIO's blank investment is carried by its votes total
    assert twelve["y_pool_yen_win"] == pytest.approx(A_WIN_VOTES * 100)
    assert twelve["y_pool_yen_quinella"] == pytest.approx(26_845_500)
    assert twelve["y_pool_yen_trio"] == pytest.approx(40_133_700)

    # every runner of every race, against the values read off the jravan rows
    nos = horse_nos(PRICED_2015)
    spine = pq.read_table(spine_path(data, 2015)).to_pylist()
    assert [tuple(r[k] for k in KEYS) for r in block] == [tuple(r[k] for k in KEYS) for r in spine]
    assert set(by_key(block)) == set(nos)
    for row in block:
        race_id = row["race_id"]
        assert_runner(row, expected_runner(rows, race_id, nos[(race_id, row["horse_id"])]))
        assert_race(row, expected_race(rows, race_id))

    # a race's values are the same on each of its runner rows
    for race_id in {r["race_id"] for r in block}:
        mine = [r for r in block if r["race_id"] == race_id]
        for name in (*POOL_YEN_COLUMNS, *DIV_COLUMNS):
            assert all(r[name] == mine[0][name] for r in mine), (race_id, name)


def test_a_runner_whose_combination_paid_nothing_has_a_null_dividend(data: Path) -> None:
    rows, block = build_2015(data)
    losers = [(RACE_A, no) for no in (2, 3, 5, 6, 7, 8, 9, 10, 11)] + [(RACE_E, 2), (RACE_E, 4)]
    for race_id, no in losers:
        row = runner_of(block, race_id, no)
        assert row["y_win_dividend"] is None, (race_id, no)
        assert row["y_place_dividend"] is None, (race_id, no)
        assert row["y_win_refund"] in (None, False), (race_id, no)
        assert row["y_final_win_odds"] is not None, (race_id, no)  # it ran: its price is there
    # horse 1 placed but did not win: its place dividend only
    one = runner_of(block, RACE_A, 1)
    assert one["y_win_dividend"] is None
    assert one["y_place_dividend"] == pytest.approx(210)
    # E's winner pays 560, its second-favourite runner (4) nothing
    assert runner_of(block, RACE_E, 3)["y_win_dividend"] == pytest.approx(560)

    # an undrawn runner (no horse_no) matches no combination: every per-runner value is null
    undrawn = runner_of(block, RACE_A, None)
    for name in RUNNER_COLUMNS:
        if name.endswith("_refund"):
            assert undrawn[name] in (None, False), name
        else:
            assert undrawn[name] is None, name
    assert list(undrawn["y_div_win_combinations"]) == ["4"]  # the race's values still repeat

    # a race with no row in any jravan table: every value null, its lists null or empty
    for no in (1, 2, 3):
        row = runner_of(block, RACE_D, no)
        for name in (*RUNNER_COLUMNS, *POOL_YEN_COLUMNS):
            if name.endswith("_refund"):
                assert row[name] in (None, False), (no, name)
            else:
                assert row[name] is None, (no, name)
        for name in DIV_COLUMNS:
            assert row[name] in (None, []), (no, name)

    # a pool C did not sell has no total; one E did not sell either
    c = runner_of(block, RACE_C, 1)
    for pool in ("bracket_quinella", "quinella_place", "forecast", "trio", "tierce"):
        assert c[f"y_pool_yen_{pool}"] is None, pool
        assert c[f"y_div_{pool}_combinations"] in (None, []), pool
    assert runner_of(block, RACE_E, 1)["y_pool_yen_quinella"] is None


def test_a_dead_heat_lists_both_paid_combinations(data: Path) -> None:
    _rows, block = build_2015(data)
    two, five = runner_of(block, RACE_B, 2), runner_of(block, RACE_B, 5)
    # both winners are paid their own dividend
    assert two["y_win_dividend"] == pytest.approx(190)
    assert five["y_win_dividend"] == pytest.approx(210)
    assert two["y_place_dividend"] == pytest.approx(120)
    assert five["y_place_dividend"] == pytest.approx(110)
    assert runner_of(block, RACE_B, 6)["y_win_dividend"] is None
    assert runner_of(block, RACE_B, 6)["y_place_dividend"] == pytest.approx(230)
    for row in block:
        if row["race_id"] != RACE_B:
            continue
        assert list(row["y_div_win_combinations"]) == ["2", "5"]
        assert list(row["y_div_win_yen"]) == [190, 210]
        assert list(row["y_div_win_refund"]) == [False, False]
        assert list(row["y_div_place_combinations"]) == ["5", "2", "6"]  # table order, unsorted
        assert list(row["y_div_place_yen"]) == [110, 120, 230]
        assert list(row["y_div_forecast_combinations"]) == ["5,2", "2,5"]
        assert list(row["y_div_forecast_yen"]) == [900, 880]
        assert list(row["y_div_tierce_combinations"]) == ["5,2,6", "2,5,6"]
        assert list(row["y_div_tierce_yen"]) == [4410, 4290]
        assert list(row["y_div_quinella_combinations"]) == ["2,5"]
        assert list(row["y_div_quinella_place_yen"]) == [180, 520, 490]
    # the other race's dead-heat lists do not leak into A
    assert list(runner_of(block, RACE_A, 4)["y_div_forecast_combinations"]) == ["4,12"]


def test_refunds_are_flagged(data: Path) -> None:
    _rows, block = build_2015(data)
    scratched = runner_of(block, RACE_C, 3)
    assert scratched["y_win_refund"] is True
    assert scratched["y_place_refund"] is True
    assert scratched["y_win_dividend"] is None
    assert scratched["y_place_dividend"] is None
    assert scratched["y_final_win_odds"] is None  # '****': no final price
    assert scratched["y_win_votes"] == 3100
    winner = runner_of(block, RACE_C, 1)
    assert winner["y_win_refund"] is False and winner["y_win_dividend"] == pytest.approx(450)
    assert winner["y_place_refund"] is False and winner["y_place_dividend"] == pytest.approx(150)
    second = runner_of(block, RACE_C, 2)
    assert second["y_place_refund"] is False and second["y_place_dividend"] == pytest.approx(130)
    for no in (4, 5):
        row = runner_of(block, RACE_C, no)
        assert row["y_win_refund"] in (None, False) and row["y_place_refund"] in (None, False)
    for row in block:
        if row["race_id"] != RACE_C:
            continue
        assert list(row["y_div_win_combinations"]) == ["1", "3"]
        assert list(row["y_div_win_yen"]) == [450, None]
        assert list(row["y_div_win_refund"]) == [False, True]
        assert list(row["y_div_place_refund"]) == [False, False, True]
        assert list(row["y_div_quinella_combinations"]) == ["1,2", "1,3", "2,3", "3,4", "3,5"]
        assert list(row["y_div_quinella_yen"]) == [700, None, None, None, None]
        assert list(row["y_div_quinella_refund"]) == [False, True, True, True, True]
        # the pool totals as the tables carry them (refunded votes included)
        assert row["y_pool_yen_win"] == pytest.approx(16_480_000)
        assert row["y_pool_yen_quinella"] == pytest.approx(6_604_400)
    # a race without refunds flags none
    for row in block:
        if row["race_id"] == RACE_A and row["y_div_win_refund"]:
            assert not any(row["y_div_win_refund"])
            assert not any(row["y_div_trio_refund"])


# ---------------------------------------------------------------------------------------------
# #908: the block reads the dividends through `jravan.dividends.read_dividends`, so a store
# written a row group per race day gives up no holdout day's dividends bytes (D14)
# ---------------------------------------------------------------------------------------------

PAD_DIVIDEND_DAY = date(2016, 6, 5)  # after every other day: its group sits under the footer read


def write_dividend_days(path: Path, rows: list[dict]) -> None:
    """`rows` (race_id order) one row group per race day of their race_ids, uncompressed and
    without dictionaries, as #908's builder writes them, with a padding day's long rows last."""
    pad = [
        {"jurisdiction": "jra", "race_id": f"jra:{PAD_DIVIDEND_DAY.isoformat()}:SAP:{k:02d}",
         "pool": "WIN", "combination": f"{k}" + "9" * fs.PAD_CHARS, "dividend": 100.0,
         "is_refund": False}
        for k in range(1, fs.PAD_ROWS + 1)
    ]  # fmt: skip
    rows = [*rows, *pad]
    schema = arrow_schema("dividends")
    table = pa.Table.from_pylist(rows, schema=schema)
    of_day = [fs.day_of(r["race_id"]) for r in rows]
    with pq.ParquetWriter(path, schema, compression="none", use_dictionary=False) as writer:
        for day in sorted(set(of_day)):
            part = table.filter(pa.array([d == day for d in of_day]))
            writer.write_table(part, row_group_size=part.num_rows)


def dividend_layout(data: bytes) -> fs.Layout:
    """`fs.layout_of` with each row group's days taken from its race_ids (no race_date)."""
    file = pq.ParquetFile(pa.BufferReader(data))
    meta = file.metadata
    extents, days = [], []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        spans = []
        for c in range(group.num_columns):
            chunk = group.column(c)
            first = chunk.data_page_offset
            if chunk.has_dictionary_page and chunk.dictionary_page_offset is not None:
                first = min(first, chunk.dictionary_page_offset)
            spans.append((first, first + chunk.total_compressed_size))
        extents.append((min(lo for lo, _ in spans), max(hi for _, hi in spans)))
        ids = file.read_row_group(g, columns=["race_id"]).column("race_id").to_pylist()
        days.append(frozenset(fs.day_of(r) for r in ids))
    return fs.Layout(tuple(extents), tuple(days), fs.footer_reads(data))


def test_a_holdout_day_s_dividends_row_group_is_not_read(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RACE_E's day a holdout day: the block is built for the other day's runners, with the same
    values, and the dividends file (a row group per race day) is read through the store reader's
    handle without a byte of the held day's group."""
    held = frozenset({fs.day_of(RACE_E)})
    rows = write_all(data, PRICED_2015, extra_dividends=OTHER_YEAR)
    path = data / "processed" / "jravan" / "dividends.parquet"
    write_dividend_days(path, rows.dividends)
    layout = dividend_layout(path.read_bytes())
    held_groups = {g for g, days in enumerate(layout.days) if days & held}
    dev_groups = {g for g, days in enumerate(layout.days) if days == {DAY}}
    assert len(held_groups) == 1 and len(dev_groups) == 1, layout.days
    assert not layout.touched(layout.footer) & (held_groups | dev_groups), (
        "the fixture is too small: its footer read covers the 2015 days"
    )

    with monkeypatch.context() as mp:
        asked = fs.stand_in(mp, held)
        spy = fs.ByteSpy(mp, path.parent)
        build_year(2015, blocks=[BLOCK])
        assert held <= set(asked), "the holdout rule was not asked about the held day"
    copies = spy.opened.get("dividends.parquet")
    assert copies, (
        "dividends.parquet was not opened through pyarrow.memory_map or pyarrow.OSFile (the "
        "store reader's route): its reads cannot be seen"
    )
    read = layout.touched(
        r for f in copies for r in f.reads if r[1] > r[0] and r not in layout.footer
    )
    assert not read & held_groups, "the held day's dividends row group was read"
    assert dev_groups <= read, "the development day's dividends were not read through the handle"

    block = read_block(data, 2015)
    nos = horse_nos(PRICED_2015)
    assert {r["race_id"] for r in block} == {RACE_A, RACE_B, RACE_C, RACE_D}
    for row in block:
        race_id = row["race_id"]
        assert_runner(row, expected_runner(rows, race_id, nos[(race_id, row["horse_id"])]))
        assert_race(row, expected_race(rows, race_id))


# ---------------------------------------------------------------------------------------------
# DoD: every column starts with y_ (answer 8)
# ---------------------------------------------------------------------------------------------


def test_every_column_is_a_y_label(data: Path) -> None:
    _rows, built = build_2015(data)
    block = frame_blocks.registry()[BLOCK]
    assert block.panel == "runners"
    assert block.rule == "label"
    assert tuple(block.key) == KEYS
    names = pq.read_schema(block_path(data, 2015)).names
    assert names[:2] == list(KEYS)
    rest = names[2:]
    assert rest, "the block wrote no label column"
    assert all(name.startswith("y_") for name in rest), [n for n in rest if not n.startswith("y_")]
    declared = {c.name: c for c in block.columns()}
    for name in KEYS:
        assert declared[name].kind == "key"
    for name in rest:
        column = declared[name]
        assert column.kind in ("label", "has"), (name, column.kind)
        if column.kind == "has":
            assert name.startswith("y_has_"), name
    # the block's label flag (docs/specs/frame.md: a label block writes y_has_<block>)
    flags = [n for n in rest if declared[n].kind == "has"]
    assert len(flags) == 1, flags
    for row in built:
        if row["race_id"] == RACE_D:
            assert row[flags[0]] == 0, row
        elif row["y_final_win_odds"] is not None:
            assert row[flags[0]] == 1, row


# ---------------------------------------------------------------------------------------------
# DoD: pre-2014 races are read under D10 as amended (#805: full_era reads)
# ---------------------------------------------------------------------------------------------


def small_race(race_id: str, post: str, prefix: str, winner: int, paid: float) -> PricedRace:
    nos = (1, 2, 3)
    return PricedRace(
        Race(race_id, post),
        tuple((f"{prefix}{no:04d}", no) for no in nos),
        tuple(
            Board(
                no,
                round(1.5 + no * 1.7 + winner * 0.1, 1),
                no,
                round(1.1 + no * 0.4, 1),
                round(1.4 + no * 0.6, 1),
                no,
                40000 - no * 7000 + winner,
                30000 - no * 5000 + winner,
            )
            for no in nos
        ),
        {"WIN": (9_900_000.0 + paid, 99_000, None), "PLACE": (None, 61_234 + winner, None)},
        (),
        (
            ("WIN", str(winner), paid, False),
            ("PLACE", str(winner), round(paid / 3), False),
        ),
    )


ERA_PRICED = (
    small_race("jra:2003-10-04:TOK:11", "15:40", "200310", 2, 430.0),
    small_race("jra:2010-07-04:HAN:11", "15:35", "201007", 3, 1270.0),
    small_race("jra:2014-06-01:TOK:01", "10:05", "201406", 1, 250.0),
    small_race("jra:2014-06-08:TOK:02", "10:35", "201460", 2, 610.0),
)


def test_pre_2014_races_are_read_with_full_era(data: Path) -> None:
    rows = write_all(data, ERA_PRICED)
    nos = horse_nos(ERA_PRICED)
    seen: dict[str, float] = {}
    for year in (2003, 2010, 2014):
        build_year(year, blocks=[BLOCK])
        block = read_block(data, year)
        spine = {
            (r["race_id"], r["horse_id"]): r["era_pre_reform"]
            for r in pq.read_table(spine_path(data, year)).to_pylist()
        }
        assert set(by_key(block)) == set(spine)
        for row in block:
            race_id = row["race_id"]
            no = nos[(race_id, row["horse_id"])]
            assert_runner(row, expected_runner(rows, race_id, no))
            assert_race(row, expected_race(rows, race_id))
            assert row["y_final_win_odds"] is not None, (race_id, no)
            if row["y_win_dividend"] is not None:
                seen[race_id] = row["y_win_dividend"]
    # every era's race is priced: the pre-reform ones (2003, 2010, 2014-06-01) included
    assert seen == pytest.approx(
        {
            "jra:2003-10-04:TOK:11": 430,
            "jra:2010-07-04:HAN:11": 1270,
            "jra:2014-06-01:TOK:01": 250,
            "jra:2014-06-08:TOK:02": 610,
        }
    )


# ---------------------------------------------------------------------------------------------
# The column dictionary covers every built column
# ---------------------------------------------------------------------------------------------


def arrow_name(kind: pa.DataType) -> str:
    """A file's Arrow type in the dictionary's spelling (string, int64, float64, bool, ...)."""
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return f"list<{arrow_name(kind.value_type)}>"
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "string"
    view = getattr(pa.types, "is_string_view", lambda _: False)
    if view(kind):
        return "string"
    if pa.types.is_floating(kind):
        return f"float{kind.bit_width}"
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_date32(kind):
        return "date32"
    if pa.types.is_timestamp(kind):
        return f"timestamp[{kind.unit}, {kind.tz}]" if kind.tz else f"timestamp[{kind.unit}]"
    return str(kind)


def declared_name(dtype: str) -> str:
    """A declared dtype in the same spelling (aliases folded)."""
    text = dtype.strip().lower().replace("item: ", "").replace("element: ", "")
    for alias, name in (
        ("large_string", "string"),
        ("double", "float64"),
        ("boolean", "bool"),
        ("date32[day]", "date32"),
        ("large_list", "list"),
    ):
        text = text.replace(alias, name)
    return text


def test_describe_covers_every_built_column(data: Path) -> None:
    build_2015(data)
    block = frame_blocks.registry()[BLOCK]
    declared = block.columns()
    schema = pq.read_schema(block_path(data, 2015))
    # every built column is declared, in the order written, and nothing else is declared
    assert [c.name for c in declared] == schema.names
    names = set(schema.names)
    missing = [n for n in EXPECTED_COLUMNS if n not in names]
    assert not missing, missing
    for column in declared:
        got = arrow_name(schema.field(column.name).type)
        assert declared_name(column.dtype) == got, (column.name, column.dtype, got)
        assert column.source and column.rule, column.name
    by_name = {c.name: c for c in declared}
    # the outline's list types
    for pool in POOLS:
        name = pool.lower()
        assert arrow_name(schema.field(f"y_div_{name}_combinations").type) == "list<string>"
        assert arrow_name(schema.field(f"y_div_{name}_yen").type) == "list<int64>"
        assert arrow_name(schema.field(f"y_div_{name}_refund").type) == "list<bool>"
    # each column names the jravan table it comes from
    for name in ("y_final_win_odds", "y_final_win_fav_rank", "y_final_place_odds_lo"):
        assert "final_odds" in by_name[name].source, (name, by_name[name].source)
    for name in ("y_win_votes", "y_place_votes"):
        assert "pool_votes" in by_name[name].source, (name, by_name[name].source)
    for name in ("y_win_dividend", "y_place_refund", *DIV_COLUMNS):
        assert "dividends" in by_name[name].source, (name, by_name[name].source)
    for name in POOL_YEN_COLUMNS:
        source = by_name[name].source
        assert "final_odds" in source or "pool_votes" in source, (name, source)
    # a rebuild of the year writes the same declared columns
    build_year(2015, blocks=[BLOCK])
    assert pq.read_schema(block_path(data, 2015)).names == [c.name for c in declared]
