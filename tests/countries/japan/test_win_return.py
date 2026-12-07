"""The first Win return study's machinery: policy, settlement, intervals, log loss, nulls, spec
(ticket #1294, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.win_return`, a new module):

Constants: `TICKET = 1294`; `FAMILY_ID`, `HYPOTHESIS_ID` (str); `STAKE = 100.0` (the flat stake in
yen); the model names `MAIN_MODEL` (the betting row's model: the conditional logit trained from
2003), `RECENT_MODEL` (the same fitted from 2020-09-26 only), `MARKET` (the raw market null,
p = q_d) and `CALIBRATED` (the in-fold calibrated market null, u = b ln q_d only), with
`MODEL_STARTS = {MAIN_MODEL: date(2003, 1, 1), RECENT_MODEL: date(2020, 9, 26)}`; the price names
`BOARD` (the board available at d, the playable price) and `CEILING` (the actual final odds as
the price: the perfect-foresight ceiling, never playable) with
`PRICE_COLUMNS = {BOARD: "odds_d", CEILING: "final_odds"}`; `SpecNotFrozen` (an exception).

A study frame has one row per card runner at the decision: race_id, horse_id, race_date
(datetime64), meeting_id (the venue on the day, D7's cluster), odds_d (the Win odds on the board
available at d; NaN when the runner has no price there), final_odds (NaN for a runner scratched
after d), won (bool; a dead heat has several winners), win_dividend (the Win dividend per ¥100
paid on a winner, the money a winning bet is settled at; NaN on a loser), starter (bool; False: a
runner scratched after d, whose bet is refunded) and the feature columns. q_d, the market at d,
is (1/odds_d) normalised over the race's priced runners.

- `stakes(p, odds) -> np.ndarray`: the frozen rule, one float per row: STAKE where p x odds >= 1,
  else 0; a NaN or non-finite p or odds is no bet. There is no margin grid.
- `place_bets(frame, p, *, price) -> np.ndarray`: `stakes(p, frame[PRICE_COLUMNS[price]])`; the
  ceiling reads final_odds and nothing else does.
- `receipts(frame, stake) -> np.ndarray`: per row, the yen a bet of `stake` returns: its stake on a
  non-starter (a refund), stake / 100 x win_dividend on a winner (each co-winner of a dead heat at
  its own dividend), 0 otherwise or without a stake. A winning bet without a dividend is a
  ValueError (never settled at 0).
- `summarise(frame, stake, *, n_boot, level, seed) -> dict`: n_bets, n_races (races holding a
  bet), n_meetings, n_refunds, staked and received (yen), return_per_100 = 100 x received /
  staked and its one-sided bounds lo, hi: the (1 - level) and level quantiles of the meeting
  bootstrap (D7: whole meetings resampled); without a bet n_bets 0, staked 0 and
  return_per_100, lo, hi NaN.
- `winner_log_loss(frame, p) -> pd.Series`: per race (indexed by race_id) -(1/k) sum of ln p over
  its k winners; a race without a winner is absent.
- `matched_stakes(frame, stake, *, price, edges, seed) -> np.ndarray`: the market-only bettor
  matched on odds band and volume: per cell (the quarter of race_date x the band of the price's
  odds, band = the first i with odds <= edges[i], else len(edges)), as many STAKE bets as `stake`
  holds there, drawn uniformly without replacement among the cell's rows with a finite price
  (numpy default_rng(seed)). It never reads an outcome.
- `build_spec(*, families, fills, late, decisions, quarters, ridge_grid, late_grid, inner_splits,
  embargo_days, bootstrap, odds_edges, null_seeds) -> dict` (optional extras must default): the
  pre-registered spec, plain JSON, holding family_id, hypothesis_id, ticket, `models` (every
  p-producing model scored under the rule: at least MAIN_MODEL, RECENT_MODEL, MARKET,
  CALIBRATED), `decisions`, `prices` (BOARD and CEILING; the #1293 forecast is a later run),
  `rules` (exactly one: p x O >= 1), `variants` = models x decisions x prices x rules (failures
  included) and `betting_row` (the pre-declared row: MAIN_MODEL at BOARD, at BET when BET is a
  decision). `variant_keys(spec)` lists the (model, decision, price, rule) of every variant.

Expected values come from hand-built rows and first principles, never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import itertools
import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.studies import win_return as wr

BOOT = {"n_boot": 2000, "level": 0.95, "seed": 3}
NAN = float("nan")


def test_constants_name_the_models_prices_and_the_challenger_start():
    assert wr.TICKET == 1294
    assert wr.STAKE == 100.0
    models = {wr.MAIN_MODEL, wr.RECENT_MODEL, wr.MARKET, wr.CALIBRATED}
    assert len(models) == 4
    assert wr.MODEL_STARTS == {wr.MAIN_MODEL: date(2003, 1, 1), wr.RECENT_MODEL: date(2020, 9, 26)}
    assert wr.BOARD != wr.CEILING
    assert wr.PRICE_COLUMNS == {wr.BOARD: "odds_d", wr.CEILING: "final_odds"}


# ---------------------------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------------------------

RULE_CASES = [  # (p, odds, stake): flat ¥100 where p x odds >= 1
    pytest.param(0.25, 4.0, 100.0, id="exactly-one-bets"),
    pytest.param(0.2, 4.9, 0.0, id="just-under-one"),
    pytest.param(0.1, 12.0, 100.0, id="longshot-value"),
    pytest.param(0.6, 1.5, 0.0, id="favourite-no-value"),
    pytest.param(0.6, 1.7, 100.0, id="favourite-value"),
    pytest.param(0.5, NAN, 0.0, id="unpriced-at-d"),
    pytest.param(0.5, math.inf, 0.0, id="non-finite-odds"),
    pytest.param(NAN, 3.0, 0.0, id="no-p"),
]


def test_the_rule_stakes_a_flat_100_where_p_times_odds_reaches_one():
    """The frozen policy row by row: STAKE on p x O >= 1 (inclusive), nothing below it, nothing
    on a runner without a finite price or p."""
    p = np.array([c.values[0] for c in RULE_CASES])
    odds = np.array([c.values[1] for c in RULE_CASES])
    want = np.array([c.values[2] for c in RULE_CASES])
    got = np.asarray(wr.stakes(p, odds), dtype=float)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("case", RULE_CASES)
def test_the_rule_alone_on_each_case(case):
    p, odds, want = case
    got = np.asarray(wr.stakes(np.array([p]), np.array([odds])), dtype=float)
    np.testing.assert_array_equal(got, [want])


def _priced_frame() -> pd.DataFrame:
    # The board at d and the final odds disagree runner by runner.
    return pd.DataFrame(
        {
            "race_id": ["r1"] * 4,
            "horse_id": ["a", "b", "c", "d"],
            "odds_d": [4.0, 2.0, 30.0, NAN],
            "final_odds": [2.0, 4.0, 10.0, 3.0],
        }
    )


def test_bets_at_the_board_read_odds_at_d_and_the_ceiling_reads_final_odds():
    """The main price is the board available at d; only the ceiling's own variant prices on the
    final odds (p x O_d = 1.2, 0.6, 1.5, none; p x O_final = 0.6, 1.2, 0.5, 1.5)."""
    frame = _priced_frame()
    p = np.array([0.3, 0.3, 0.05, 0.5])
    board = np.asarray(wr.place_bets(frame, p, price=wr.BOARD), dtype=float)
    ceiling = np.asarray(wr.place_bets(frame, p, price=wr.CEILING), dtype=float)
    np.testing.assert_array_equal(board, [100.0, 0.0, 100.0, 0.0])
    np.testing.assert_array_equal(ceiling, [0.0, 100.0, 0.0, 100.0])


def test_final_odds_never_move_a_board_bet_and_odds_at_d_never_move_a_ceiling_bet():
    frame = _priced_frame()
    p = np.array([0.3, 0.3, 0.05, 0.5])
    board = np.asarray(wr.place_bets(frame, p, price=wr.BOARD), dtype=float)
    ceiling = np.asarray(wr.place_bets(frame, p, price=wr.CEILING), dtype=float)
    moved_final = frame.assign(final_odds=[50.0, 1.1, 1.1, 1.1])
    np.testing.assert_array_equal(wr.place_bets(moved_final, p, price=wr.BOARD), board)
    assert not np.array_equal(wr.place_bets(moved_final, p, price=wr.CEILING), ceiling)
    moved_board = frame.assign(odds_d=[1.1, 50.0, 1.1, 50.0])
    np.testing.assert_array_equal(wr.place_bets(moved_board, p, price=wr.CEILING), ceiling)
    assert not np.array_equal(wr.place_bets(moved_board, p, price=wr.BOARD), board)


# ---------------------------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------------------------


def _settled_frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Four races in two meetings: (frame, stake, the yen each row returns by hand)."""
    rows = [
        # race, meeting, horse, won, dividend, starter, stake, receipts
        ("R1", "M1", "a", True, 350.0, True, 100.0, 350.0),  # a winner at its dividend
        ("R1", "M1", "b", False, NAN, True, 100.0, 0.0),  # a loser
        ("R1", "M1", "c", False, NAN, True, 0.0, 0.0),  # no bet
        ("R2", "M1", "a", True, 180.0, True, 100.0, 180.0),  # dead heat: each co-winner at
        ("R2", "M1", "b", True, 240.0, True, 100.0, 240.0),  # its own dividend
        ("R2", "M1", "c", False, NAN, True, 100.0, 0.0),
        ("R3", "M2", "a", False, NAN, False, 100.0, 100.0),  # scratched after d: refunded
        ("R3", "M2", "b", True, 1230.0, True, 100.0, 1230.0),
        ("R3", "M2", "c", False, NAN, True, 0.0, 0.0),
        ("R4", "M2", "a", True, 500.0, True, 0.0, 0.0),  # a race without a bet adds nothing
        ("R4", "M2", "b", False, NAN, True, 0.0, 0.0),
    ]
    frame = pd.DataFrame(
        [r[:6] for r in rows],
        columns=["race_id", "meeting_id", "horse_id", "won", "win_dividend", "starter"],
    )
    frame["race_date"] = pd.Timestamp("2021-02-06")
    return frame, np.array([r[6] for r in rows]), np.array([r[7] for r in rows])


def test_receipts_pay_dividends_dead_heats_and_refunds_by_hand():
    frame, stake, want = _settled_frame()
    np.testing.assert_allclose(np.asarray(wr.receipts(frame, stake), dtype=float), want)


def test_the_summary_adds_stakes_and_receipts_into_return_per_100():
    """7 bets of ¥100 in 3 races and 2 meetings, one refunded: ¥2,100 back on ¥700, 300 per ¥100;
    the race without a bet counts nowhere."""
    frame, stake, _ = _settled_frame()
    got = wr.summarise(frame, stake, **BOOT)
    assert got["n_bets"] == 7
    assert got["n_races"] == 3
    assert got["n_meetings"] == 2
    assert got["n_refunds"] == 1
    assert got["staked"] == pytest.approx(700.0)
    assert got["received"] == pytest.approx(2100.0)
    assert got["return_per_100"] == pytest.approx(300.0)


def test_the_return_follows_the_dividend_not_a_constant():
    frame, stake, _ = _settled_frame()
    richer = frame.assign(win_dividend=frame["win_dividend"] * 2.0)
    got = wr.summarise(richer, stake, **BOOT)
    # every paid bet doubles, the refund does not: (2 x 2000 + 100) / 700
    assert got["return_per_100"] == pytest.approx(100.0 * 4100.0 / 700.0)


def test_no_bet_at_all_reports_zero_bets_and_no_return():
    frame, stake, _ = _settled_frame()
    got = wr.summarise(frame, np.zeros_like(stake), **BOOT)
    assert got["n_bets"] == 0
    assert got["staked"] == 0
    assert math.isnan(got["return_per_100"])
    assert math.isnan(got["lo"]) and math.isnan(got["hi"])


def test_a_winning_bet_without_a_dividend_is_refused():
    frame, stake, _ = _settled_frame()
    frame.loc[0, "win_dividend"] = NAN  # R1's winner, backed
    with pytest.raises(ValueError):
        wr.receipts(frame, stake)


def _two_bets(meetings: tuple[str, str]) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.DataFrame(
        {
            "race_id": ["R1", "R2"],
            "meeting_id": list(meetings),
            "horse_id": ["a", "a"],
            "won": [True, False],
            "win_dividend": [300.0, NAN],
            "starter": [True, True],
            "race_date": pd.Timestamp("2021-02-06"),
        }
    )
    return frame, np.array([100.0, 100.0])


def test_the_interval_resamples_whole_meetings_one_sided():
    """A ¥300 winner and a loser. In two meetings the replicates are 300, 150 or 0 (a quarter of
    them 0, a quarter 300), so the 5% and 95% quantiles are 0 and 300. In one meeting every
    replicate is the meeting itself: lo = hi = 150. A bootstrap over bets, not meetings, would
    spread the second case too."""
    apart = wr.summarise(*_two_bets(("M1", "M2")), **BOOT)
    assert apart["return_per_100"] == pytest.approx(150.0)
    assert apart["lo"] == pytest.approx(0.0)
    assert apart["hi"] == pytest.approx(300.0)
    together = wr.summarise(*_two_bets(("M1", "M1")), **BOOT)
    assert together["return_per_100"] == pytest.approx(150.0)
    assert together["lo"] == pytest.approx(150.0)
    assert together["hi"] == pytest.approx(150.0)


# ---------------------------------------------------------------------------------------------
# Winner log loss
# ---------------------------------------------------------------------------------------------


def test_winner_log_loss_averages_a_dead_heat_and_skips_a_race_without_a_winner():
    frame = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R1", "R2", "R2", "R2", "R3", "R3"],
            "won": [True, False, False, True, True, False, False, False],
        }
    )
    p = np.array([0.5, 0.3, 0.2, 0.2, 0.4, 0.4, 0.5, 0.5])
    got = wr.winner_log_loss(frame, p)
    assert set(got.index) == {"R1", "R2"}
    assert got["R1"] == pytest.approx(math.log(2.0))
    assert got["R2"] == pytest.approx(-(math.log(0.2) + math.log(0.4)) / 2.0)


# ---------------------------------------------------------------------------------------------
# The market-only bettor matched on odds band and volume
# ---------------------------------------------------------------------------------------------

EDGES = (3.0, 10.0)
# (quarter's day, band odds, candidates, the model's bets among them)
CELLS = [
    ("2021-02-06", 2.0, 10, 4),
    ("2021-02-06", 6.0, 12, 2),
    ("2021-02-06", 25.0, 8, 0),
    ("2021-05-08", 2.0, 10, 0),
    ("2021-05-08", 6.0, 12, 5),
    ("2021-05-08", 25.0, 8, 3),
]


def _candidates() -> tuple[pd.DataFrame, np.ndarray]:
    rows, stake = [], []
    for c, (day, odds, n, bets) in enumerate(CELLS):
        for i in range(n):
            # one row on an edge (3.0 is band 0), and the ceiling's final odds in other bands
            o = EDGES[0] if (odds == 2.0 and i == 0) else odds + 0.01 * i
            rows.append(
                {
                    "race_id": f"c{c}-r{i // 4}",
                    "horse_id": f"c{c}-h{i}",
                    "race_date": pd.Timestamp(day),
                    "meeting_id": f"{day}-0",
                    "odds_d": o,
                    "final_odds": 40.0 if i % 2 else 1.5,
                    "won": i == 0,
                    "win_dividend": 100.0 * o if i == 0 else NAN,
                    "starter": True,
                }
            )
            stake.append(100.0 if i < bets else 0.0)
    # an unpriced runner: never a candidate
    rows.append({**rows[0], "horse_id": "unpriced", "odds_d": NAN, "final_odds": NAN})
    stake.append(0.0)
    return pd.DataFrame(rows), np.array(stake)


def _cell_counts(frame: pd.DataFrame, stake: np.ndarray, column: str) -> dict:
    odds = frame[column].to_numpy(dtype=float)
    band = np.where(odds <= EDGES[0], 0, np.where(odds <= EDGES[1], 1, 2))
    quarter = [f"{d.year}Q{d.quarter}" for d in frame["race_date"]]
    out: dict = {}
    for q, b, s, o in zip(quarter, band, stake, odds, strict=True):
        if s > 0 and np.isfinite(o):
            out[(q, int(b))] = out.get((q, int(b)), 0) + 1
    return out


@pytest.mark.parametrize("price", ["board", "ceiling"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_the_matched_bettor_copies_the_volume_per_quarter_and_odds_band(price, seed):
    """Per quarter x band of the variant's own price, as many ¥100 bets as the model placed; the
    model's mix differs between the quarters, so matching on the band alone fails."""
    frame, stake = _candidates()
    key = {"board": wr.BOARD, "ceiling": wr.CEILING}[price]
    column = wr.PRICE_COLUMNS[key]
    got = np.asarray(wr.matched_stakes(frame, stake, price=key, edges=EDGES, seed=seed), float)
    assert set(np.unique(got)) <= {0.0, 100.0}
    assert got.sum() == stake.sum()
    assert not got[~np.isfinite(frame[column].to_numpy(dtype=float))].any()
    assert _cell_counts(frame, got, column) == _cell_counts(frame, stake, column)


def test_the_matched_bettor_is_seeded_random_and_blind_to_outcomes():
    frame, stake = _candidates()
    draws = [
        np.asarray(wr.matched_stakes(frame, stake, price=wr.BOARD, edges=EDGES, seed=s), float)
        for s in range(1, 6)
    ]
    again = np.asarray(wr.matched_stakes(frame, stake, price=wr.BOARD, edges=EDGES, seed=1), float)
    np.testing.assert_array_equal(again, draws[0])
    assert any(not np.array_equal(draws[0], d) for d in draws[1:])
    flipped = frame.assign(won=~frame["won"], win_dividend=777.0)
    np.testing.assert_array_equal(
        wr.matched_stakes(flipped, stake, price=wr.BOARD, edges=EDGES, seed=1), draws[0]
    )


# ---------------------------------------------------------------------------------------------
# The spec and the variant count
# ---------------------------------------------------------------------------------------------


def _spec(decisions=("BET", "T-3"), **change) -> dict:
    args = {
        "families": {"alpha": ["x_signal", "x_noise", "late_move"]},
        "fills": {d: {"alpha": "fold_mean"} for d in decisions},
        "late": ["late_move"],
        "decisions": list(decisions),
        "quarters": ["2021Q1", "2021Q2"],
        "ridge_grid": [1.0, 100.0],
        "late_grid": [1.0, 100.0],
        "inner_splits": 2,
        "embargo_days": 7,
        "bootstrap": {"n_boot": 200, "level": 0.95, "seed": 7},
        "odds_edges": [3.0, 10.0, 30.0],
        "null_seeds": [11, 12],
    }
    args.update(change)
    return wr.build_spec(**args)


@pytest.mark.parametrize("decisions", [("BET",), ("BET", "T-3")])
def test_the_variant_count_is_models_by_decisions_by_prices_by_rules(decisions):
    """The frozen count multiplies out, every variant is enumerated once, and one decision more
    multiplies it (a hard-coded count cannot pass both rows)."""
    spec = _spec(decisions)
    assert json.loads(json.dumps(spec)) == spec
    assert spec["ticket"] == 1294
    assert spec["family_id"] == wr.FAMILY_ID
    assert spec["hypothesis_id"] == wr.HYPOTHESIS_ID
    assert {wr.MAIN_MODEL, wr.RECENT_MODEL, wr.MARKET, wr.CALIBRATED} <= set(spec["models"])
    assert list(spec["decisions"]) == list(decisions)
    assert set(spec["prices"]) == {wr.BOARD, wr.CEILING}
    assert len(spec["rules"]) == 1  # no margin grid: p x O >= 1
    product = len(spec["models"]) * len(decisions) * len(spec["prices"]) * len(spec["rules"])
    assert spec["variants"] == product
    keys = [tuple(k) for k in wr.variant_keys(spec)]
    assert len(keys) == len(set(keys)) == product
    assert set(keys) == set(
        itertools.product(spec["models"], decisions, spec["prices"], spec["rules"])
    )


def test_the_betting_row_is_the_main_model_at_the_board_at_bet():
    row = _spec()["betting_row"]
    assert row["model"] == wr.MAIN_MODEL
    assert row["decision"] == "BET"
    assert row["price"] == wr.BOARD


def test_a_changed_choice_is_another_spec():
    spec = _spec()
    assert _spec(quarters=["2021Q1"]) != spec
    assert _spec(ridge_grid=[1.0]) != spec
    assert _spec() == spec
