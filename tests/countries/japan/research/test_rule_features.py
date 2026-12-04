"""Ticket #1025: the rule findings and the late path as gradient-boosting inputs (epic #1022).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.rule_features``:

``rule_indicators(boards, *, checkpoint, captures) -> pd.DataFrame``

- ``boards``: one row per runner per checkpoint, race_id, horse_id, horse_no, checkpoint,
  win_odds (the observed Win price on the T-k board, as the board_t11 / board_t6 blocks hold it;
  NaN for a runner not priced) and ln_q_proj (the projected final chance at T-k, already
  normalised over the race). Only the rows with checkpoint == k are read.
- ``captures``: the capture panel in the shape ``frame.blocks.captures.load_captures`` returns
  (race_id, horse_no, stamp_utc, horse_id, kind, avail_utc, min_to_post, win_odds, scratched, ...).
  A race's post is stamp_utc + min_to_post. Here every capture's avail_utc is its stamp (no lag)
  and the T-k board equals the capture stamped at post - k, so either source of the T-k price
  gives the same values.
- Output: one row per (race_id, horse_id, checkpoint) of every runner priced on the T-k board
  (checkpoint = k), with, over the race's priced runners and O the Win odds at T-k:
  - ``win_rank``: 1 for the shortest O, ties to the lower horse number; ``fav_odds``: the rank-1
    runner's O; ``fav_q``: its normalised chance (1/fav_odds) / sum(1/O);
  - ``e15_coplacer``: 1 for ranks 2 and 3 when fav_odds <= 1.5 and at least three runners are
    priced, else 0;
  - ``flat_quintile``: ``studies.avoidance_price.entropy_quintile`` of
    ``studies.calibration.normalised_entropy`` of the race's board, with
    config/avoidance_price.yaml's ``l7_entropy_cut_points``; ``flattest``: 1 when flat_quintile is
    5, else 0;
  - ``tail_51``, ``tail_101``: 1 when O is strictly above L3's cut-off (``l3_tail_odds``, 51 and
    101);
  - ``late_change_5``: ln O at T-k minus ln O at the latest capture stamped at or before
    post - k - 5 min (min_to_post >= k + 5); NaN when there is no such capture;
  - ``c1_drift``: ln_q_proj minus ln q at T-k, q = (1/O) / sum(1/O).

``trajectory_features(captures, *, checkpoint) -> pd.DataFrame`` and ``TRAJECTORY_COLUMNS`` (the
owner's trajectory pack, 2026-12-01, measured on board stamps, never fetch times):

- one row per (race_id, horse_id, checkpoint) priced on the race's capture stamped at post - k
  (here the latest at or before it), with every column of ``TRAJECTORY_COLUMNS``, which include
  ``velocity_1``, ``velocity_3`` and ``velocity_6``: the change of ln s per minute over the last 1,
  3 and 6 stamped minutes, s = (1/O) / sum(1/O) over the race's runners priced on that capture
  (here each window's base capture is stamped exactly at post - k - w);
- a capture stamped after post - k is never read, and a window with no capture is NaN, never a
  zero move: with only the capture at post - k, every trajectory column is NaN.

Every value is made up; nothing reads the store.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.studies.avoidance_price import entropy_quintile
from horsetrack.countries.japan.studies.calibration import normalised_entropy

POST = pd.Timestamp("2020-02-02 06:25:00", tz="UTC")
COLUMNS = (
    "win_rank",
    "fav_odds",
    "fav_q",
    "e15_coplacer",
    "flat_quintile",
    "flattest",
    "tail_51",
    "tail_101",
    "late_change_5",
    "c1_drift",
)
FIRST_BOARD = {1: 1.4, 2: 4.0, 3: 6.0, 4: 60.0, 5: 120.0}


def R():
    from horsetrack.countries.japan.research import rule_features

    return rule_features


# --------------------------------------------------------------------------- builders


def horse_id(race: str, no: int) -> str:
    return f"{race}-H{no:02d}"


def ln_q(odds: dict[int, float]) -> dict[int, float]:
    """ln of the normalised 1/O over the priced runners."""
    priced = {n: o for n, o in odds.items() if np.isfinite(o) and o > 0}
    total = sum(1.0 / o for o in priced.values())
    return {n: math.log((1.0 / o) / total) for n, o in priced.items()}


def board(race: str, odds: dict[int, float], *, k: int = 11, proj=None) -> pd.DataFrame:
    """The race's T-k Win board; ln_q_proj defaults to ln q shifted by horse number."""
    nos = sorted(odds)
    if proj is None:
        base = ln_q(odds)
        raw = {n: base[n] + 0.05 * (n % 3 - 1) for n in base}
        z = math.log(sum(math.exp(v) for v in raw.values()))
        proj = {n: v - z for n, v in raw.items()}
    return pd.DataFrame(
        {
            "race_id": [race] * len(nos),
            "horse_id": [horse_id(race, n) for n in nos],
            "horse_no": np.array(nos, dtype=np.int64),
            "checkpoint": np.full(len(nos), k, dtype=np.int64),
            "win_odds": np.array([odds[n] for n in nos], dtype=float),
            "ln_q_proj": np.array([proj.get(n, np.nan) for n in nos], dtype=float),
        }
    )


def capture(race: str, odds: dict[int, float], minutes: float) -> pd.DataFrame:
    """One capture of the race stamped `minutes` before post, in load_captures' columns."""
    nos = sorted(odds)
    stamp = POST - pd.Timedelta(minutes=minutes)
    prices = np.array([odds[n] for n in nos], dtype=np.float32)
    return pd.DataFrame(
        {
            "race_id": pd.array([race] * len(nos), dtype="string"),
            "horse_no": np.array(nos, dtype=np.int64),
            "stamp_utc": pd.Series([stamp] * len(nos)).astype("datetime64[us, UTC]"),
            "horse_id": pd.array([horse_id(race, n) for n in nos], dtype="string"),
            "kind": pd.array(["window"] * len(nos), dtype="string"),
            "avail_utc": pd.Series([stamp] * len(nos)).astype("datetime64[us, UTC]"),
            "min_to_post": np.full(len(nos), float(minutes)),
            "win_odds": prices,
            "place_lo": np.full(len(nos), np.nan, dtype=np.float32),
            "place_hi": np.full(len(nos), np.nan, dtype=np.float32),
            "scratched": ~np.isfinite(prices),
            "win_pool_yen": np.full(len(nos), 1.0e7),
            "place_pool_yen": np.full(len(nos), 5.0e6),
            "bracket_pool_yen": np.full(len(nos), np.nan),
            "quinella_pool_yen": np.full(len(nos), np.nan),
        }
    )


def panel(*parts: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(parts, ignore_index=True)


def indicators(boards: pd.DataFrame, captures: pd.DataFrame, k: int = 11) -> pd.DataFrame:
    """rule_indicators' output indexed by horse_id, after the contract's shape checks."""
    out = R().rule_indicators(boards, checkpoint=k, captures=captures)
    missing = [c for c in ("race_id", "horse_id", "checkpoint", *COLUMNS) if c not in out.columns]
    assert not missing, f"rule_indicators lacks the columns {missing}"
    keys = list(zip(out["race_id"].astype(str), out["horse_id"].astype(str), strict=True))
    assert len(keys) == len(set(keys)), "a (race_id, horse_id) appears twice"
    assert (out["checkpoint"].astype("int64") == k).all()
    at = boards[boards["checkpoint"] == k]
    priced = at[np.isfinite(at["win_odds"]) & (at["win_odds"] > 0)]
    want = set(zip(priced["race_id"], priced["horse_id"], strict=True))
    assert want <= set(keys), f"priced runners without a row: {sorted(want - set(keys))}"
    return out.assign(horse_id=out["horse_id"].astype(str)).set_index("horse_id")


def boards_with_captures(races: dict[str, dict[int, float]], k: int = 11):
    """The T-k boards of `races` and one capture of each at post - k (the same prices)."""
    boards = pd.concat([board(r, o, k=k) for r, o in races.items()], ignore_index=True)
    caps = panel(*(capture(r, o, k) for r, o in races.items()))
    return boards, caps


def flag(out: pd.DataFrame, race: str, column: str) -> set[int]:
    """The horse numbers of `race` whose `column` is 1."""
    rows = out[out["race_id"].astype(str) == race]
    values = rows[column].astype(float)
    assert values.isin([0.0, 1.0]).all(), f"{column} is not 0/1: {values.tolist()}"
    return {int(h.rsplit("-H", 1)[1]) for h in rows.index[values == 1.0]}


# --------------------------------------------------------------------------- the named tests


E15_CASES = {
    "R-first": (FIRST_BOARD, {2, 3}),
    "R-fav-1.6": ({1: 1.6, 2: 4.0, 3: 6.0, 4: 60.0, 5: 120.0}, set()),
    "R-fav-1.5": ({1: 1.5, 2: 4.0, 3: 6.0, 4: 60.0, 5: 120.0}, {2, 3}),
    "R-fav-is-4": ({1: 6.0, 2: 60.0, 3: 4.0, 4: 1.3, 5: 120.0}, {1, 3}),
    "R-tie-at-3": ({1: 1.4, 2: 5.0, 3: 7.0, 4: 7.0, 5: 30.0}, {2, 3}),
    "R-tie-at-2": ({1: 1.2, 2: 9.0, 3: 9.0, 4: 3.0, 5: 30.0}, {4, 2}),
    "R-two-priced": ({1: 1.2, 2: 3.0, 3: np.nan}, set()),
    "R-three-priced": ({1: 1.2, 2: 3.0, 3: 8.0, 4: np.nan}, {2, 3}),
}


def test_e15_coplacer_flags_ranks_two_and_three_behind_a_short_favourite():
    """E15: the board {1: 1.4, 2: 4.0, 3: 6.0, 4: 60.0, 5: 120.0} flags horses 2 and 3, and with
    the favourite at 1.6 nothing. Also: a favourite at exactly 1.5 flags; the flags follow the
    ranks, not the horse numbers; ties go to the lower horse number; a race with two runners
    priced flags nothing, and one with three priced (and a fourth unpriced) flags ranks 2 and 3.
    The races are read together and each keeps its own flags."""
    boards, caps = boards_with_captures({r: odds for r, (odds, _) in E15_CASES.items()})
    out = indicators(boards, caps)
    for race, (odds, want) in E15_CASES.items():
        got = flag(out, race, "e15_coplacer")
        priced = {n for n, o in odds.items() if np.isfinite(o)}
        assert got == want, f"{race}: flagged {sorted(got)}, expected {sorted(want)}"
        assert got <= priced


def test_tail_flags_use_l3s_cut_offs():
    """L3's cut-offs come from config/avoidance_price.yaml (51 and 101, strictly above): the first
    board gives tail_51 for horses 4 and 5 and tail_101 for horse 5 only; odds of exactly 51.0 and
    101.0 are not in their tail, 51.5 and 101.0 are above 51."""
    assert [float(x) for x in load_country_yaml("japan", "avoidance_price")["l3_tail_odds"]] == [
        51.0,
        101.0,
    ], "premise: L3's frozen cut-offs"
    races = {
        "R-first": FIRST_BOARD,
        "R-edges": {1: 51.0, 2: 101.0, 3: 51.5, 4: 2.0, 5: 250.0},
        "R-short": {1: 1.8, 2: 3.0, 3: 12.0, 4: 50.9},
    }
    want = {
        "R-first": ({4, 5}, {5}),
        "R-edges": ({2, 3, 5}, {5}),
        "R-short": (set(), set()),
    }
    boards, caps = boards_with_captures(races)
    out = indicators(boards, caps)
    for race, (t51, t101) in want.items():
        assert flag(out, race, "tail_51") == t51, race
        assert flag(out, race, "tail_101") == t101, race


def _slope_board(a: float, n: int) -> dict[int, float]:
    return {i + 1: round(2.0 * math.exp(a * i), 1) for i in range(n)}


FLAT_RACES = {
    f"R-a{a:g}-n{n}": _slope_board(a, n)
    for a, n in (
        (0.0, 10),
        (0.2, 8),
        (0.4, 12),
        (0.45, 8),
        (0.5, 8),
        (0.6, 8),
        (0.8, 12),
        (1.0, 8),
    )
}
FLAT_RACES["R-first"] = FIRST_BOARD


def _expected_quintile(odds: dict[int, float]) -> int:
    cuts = tuple(
        float(c) for c in load_country_yaml("japan", "avoidance_price")["l7_entropy_cut_points"]
    )
    nos = sorted(odds)
    entropy = normalised_entropy(
        pd.Series([odds[n] for n in nos], dtype=float), pd.Series(["race"] * len(nos))
    ).iloc[0]
    return entropy_quintile(float(entropy), cuts)


def test_flatness_quintile_uses_l7s_frozen_cut_points():
    """flat_quintile equals entropy_quintile(normalised_entropy(board)) with the yaml's cut points,
    the same for every runner of the race, and flattest is 1 exactly in quintile 5. Another race's
    prices do not move a race's quintile."""
    want = {race: _expected_quintile(odds) for race, odds in FLAT_RACES.items()}
    assert {1, 5} <= set(want.values()) and len(set(want.values())) >= 4, (
        f"premise: the races span the quintiles, got {want}"
    )
    boards, caps = boards_with_captures(FLAT_RACES)
    out = indicators(boards, caps)
    for race, quintile in want.items():
        rows = out[out["race_id"].astype(str) == race]
        assert (rows["flat_quintile"].astype(float) == quintile).all(), (
            race,
            rows["flat_quintile"].tolist(),
            quintile,
        )
        assert flag(out, race, "flattest") == (set(FLAT_RACES[race]) if quintile == 5 else set())

    # another race's prices do not move it: R-first alone, and beside a redrawn R-a0-n10
    alone = indicators(*boards_with_captures({"R-first": FIRST_BOARD}))
    other = {i: 1.5 + 0.1 * i for i in range(1, 11)}
    beside = indicators(*boards_with_captures({"R-first": FIRST_BOARD, "R-a0-n10": other}))
    for column in ("flat_quintile", "flattest"):
        a = alone.loc[alone["race_id"].astype(str) == "R-first", column].astype(float)
        b = beside.loc[beside["race_id"].astype(str) == "R-first", column].astype(float)
        pd.testing.assert_series_equal(a.sort_index(), b.sort_index(), check_names=False)
        assert (a == float(want["R-first"] if column == "flat_quintile" else 0)).all()


def test_favourite_strength_is_its_normalised_chance():
    """fav_q = (1/1.4) / sum(1/O) and fav_odds = 1.4 on every runner of the first board; another
    race (its favourite horse 3 at 2.2, tied with horse 5) carries its own favourite."""
    races = {"R-first": FIRST_BOARD, "R-tied": {1: 3.5, 2: 9.0, 3: 2.2, 4: 15.0, 5: 2.2}}
    boards, caps = boards_with_captures(races)
    out = indicators(boards, caps)
    for race, odds, fav in (("R-first", FIRST_BOARD, 1.4), ("R-tied", races["R-tied"], 2.2)):
        rows = out[out["race_id"].astype(str) == race]
        want = (1.0 / fav) / sum(1.0 / o for o in odds.values())
        assert np.allclose(rows["fav_q"].astype(float), want, rtol=0, atol=1e-6), race
        assert np.allclose(rows["fav_odds"].astype(float), fav, rtol=0, atol=1e-6), race
    tied = out[out["race_id"].astype(str) == "R-tied"]
    assert int(tied.loc[horse_id("R-tied", 3), "win_rank"]) == 1, "ties to the lower horse number"
    assert int(tied.loc[horse_id("R-tied", 5), "win_rank"]) == 2


def _late_inputs():
    """R-path: captures at post - 30, 16, 14 and 11 (the T-11 board), then 6 (the T-6 board).
    R-short: its first capture at post - 15, so no capture at or before post - 16."""
    path = {
        30: {1: 8.0, 2: 3.0, 3: 10.0, 4: 20.0},
        16: {1: 5.0, 2: 3.2, 3: 10.0, 4: 25.0},
        14: {1: 4.6, 2: 3.4, 3: 10.0, 4: 30.0},
        11: {1: 4.0, 2: 3.6, 3: 10.0, 4: 40.0},
        6: {1: 3.5, 2: 3.0, 3: 12.0, 4: 40.0},
    }
    short = {15: {1: 2.0, 2: 5.0, 3: 7.0}, 11: {1: 2.5, 2: 4.0, 3: 7.0}}
    caps = panel(
        *(capture("R-path", o, m) for m, o in path.items()),
        *(capture("R-short", o, m) for m, o in short.items()),
    )
    boards = pd.concat(
        [
            board("R-path", path[11], k=11),
            board("R-path", path[6], k=6),
            board("R-short", short[11], k=11),
        ],
        ignore_index=True,
    )
    return boards, caps, path, short


def test_late_change_is_the_move_over_the_five_minutes_before_the_checkpoint():
    """O = 5.0 at post - 16 and 4.0 at post - 11 give ln 4 - ln 5 at T-11 (the capture at
    post - 16 is in, post - 14 is too late, post - 30 is not the latest). At T-6 the base is the
    post - 11 capture. Without a capture at or before post - k - 5 it is NaN."""
    boards, caps, path, _ = _late_inputs()
    t11 = indicators(boards, caps, k=11)
    rows = t11[t11["race_id"].astype(str) == "R-path"]
    for no in path[11]:
        want = math.log(path[11][no]) - math.log(path[16][no])
        got = float(rows.loc[horse_id("R-path", no), "late_change_5"])
        assert got == pytest.approx(want, abs=1e-6), (no, got, want)
    assert float(rows.loc[horse_id("R-path", 1), "late_change_5"]) == pytest.approx(
        math.log(4.0) - math.log(5.0), abs=1e-6
    )
    short = t11[t11["race_id"].astype(str) == "R-short"]
    assert short["late_change_5"].astype(float).isna().all(), "no capture at or before post - 16"

    t6 = indicators(boards, caps, k=6)
    rows6 = t6[t6["race_id"].astype(str) == "R-path"]
    for no in path[6]:
        want = math.log(path[6][no]) - math.log(path[11][no])
        assert float(rows6.loc[horse_id("R-path", no), "late_change_5"]) == pytest.approx(
            want, abs=1e-6
        ), no


def test_only_the_board_at_the_checkpoint_is_read():
    """At T-11, captures stamped after post - 11 (post - 10, 6, 2 and after the post) and a changed
    T-6 board change nothing; at T-6 the values move with them (the premise that they would be
    read if they were readable)."""
    boards, caps, path, _ = _late_inputs()
    before = indicators(boards, caps, k=11)

    later = panel(
        caps,
        capture("R-path", {1: 1.3, 2: 40.0, 3: 2.0, 4: 90.0}, 10),
        capture("R-path", {1: 1.2, 2: 55.0, 3: 2.5, 4: 140.0}, 2),
        capture("R-path", {1: 1.1, 2: 60.0, 3: 2.6, 4: 150.0}, -1),
        capture("R-short", {1: 1.1, 2: 9.0, 3: 30.0}, 10),
        capture("R-short", {1: 1.05, 2: 9.0, 3: 60.0}, 3),
    )
    later = later[~((later["race_id"] == "R-path") & (later["min_to_post"] == 6.0))]
    later = panel(later, capture("R-path", {1: 1.25, 2: 70.0, 3: 1.9, 4: 200.0}, 6))
    t6_board = board("R-path", {1: 1.25, 2: 70.0, 3: 1.9, 4: 200.0}, k=6)
    changed = pd.concat([boards[boards["checkpoint"] == 11], t6_board], ignore_index=True)
    after = indicators(changed, later, k=11)

    columns = ["race_id", "checkpoint", *COLUMNS]
    pd.testing.assert_frame_equal(
        before.sort_index()[columns].astype({"race_id": str}),
        after.sort_index()[columns].astype({"race_id": str}),
        check_dtype=False,
    )
    t6_before = indicators(boards, caps, k=6)
    t6_after = indicators(changed, later, k=6)
    assert not np.allclose(
        t6_before.sort_index()["fav_odds"].astype(float),
        t6_after.sort_index()["fav_odds"].astype(float),
    ), "premise: the T-6 board is read at T-6"


# --------------------------------------------------------------------------- broad: hand values


def _random_races(seed: int, n_races: int) -> dict[str, dict[int, float]]:
    rng = np.random.default_rng(seed)
    races = {}
    for r in range(n_races):
        n = int(rng.integers(3, 17))
        logits = rng.normal(0.0, float(rng.uniform(0.3, 2.0)), n)
        if r % 3 == 0:  # a short favourite in every third race
            logits[int(rng.integers(n))] += 4.0
        q = np.exp(logits) / np.exp(logits).sum()
        odds = np.maximum(1.1, np.round(0.8 / q, 1))
        if r % 5 == 0 and n >= 4:  # a tie at the top
            odds[1] = odds[0] = min(odds[0], odds[1])
        races[f"R{r:02d}"] = {i + 1: float(o) for i, o in enumerate(odds)}
    return races


def _hand(odds: dict[int, float], proj: dict[int, float]) -> dict[int, dict[str, float]]:
    nos = sorted(odds, key=lambda n: (odds[n], n))
    rank = {n: i + 1 for i, n in enumerate(nos)}
    fav = odds[nos[0]]
    inv = sum(1.0 / o for o in odds.values())
    q = ln_q(odds)
    short = fav <= 1.5 and len(odds) >= 3
    return {
        n: {
            "win_rank": float(rank[n]),
            "fav_odds": fav,
            "fav_q": (1.0 / fav) / inv,
            "e15_coplacer": float(short and rank[n] in (2, 3)),
            "tail_51": float(odds[n] > 51.0),
            "tail_101": float(odds[n] > 101.0),
            "c1_drift": proj[n] - q[n],
        }
        for n in odds
    }


@pytest.mark.parametrize("k", [11, 6])
def test_indicators_match_hand_values_over_varied_boards(k):
    """Thirty random boards (3 to 16 runners, short favourites, ties at the top, tails), each with
    its own ln_q_proj: win_rank, fav_odds, fav_q, e15_coplacer, the tail flags and c1_drift match
    values worked from the definitions; flat_quintile matches the study functions."""
    races = _random_races(1025 + k, 30)
    rng = np.random.default_rng(k)
    parts, projs = [], {}
    for race, odds in races.items():
        raw = {n: v + float(rng.normal(0.0, 0.3)) for n, v in ln_q(odds).items()}
        z = math.log(sum(math.exp(v) for v in raw.values()))
        projs[race] = {n: v - z for n, v in raw.items()}
        parts.append(board(race, odds, k=k, proj=projs[race]))
    boards = pd.concat(parts, ignore_index=True)
    caps = panel(*(capture(r, o, k) for r, o in races.items()))
    out = indicators(boards, caps, k=k)

    flagged = tails = 0
    for race, odds in races.items():
        hand = _hand(odds, projs[race])
        quintile = _expected_quintile(odds)
        for no, values in hand.items():
            row = out.loc[horse_id(race, no)]
            for column, want in values.items():
                assert float(row[column]) == pytest.approx(want, abs=1e-6), (race, no, column)
            assert float(row["flat_quintile"]) == quintile, (race, no)
            assert float(row["flattest"]) == float(quintile == 5), (race, no)
            assert math.isnan(float(row["late_change_5"])), "one capture: no base, NaN"
            flagged += int(values["e15_coplacer"])
            tails += int(values["tail_51"])
    assert flagged >= 6 and tails >= 3, "premise: the boards exercise the flags"


# --------------------------------------------------------------------------- the trajectory pack


def _shares(odds: dict[int, float]) -> dict[int, float]:
    inv = {n: 1.0 / o for n, o in odds.items()}
    total = sum(inv.values())
    return {n: v / total for n, v in inv.items()}


def test_trajectory_velocity_reads_stamps_up_to_the_checkpoint_and_is_nan_without_a_window():
    """The trajectory pack on board stamps: velocity_w is the change of ln share per minute from
    the capture stamped at post - k - w to the one at post - k (w = 1, 3, 6); captures stamped after
    post - k change nothing; a race whose only capture is the one at post - k has every trajectory
    column NaN, never a zero move."""
    R_ = R()
    assert {"velocity_1", "velocity_3", "velocity_6"} <= set(R_.TRAJECTORY_COLUMNS)
    k = 11
    path = {
        17: {1: 6.0, 2: 3.0, 3: 9.0},
        14: {1: 5.0, 2: 3.2, 3: 9.5},
        12: {1: 4.2, 2: 3.5, 3: 9.0},
        11: {1: 3.8, 2: 3.9, 3: 8.0},
    }
    caps = panel(
        *(capture("R-path", o, m) for m, o in path.items()),
        capture("R-alone", {1: 2.0, 2: 4.0, 3: 6.0}, 11),
    )
    late = panel(
        caps,
        capture("R-path", {1: 1.5, 2: 9.0, 3: 30.0}, 8),
        capture("R-path", {1: 1.4, 2: 12.0, 3: 40.0}, 2),
        capture("R-alone", {1: 9.0, 2: 1.5, 3: 6.0}, 5),
    )

    def run(panel_):
        out = R_.trajectory_features(panel_, checkpoint=k)
        wanted = ("race_id", "horse_id", "checkpoint", *R_.TRAJECTORY_COLUMNS)
        missing = [c for c in wanted if c not in out.columns]
        assert not missing, f"trajectory_features lacks {missing}"
        assert (out["checkpoint"].astype("int64") == k).all()
        return out.assign(horse_id=out["horse_id"].astype(str)).set_index("horse_id").sort_index()

    out = run(caps)
    now = _shares(path[11])
    for w, base_min in ((1, 12), (3, 14), (6, 17)):
        base = _shares(path[base_min])
        for no in path[11]:
            want = (math.log(now[no]) - math.log(base[no])) / w
            got = float(out.loc[horse_id("R-path", no), f"velocity_{w}"])
            assert got == pytest.approx(want, abs=1e-6), (w, no, got, want)

    alone = out[out["race_id"].astype(str) == "R-alone"]
    assert len(alone) == 3
    values = alone[list(R_.TRAJECTORY_COLUMNS)].astype(float)
    assert values.isna().all().all(), (
        "no earlier capture: every trajectory column is NaN, got "
        f"{values.columns[values.notna().any()].tolist()}"
    )

    columns = ["race_id", *R_.TRAJECTORY_COLUMNS]
    pd.testing.assert_frame_equal(
        out[columns].astype({"race_id": str}),
        run(late)[columns].astype({"race_id": str}),
        check_dtype=False,
    )
