"""Synthetic races and reference maths for #808's tests (test_mining_confirm.py and the mining row
test in test_leaderboard_backfill.py).

The frame is #807's (`mining_discovery_support.make_frame`, one row per race x horse x checkpoint
at T-11 and T-6) over three spans of meetings, ten races each:

- four meetings before the 2014-06-07 takeout reform, so every fold's training rows hold the era
  before it (D10 as amended);
- thirty meetings from 2014-06-08 to 2019-12-22 and one on 2019-12-31: the discovery years
  (`discovery_end` 2019-12-31), read by `discover` on their own;
- fifteen meetings in 2020-Q1 to 2020-Q3, five a quarter, each quarter's first on its first
  Sunday and, in Q1 and Q2, one on the quarter's last day.

With config/folds.yaml (quarters, expanding, a 1-week embargo) a quarter's train_end is the earlier
of its first race day less 7 days and the day before it starts (`core.eval.folds`), derived here
from the days alone: 2019-12-29, 2020-03-29 and 2020-06-28. The meetings on 2019-12-31, 2020-03-31
and 2020-06-30 therefore sit in the embargo before Q1, Q2 and Q3: none trains the next quarter.

feat_up (+0.8) and feat_down (-0.8) are planted effects shared by both checkpoints, noise_a is
null; discovery keeps feat_up and feat_down at both checkpoints (`SURVIVORS`, checked by each test
as its premise). `settle` and `mean_gain` are the tests' own settlement and log-loss gain (from
`core.eval.scoring`, not the code under test). Every value is made up (D21).
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import mining_discovery_support as S
import numpy as np
import pandas as pd

from horsetrack.core.eval import scoring
from horsetrack.countries.japan.research.mining import Discovery, MiningSpec

TICKET = 808
DISCOVERY_END = date(2019, 12, 31)
REFORM_DAY = S.REFORM_DAY
CHECKPOINTS = (11, 6)
NAMES = ("feat_up", "feat_down", "noise_a")
FEATURES = (
    S.Feature("feat_up", beta=0.8),
    S.Feature("feat_down", beta=-0.8),
    S.Feature("noise_a"),
)
SURVIVORS = {("feat_up", 11, 1), ("feat_up", 6, 1), ("feat_down", 11, -1), ("feat_down", 6, -1)}
SURVIVING = ("feat_up", "feat_down")  # the survivors' features, at each checkpoint
STACKING_COLUMNS = (
    "race_id",
    "horse_id",
    "member",
    "logp",
    "p",
    "member_fold",
    "member_train_end",
)

PRE_DAYS = S.spread_days(date(2013, 9, 1), date(2014, 5, 25), 4)
DISCOVERY_DAYS = [*S.spread_days(date(2014, 6, 8), date(2019, 12, 22), 30), date(2019, 12, 31)]
SCORED_DAYS = [
    date(2020, m, d)
    for m, d in (
        (1, 5),
        (1, 26),
        (2, 16),
        (3, 8),
        (3, 31),
        (4, 5),
        (4, 26),
        (5, 17),
        (6, 7),
        (6, 30),
        (7, 5),
        (7, 26),
        (8, 16),
        (9, 6),
        (9, 27),
    )
]
DAYS = [*PRE_DAYS, *DISCOVERY_DAYS, *SCORED_DAYS]

Q1, Q2, Q3 = date(2020, 1, 1), date(2020, 4, 1), date(2020, 7, 1)
QUARTERS = (Q1, Q2, Q3)  # the scored quarters: every fold of the frame after discovery_end


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def _next_quarter(start: date) -> date:
    return date(start.year + start.month // 10, (start.month + 2) % 12 + 1, 1)


def _train_end(start: date) -> date:
    """The quarter's last training day under folds.yaml, from the race days alone."""
    first = min(d for d in DAYS if quarter_start(d) == start)
    return min(first - timedelta(days=7), start - timedelta(days=1))


TRAIN_END = {q: _train_end(q) for q in QUARTERS}
TEST_END = {q: _next_quarter(q) - timedelta(days=1) for q in QUARTERS}
assert TRAIN_END == {Q1: date(2019, 12, 29), Q2: date(2020, 3, 29), Q3: date(2020, 6, 28)}
assert TEST_END[Q1] == date(2020, 3, 31) and TEST_END[Q3] == date(2020, 9, 30)


def make_frame(seed: int = 808) -> pd.DataFrame:
    return S.make_frame(seed=seed, days=DAYS, features=FEATURES, checkpoints=CHECKPOINTS)


def early(frame: pd.DataFrame) -> pd.DataFrame:
    """The discovery years' rows, the input of `discover`."""
    keep = np.array([d <= DISCOVERY_END for d in frame["race_date"]])
    return frame.loc[keep].reset_index(drop=True)


def spec(family_id: str, **overrides) -> MiningSpec:
    return MiningSpec(family_id=family_id, ticket=TICKET, features=NAMES, seed=11, **overrides)


def survivor_set(discovery: Discovery) -> set[tuple[str, int, int]]:
    return {(s.feature, int(s.checkpoint), int(s.sign)) for s in discovery.survivors}


def _days(frame: pd.DataFrame) -> np.ndarray:
    return np.array(list(frame["race_date"]), dtype=object)


# --------------------------------------------------------------------------- perturbations


def move_wins(frame: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """A copy where every race with a row in `mask` is won instead by its runner with the least
    feat_up - feat_down (the planted effects reversed), with that runner's dividend."""
    out = frame.copy()
    rows = np.asarray(mask, dtype=bool)
    races = set(out.loc[rows, "race_id"])
    hit = out["race_id"].isin(races).to_numpy()
    first_cp = out["checkpoint"].to_numpy() == CHECKPOINTS[0]
    sub = out.loc[hit & first_cp, ["race_id", "horse_id"]].copy()
    sub["score"] = out.loc[hit & first_cp, "feat_up"].to_numpy(dtype=float) - out.loc[
        hit & first_cp, "feat_down"
    ].to_numpy(dtype=float)
    winner = sub.loc[sub.groupby("race_id")["score"].idxmin()].set_index("race_id")["horse_id"]
    new_won = out["horse_id"].to_numpy() == out["race_id"].map(winner).to_numpy()
    dividend = np.floor(80.0 / np.exp(out["ln_q_final"].to_numpy(dtype=float)) / 10.0) * 10.0
    won = out["won"].to_numpy(dtype=bool).copy()
    div = out["win_dividend"].to_numpy(dtype=float).copy()
    won[hit] = new_won[hit]
    div[hit] = np.where(new_won[hit], dividend[hit], np.nan)
    out["won"] = won
    out["win_dividend"] = div
    return out


def shift_features(frame: pd.DataFrame, *, after: date) -> pd.DataFrame:
    """A copy where every feature of the rows after `after` is replaced by 0.7 - itself."""
    out = frame.copy()
    late = _days(out) > after
    for name in NAMES:
        values = out[name].to_numpy(dtype=np.float32).copy()
        values[late] = (np.float32(0.7) - values[late]).astype(np.float32)
        out[name] = values
    return out


def blank_feature(frame: pd.DataFrame, name: str, *, checkpoint: int, after: date) -> pd.DataFrame:
    """A copy where `name` is missing at `checkpoint` on every row after `after`."""
    out = frame.copy()
    mask = (_days(out) > after) & (out["checkpoint"].to_numpy() == checkpoint)
    values = out[name].to_numpy(dtype=np.float32).copy()
    values[mask] = np.nan
    out[name] = values
    return out


def race_dates(frame: pd.DataFrame) -> pd.Series:
    return frame.drop_duplicates("race_id").set_index("race_id")["race_date"]


# --------------------------------------------------------------------------- reference maths


def at_checkpoint(frame: pd.DataFrame, checkpoint: int, preds: pd.DataFrame) -> pd.DataFrame:
    """The frame's rows at `checkpoint` that `preds` (race_id, horse_id, p) covers, with p."""
    rows = frame.loc[frame["checkpoint"].to_numpy() == checkpoint]
    rows = rows.assign(race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str))
    keyed = preds[["race_id", "horse_id", "p"]].astype({"race_id": str, "horse_id": str})
    return rows.merge(keyed, on=["race_id", "horse_id"], how="inner", validate="one_to_one")


def settle(rows: pd.DataFrame, k: float) -> tuple[int, float]:
    """The bets with p / exp(ln_q_proj) >= k, 100 yen each at win_dividend: (bets, return per
    100 yen, NaN without a bet)."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bet = ratio >= k
    n = int(bet.sum())
    if n == 0:
        return 0, math.nan
    won = rows["won"].to_numpy(dtype=bool) & bet
    returned = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won]))
    return n, 100.0 * returned / (100.0 * n)


def closest_ratio_gap(rows: pd.DataFrame, k: float) -> float:
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    return float(np.min(np.abs(ratio - k)))


def mean_gain(rows: pd.DataFrame) -> float:
    """The mean per-race log-loss gain of p over the final price exp(ln_q_final) (D6)."""
    none = pd.Series(False, index=rows.index)
    race = rows["race_id"]
    member = scoring.per_race_log_loss(rows["p"].astype(float), rows["won"], race, none)
    final = scoring.per_race_log_loss(
        pd.Series(np.exp(rows["ln_q_final"].to_numpy(dtype=float)), index=rows.index),
        rows["won"],
        race,
        none,
    )
    return float(scoring.gain(member.per_race, final.per_race).per_race.mean())


def tilt(rows: pd.DataFrame) -> np.ndarray:
    """ln p - ln_q_proj, demeaned within race: the member's departure from the projected crowd."""
    t = pd.Series(
        np.log(rows["p"].to_numpy(dtype=float)) - rows["ln_q_proj"].to_numpy(dtype=float),
        index=rows.index,
    )
    return (t - t.groupby(rows["race_id"]).transform("mean")).to_numpy()


def demeaned(rows: pd.DataFrame, columns) -> np.ndarray:
    """The columns as floats, demeaned within race."""
    x = rows[list(columns)].astype(float)
    return (x - x.groupby(rows["race_id"]).transform("mean")).to_numpy()
