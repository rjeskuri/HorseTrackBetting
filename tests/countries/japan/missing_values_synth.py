"""Synthetic race worlds for the missing-value study (#1215).

Nothing here calls the code under test (`studies.missing_values`). A world is a weekend calendar of
meetings (`venues` per day, `races` per meeting, `FIELD` runners per race, each race's runners
contiguous). Each race's as-of market q is a softmax of normal strengths. The winner is drawn by
the Gumbel-max trick from the planted utility

    ln q + A1_EFFECT * a1_true + B_MISSING_EFFECT * b_missing

so two truths are known:
- family "alpha" (a1, a2): a1 carries a strong effect and is missing at random in a quarter of the
  rows, a2 is noise missing in a tenth; every `WHOLE_RACE_EVERY`-th race has the whole family
  missing (the race-mean fill must fall back). A filled alpha beats the market whatever the fill.
- family "beta" (b1): b1 is noise, but a missing b1 marks a weaker runner, so the missingness
  flags alone beat the market.

One race of the first test quarter (2015Q2) is a dead heat (two winners). Every RNG is seeded.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

FIELD = 8
A1_EFFECT = 1.0
B_MISSING_EFFECT = -3.0
WHOLE_RACE_EVERY = 25
INDEX_OFFSET = 100_000
FAMILIES = {"alpha": ["a1", "a2"], "beta": ["b1"]}
DEAD_HEAT_DAY = date(2015, 5, 9)


def weekend_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() >= 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def make_world(
    seed: int,
    *,
    start: date = date(2014, 7, 1),
    end: date = date(2015, 12, 31),
    venues: int = 2,
    races: int = 3,
) -> pd.DataFrame:
    """One row per runner: race_id, race_date (datetime64), meeting_id, won (bool), q (the as-of
    market, summing to 1 per race), a1, a2, b1 (NaN where missing)."""
    rng = np.random.default_rng(seed)
    cards = [
        (d, v, r) for d in weekend_days(start, end) for v in range(venues) for r in range(races)
    ]
    n = len(cards)
    strength = rng.normal(0.0, 1.0, (n, FIELD))
    q = np.exp(strength)
    q /= q.sum(axis=1, keepdims=True)
    a1 = rng.normal(0.0, 1.0, (n, FIELD))
    a2 = rng.normal(0.0, 1.0, (n, FIELD))
    b1 = rng.normal(0.0, 1.0, (n, FIELD))
    b_missing = rng.random((n, FIELD)) < 0.4
    utility = np.log(q) + A1_EFFECT * a1 + B_MISSING_EFFECT * b_missing
    winner = np.argmax(utility + rng.gumbel(size=(n, FIELD)), axis=1)
    won = np.zeros((n, FIELD), dtype=bool)
    won[np.arange(n), winner] = True
    dead = [i for i, (d, v, r) in enumerate(cards) if d == DEAD_HEAT_DAY and v == 0 and r == 0]
    for i in dead:
        won[i, (winner[i] + 1) % FIELD] = True
    a1_obs = np.where(rng.random((n, FIELD)) < 0.25, np.nan, a1)
    a2_obs = np.where(rng.random((n, FIELD)) < 0.10, np.nan, a2)
    whole = (np.arange(n) % WHOLE_RACE_EVERY) == 7
    a1_obs[whole] = np.nan
    a2_obs[whole] = np.nan
    b1_obs = np.where(b_missing, np.nan, b1)
    race_id = [f"{d:%Y%m%d}-{v}-{r:02d}" for d, v, r in cards]
    meeting = [f"{d:%Y%m%d}-{v}" for d, v, _ in cards]
    frame = pd.DataFrame(
        {
            "race_id": np.repeat(race_id, FIELD),
            "race_date": pd.to_datetime(np.repeat([d.isoformat() for d, _, _ in cards], FIELD)),
            "meeting_id": np.repeat(meeting, FIELD),
            "won": won.ravel(),
            "q": q.ravel(),
            "a1": a1_obs.ravel(),
            "a2": a2_obs.ravel(),
            "b1": b1_obs.ravel(),
        }
    )
    frame.index = INDEX_OFFSET + np.arange(len(frame))
    return frame


def quarter_of(stamp: pd.Timestamp) -> str:
    return f"{stamp.year}Q{stamp.quarter}"


def hand_winner_loss(frame: pd.DataFrame, column: str) -> pd.Series:
    """-(1/k) sum ln p over each race's k winners, indexed by race_id."""
    winners = frame[frame["won"].astype(bool)]
    return (-np.log(winners[column].astype(float))).groupby(winners["race_id"].to_numpy()).mean()
