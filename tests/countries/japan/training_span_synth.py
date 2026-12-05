"""Synthetic race worlds for the training-span study (#1216).

Nothing here calls the code under test (`studies.training_span`). A world is a weekend calendar of
meetings (`venues` per day, `races` per meeting, `field` runners per race). Each race's market q is
a softmax of normal strengths and its final odds are TAKE / q, so normalising 1/odds within the race
gives q back exactly. The winner is drawn by the Gumbel-max trick from the planted utility

    beta_pre * ln q + coef_pre * x_signal    for pre-reform races (race_date < 2014-06-07),
    beta_post * ln q + coef_post * x_signal  from 2014-06-07 on,

so the truths a fit should recover are known: the market slope in each era and x_signal's effect
per raw unit. The tests keep beta_post at 1 (the offset) and plant the old market's slope in
beta_pre, so a pre-reform era flag times ln q should come out at beta_pre - 1. x_noise carries
nothing. Rows are ordered by race (each race's runners contiguous)
and carry index labels that are not positions. Every RNG is seeded.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

ERA = date(2014, 6, 7)
TAKE = 0.8
INDEX_OFFSET = 100_000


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
    start: date = date(2012, 1, 1),
    end: date = date(2015, 12, 31),
    venues: int = 2,
    races: int = 5,
    field: int = 8,
    beta_pre: float = 1.0,
    beta_post: float = 1.0,
    coef_pre: float = 0.0,
    coef_post: float = 0.0,
    x_mean: float = 0.0,
    x_sd: float = 1.0,
) -> pd.DataFrame:
    """One row per runner: race_id, race_date (datetime64), meeting_id, horse_id, win_odds, won,
    q_true (the planted market), x_signal, x_noise."""
    rng = np.random.default_rng(seed)
    cards = [
        (d, v, r) for d in weekend_days(start, end) for v in range(venues) for r in range(races)
    ]
    n = len(cards)
    strength = rng.normal(0.0, 1.0, (n, field))
    q = np.exp(strength)
    q /= q.sum(axis=1, keepdims=True)
    x = rng.normal(x_mean, x_sd, (n, field))
    noise = rng.normal(0.0, 1.0, (n, field))
    post = np.array([d >= ERA for d, _, _ in cards])[:, None]
    beta = np.where(post, beta_post, beta_pre)
    coef = np.where(post, coef_post, coef_pre)
    utility = beta * np.log(q) + coef * x
    winner = np.argmax(utility + rng.gumbel(size=(n, field)), axis=1)
    won = np.zeros((n, field), dtype=bool)
    won[np.arange(n), winner] = True
    race_id = [f"{d:%Y%m%d}-{v}-{r:02d}" for d, v, r in cards]
    meeting = [f"{d:%Y%m%d}-{v}" for d, v, _ in cards]
    frame = pd.DataFrame(
        {
            "race_id": np.repeat(race_id, field),
            "race_date": pd.to_datetime(np.repeat([d.isoformat() for d, _, _ in cards], field)),
            "meeting_id": np.repeat(meeting, field),
            "horse_id": [f"h{i}" for i in range(n * field)],
            "win_odds": (TAKE / q).ravel(),
            "won": won.ravel(),
            "q_true": q.ravel(),
            "x_signal": x.ravel(),
            "x_noise": noise.ravel(),
        }
    )
    frame.index = INDEX_OFFSET + np.arange(len(frame))
    return frame


def within_race_slope(y: np.ndarray, x: np.ndarray, race: np.ndarray) -> float:
    """The least-squares slope of y on x after removing each race's mean from both."""
    y = pd.Series(np.asarray(y, dtype=float))
    x = pd.Series(np.asarray(x, dtype=float))
    race = np.asarray(race)
    yd = y - y.groupby(race).transform("mean")
    xd = x - x.groupby(race).transform("mean")
    return float((xd * yd).sum() / (xd * xd).sum())


def market_q(win_odds: pd.Series, race_id: pd.Series) -> pd.Series:
    """q = (1/O) / sum over the race of 1/O."""
    inv = 1.0 / win_odds.astype(float)
    return inv / inv.groupby(race_id.to_numpy()).transform("sum")
