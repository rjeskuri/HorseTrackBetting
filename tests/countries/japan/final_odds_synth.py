"""Synthetic race worlds for the final-odds forecast (#1293); nothing here calls the code tested.

A world is a weekend calendar of meetings (`venues` per day, `races` per meeting, `FIELD` runners
per race, each race's runners contiguous), one row per runner:

    race_id, horse_id, race_date (datetime64), venue, meeting_id ("YYYY-MM-DD:<venue>"), won (bool),
    ln_share_d (the Win ln share on the board out by d: log softmax of normal strengths, so the
    random walk's level), ln_final_share, x_signal, x_noise (missing in a tenth of the rows),
    late_move (a late-tier feature: NaN before LATE_START, by race date, as the store holds it)

The planted residual y = ln_final_share - ln_share_d is

    y = beta * x_signal + (gamma * late_move from LATE_START, era_shift before) + noise * eps

`residual_world` keeps ln_final_share = ln_share_d + y (not renormalised: the model tests read the
residual only); `board_world` renormalises the final strengths over the race, so ln_final_share is
a real final board's ln share. In both, each race's winner is drawn from its final shares by the
Gumbel-max trick, and `board_world` plants one dead heat (`DEAD_HEAT_RACE`, two co-winners). Every
RNG is seeded.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

FIELD = 8
LATE_START = date(2020, 9, 26)  # Team-Nave's first day: the late tier exists from here
FEATURES = ["x_signal", "x_noise", "late_move"]
LATE = ["late_move"]
DEAD_HEAT_RACE = "20210508" + "00" + "00"  # a Saturday of 2021Q2, venue 0, race 0


def weekend_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() >= 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _log_softmax(s: np.ndarray) -> np.ndarray:
    top = s.max(axis=1, keepdims=True)
    return s - top - np.log(np.exp(s - top).sum(axis=1, keepdims=True))


def _world(
    seed: int,
    *,
    start: date,
    end: date,
    venues: int,
    races: int,
    beta: float,
    gamma: float,
    noise: float,
    era_shift: float,
    late_mean: float,
    renormalise: bool,
    dead_heat: bool,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cards = [
        (d, v, r) for d in weekend_days(start, end) for v in range(venues) for r in range(races)
    ]
    n = len(cards)
    ln_d = _log_softmax(rng.normal(0.0, 1.0, (n, FIELD)))
    x = rng.normal(0.0, 1.0, (n, FIELD))
    z = rng.normal(0.0, 1.0, (n, FIELD))
    late = rng.normal(late_mean, 1.0, (n, FIELD))
    eps = rng.normal(0.0, 1.0, (n, FIELD))
    recent = np.array([d >= LATE_START for d, _, _ in cards])[:, None]
    y = beta * x + np.where(recent, gamma * late, era_shift) + noise * eps
    final = ln_d + y
    if renormalise:
        final = _log_softmax(final)
    p_final = np.exp(_log_softmax(final))
    winner = np.argmax(np.log(p_final) + rng.gumbel(size=(n, FIELD)), axis=1)
    won = np.zeros((n, FIELD), dtype=bool)
    won[np.arange(n), winner] = True
    race_id = [f"{d:%Y%m%d}{v:02d}{r:02d}" for d, v, r in cards]
    if dead_heat:
        for i, rid in enumerate(race_id):
            if rid == DEAD_HEAT_RACE:
                won[i, (winner[i] + 1) % FIELD] = True
    z_obs = np.where(rng.random((n, FIELD)) < 0.10, np.nan, z)
    late_obs = np.where(recent, late, np.nan)
    frame = pd.DataFrame(
        {
            "race_id": np.repeat(race_id, FIELD),
            "horse_id": [f"{rid}h{h:02d}" for rid in race_id for h in range(FIELD)],
            "race_date": pd.to_datetime(np.repeat([d.isoformat() for d, _, _ in cards], FIELD)),
            "venue": np.repeat([f"V{v}" for _, v, _ in cards], FIELD),
            "meeting_id": np.repeat([f"{d.isoformat()}:V{v}" for d, v, _ in cards], FIELD),
            "won": won.ravel(),
            "ln_share_d": ln_d.ravel(),
            "ln_final_share": final.ravel(),
            "x_signal": x.ravel(),
            "x_noise": z_obs.ravel(),
            "late_move": late_obs.ravel(),
        }
    )
    return frame


def residual_world(
    seed: int,
    *,
    start: date = date(2019, 10, 1),
    end: date = date(2021, 6, 30),
    venues: int = 2,
    races: int = 3,
    beta: float = 0.6,
    gamma: float = 0.5,
    noise: float = 0.3,
    era_shift: float = 0.0,
    late_mean: float = 0.0,
) -> pd.DataFrame:
    """A world whose ln_final_share is ln_share_d plus the planted residual, not renormalised."""
    return _world(
        seed,
        start=start,
        end=end,
        venues=venues,
        races=races,
        beta=beta,
        gamma=gamma,
        noise=noise,
        era_shift=era_shift,
        late_mean=late_mean,
        renormalise=False,
        dead_heat=False,
    )


def board_world(
    seed: int,
    *,
    start: date = date(2019, 10, 1),
    end: date = date(2021, 6, 30),
    venues: int = 2,
    races: int = 3,
    beta: float = 0.6,
    gamma: float = 0.3,
    noise: float = 0.3,
) -> pd.DataFrame:
    """A world of real final boards (renormalised per race), with one dead heat in 2021Q2."""
    return _world(
        seed,
        start=start,
        end=end,
        venues=venues,
        races=races,
        beta=beta,
        gamma=gamma,
        noise=noise,
        era_shift=0.0,
        late_mean=0.0,
        renormalise=True,
        dead_heat=True,
    )


def split(frame: pd.DataFrame, train_end: str, test_from: str, test_to: str):
    """Rows dated on or before `train_end`, and rows dated in [test_from, test_to]."""
    day = frame["race_date"]
    train = frame[day <= pd.Timestamp(train_end)].reset_index(drop=True)
    test = frame[(day >= pd.Timestamp(test_from)) & (day <= pd.Timestamp(test_to))]
    return train, test.reset_index(drop=True)
