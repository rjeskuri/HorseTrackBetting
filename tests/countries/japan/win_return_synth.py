"""Synthetic study frames for the first Win return study (#1294).

Nothing here calls the code under test (`studies.win_return`). A world is a weekend calendar of
meetings (`VENUES` per day, `RACES` per meeting, `FIELD` card runners per race, each race's runners
contiguous) from 2014-01-01 (before the 2014-06-07 era start) to 2021-06-30. One row per card
runner at the decision, in the study frame's columns:

- race_id, horse_id, race_date (datetime64), meeting_id (the day x venue, D7's cluster);
- odds_d: the Win odds on the board available at d, TAKE / q with q the race's true chances over
  the whole field, so (1/odds_d) normalised over the race's priced runners is the market at d;
  NaN for the last runner of every `UNPRICED_EVERY`-th race (off the board at d; it never wins in
  the base world, so no race is dropped for an unpriced winner unless planted);
- final_odds: the final Win odds, TAKE / q_final (the market moves after d); NaN for a runner
  scratched after d;
- won (bool), win_dividend (on a winner: DIVIDEND_RATE x 100 x final_odds rounded down to 10 yen,
  at least 100, halved for each co-winner of a dead heat, so it is never final_odds x 100; NaN on a
  loser), starter (False: scratched after d, about 2% of the priced runners; it never wins);
- x_signal (planted effect `SIGNAL` per unit), x_noise (no effect) and late_move (the late tier:
  NaN before `LATE_START`, planted effect `LATE` from then on), each also missing at random.

The winner is drawn by the Gumbel-max trick from ln q + SIGNAL x_signal + LATE late_move among the
priced starters. The first race of 2021Q1 and of 2021Q2 is a dead heat. Every RNG is seeded.

`with_planted(world)` adds `PLANTED`, four ineligible races (owner's rule of 2026-12-07, #1292):
"X-A1" (one runner priced, and it won) and "X-A0" (none priced) fall under (a); "X-B-BET" and
"X-B-NONE" have two priced runners with identical features and equal odds (so any within-race
model gives each p = 1/2) and an unpriced winner, so they fall under (b): at odds 1000 the frozen
rule p x O >= 1 would back both (a would-be stake of 200), at odds 1.0 neither (0).
`at_t3(frame, seed)` is the same frame read at T-3: other board odds (same unpriced runners),
the planted races unchanged.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

FIELD = 8
VENUES = 2
RACES = 2
TAKE = 0.8
DIVIDEND_RATE = 0.97
SIGNAL = 1.0
LATE = 0.6
LATE_START = date(2020, 9, 26)
UNPRICED_EVERY = 5
SCRATCH_RATE = 0.02
START, END = date(2014, 1, 1), date(2021, 6, 30)
INDEX_OFFSET = 500_000
FEATURES = ("x_signal", "x_noise", "late_move")

# race_id -> (day, venue, [(odds_d, won)]): the planted ineligible races
PLANTED = {
    "X-A1": ("2021-02-06", 0, [(3.0, True), (np.nan, False), (np.nan, False), (np.nan, False)]),
    "X-A0": ("2021-05-08", 1, [(np.nan, True), (np.nan, False), (np.nan, False)]),
    "X-B-BET": ("2021-02-13", 0, [(1000.0, False), (1000.0, False), (np.nan, True)]),
    "X-B-NONE": ("2021-05-15", 1, [(1.0, False), (1.0, False), (np.nan, True)]),
}
UNDER_TWO = {"X-A1": "2021Q1", "X-A0": "2021Q2"}  # (a): race -> quarter
UNPRICED_WINNER = {"X-B-BET": ("2021Q1", 200.0), "X-B-NONE": ("2021Q2", 0.0)}  # (b): quarter, stake


def weekend_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() >= 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def quarter_of(stamp) -> str:
    stamp = pd.Timestamp(stamp)
    return f"{stamp.year}Q{stamp.quarter}"


def _dividend(final_odds: np.ndarray) -> np.ndarray:
    return np.maximum(100.0, np.floor(DIVIDEND_RATE * 100.0 * final_odds / 10.0) * 10.0)


def make_world(seed: int, *, start: date = START, end: date = END) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cards = [
        (d, v, r) for d in weekend_days(start, end) for v in range(VENUES) for r in range(RACES)
    ]
    n = len(cards)
    days = [d for d, _, _ in cards]
    strength = rng.normal(0.0, 1.0, (n, FIELD))
    q = np.exp(strength)
    q /= q.sum(axis=1, keepdims=True)
    x_signal = rng.normal(0.0, 1.0, (n, FIELD))
    x_noise = rng.normal(0.0, 1.0, (n, FIELD))
    late = rng.normal(0.0, 1.0, (n, FIELD))
    recent = np.array([d >= LATE_START for d in days])

    unpriced = np.zeros((n, FIELD), dtype=bool)
    unpriced[np.arange(n) % UNPRICED_EVERY == 3, FIELD - 1] = True
    scratched = (rng.random((n, FIELD)) < SCRATCH_RATE) & ~unpriced
    utility = np.log(q) + SIGNAL * x_signal + LATE * late * recent[:, None]
    utility = np.where(unpriced | scratched, -np.inf, utility)
    winner = np.argmax(utility + rng.gumbel(size=(n, FIELD)), axis=1)
    won = np.zeros((n, FIELD), dtype=bool)
    won[np.arange(n), winner] = True

    odds_d = np.where(unpriced, np.nan, TAKE / q)
    q_final = np.where(scratched, 0.0, q * np.exp(0.15 * rng.normal(0.0, 1.0, (n, FIELD))))
    q_final /= q_final.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        final_odds = np.where(scratched, np.nan, TAKE / q_final)
    dividend = np.where(won, _dividend(np.nan_to_num(final_odds, nan=1.0)), np.nan)

    for label in ("2021Q1", "2021Q2"):  # one dead heat per scored quarter
        i = next(k for k, d in enumerate(days) if quarter_of(d) == label)
        able = np.flatnonzero(~unpriced[i] & ~scratched[i])
        second = able[(np.flatnonzero(able == winner[i])[0] + 1) % len(able)]
        won[i, second] = True
        both = won[i]
        dividend[i, both] = np.maximum(
            100.0, np.floor(_dividend(final_odds[i, both]) / 20.0) * 10.0
        )

    x_signal_obs = np.where(rng.random((n, FIELD)) < 0.15, np.nan, x_signal)
    x_noise_obs = np.where(rng.random((n, FIELD)) < 0.10, np.nan, x_noise)
    late_obs = np.where(~recent[:, None] | (rng.random((n, FIELD)) < 0.10), np.nan, late)
    race_id = [f"{d:%Y%m%d}-{v}-{r:02d}" for d, v, r in cards]
    meeting = [f"{d:%Y-%m-%d}-{v}" for d, v, _ in cards]
    frame = pd.DataFrame(
        {
            "race_id": np.repeat(race_id, FIELD),
            "horse_id": [f"{rid}-h{k}" for rid in race_id for k in range(FIELD)],
            "race_date": pd.to_datetime(np.repeat([d.isoformat() for d in days], FIELD)),
            "meeting_id": np.repeat(meeting, FIELD),
            "odds_d": odds_d.ravel(),
            "final_odds": final_odds.ravel(),
            "won": won.ravel(),
            "win_dividend": dividend.ravel(),
            "starter": ~scratched.ravel(),
            "x_signal": x_signal_obs.ravel(),
            "x_noise": x_noise_obs.ravel(),
            "late_move": late_obs.ravel(),
        }
    )
    frame.index = INDEX_OFFSET + np.arange(len(frame))
    return frame


def with_planted(world: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race, (day, venue, runners) in PLANTED.items():
        for k, (odds, won) in enumerate(runners):
            rows.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-h{k}",
                    "race_date": pd.Timestamp(day),
                    "meeting_id": f"{day}-{venue}",
                    "odds_d": odds,
                    "final_odds": 5.0,
                    "won": won,
                    "win_dividend": 480.0 if won else np.nan,
                    "starter": True,
                    "x_signal": 0.3,
                    "x_noise": -0.2,
                    "late_move": 0.1,
                }
            )
    extra = pd.DataFrame(rows, columns=world.columns)
    extra.index = world.index.max() + 1 + np.arange(len(extra))
    out = pd.concat([world, extra])
    out["won"] = out["won"].astype(bool)
    out["starter"] = out["starter"].astype(bool)
    return out.sort_values(["race_date", "race_id"], kind="stable")


def at_t3(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    move = ~out["race_id"].isin(list(PLANTED)).to_numpy()
    out.loc[move, "odds_d"] = out.loc[move, "odds_d"] * np.exp(0.1 * rng.normal(size=move.sum()))
    return out


def frames(seed: int = 1294) -> dict[str, pd.DataFrame]:
    """The study frames per decision: BET's (the world with the planted races) and T-3's."""
    bet = with_planted(make_world(seed))
    return {"BET": bet, "T-3": at_t3(bet, seed + 1)}


def kept_races(frame: pd.DataFrame) -> set[str]:
    """The races the owner's rule keeps, by hand: two or more runners priced at d and a winner
    among them."""
    priced = np.isfinite(frame["odds_d"].to_numpy(dtype=float))
    per = pd.DataFrame(
        {"race": frame["race_id"].to_numpy(), "priced": priced, "pw": priced & frame["won"]}
    ).groupby("race")
    ok = (per["priced"].sum() >= 2) & per["pw"].any()
    return set(ok.index[ok.to_numpy()])


def market_q(frame: pd.DataFrame) -> pd.Series:
    """q at d by hand: (1/odds_d) normalised over the race's priced runners (NaN unpriced)."""
    inv = 1.0 / frame["odds_d"].astype(float)
    return inv / inv.groupby(frame["race_id"].to_numpy()).transform("sum")


def winner_loss(race_id, won, p) -> pd.Series:
    """-(1/k) sum ln p over each race's k winners, by race_id; races without a winner absent."""
    frame = pd.DataFrame({"race": np.asarray(race_id), "won": np.asarray(won, dtype=bool)})
    frame["p"] = np.asarray(p, dtype=float)
    winners = frame[frame["won"]]
    return (-np.log(winners["p"])).groupby(winners["race"].to_numpy()).mean()
