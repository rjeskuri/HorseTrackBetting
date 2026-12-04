"""Synthetic races and reference maths for #813's tests (test_ensemble_gbm.py).

The race days are #808's (`mining_confirm_support.DAYS`): four meetings before the 2014-06-07
takeout reform, the discovery years to 2019-12-31 and fifteen meetings in 2020-Q1 to 2020-Q3. With
config/folds.yaml the folds whose test window starts after 2019-12-31 are 2020-Q1, Q2 and Q3, with
train_end 2019-12-29, 2020-03-29 and 2020-06-28 (`TRAIN_END`, derived from the days alone in
`mining_confirm_support`); the meetings on 2019-12-31, 2020-03-31 and 2020-06-30 sit in the
embargo, so each fold's last training day (`LAST_TRAIN_DAY`) is 2019-12-22, 2020-03-08 and
2020-06-07.

One row per race x horse x checkpoint in the columns `mining.confirm` reads: race_id, horse_id,
race_date, meeting_id, checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per 100 yen, NaN
when the horse lost), era_pre_reform and the feature columns (float32, one value per horse at
every checkpoint). Each race draws the crowd's final chances q from a softmax of N(0, 1) logits
and its winner from softmax(ln q + sum of the main effects + gamma x a x b) for a planted
interaction (a, b, gamma); ln_q_proj is ln q plus N(0, 0.1) noise, renormalised. `tag`, when
named, is a feature holding the race day's ordinal (an exact float32): the leakage test reads it
back from the rows a fit saw. Every value is made up (D21).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

import mining_confirm_support as C
import numpy as np
import pandas as pd

DAYS = C.DAYS
SCORED_AFTER = C.DISCOVERY_END
SCORED_DAYS = C.SCORED_DAYS
QUARTERS = C.QUARTERS
TRAIN_END = C.TRAIN_END
TEST_END = C.TEST_END
LAST_TRAIN_DAY = {q: max(d for d in DAYS if d <= TRAIN_END[q]) for q in QUARTERS}
assert LAST_TRAIN_DAY == {
    C.Q1: date(2019, 12, 22),
    C.Q2: date(2020, 3, 8),
    C.Q3: date(2020, 6, 7),
}
STACKING_COLUMNS = C.STACKING_COLUMNS

MAIN_EFFECTS = {"feat_up": 0.8, "feat_down": -0.8, "noise_a": 0.0}
INTERACTION = ("int_a", "int_b", 1.5)
INTERACTION_FEATURES = ("int_a", "int_b", "noise_a")


def quarter_start(day: date) -> date:
    return C.quarter_start(day)


def make_frame(
    *,
    seed: int,
    effects: Mapping[str, float],
    interaction: tuple[str, str, float] | None = None,
    checkpoints: Sequence[int] = (11, 6),
    races_per_meeting: int = 4,
    tag: str | None = None,
    days: Sequence[date] = DAYS,
) -> pd.DataFrame:
    """One meeting per day, `races_per_meeting` races each, 8 to 12 runners a race."""
    rng = np.random.default_rng(seed)
    names = list(effects)
    if interaction is not None:
        names += [n for n in interaction[:2] if n not in names]
    parts: list[pd.DataFrame] = []
    for m, day in enumerate(days):
        meeting = f"M{m:03d}-{day.isoformat()}"
        for r in range(races_per_meeting):
            race = f"{meeting}-R{r:02d}"
            n = int(rng.integers(8, 13))
            logits = rng.normal(0.0, 1.0, n)
            ln_q = logits - np.log(np.exp(logits).sum())
            values = {name: rng.normal(0.0, 1.0, n) for name in names}
            u = ln_q.copy()
            for name, beta in effects.items():
                u = u + beta * values[name]
            if interaction is not None:
                a, b, gamma = interaction
                u = u + gamma * values[a] * values[b]
            p = np.exp(u - u.max())
            p = p / p.sum()
            winner = int(rng.choice(n, p=p))
            won = np.arange(n) == winner
            dividend = np.where(won, np.floor(80.0 / np.exp(ln_q) / 10.0) * 10.0, np.nan)
            for cp in checkpoints:
                proj = ln_q + rng.normal(0.0, 0.1, n)
                proj = proj - np.log(np.exp(proj).sum())
                part = {
                    "race_id": [race] * n,
                    "horse_id": [f"{race}-H{i:02d}" for i in range(n)],
                    "race_date": [day] * n,
                    "meeting_id": [meeting] * n,
                    "checkpoint": np.full(n, cp, dtype=np.int64),
                    "won": won,
                    "ln_q_final": ln_q,
                    "ln_q_proj": proj,
                    "win_dividend": dividend,
                    "era_pre_reform": np.full(n, day < C.REFORM_DAY, dtype=bool),
                    "starter": np.ones(n, dtype=bool),  # #1067: every runner here started
                }
                for name in names:
                    part[name] = values[name].astype(np.float32)
                if tag is not None:
                    part[tag] = np.full(n, float(day.toordinal()), dtype=np.float32)
                parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def scored_rows(frame: pd.DataFrame, checkpoint: int) -> pd.DataFrame:
    """The frame's rows at `checkpoint` on a race day after SCORED_AFTER (every scored row)."""
    late = np.array([d > SCORED_AFTER for d in frame["race_date"]])
    at = frame["checkpoint"].to_numpy() == checkpoint
    return frame.loc[late & at]


def keys(rows: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(rows["race_id"].astype(str), rows["horse_id"].astype(str), strict=True))


def with_p(frame: pd.DataFrame, checkpoint: int, preds: pd.DataFrame) -> pd.DataFrame:
    """The frame's rows at `checkpoint` that `preds` covers, with p."""
    return C.at_checkpoint(frame, checkpoint, preds)


def settle(rows: pd.DataFrame, k: float) -> tuple[int, float]:
    return C.settle(rows, k)


def closest_ratio_gap(rows: pd.DataFrame, k: float) -> float:
    return C.closest_ratio_gap(rows, k)


def mean_log_loss(won: np.ndarray, p: np.ndarray, race: np.ndarray) -> float:
    """The mean over races of -ln p(winner); the rows are whole races with one winner each."""
    won = np.asarray(won, dtype=bool)
    assert pd.Series(won).groupby(np.asarray(race)).sum().eq(1).all(), "one winner a race"
    return float(-np.log(np.asarray(p, dtype=float)[won]).mean())


def oracle_log_loss(rows: pd.DataFrame, interaction: tuple[str, str, float]) -> float:
    """The log loss of the generating model softmax(ln q + gamma a b): the premise check that the
    planted interaction is there to learn."""
    a, b, gamma = interaction
    u = rows["ln_q_final"].to_numpy(dtype=float) + gamma * rows[a].to_numpy(dtype=float) * rows[
        b
    ].to_numpy(dtype=float)
    race = rows["race_id"].to_numpy()
    s = pd.Series(u)
    top = s.groupby(race).transform("max").to_numpy()
    z = pd.Series(np.exp(u - top)).groupby(race).transform("sum").to_numpy()
    return mean_log_loss(rows["won"].to_numpy(), np.exp(u - top) / z, race)


def within_race_corr(rows: pd.DataFrame, a: str, b: str) -> float:
    """The mean over races of the Pearson correlation of columns a and b within the race."""
    out = []
    for _, race in rows.groupby("race_id"):
        x, y = race[a].to_numpy(dtype=float), race[b].to_numpy(dtype=float)
        if x.std() > 0 and y.std() > 0:
            out.append(float(np.corrcoef(x, y)[0, 1]))
    return float(np.mean(out)) if out else float("nan")
