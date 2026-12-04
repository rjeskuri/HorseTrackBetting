"""Synthetic races and reference maths for #807's tests (test_mining_discovery.py).

One row per race x horse x checkpoint, in the columns the discovery stage reads: race_id,
horse_id, race_date, meeting_id, checkpoint, won, ln_q_final, ln_q_proj, win_dividend (per 100
yen, NaN when the horse lost), era_pre_reform, starter (#1067: True, every runner here started)
and the feature columns (float32).

Each race draws its crowd's final chances q from a softmax of N(0, 1) logits and its winner from
softmax(slope * ln q + sum of the planted effects), slope 1 on and after the 2014-06-07 takeout
reform and `pre_slope` before it (a deliberately exaggerated favourite-longshot bend, so the
era x ln_q_final term of D10 as amended has something to absorb). A feature is either shared (one
value per horse at every checkpoint, its effect `beta` entered once) or per checkpoint (a fresh
value at each checkpoint, an effect only at the checkpoints named in `betas`).

`reference_p` is the test's own meeting-clustered conditional-logit p of one standardised feature
beside the offset ln_q_final, fitted with `models.condlogit.fit_conditional_logit` (not the code
under test); the tests use it only to check their own premises (a planted effect is far below
any BH threshold, a null one far above). Every value is made up (D21).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from horsetrack.countries.japan.models.condlogit import fit_conditional_logit

REFORM_DAY = date(2014, 6, 7)  # D10: the first race day under the reformed takeout
RACES_PER_MEETING = 10


@dataclass(frozen=True)
class Feature:
    """A synthetic feature: shared (`beta` on its one value) or per checkpoint (`betas`)."""

    name: str
    beta: float = 0.0
    shared: bool = True
    betas: dict[int, float] = field(default_factory=dict)


def spread_days(first: date, last: date, n: int) -> list[date]:
    """`n` race days spread evenly from `first` to `last`, both included."""
    span = (last - first).days
    return [first + timedelta(days=round(k * span / max(n - 1, 1))) for k in range(n)]


def make_frame(
    *,
    seed: int,
    days: Sequence[date],
    features: Sequence[Feature],
    checkpoints: Sequence[int] = (11, 6),
    pre_slope: float = 1.0,
    fav: str | None = None,
    races_per_meeting: int = RACES_PER_MEETING,
) -> pd.DataFrame:
    """One meeting per day in `days`, `races_per_meeting` races each, 8 to 12 runners a race.

    `fav`, when named, is a shared feature equal to ln_q_final plus N(0, 0.5) noise: no effect
    of its own beyond q, but correlated with the era bend before the reform."""
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for m, day in enumerate(days):
        pre = day < REFORM_DAY
        meeting = f"M{m:03d}-{day.isoformat()}"
        for r in range(races_per_meeting):
            race = f"{meeting}-R{r:02d}"
            n = int(rng.integers(8, 13))
            logits = rng.normal(0.0, 1.0, n)
            ln_q = logits - np.log(np.exp(logits).sum())
            values: dict[tuple[str, int], np.ndarray] = {}
            u = (pre_slope if pre else 1.0) * ln_q
            for f in features:
                if f.shared:
                    base = rng.normal(0.0, 1.0, n)
                    u = u + f.beta * base
                    for cp in checkpoints:
                        values[(f.name, cp)] = base
                else:
                    for cp in checkpoints:
                        values[(f.name, cp)] = rng.normal(0.0, 1.0, n)
                        u = u + f.betas.get(cp, 0.0) * values[(f.name, cp)]
            if fav is not None:
                noisy = ln_q + rng.normal(0.0, 0.5, n)
                for cp in checkpoints:
                    values[(fav, cp)] = noisy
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
                    "era_pre_reform": np.full(n, pre, dtype=bool),
                    "starter": np.ones(n, dtype=bool),  # #1067: every runner here started
                }
                for name in [f.name for f in features] + ([fav] if fav else []):
                    part[name] = values[(name, cp)].astype(np.float32)
                parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def reference_p(frame: pd.DataFrame, feature: str, checkpoint: int, *, era: bool) -> float:
    """Two-sided meeting-clustered p of the standardised `feature`'s conditional-logit
    coefficient at `checkpoint`, beside the offset ln_q_final (and era x ln_q_final with
    `era`). Not the code under test: the test's own premise check."""
    sub = frame[frame["checkpoint"] == checkpoint]
    x = sub[feature].to_numpy(dtype=float)
    columns = [(x - x.mean()) / x.std()]
    if era:
        columns.append(
            sub["era_pre_reform"].to_numpy(dtype=float) * sub["ln_q_final"].to_numpy(dtype=float)
        )
    fit = fit_conditional_logit(
        np.column_stack(columns),
        sub["race_id"].to_numpy(),
        sub["won"].to_numpy(),
        offset=sub["ln_q_final"].to_numpy(dtype=float),
        cluster=sub["meeting_id"].to_numpy(),
    )
    z = float(fit.coef[0] / fit.se_cluster[0])
    return math.erfc(abs(z) / math.sqrt(2.0))
