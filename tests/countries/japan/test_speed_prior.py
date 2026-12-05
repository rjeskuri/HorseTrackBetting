"""An injected day-variant prior in #96's `SpeedModel` (#328, epic #73; follow-up of #305).

#328's carry-over priors (`models.speed_prior.CarryOverPrior`) and their study
(`studies.speed_prior_run`) are archived by #1227 with their cases. What `models.speed` gives any
prior stays, pinned here:

- `SpeedModel(spec, variant_prior=prior)` takes a three-argument callable,
  `prior(race_date, track, surface) -> (mean, sd)`, the day variant's prior for that race day and
  variant group in place of #305's N(0, tau^2). #96's ruling holds: the fit never reads it (sigma,
  tau and every par are the fit's without a prior); only `variant` and `expected_top3_time` do.
- With `same_day_variant=False` the expected top-3 time is the par plus the prior's mean.
- With `same_day_variant=True` it is the par plus the normal posterior mean from that prior given
  the day's same-group residuals published strictly before t: precision 1/sd^2 + n/sigma^2, mean
  (mean/sd^2 + sum(r)/sigma^2) / precision. Without a prior it is #305's posterior from N(0, tau^2).

The prior here is a fixed table, so the expected values come from it and the planted residuals
through the closed form, never from the code under test. Every frame is synthetic; no JRDB input
(D21).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.models.speed import SpeedModel, SpeedSpec

JST = ZoneInfo("Asia/Tokyo")
UTC = timezone.utc
RESULT_LAG = timedelta(minutes=30)  # post + 30 min, the same-day results rule (availability.yaml)
PAR_KEYS = ("track", "surface", "distance", "layout", "rail", "class_level")
VARIANT_KEYS = ("track", "surface")
NORMAL = SpeedSpec(par_keys=PAR_KEYS, variant_keys=VARIANT_KEYS, same_day_variant=True, t_df=None)
NORMAL_OFF = SpeedSpec(PAR_KEYS, VARIANT_KEYS, same_day_variant=False, t_df=None)
ATOL = 1e-9


def at(day: date, hhmm: str) -> pd.Timestamp:
    """A JST wall-clock time on `day` as a UTC instant, from first principles."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    return pd.Timestamp(datetime.combine(day, time(hh, mm), tzinfo=JST).astimezone(UTC))


def posterior(resids, sigma, tau):
    """#305's normal posterior of a day variant from N(0, tau^2) given its residuals."""
    if len(resids) == 0:
        return 0.0, tau
    prec = 1.0 / tau**2 + len(resids) / sigma**2
    return (sum(resids) / sigma**2) / prec, prec**-0.5


# ---------------------------------------------------------------------------------------------
# A fitted model and hand-made results
# ---------------------------------------------------------------------------------------------

_CELL_REST = {
    ("TOK", "turf"): [(1600, "outer", "unknown", "C1"), (2000, "outer", "unknown", "C2")],
    ("TOK", "dirt"): [(1400, "inner", "unknown", "C1"), (1800, "inner", "unknown", "C2")],
    ("KYO", "turf"): [(1600, "outer", "unknown", "C1"), (2200, "outer", "unknown", "C3")],
    ("KYO", "dirt"): [(1200, "inner", "unknown", "C1"), (1900, "inner", "unknown", "C2")],
}
# (track, surface) -> its two cells (the par keys' values)
CELLS = {key: [(*key, *rest) for rest in cells] for key, cells in _CELL_REST.items()}
PARS = dict(
    zip(
        [c for cells in CELLS.values() for c in cells],
        (96.0, 121.0, 84.0, 111.5, 95.5, 134.0, 71.0, 118.0),
        strict=True,
    )
)
UNSEEN = ("TOK", "turf", 3200, "outer", "unknown", "G1")
TRAIN_DAYS = [date(2026, 9, 5) + timedelta(days=k) for k in range(30) if (k % 7) in (0, 1)]
D = date(2026, 11, 15)  # the target day, a Sunday; no fit day is near it
P = D - timedelta(days=1)  # its previous race day
E = D - timedelta(days=8)  # an earlier one
T = at(D, "12:00") - timedelta(minutes=2)  # the target race's decision time


def _race(race_id, day, hhmm, cell, top3, avail="lag"):
    post = at(day, hhmm)
    return {
        "race_id": race_id,
        "meeting_id": f"jra:{day.isoformat()}:{cell[0]}",
        "race_date": day,
        "post_utc": post,
        "race_utc": post,
        "result_available_utc": post + RESULT_LAG if avail == "lag" else avail,
        "top3_time_s": top3,
        **dict(zip(PAR_KEYS, cell, strict=True)),
    }


def frame(rows) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    for column in ("post_utc", "race_utc", "result_available_utc"):
        out[column] = pd.to_datetime(out[column], utc=True)
    return out


@pytest.fixture(scope="module")
def train():
    rng = np.random.default_rng(328)
    rows = []
    for day in TRAIN_DAYS:
        for (venue, surface), cells in CELLS.items():
            v = rng.normal(0.0, 1.0)
            for k in range(4):
                cell = cells[k % 2]
                hhmm = f"{10 + k}:{'05' if surface == 'turf' else '35'}"
                top3 = PARS[cell] + v + rng.normal(0.0, 0.3)
                rows.append(_race(f"tr:{day}:{venue}:{surface}:{k}", day, hhmm, cell, top3))
    return frame(rows)


@pytest.fixture(scope="module")
def model(train):
    return SpeedModel(NORMAL).fit(train)


class Results:
    """Results with planted residuals against the fitted pars."""

    def __init__(self, model):
        self.model, self.rows = model, []

    def add(self, day, track, surface, resid, hhmm="10:00", avail="lag", k=0):
        cell = CELLS[(track, surface)][k]
        top3 = self.model.par(**dict(zip(PAR_KEYS, cell, strict=True))) + resid
        self.rows.append(_race(f"r:{len(self.rows)}", day, hhmm, cell, top3, avail))
        return self

    def add_unseen(self, day, hhmm="10:00"):
        self.rows.append(_race(f"r:{len(self.rows)}", day, hhmm, UNSEEN, 210.0))
        return self

    def frame(self):
        return frame(self.rows)


def base_results(model) -> Results:
    """Earlier days' Tokyo turf (with an unseen-cell race), D's Tokyo dirt and Kyoto, a later day,
    and D's own Tokyo turf at 10:20 (residual 5.0): the only same-day, same-group result a 12:00
    Tokyo turf race on D may read, once it is published (10:50)."""
    r = Results(model)
    for k, resid in enumerate((0.9, 1.3, 0.7)):
        r.add(P, "TOK", "turf", resid, hhmm=f"1{k}:15", k=k % 2)
    r.add_unseen(P, "15:00")
    r.add(P, "TOK", "dirt", -0.4, hhmm="13:35")
    for resid in (-2.0, -1.5):
        r.add(E, "TOK", "turf", resid, hhmm="11:15")
    for resid, hhmm in ((0.6, "10:00"), (0.8, "10:40"), (0.2, "11:20")):
        r.add(D, "TOK", "dirt", resid, hhmm=hhmm)
    r.add(D, "TOK", "turf", 5.0, hhmm="10:20")
    r.add(D, "KYO", "dirt", -3.0, hhmm="10:00")
    r.add(P, "KYO", "turf", -2.5, hhmm="11:00")
    r.add(D + timedelta(days=1), "TOK", "turf", 4.0, hhmm="10:00")
    return r


def table_prior(mean: float, sd: float):
    """A prior of (mean, sd) for D's Tokyo turf; any other day or group gets a prior far off, so a
    model asking for the wrong one shows it."""

    def prior(race_date, track, surface):
        if (race_date, track, surface) == (D, "TOK", "turf"):
            return mean, sd
        return 25.0, 0.05

    return prior


@pytest.mark.parametrize(("m0", "s0"), [(0.6, 0.4), (-1.1, 0.9), (2.0, 0.25)])
def test_an_injected_prior_leaves_the_fit_and_starts_the_same_day_variant_from_it(
    train, model, m0, s0
):
    s, tau = model.sigma, model.tau
    results = base_results(model).frame()
    prior = table_prior(m0, s0)
    cell = dict(zip(PAR_KEYS, CELLS[("TOK", "turf")][0], strict=True))
    par = model.par(**cell)
    # target 1: 10:20 Tokyo turf, t 10:18, no same-day Tokyo turf result published yet;
    # target 2: 12:00 Tokyo turf, t T, after the 10:20 turf (5.0) was published
    targets = {"first": (at(D, "10:18"), []), "later": (T, [5.0])}
    on = SpeedModel(NORMAL, variant_prior=prior).fit(train).observe(results)
    off = SpeedModel(NORMAL_OFF, variant_prior=prior).fit(train).observe(results)
    base = SpeedModel(NORMAL).fit(train).observe(results)
    # #96's ruling: the fit never reads the prior
    for m in (on, off):
        assert m.sigma == pytest.approx(s, abs=1e-12) and m.tau == pytest.approx(tau, abs=1e-12)
        for cells in CELLS.values():
            for c in cells:
                keys = dict(zip(PAR_KEYS, c, strict=True))
                assert m.par(**keys) == pytest.approx(model.par(**keys), abs=1e-12)
    for name, (t, same_day) in targets.items():
        race = {"race_id": f"target:{name}", "race_utc": t + timedelta(minutes=2), **cell}
        # variant off: the par plus the prior's mean
        assert off.expected_top3_time(race, at_utc=t) == pytest.approx(par + m0, abs=ATOL), name
        # variant on: the normal posterior from the prior given the same-day residuals
        prec = s0**-2 + len(same_day) / s**2
        mean = (m0 * s0**-2 + sum(same_day) / s**2) / prec
        assert on.expected_top3_time(race, at_utc=t) == pytest.approx(par + mean, abs=ATOL), name
        # #305's variant on, without the prior, from N(0, tau^2)
        plain = posterior(same_day, s, tau)[0]
        assert base.expected_top3_time(race, at_utc=t) == pytest.approx(par + plain, abs=ATOL)
