"""#96's `SpeedModel` (`horsetrack.countries.japan.models.speed`) as #97 extended it: what the C3
horse-level model needed of it. #1227 archives that model (`models.speed_horse`: HorseSpeed,
p_speed, same_day_bias) with its cases; `models.speed` stays, and so do these.

Contract pinned here:
- `SpeedModel.version` moves with every fit and every observation kept; `fit_generation` moves
  with every fit alone (the same frame fitted again included) and never with an observation.
- `SpeedModel.expected_top3_time(race, *, at_utc, pace_s=0.0)`: #96's par + variant at t, plus
  pace_s, the race's pace term in seconds (the #97 addition); a pace_s that is not finite is a
  ValueError. Without pace_s it is #96's value.
- Runs on the speed model's fit days (the owner, 2026-11-26, Q3 (b)): a (day, group) of the fit
  frame is fully resulted at the latest publication over all its races, timed or not (a null
  publication on any of them: never). `SpeedModel.in_sample_variant`'s third element is that
  instant (None: never); its mean and SD come from the timed races alone, as if the untimed rows
  were not there, and the pars and scales are those of the timed races alone.

The worlds: 12 days of races fit the speed model's pars; 16 days after them carry race-level
results the speed model observes. A second world puts untimed races on a fit day. Expected values
come from the planted worlds, never from the code under test. Every frame is synthetic; nothing
reads a store.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import math
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from horsetrack.countries.japan.models.speed import SpeedModel, SpeedSpec

PAR_KEYS = ("track", "surface", "distance")
VARIANT_KEYS = ("track", "surface")
STYLES = ("front", "stalker", "midpack", "closer")
TOK, KYO = ("TOK", "turf"), ("KYO", "turf")
RACE_COLUMNS = ("race_id", "race_utc", *PAR_KEYS, "top3_time_s", "result_available_utc")

# ---------------------------------------------------------------------------------------------
# The planted world
# ---------------------------------------------------------------------------------------------

PAR = {(*TOK, 1600): 96.0, (*TOK, 2000): 120.5, (*KYO, 1600): 95.4, (*KYO, 2000): 120.0}
W_PER_KG = 0.15  # s per kg carried
REF_KG = 56.0
WEIGHTS = (54.0, 55.0, 56.0, 57.0, 58.0)
EPS_SD = 0.4  # run noise, s
V_SD = 0.5  # day variant spread, s
N_REG = 120  # regular horses, theta ~ N(0.8, 0.8^2) s behind the par, constant
THETA_MEAN, THETA_SD = 0.8, 0.8
FIELD = 8  # regulars per race
RESULT_DELAY = timedelta(minutes=10)

S0 = date(2025, 1, 4)
FIT_DAYS = tuple(S0 + timedelta(days=k) for k in range(12))  # the speed model's fit frame
H_DAYS = tuple(S0 + timedelta(days=12 + k) for k in range(16))  # the horse runs, observed
TD = H_DAYS[-1]

# A normal day: (post UTC (hh, mm), distance) of R1..R3 per (track, surface).
DAILY = {
    TOK: (((1, 5), 1600), ((2, 15), 2000), ((3, 25), 1600)),
    KYO: (((1, 10), 1600), ((2, 20), 2000), ((3, 30), 1600)),
}
# TD's Tokyo turf, R1..R7: (post, distance, publication (hh, mm) or None). R2's result is never
# published; R3 is held after an inquiry until 03:05, after R4's; R7's runners are not in the runs
# frame, only its race-level result (the speed model sees it). Planted variant: exactly 0.
TD_TOK = (
    ((1, 5), 1600, (1, 15)),
    ((1, 40), 2000, None),
    ((2, 15), 1600, (3, 5)),
    ((2, 50), 1600, (3, 0)),
    ((3, 25), 2000, (3, 35)),
    ((4, 0), 1600, (4, 10)),
    ((4, 35), 1600, (4, 45)),
)

# Six twin horses, theta 0.3, midpack, 56 kg, draw 9 (shared, so no draw term can tell them
# apart): the same runs, dead heats, on six horse days before TD. On TD they part: a and e run R1
# (published 01:15), a 2.0 s quicker than usual, e eased 5.0 s behind it; n runs R2 (never
# published); d runs R3 (off 02:15, published 03:05); r runs R6 (off 04:00, published 04:10), each
# 2.0 s quicker. ref does not run on TD.
TWIN_THETA = 0.3
TWIN_STYLE = "midpack"
TWIN_DRAW = 9
TWINS = ("ref", "a", "n", "d", "r", "e")
TWIN_HISTORY = {1: (TOK, 1), 3: (KYO, 2), 5: (TOK, 3), 7: (KYO, 1), 9: (TOK, 2), 11: (KYO, 3)}
TWIN_TD = {"a": (1, -2.0), "e": (1, 5.0), "n": (2, -2.0), "d": (3, -2.0), "r": (6, -2.0)}

# The shifter: KYO turf R2 on eight horse days, 1.5 s slow on the first four, 1.5 s quick on the
# last four, no noise.
SHIFTER = "syn-shift"
SHIFTER_THETA = {0: 1.5, 2: 1.5, 4: 1.5, 6: 1.5, 8: -1.5, 10: -1.5, 12: -1.5, 14: -1.5}

# early_pos_mean3 here (no effect planted on it): a regular's own level, drawn once, with a little
# noise on each run and null on a tenth of its runs; the twins and the shifter one fixed value.
EARLY_SEED = 9703
EARLY_NULL = 0.1
TWIN_EARLY = 0.5
SHIFTER_EARLY = 0.4


def at(day, hh, mm, ss=0, us=0):
    return datetime(day.year, day.month, day.day, hh, mm, ss, us, tzinfo=timezone.utc)


def twin(x):
    return f"syn-tw-{x}"


def race_id(day, group, i):
    return f"syn-{day:%Y%m%d}-{group[0]}-{i:02d}"


R6_ID, R7_ID = race_id(TD, TOK, 6), race_id(TD, TOK, 7)


def schedule(day):
    """(group, race number, post, distance, publication) of the day's races."""
    out = []
    for group, card_ in DAILY.items():
        if day == TD and group == TOK:
            continue
        for i, ((hh, mm), distance) in enumerate(card_, start=1):
            post = at(day, hh, mm)
            out.append((group, i, post, distance, post + RESULT_DELAY))
    if day == TD:
        for i, ((hh, mm), distance, pub) in enumerate(TD_TOK, start=1):
            out.append((TOK, i, at(day, hh, mm), distance, None if pub is None else at(day, *pub)))
    return out


@lru_cache(maxsize=1)
def _world():
    rng = np.random.default_rng(9701)
    theta = rng.normal(THETA_MEAN, THETA_SD, N_REG)
    styles = [STYLES[k] for k in rng.integers(0, len(STYLES), N_REG)]
    variant = {(d, g): rng.normal(0.0, V_SD) for d in FIT_DAYS + H_DAYS for g in DAILY}
    variant[(TD, TOK)] = 0.0
    runs, races = [], []
    for day in FIT_DAYS + H_DAYS:
        k = (day - H_DAYS[0]).days  # negative on the fit days
        pool = rng.permutation(N_REG)
        for j, (group, i, post, distance, pub) in enumerate(schedule(day)):
            base = PAR[(*group, distance)] + variant[(day, group)]
            field = []
            for draw, h in enumerate(pool[FIELD * j : FIELD * (j + 1)], start=1):
                style = styles[h] if rng.random() < 0.8 else STYLES[rng.integers(0, len(STYLES))]
                weight = WEIGHTS[rng.integers(0, len(WEIGHTS))]
                time = base + theta[h] + W_PER_KG * (weight - REF_KG) + rng.normal(0.0, EPS_SD)
                field.append((f"syn-h{h:03d}", time, style, weight, draw))
            if TWIN_HISTORY.get(k) == (group, i):
                eps = rng.normal(0.0, EPS_SD)
                for x in TWINS:
                    field.append((twin(x), base + TWIN_THETA + eps, TWIN_STYLE, REF_KG, TWIN_DRAW))
            if day == TD and group == TOK:
                for x, (number, off) in TWIN_TD.items():
                    if number == i:
                        time = base + TWIN_THETA + off
                        field.append((twin(x), time, TWIN_STYLE, REF_KG, TWIN_DRAW))
            if k in SHIFTER_THETA and group == KYO and i == 2:
                field.append((SHIFTER, base + SHIFTER_THETA[k], "stalker", REF_KG, 9))
            rid = race_id(day, group, i)
            common = {
                "race_id": rid,
                "race_utc": post,
                "track": group[0],
                "surface": group[1],
                "distance": distance,
                "result_available_utc": pub,
            }
            top3 = float(np.mean(sorted(f[1] for f in field)[:3]))
            races.append({**common, "top3_time_s": top3, "horse_day": k >= 0})
            for horse_id, time, style, weight, draw in field:
                runs.append(
                    {
                        **common,
                        "horse_id": horse_id,
                        "finish_time_s": time,
                        "style": style,
                        "weight_kg": weight,
                        "draw": draw,
                        "in_runs": k >= 0 and rid != R7_ID,
                    }
                )
    runs, races = pd.DataFrame(runs), pd.DataFrame(races)
    for frame in (runs, races):
        for col in ("race_utc", "result_available_utc"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
    # its own generator, so the planted times are the world's as before
    erng = np.random.default_rng(EARLY_SEED)
    early_level = {f"syn-h{h:03d}": float(v) for h, v in enumerate(erng.uniform(0.1, 0.9, N_REG))}
    early = np.empty(len(runs))
    for i, horse_id in enumerate(runs["horse_id"]):
        if horse_id in early_level:
            value = min(max(early_level[horse_id] + erng.normal(0.0, 0.05), 0.0), 1.0)
            early[i] = math.nan if erng.random() < EARLY_NULL else value
        else:
            early[i] = SHIFTER_EARLY if horse_id == SHIFTER else TWIN_EARLY
    runs["early_pos_mean3"] = early
    planted = {f"syn-h{h:03d}": float(theta[h]) for h in range(N_REG)}
    base_style = {f"syn-h{h:03d}": styles[h] for h in range(N_REG)}
    return runs, races, planted, base_style, early_level


def jst_day(frame):
    return frame["race_utc"].dt.tz_convert("Asia/Tokyo").dt.date


def fit_races():
    races = _world()[1]
    return races[~races["horse_day"]][list(RACE_COLUMNS)].reset_index(drop=True)


def observed_races(r7_slower=0.0):
    races = _world()[1]
    obs = races[races["horse_day"]][list(RACE_COLUMNS)].reset_index(drop=True)
    obs.loc[obs["race_id"] == R7_ID, "top3_time_s"] += r7_slower
    return obs


@lru_cache(maxsize=2)
def speed_model(r7_slower=0.0):
    spec = SpeedSpec(par_keys=PAR_KEYS, variant_keys=VARIANT_KEYS, same_day_variant=True, t_df=None)
    return SpeedModel(spec).fit(fit_races()).observe(observed_races(r7_slower))


# Frames the shared speed model is fitted on again, in place: every par moves.
REFIT_FRAMES = {
    "slower_by_half_a_second": lambda r: r.assign(top3_time_s=r["top3_time_s"] + 0.5),
    "first_six_days": lambda r: r[jst_day(r) <= FIT_DAYS[5]].reset_index(drop=True),
}


def of_day(frame, day):
    return (jst_day(frame) == day).to_numpy()


def test_the_speed_models_fit_generation_counts_its_fits_not_its_observations():
    # version moves with every fit and every observation kept (the baselines' cache reads it);
    # fit_generation moves with every fit alone, the same frame fitted again included, and never
    # with an observation: an observation is never taken for a refit.
    spec = SpeedSpec(par_keys=PAR_KEYS, variant_keys=VARIANT_KEYS, same_day_variant=True, t_df=None)
    races = observed_races()
    model = SpeedModel(spec)
    frames = {"world": lambda r: r, **REFIT_FRAMES, "world_again": lambda r: r}
    gen = version = None
    for name, make in frames.items():
        assert model.fit(make(fit_races())) is model
        if gen is not None:
            assert model.fit_generation > gen, name
            assert model.version > version, name
        gen, version = model.fit_generation, model.version
        for day in H_DAYS[:3]:
            assert model.observe(races[of_day(races, day)]) is model
            assert model.version > version, (name, day)
            assert model.fit_generation == gen, (name, day)
            version = model.version


# The pace term: one cell (TOK turf 1600 m) at exactly 96.0 s plus each day's variant, the
# variants symmetric so the par is 96.0; the card day has an injected variant prior of +0.4 s.
PACE_DAYS = tuple(date(2025, 3, 1) + timedelta(days=k) for k in range(8))
PACE_V = (0.5, -0.5, 0.3, -0.3, 0.2, -0.2, 0.1, -0.1)
PACE_CARD_DAY = date(2025, 3, 20)


def flat_races():
    rows = []
    for day, v in zip(PACE_DAYS, PACE_V, strict=True):
        for i, (hh, mm) in enumerate(((1, 5), (2, 15)), start=1):
            post = at(day, hh, mm)
            rows.append(
                {
                    "race_id": f"syn-pace-{day:%Y%m%d}-{i:02d}",
                    "race_utc": post,
                    "track": "TOK",
                    "surface": "turf",
                    "distance": 1600,
                    "top3_time_s": 96.0 + v,
                    "result_available_utc": post + RESULT_DELAY,
                }
            )
    frame = pd.DataFrame(rows)
    for col in ("race_utc", "result_available_utc"):
        frame[col] = pd.to_datetime(frame[col], utc=True)
    return frame


def test_expected_top3_time_adds_the_pace_term():
    spec = SpeedSpec(par_keys=PAR_KEYS, variant_keys=VARIANT_KEYS, same_day_variant=True, t_df=None)

    def prior(race_date, track, surface):
        return 0.4, 0.2

    model = SpeedModel(spec, variant_prior=prior).fit(flat_races())
    race = {
        "race_id": "syn-pace-card-01",
        "race_utc": at(PACE_CARD_DAY, 2, 0),
        "track": "TOK",
        "surface": "turf",
        "distance": 1600,
    }
    t = at(PACE_CARD_DAY, 0, 30)
    par = model.par(track="TOK", surface="turf", distance=1600)
    assert par == pytest.approx(96.0, abs=0.05)
    assert model.variant(PACE_CARD_DAY, "TOK", "turf", at_utc=t) == pytest.approx((0.4, 0.2))
    default = model.expected_top3_time(race, at_utc=t)
    assert default == pytest.approx(par + 0.4, abs=1e-9)  # #96's value, unchanged
    assert model.expected_top3_time(race, at_utc=t, pace_s=0.0) == default
    # par 96.0 + variant 0.4 + pace 0.3
    assert model.expected_top3_time(race, at_utc=t, pace_s=0.3) == pytest.approx(96.7, abs=0.05)
    for pace in (-0.8, 0.3, 1.25):
        got = model.expected_top3_time(race, at_utc=t, pace_s=pace)
        assert got == pytest.approx(default + pace, abs=1e-9), pace
    # On an observed day the pace term adds to the variant at t as well (TD's R6, before and
    # after the day's first results).
    world = speed_model()
    r6 = {"race_id": R6_ID, "race_utc": at(TD, 4, 0), "track": "TOK", "surface": "turf"}
    r6["distance"] = 1600
    for when in ((0, 30), (3, 59)):
        t_td = at(TD, *when)
        plain = world.expected_top3_time(r6, at_utc=t_td)
        got = world.expected_top3_time(r6, at_utc=t_td, pace_s=-0.5)
        assert got == pytest.approx(plain - 0.5, abs=1e-9), when
    assert world.expected_top3_time(r6, at_utc=at(TD, 3, 59)) != pytest.approx(
        world.expected_top3_time(r6, at_utc=at(TD, 0, 30)), abs=1e-6
    )  # the day's results did move the variant between the two times
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            model.expected_top3_time(race, at_utc=t, pace_s=bad)


# ---------------------------------------------------------------------------------------------
# The second world: pace by the field's mean early position, horse runs on a fit day
# ---------------------------------------------------------------------------------------------

# The owner on #97 (2026-11-26): pace_r is the field's mean early position from earlier races
# (#129's early_pos_mean3, Q2 (c)), and a fit day's in-sample variant is used only once that
# (day, group) is fully resulted before t (Q3 (b)).
#
# One par per (surface, distance), shared by every track, the variant per (track, surface): a TOK
# and a KYO race of the same distance share a par but not a variant. The speed model's top-3 times
# are planted directly, par + variant + N(0, 0.15^2), apart from the runners. 7 fit days, then 12
# horse days whose race-level results the speed model observes, then GOING_DAY, the speed model's
# last fit day. HorseSpeed's global terms are fitted on the horse days' runs; GOING_DAY's runs are
# observed. (The world is drawn with GOING_DAY in the eighth place, so its random draws are those
# of the draft that had GOING_DAY before the horse days.)
#
# Regulars (horse days only): theta ~ N(0.8, 1.2^2), style drawn afresh each run and apart from the
# early positions, so the field's front-runner share carries no pace. A race's runners have
# early_pos_mean3 around a race level drawn from U(0.15, 0.85) (null on a tenth), and the race's
# pace is the mean of its non-null values; each run is planted as
#     par + variant + theta + PACE_SLOPE[style] * (field mean - 0.5) + 0.15 s/kg * (kg - 56)
#     + noise.
# One race (DEBUT) has no early position at all (planted pace effect 0).
#
# GOING_DAY is planted 2.0 s slow at every track. Five sets of five special horses, the same five
# thetas and styles, 56 kg, early_pos_mean3 0.5 in a field of their own (so the same pace in every
# special race), one noise-free run each:
# - F_j in GOING_DAY's TOK R1 (01:05, published 01:15): par + 2.0 + theta_j. TOK's R3 is in at
#   02:25 and its R2 held until 03:00: the TOK group's three races are all resulted at 03:00.
# - G_j in GOING_DAY's KYO R1, at the same off and publication: par + 2.0 + theta_j. KYO's R3 has
#   no top-3 time in the speed model's frame and is never published, so the KYO group is never
#   fully resulted. (Untimed: a timed race never published would leave predict no safe t. Its
#   random draw is kept, so the world's other draws are as before.)
# - P_j in GOING_DAY's NAK R1, at the same off and publication: par + 2.0 + theta_j. NAK's R1 and
#   R2 have top-3 times, both in by 01:50; its R3 has none in the speed model's frame and is
#   published at 04:00, so the NAK group is fully resulted at 04:00, not at 01:50.
# - U_j in GOING_DAY's HAN R1, as P_j, but HAN's R3, untimed, is never published: never fully
#   resulted.
# - O_j in O_DAY's TOK R4 (05:00), a horse day planted at exactly 0: par + theta_j. Its baseline
#   reads the day's three TOK results before it, as F's in-sample variant reads GOING_DAY's three:
#   the same evidence on the variant, without the going.
# NAK's and HAN's timed races are planted at exactly par + 2.0, from no random draw. The speed
# model's fit cutoff, the latest publication among its fit frame's timed races, is TOK's R2 on
# GOING_DAY (03:00): predict refuses every t at or before it, when TOK is fully resulted too.
W2_PAR_KEYS = ("surface", "distance")
NAK, HAN = ("NAK", "turf"), ("HAN", "turf")


# A fit day of six groups, each a track's turf 1600 m races on COMPLETION_DAY, beside the flat
# TOK frame above (one par, turf 1600 m, shared by every track): each race's (publication (hh, mm)
# or None, whether it has a top-3 time), and the instant (hh, mm) the (day, group) is fully
# resulted at (None: never).
COMPLETION_DAY = date(2025, 4, 5)
COMPLETION_POSTS = ((1, 5), (1, 40), (2, 15))
COMPLETION_CASES = (
    ("TOK", (((1, 15), True), ((1, 50), True), ((4, 0), False)), (4, 0)),  # untimed, in last
    ("KYO", (((1, 15), True), ((1, 50), True), (None, False)), None),  # untimed, never in
    ("NAK", (((1, 15), True), ((1, 30), False), ((2, 25), True)), (2, 25)),  # untimed, in earlier
    ("HAN", (((1, 15), True), ((1, 50), True), ((2, 25), True)), (2, 25)),  # every race timed
    ("SAP", (((1, 15), True), (None, True)), None),  # a timed race never in
    ("CHU", (((5, 0), False), ((1, 50), True)), (5, 0)),  # the first race untimed, in last
)
COMPLETION_GOING = {"TOK": 0.6, "KYO": -0.4, "NAK": 0.3, "HAN": 0.8, "SAP": -0.2, "CHU": 0.5}


def completion_races():
    rows = []
    for track, plan, _ in COMPLETION_CASES:
        for i, (pub, timed) in enumerate(plan, start=1):
            rows.append(
                {
                    "race_id": f"syn-done-{track}-{i:02d}",
                    "race_utc": at(COMPLETION_DAY, *COMPLETION_POSTS[i - 1]),
                    "track": track,
                    "surface": "turf",
                    "distance": 1600,
                    "top3_time_s": 96.0 + COMPLETION_GOING[track] + 0.1 * i if timed else math.nan,
                    "result_available_utc": None if pub is None else at(COMPLETION_DAY, *pub),
                }
            )
    probe = pd.DataFrame(rows)
    for col in ("race_utc", "result_available_utc"):
        probe[col] = pd.to_datetime(probe[col], utc=True)
    return pd.concat([flat_races(), probe], ignore_index=True)


@pytest.mark.parametrize("t_df", [None, 5.0], ids=["normal", "student_t5"])
def test_a_fit_day_is_fully_resulted_once_its_untimed_races_are_too(t_df):
    # SpeedModel.fit on the frame with the untimed rows and without them: the same pars, scales
    # and in-sample variants (estimated from the timed races alone), but the instant a (day,
    # group) is fully resulted is the latest publication over all its races, timed or not.
    spec = SpeedSpec(
        par_keys=W2_PAR_KEYS, variant_keys=VARIANT_KEYS, same_day_variant=True, t_df=t_df
    )
    races = completion_races()
    model = SpeedModel(spec).fit(races)
    timed = SpeedModel(spec).fit(races[races["top3_time_s"].notna()].reset_index(drop=True))
    cell = {"surface": "turf", "distance": 1600}
    assert model.par(**cell) == pytest.approx(timed.par(**cell), abs=1e-12)
    assert (model.sigma, model.tau) == pytest.approx((timed.sigma, timed.tau), abs=1e-12)
    for track, _, done in COMPLETION_CASES:
        got = model.in_sample_variant(COMPLETION_DAY, track, "turf")
        ref = timed.in_sample_variant(COMPLETION_DAY, track, "turf")
        assert got is not None and ref is not None, track
        assert got[:2] == pytest.approx(ref[:2], abs=1e-12), track
        if done is None:
            assert got[2] is None, track
        else:
            assert got[2] == pd.Timestamp(at(COMPLETION_DAY, *done)), track
