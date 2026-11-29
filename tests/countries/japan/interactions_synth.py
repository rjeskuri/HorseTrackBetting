"""Synthetic races for test_interactions.py (#93, epic #73).

Nothing here calls the code under test (`models.interactions`). The expected values are the
planted effects; finishing orders are drawn by Plackett-Luce on the planted utility (the Gumbel
sampler of ability_synth.py). Every RNG is seeded. The designs' sizes were set so that the
reference estimator (#92's `AbilityModel` with the cell as one more entity column) meets the
tolerances by a wide margin over many seeds; that reference is not used by any test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ability_synth import centred, field, labels, pl_positions

from horsetrack.core.eval.folds import Fold

FIRST_POST = pd.Timestamp("2024-01-06 01:00", tz="UTC")
RACES_PER_DAY = 24
X_COEF = 0.7
VENUES = ("tokyo", "nakayama", "kyoto", "hanshin")
DISTANCES = np.array([1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 3000, 3200, 3400])


def race_times(codes: np.ndarray) -> pd.DatetimeIndex:
    """One tz-aware UTC post time per row: race c runs on day c // RACES_PER_DAY at slot
    c % RACES_PER_DAY, 30 minutes apart, so race codes are in time order."""
    codes = np.asarray(codes)
    days = pd.to_timedelta(codes // RACES_PER_DAY, unit="D")
    slots = pd.to_timedelta((codes % RACES_PER_DAY) * 30, unit="min")
    return FIRST_POST + days + slots


def after(frame: pd.DataFrame, days: int = 7) -> pd.Timestamp:
    """A post time `days` after frame's last race, for probe races."""
    return pd.Timestamp(frame["race_utc"].max()) + pd.Timedelta(days=days)


# ---------------------------------------------------------------------------------------------
# Trainer x track as a variance component (planted tau)
# ---------------------------------------------------------------------------------------------

# 12 trainers x 4 venues = 48 cells; 9,000 races of 6 to 8 runners, about 1,300 runs per cell
# (about 1,000 in the first 7,000 races, the training window). u = X_COEF * x1 + the trainer's
# main effect (sd TRAINER_SD) + the trainer x venue cell effect.
TT_TRAINERS = 12
TT_RACES = 9000
TT_TRAIN_RACES = 7000
TRAINER_SD = 0.3


def doubly_centred(rng: np.random.Generator, rows: int, cols: int, tau: float) -> np.ndarray:
    """Cell effects with mean 0 in every row and column, scaled so that their sample variance on
    (rows - 1) * (cols - 1) degrees of freedom is exactly tau^2 (all 0 at tau = 0). Row means
    would be a trainer main effect and column means a venue constant, which cancels within a
    race, so the planted tau is the spread the data can identify."""
    if tau == 0:
        return np.zeros((rows, cols))
    g = rng.normal(size=(rows, cols))
    g = g - g.mean(axis=0, keepdims=True)
    g = g - g.mean(axis=1, keepdims=True)
    return g * tau / np.sqrt((g * g).sum() / ((rows - 1) * (cols - 1)))


def trainer_track_frame(seed: int, tau: float) -> tuple[pd.DataFrame, np.ndarray]:
    """(frame, race codes): race_id, race_utc, horse_id, finish_pos, x1, trainer_id, venue."""
    rng = np.random.default_rng(seed)
    codes = field(rng, TT_RACES, sizes=(6, 8))
    n = len(codes)
    venue = rng.integers(0, len(VENUES), size=TT_RACES)[codes]
    trainer = rng.integers(0, TT_TRAINERS, size=n)
    main = centred(rng.normal(0.0, TRAINER_SD, size=TT_TRAINERS))
    cells = doubly_centred(rng, TT_TRAINERS, len(VENUES), tau)
    x1 = rng.normal(size=n)
    u = X_COEF * x1 + main[trainer] + cells[trainer, venue]
    pos = pl_positions(rng, u, codes)
    frame = pd.DataFrame(
        {
            "race_id": labels(codes),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:06d}" for i in range(n)], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "trainer_id": np.array([f"t:{i:02d}" for i in trainer], dtype=object),
            "venue": np.array(VENUES, dtype=object)[venue],
        }
    )
    return frame, codes


# ---------------------------------------------------------------------------------------------
# Structured distance aptitude (planted optimum)
# ---------------------------------------------------------------------------------------------

# 900 races of 8 runners: 3 of the 6 focal horses and 5 of the 50 field horses. Each focal horse
# has a peaked aptitude -KAPPA * ((d - optimum) / 1000 m)^2 (about 450 runs over the 12
# distances); the field horses have none. Every horse has a level (sd 0.3). Surface and venue
# are drawn per race and carry no planted effect.
OPTIMA = {"h:f0": 1200, "h:f1": 1200, "h:f2": 2000, "h:f3": 2000, "h:f4": 3000, "h:f5": 3000}
FIELD_HORSES = tuple(f"h:n{i:02d}" for i in range(50))
KAPPA = 2.0
APT_RACES = 900
FOCAL_PER_RACE = 3
FIELD_PER_RACE = 5


def aptitude_frame(seed: int) -> pd.DataFrame:
    """race_id, race_utc, horse_id, finish_pos, x1, distance_m, surface, venue."""
    rng = np.random.default_rng(seed)
    ids = np.array([*OPTIMA, *FIELD_HORSES], dtype=object)
    n_focal = len(OPTIMA)
    picks = [
        np.r_[
            rng.choice(n_focal, FOCAL_PER_RACE, replace=False),
            n_focal + rng.choice(len(FIELD_HORSES), FIELD_PER_RACE, replace=False),
        ]
        for _ in range(APT_RACES)
    ]
    horse = np.concatenate(picks)
    codes = np.repeat(np.arange(APT_RACES), FOCAL_PER_RACE + FIELD_PER_RACE)
    distance = rng.choice(DISTANCES, size=APT_RACES)[codes]
    surface = rng.choice(np.array(["turf", "dirt"], dtype=object), size=APT_RACES)[codes]
    venue = rng.choice(np.array(VENUES, dtype=object), size=APT_RACES)[codes]
    level = rng.normal(0.0, 0.3, size=len(ids))
    optimum = np.array([OPTIMA.get(h, 0) for h in ids], dtype=float)[horse]
    focal = horse < n_focal
    aptitude = np.where(focal, -KAPPA * ((distance - optimum) / 1000.0) ** 2, 0.0)
    x1 = rng.normal(size=len(codes))
    u = X_COEF * x1 + level[horse] + aptitude
    pos = pl_positions(rng, u, codes)
    return pd.DataFrame(
        {
            "race_id": labels(codes, prefix="jra:a"),
            "race_utc": race_times(codes),
            "horse_id": ids[horse],
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "distance_m": distance.astype(np.int64),
            "surface": surface,
            "venue": venue,
        }
    )


# ---------------------------------------------------------------------------------------------
# One-factor trainer x track term (east/west, E36)
# ---------------------------------------------------------------------------------------------

# Venues: tokyo and nakayama east (+1), kyoto and hanshin west (-1). Trainers by role: four east
# (+1), four west (-1), two neutral (0), and two sparse ones, one east and one west, that run at
# tokyo and kyoto only. The planted cell effect is EW_EFFECT * s_trainer * s_venue (rank one).
# 3,000 races of 6 to 8 runners. Trainer ids are opaque: the role is not in the id.
EW_EFFECT = 0.4
VENUE_SIGN = {"tokyo": 1, "nakayama": 1, "kyoto": -1, "hanshin": -1}
EW_ROLES = {
    "e1": 1,
    "e2": 1,
    "e3": 1,
    "e4": 1,
    "w1": -1,
    "w2": -1,
    "w3": -1,
    "w4": -1,
    "n1": 0,
    "n2": 0,
    "se": 1,
    "sw": -1,
}
SPARSE_ROLES = ("se", "sw")
SPARSE_VENUES = ("tokyo", "kyoto")
EW_RACES = 3000


def east_west_frame(seed: int) -> tuple[pd.DataFrame, dict[str, str]]:
    """(frame, trainer id by role): race_id, race_utc, horse_id, finish_pos, x1, trainer_id,
    venue."""
    rng = np.random.default_rng(seed)
    roles = list(EW_ROLES)
    perm = rng.permutation(len(roles))
    trainer_of = {role: f"t:{perm[i]:02d}" for i, role in enumerate(roles)}
    codes = field(rng, EW_RACES, sizes=(6, 8))
    n = len(codes)
    venue = np.array(VENUES, dtype=object)[rng.integers(0, len(VENUES), size=EW_RACES)][codes]
    regular = np.array([i for i, r in enumerate(roles) if r not in SPARSE_ROLES])
    everyone = np.arange(len(roles))
    open_to_all = np.isin(venue, SPARSE_VENUES)
    role = np.where(
        open_to_all,
        everyone[rng.integers(0, len(everyone), size=n)],
        regular[rng.integers(0, len(regular), size=n)],
    )
    sign = np.array([EW_ROLES[r] for r in roles], dtype=float)
    main = centred(rng.normal(0.0, 0.2, size=len(roles)))
    venue_sign = np.array([VENUE_SIGN[v] for v in venue], dtype=float)
    x1 = rng.normal(size=n)
    u = X_COEF * x1 + main[role] + EW_EFFECT * sign[role] * venue_sign
    pos = pl_positions(rng, u, codes)
    ids = np.array([trainer_of[r] for r in roles], dtype=object)
    frame = pd.DataFrame(
        {
            "race_id": labels(codes, prefix="jra:e"),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:06d}" for i in range(n)], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "trainer_id": ids[role],
            "venue": venue,
        }
    )
    return frame, trainer_of


# ---------------------------------------------------------------------------------------------
# Every block kind on one card (horse x jockey cells of 1 to 10 runs)
# ---------------------------------------------------------------------------------------------

# 400 races of 8 runners from 60 horses and 12 jockeys (distinct within a race); each horse keeps
# one of 6 trainers (horse % 6). Planted: x1, a horse level, a trainer main effect, trainer x
# venue cells (sd 0.2), a per-horse distance slope (sd 0.3); no horse x jockey effect (E35's
# negative control).
MIX_RACES = 400
MIX_TRAIN_RACES = 350


def mixed_frame(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """(frame, race codes): race_id, race_utc, horse_id, finish_pos, x1, jockey_id, trainer_id,
    venue, distance_m, surface."""
    rng = np.random.default_rng(seed)
    runners = 8
    codes = np.repeat(np.arange(MIX_RACES), runners)
    horse = np.concatenate([rng.choice(60, runners, replace=False) for _ in range(MIX_RACES)])
    jockey = np.concatenate([rng.choice(12, runners, replace=False) for _ in range(MIX_RACES)])
    trainer = horse % 6
    venue_idx = rng.integers(0, len(VENUES), size=MIX_RACES)[codes]
    distance = rng.choice(DISTANCES, size=MIX_RACES)[codes]
    surface = rng.choice(np.array(["turf", "dirt"], dtype=object), size=MIX_RACES)[codes]
    level = rng.normal(0.0, 0.3, size=60)
    slope = rng.normal(0.0, 0.3, size=60)
    t_main = centred(rng.normal(0.0, 0.2, size=6))
    cells = rng.normal(0.0, 0.2, size=(6, len(VENUES)))
    x1 = rng.normal(size=len(codes))
    z = (distance - 2000.0) / 700.0
    u = X_COEF * x1 + level[horse] + slope[horse] * z + t_main[trainer] + cells[trainer, venue_idx]
    pos = pl_positions(rng, u, codes)
    frame = pd.DataFrame(
        {
            "race_id": labels(codes, prefix="jra:m"),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:02d}" for i in horse], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "jockey_id": np.array([f"j:{i:02d}" for i in jockey], dtype=object),
            "trainer_id": np.array([f"t:{i}" for i in trainer], dtype=object),
            "venue": np.array(VENUES, dtype=object)[venue_idx],
            "distance_m": distance.astype(np.int64),
            "surface": surface,
        }
    )
    return frame, codes


# ---------------------------------------------------------------------------------------------
# Aliasing: horse x trainer when every horse keeps one trainer
# ---------------------------------------------------------------------------------------------

# 50 races of 8 runners; race r runs horses (8r .. 8r + 7) mod 40, so each of the 40 horses runs
# 10 times. A horse's home trainer is horse % 6; with trainer_change its last 5 runs are for
# (home + 1) % 6. Jockeys are drawn per race (8, distinct), or with jockey_constant each horse
# keeps jockey horse % 8 (distinct within a race too). Venue, distance and surface are drawn per
# race.
ALIAS_RACES = 50


def alias_frame(seed: int, *, trainer_change: bool, jockey_constant: bool = False) -> pd.DataFrame:
    """race_id, race_utc, horse_id, finish_pos, x1, jockey_id, trainer_id, venue, distance_m,
    surface."""
    rng = np.random.default_rng(seed)
    runners = 8
    codes = np.repeat(np.arange(ALIAS_RACES), runners)
    horse = (runners * codes + np.tile(np.arange(runners), ALIAS_RACES)) % 40
    run = pd.Series(horse).groupby(horse).cumcount().to_numpy()
    home = horse % 6
    trainer = np.where(trainer_change & (run >= 5), (home + 1) % 6, home)
    if jockey_constant:
        jockey = horse % 8
    else:
        jockey = np.concatenate([rng.permutation(runners) for _ in range(ALIAS_RACES)])
    venue = np.array(VENUES, dtype=object)[rng.integers(0, len(VENUES), size=ALIAS_RACES)]
    distance = rng.choice(DISTANCES, size=ALIAS_RACES)
    surface = rng.choice(np.array(["turf", "dirt"], dtype=object), size=ALIAS_RACES)
    x1 = rng.normal(size=len(codes))
    pos = pl_positions(rng, X_COEF * x1, codes)
    return pd.DataFrame(
        {
            "race_id": labels(codes, prefix="jra:x"),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:02d}" for i in horse], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "jockey_id": np.array([f"j:{i}" for i in jockey], dtype=object),
            "trainer_id": np.array([f"t:{i}" for i in trainer], dtype=object),
            "venue": venue[codes],
            "distance_m": distance[codes].astype(np.int64),
            "surface": surface[codes],
        }
    )


# ---------------------------------------------------------------------------------------------
# Horse x jockey cells (the block-Jacobi path) and trainer x venue cells with few runs (a weakly
# identified variance), #570
# ---------------------------------------------------------------------------------------------

HJ_HORSES = 30
HJ_JOCKEYS = 6


def horse_jockey_frame(
    seed: int, tau: float, races: int, *, level_sd: float = 0.0, horses: int = HJ_HORSES
) -> pd.DataFrame:
    """race_id, race_utc, horse_id, jockey_id, finish_pos, x1: races of 6 to 8 distinct horses of
    `horses` (30 by default), each with one of 6 jockeys drawn per run. u = X_COEF * x1 + a
    planted N(0, tau^2) effect for each of the horses x 6 horse x jockey cells + (with
    level_sd > 0) a planted N(0, level_sd^2) level for each horse; no jockey main effect. So the
    cell block's tau, and the horse entity's sd, are the ones planted. A horse level next to its
    own horse x jockey cells is the shape of #92's ability model with horse_id among its
    entities, which is what the horse-level blocks take at store scale."""
    rng = np.random.default_rng(seed)
    codes = field(rng, races, sizes=(6, 8))
    n = len(codes)
    horse = np.concatenate([rng.choice(horses, size=s, replace=False) for s in np.bincount(codes)])
    jockey = rng.integers(0, HJ_JOCKEYS, size=n)
    cells = rng.normal(0.0, tau, size=(horses, HJ_JOCKEYS))
    level = rng.normal(0.0, level_sd, size=horses) if level_sd > 0 else np.zeros(horses)
    x1 = rng.normal(size=n)
    pos = pl_positions(rng, X_COEF * x1 + level[horse] + cells[horse, jockey], codes)
    return pd.DataFrame(
        {
            "race_id": labels(codes),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:03d}" for i in horse], dtype=object),
            "jockey_id": np.array([f"j:{i}" for i in jockey], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
        }
    )


def few_run_cells_frame(seed: int, tau: float, races: int) -> pd.DataFrame:
    """race_id, race_utc, horse_id, trainer_id, venue, finish_pos, x1: races of 6 to 8 runners of
    12 trainers at 4 venues, a planted N(0, tau^2) effect on each of the 48 trainer x venue
    cells and no trainer main effect. With a few dozen races a cell has about 10 runs or fewer,
    so the cell variance (and the trainer's) is weakly identified."""
    rng = np.random.default_rng(seed)
    codes = field(rng, races, sizes=(6, 8))
    n = len(codes)
    venue = rng.integers(0, len(VENUES), size=races)[codes]
    trainer = rng.integers(0, TT_TRAINERS, size=n)
    cells = rng.normal(0.0, tau, size=(TT_TRAINERS, len(VENUES)))
    x1 = rng.normal(size=n)
    pos = pl_positions(rng, X_COEF * x1 + cells[trainer, venue], codes)
    return pd.DataFrame(
        {
            "race_id": labels(codes),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:06d}" for i in range(n)], dtype=object),
            "trainer_id": np.array([f"t:{i:02d}" for i in trainer], dtype=object),
            "venue": np.array(VENUES, dtype=object)[venue],
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
        }
    )


# ---------------------------------------------------------------------------------------------
# Trainer sequences for the transfer step
# ---------------------------------------------------------------------------------------------


def sequence_frame(sequences: dict[str, str], seed: int) -> tuple[pd.DataFrame, dict]:
    """One row per run: horse key -> its trainers run by run as letters ("AAABBB"). Runs are 14
    days apart, each horse offset by its own minutes so horses interleave; race ids are opaque
    and not in time order; rows are shuffled on index labels that are not positions. Returns
    (frame, {(horse key, run number from 0): index label})."""
    rng = np.random.default_rng(seed)
    rows = []
    for h, (key, letters) in enumerate(sequences.items()):
        for k, letter in enumerate(letters):
            when = FIRST_POST + pd.Timedelta(days=14 * k) + pd.Timedelta(minutes=7 * h)
            rows.append((key, k, f"h:{h:04d}", f"t:{letter}", when))
    frame = pd.DataFrame(rows, columns=["key", "run", "horse_id", "trainer_id", "race_utc"])
    frame["race_id"] = [f"jra:q{c:06d}" for c in rng.permutation(len(frame))]
    frame.index = pd.Index(70_000 + rng.permutation(len(frame)), name="row")
    frame = frame.iloc[rng.permutation(len(frame))]
    labelled = zip(frame.index, frame["key"], frame["run"], strict=True)
    where = {(key, run): label for label, key, run in labelled}
    return frame.drop(columns=["key", "run"]), where


# ---------------------------------------------------------------------------------------------
# The horse_aptitude member's shape: two horse-level blocks over dense jockey and trainer
# entities, horses that keep their trainer, east/west stabling, #570
# ---------------------------------------------------------------------------------------------

HA_HORSES = 60
HA_TRAINERS = 6
HA_JOCKEYS = 10
HA_RACES = 1000
HA_CROSSOVER = 0.25  # the weight of a horse's off-region runs against its home-region runs
HA_TRAINER_KEPT = 0.9  # a horse's runs for its home trainer (horse % 6)


def horse_aptitude_frame(seed: int, races: int = HA_RACES) -> pd.DataFrame:
    """race_id, race_utc, horse_id, jockey_id, trainer_id, finish_pos, x1, venue, distance_m,
    surface: `races` races of 8 of 60 horses, each at one of 4 venues (tokyo and nakayama east,
    kyoto and hanshin west). A horse is stabled east or west (half each) and its trainer, one of
    6 (3 east, 3 west), is its home trainer (horse % 6) in 90% of its runs; a horse is drawn for
    a race with weight 1 in its own region's venues and 0.25 in the other region's (a 20 to 30%
    crossover). Planted: x1, a jockey and a trainer main effect, a horse level (sd 0.3, the
    structured block's a_h), a per-horse distance slope (sd 0.3) and a per-horse east/west
    effect (sd 0.2, rank one). The two horse-level blocks of the real member then confound the
    trainer entity (the trainer is nearly the horse's stable) and each other (both carry the
    horse's level)."""
    rng = np.random.default_rng(seed)
    runners = 8
    codes = np.repeat(np.arange(races), runners)
    venue_idx = rng.integers(0, len(VENUES), size=races)
    east_venue = np.array([VENUE_SIGN[v] > 0 for v in VENUES])[venue_idx]
    stable_east = (np.arange(HA_HORSES) % HA_TRAINERS) < HA_TRAINERS // 2
    horse = np.empty(races * runners, dtype=np.int64)
    for r in range(races):
        weight = np.where(stable_east == east_venue[r], 1.0, HA_CROSSOVER)
        horse[r * runners : (r + 1) * runners] = rng.choice(
            HA_HORSES, runners, replace=False, p=weight / weight.sum()
        )
    home = horse % HA_TRAINERS
    kept = rng.random(len(horse)) < HA_TRAINER_KEPT
    trainer = np.where(kept, home, rng.integers(0, HA_TRAINERS, size=len(horse)))
    jockey = rng.integers(0, HA_JOCKEYS, size=len(horse))
    venue = venue_idx[codes]
    distance = rng.choice(DISTANCES, size=races)[codes]
    surface = rng.choice(np.array(["turf", "dirt"], dtype=object), size=races)[codes]
    sign = np.array([VENUE_SIGN[v] for v in VENUES], dtype=float)[venue]
    level = rng.normal(0.0, 0.3, size=HA_HORSES)
    slope = rng.normal(0.0, 0.3, size=HA_HORSES)
    ew = rng.normal(0.0, 0.2, size=HA_HORSES)
    t_main = centred(rng.normal(0.0, 0.3, size=HA_TRAINERS))
    j_main = centred(rng.normal(0.0, 0.2, size=HA_JOCKEYS))
    x1 = rng.normal(size=len(codes))
    z = (distance - 2000.0) / 700.0
    u = (
        X_COEF * x1
        + t_main[trainer]
        + j_main[jockey]
        + level[horse]
        + slope[horse] * z
        + ew[horse] * sign
    )
    pos = pl_positions(rng, u, codes)
    return pd.DataFrame(
        {
            "race_id": labels(codes, prefix="jra:k"),
            "race_utc": race_times(codes),
            "horse_id": np.array([f"h:{i:02d}" for i in horse], dtype=object),
            "jockey_id": np.array([f"j:{i:02d}" for i in jockey], dtype=object),
            "trainer_id": np.array([f"t:{i}" for i in trainer], dtype=object),
            "finish_pos": pos.astype(np.int64),
            "x1": x1,
            "venue": np.array(VENUES, dtype=object)[venue],
            "distance_m": distance.astype(np.int64),
            "surface": surface,
        }
    )


# ---------------------------------------------------------------------------------------------
# The study's level-1 frame and outer folds (#571: the all-blocks member out of fold)
# ---------------------------------------------------------------------------------------------

# mixed_frame's card under the study's column names (`studies.interactions._numeric`'s inputs):
# jockey_key, trainer_key, race_date, debut and debut_flag (a horse's first run in the frame),
# and transfer. Every third horse moves to the next trainer from its MOVE_AT-th run on and stays,
# so with the study's STABLE_RUNS = 2 its transfer step is on from run MOVE_AT + 1 (by hand: the
# new trainer has had it for two consecutive runs there). x1 stands in for #91's rating. Three
# outer folds of three race days each test days 8-10, 11-13 and 14-16; each trains on every
# earlier day. Days 0-7 are in no fold's test rows.
MOVE_AT = 25
# #93's single-block members (studies.interactions.MEMBERS at e8ac3b6) and, by hand from them
# and #571, the content of the member that fits every block together: each block as (cols, kind)
# and the extra features. Horse x trainer is not a block (aliased with the horse, #93).
SINGLE_BLOCK_MEMBERS = (
    "base",
    "horse_x_jockey",
    "trainer_x_track",
    "horse_aptitude",
    "trainer_debut",
    "transfer_step",
)
ALL_BLOCKS_CONTENT = (
    {
        (("horse_id", "jockey_key"), "variance_component"),
        (("trainer_key", "venue"), "variance_component"),
        (("trainer_key", "venue"), "low_rank"),
        (("horse_id", "distance_m", "surface"), "structured"),
        (("horse_id", "venue"), "low_rank"),
        (("trainer_key", "debut_flag"), "variance_component"),
    },
    {"debut", "transfer"},
)
STUDY_FOLD_DAYS = ((8, 10), (11, 13), (14, 16))
STUDY_PAIR = (1e-4, 1.0)  # the (drift_var_per_day, scale) every fold's pick names


def study_frame(seed: int) -> pd.DataFrame:
    """race_id, race_date, race_utc, horse_id, finish_pos, x1, jockey_key, trainer_key, venue,
    distance_m, surface, debut, debut_flag, transfer; in race order on a RangeIndex."""
    frame, _ = mixed_frame(seed)
    run = frame.groupby("horse_id").cumcount().to_numpy()
    number = frame["horse_id"].str[2:].astype(int).to_numpy()
    trainer = number % 6
    movers = number % 3 == 0
    trainer = np.where(movers & (run >= MOVE_AT), (trainer + 1) % 6, trainer)
    frame = frame.rename(columns={"jockey_id": "jockey_key"}).drop(columns="trainer_id")
    frame["trainer_key"] = np.array([f"t:{i}" for i in trainer], dtype=object)
    frame["finish_pos"] = frame["finish_pos"].astype(float)
    frame["distance_m"] = frame["distance_m"].astype(float)
    frame["race_date"] = frame["race_utc"].dt.tz_convert(None).dt.normalize()
    frame["debut"] = (run == 0).astype(float)
    frame["debut_flag"] = pd.Series(np.where(run == 0, "debut", None), dtype=object)
    frame["transfer"] = (movers & (run >= MOVE_AT + 1)).astype(float)
    return frame.reset_index(drop=True)


def study_folds(frame: pd.DataFrame):
    """STUDY_FOLD_DAYS as `core.eval.folds.Fold`s, positions into frame."""
    first = pd.Timestamp(frame["race_date"].min())
    day = ((frame["race_date"] - first) // pd.Timedelta(days=1)).to_numpy()
    folds = []
    for lo, hi in STUDY_FOLD_DAYS:
        folds.append(
            Fold(
                train_idx=np.flatnonzero(day < lo),
                test_idx=np.flatnonzero((day >= lo) & (day <= hi)),
                train_end=(first + pd.Timedelta(days=lo - 1)).date(),
                test_start=(first + pd.Timedelta(days=lo)).date(),
                test_end=(first + pd.Timedelta(days=hi)).date(),
            )
        )
    return folds


def member_content(members: dict, name: str) -> tuple[set, set]:
    """A study member's blocks as {(cols, kind)} and its extra features as a set, from a
    MEMBERS-shaped mapping (member -> (blocks, extra features))."""
    blocks, features = members[name]
    return {(tuple(b.cols), b.kind) for b in blocks}, set(features)


def all_blocks_member(members: dict) -> str:
    """The one member of `members` whose content is ALL_BLOCKS_CONTENT, found by its content,
    never its name; #93's single-block members stay as they were."""
    assert set(SINGLE_BLOCK_MEMBERS) <= set(members), sorted(members)
    found = [m for m in members if member_content(members, m) == ALL_BLOCKS_CONTENT]
    assert len(found) == 1, f"no single member fits every #93 block together: {sorted(members)}"
    assert found[0] not in SINGLE_BLOCK_MEMBERS, found
    return found[0]
