"""Synthetic level-1 inputs and first-principles references for test_lineage_export.py (#752).

Nothing here calls the code under test (`studies.lineage.lineage_export`, `write_export`). The
reference u and se_u of a lineage member on an outer fold are #92's `models.ability.AbilityModel`
(library code on main) fitted on the fold's training rows as the study's level 1 fits it: top-3
Plackett-Luce at the fold's discounts (1, w2, w3), the fold's rating pair and the lineage
feature as features, the entities `studies.ability.fit_entities` keeps under the study's sire
rule; a fold whose training rows have the feature 0 throughout takes the base member's u and
se_u (the spec's empty_feature rule). The folds are D9's quarters (`core.eval.folds.walk_forward`
on config/folds.yaml with min_train 1). Finishing orders are Plackett-Luce draws on planted
utilities (ability_synth's Gumbel sampler). Every RNG is seeded.
"""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import numpy as np
import pandas as pd
from ability_synth import pl_positions

from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.countries.japan.models.ability import AbilityModel
from horsetrack.countries.japan.studies import ability as c2_ability

FIRST_DAY = date(2023, 7, 1)
LAST_DAY = date(2024, 12, 31)
OUTER_FROM = date(2024, 1, 1)  # the outer (out-of-fold) quarters: 2024-Q1 to 2024-Q4
RUNNERS = 8
RACES_PER_DAY = 2
SIRE_RULE = {"sire_id": 50}  # the study's MIN_SIRES: this fixture's 8 sires never reach it
PAIR_A, PAIR_B = (0.01, 1.0), (0.04, 2.5)  # (drift_var_per_day, scale) of the rating grid
# Per outer fold: (rating pair, w2, w3); each fold differs from the last in pair or discounts.
PICKS = (
    (PAIR_A, 0.5, 0.25),
    (PAIR_B, 1.0, 1.0),
    (PAIR_A, 0.0, 0.0),
    (PAIR_B, 0.5, 0.25),
)
# The lineage variants: two with the feature on every thin runner, one whose feature is 0 on
# every run before LATE_FROM, so the first two outer folds train on a zero feature.
DENSE_A, DENSE_B, LATE = "lineage_t0.1_d0", "lineage_t0.3_d0.25", "lineage_t0.1_d0.25"
VARIANT_KEYS = (DENSE_A, DENSE_B, LATE)
LATE_FROM = date(2024, 5, 1)


def label(fold: Fold) -> str:
    """A fold's label in the meld's and the exports' terms: its test quarter's start."""
    return fold.test_start.isoformat()


@dataclasses.dataclass
class Inputs:
    level1: pd.DataFrame  # race_id, horse_id, race_date, finish_pos, the entities
    features: dict[str, np.ndarray]  # variant key -> the lineage feature per level1 row
    members: dict[tuple, pd.Series]  # rating pair -> the rating member per level1 row
    outer: list[Fold]
    selection: list[dict]
    base_u: np.ndarray  # the base member's u on the outer test rows, NaN elsewhere
    base_se: np.ndarray


def race_days() -> list[date]:
    out, day = [], FIRST_DAY
    while day <= LAST_DAY:
        out.append(day)
        day += timedelta(days=4)
    return out


def quarters(level1: pd.DataFrame) -> list[Fold]:
    scheme = dataclasses.replace(load_country_scheme("japan"), min_train=1)
    return walk_forward(level1["race_date"], scheme=scheme)


def make_inputs(seed: int = 752, horses: int = 140) -> Inputs:
    """A level-1 frame of RACES_PER_DAY races of RUNNERS a race day, every fourth day from
    FIRST_DAY, on a non-default index; each horse with a jockey, a trainer and a sire; finishing
    orders (about 3% unplaced) drawn on planted horse, jockey and rating utilities plus the
    feature; two rating pairs; three lineage features; and the base member's u and se_u on the
    outer folds' test rows."""
    rng = np.random.default_rng(seed)
    own = rng.normal(0.0, 0.6, horses)
    jockey_fx = rng.normal(0.0, 0.4, 12)
    trainer_fx = rng.normal(0.0, 0.3, 10)
    sire = rng.integers(0, 8, horses)
    rows = []
    for day in race_days():
        field_pool = rng.permutation(horses)[: RACES_PER_DAY * RUNNERS]
        for race in range(RACES_PER_DAY):
            field = field_pool[race * RUNNERS : (race + 1) * RUNNERS]
            for h in field:
                rows.append(
                    {
                        "race_id": f"jra:{day:%Y%m%d}r{race}",
                        "horse_id": f"h{h:03d}",
                        "race_date": pd.Timestamp(day),
                        "jockey_key": f"j{int(rng.integers(12)):02d}",
                        "trainer_key": f"t{h % 10:02d}",
                        "sire_id": f"s{sire[h]}",
                        "_own": own[h],
                    }
                )
    level1 = pd.DataFrame(rows)
    n = len(level1)
    jk = level1["jockey_key"].str[1:].astype(int).to_numpy()
    tk = level1["trainer_key"].str[1:].astype(int).to_numpy()
    skill = level1.pop("_own").to_numpy() + jockey_fx[jk] + trainer_fx[tk]
    rating_a = 0.8 * skill + rng.normal(0.0, 0.5, n)
    rating_b = 0.6 * skill + rng.normal(0.0, 0.7, n)
    thin = rng.random(n) < 0.6
    dense_a = np.where(thin, rng.normal(0.0, 0.5, n), 0.0)
    dense_b = np.where(thin, 0.7 * dense_a + rng.normal(0.0, 0.4, n), 0.0)
    late = np.where(
        thin & (level1["race_date"] >= pd.Timestamp(LATE_FROM)).to_numpy(),
        rng.normal(0.0, 0.5, n),
        0.0,
    )
    codes = pd.factorize(level1["race_id"])[0]
    pos = pl_positions(rng, skill + 0.4 * dense_a + 0.3 * late, codes).astype(float)
    pos[rng.random(n) < 0.03] = np.nan
    level1["finish_pos"] = pos
    level1.index = pd.Index(np.arange(n) * 3 + 11)  # not 0..n-1

    outer = [f for f in quarters(level1) if f.test_start >= OUTER_FROM]
    assert [label(f) for f in outer] == ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]
    selection = [
        {"fold": label(f), "drift_var_per_day": pair[0], "scale": pair[1]}
        | {"pooled w2": w2, "pooled w3": w3}
        for f, (pair, w2, w3) in zip(outer, PICKS, strict=True)
    ]
    base_u = np.full(n, np.nan)
    base_se = np.full(n, np.nan)
    for f in outer:
        base_u[f.test_idx] = 0.9 * skill[f.test_idx] + rng.normal(0.0, 0.3, len(f.test_idx))
        base_se[f.test_idx] = rng.uniform(0.2, 0.6, len(f.test_idx))
    return Inputs(
        level1=level1,
        features={DENSE_A: dense_a, DENSE_B: dense_b, LATE: late},
        members={
            PAIR_A: pd.Series(rating_a, index=level1.index),
            PAIR_B: pd.Series(rating_b, index=level1.index),
        },
        outer=outer,
        selection=selection,
        base_u=base_u,
        base_se=base_se,
    )


def with_places_reversed(inputs: Inputs, rows: np.ndarray) -> Inputs:
    """inputs with every placing at the positions `rows` reversed within its race (place p ->
    RUNNERS + 1 - p); an unplaced run stays unplaced."""
    level1 = inputs.level1.copy()
    col = level1.columns.get_loc("finish_pos")
    level1.iloc[rows, col] = RUNNERS + 1 - inputs.level1["finish_pos"].to_numpy()[rows]
    return dataclasses.replace(inputs, level1=level1)


def reference(inputs: Inputs, key: str) -> tuple[np.ndarray, np.ndarray]:
    """A lineage variant's u and se_u on the outer folds' test rows (NaN elsewhere): per fold,
    AbilityModel(k=3, discounts=(1, w2, w3), the fit's entities, features [rating, lineage])
    fitted on the fold's training rows and predicting its test rows, or the base member's u and
    se_u where the fold's training rows have the feature 0 throughout."""
    level1, feature = inputs.level1, inputs.features[key]
    n = len(level1)
    u, se = np.full(n, np.nan), np.full(n, np.nan)
    numeric = c2_ability.numeric_frame(level1, columns=()).assign(lineage=feature)
    for fold, pick in zip(inputs.outer, inputs.selection, strict=True):
        if not np.any(feature[fold.train_idx] != 0):
            u[fold.test_idx] = inputs.base_u[fold.test_idx]
            se[fold.test_idx] = inputs.base_se[fold.test_idx]
            continue
        pair = (pick["drift_var_per_day"], pick["scale"])
        data = numeric.assign(rating=inputs.members[pair].to_numpy())
        train = data.iloc[fold.train_idx]
        model = AbilityModel(
            k=3,
            discounts=(1.0, pick["pooled w2"], pick["pooled w3"]),
            entity_cols=c2_ability.fit_entities(train, SIRE_RULE),
            features=["rating", "lineage"],
        ).fit(train)
        out = model.predict(data.iloc[fold.test_idx])
        u[fold.test_idx] = out["u"].to_numpy()
        se[fold.test_idx] = out["se_u"].to_numpy()
    return u, se
