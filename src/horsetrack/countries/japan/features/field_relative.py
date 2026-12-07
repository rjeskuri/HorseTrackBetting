"""The concept `field_relative` (#1277; docs/feature-spec.md 2.8): each runner's main figures
against its field, and the race facts crossed with a runner trait.

The inputs are read from the store's built concepts at the same decision time (the store files
`<store>/<concept>/<decision>/<YYYY>.parquet`, only the input columns), never re-derived: `figure`
= form `last1_figure`, `figure_decayed` = form `form_figure_decayed`, `finish_pct` = form
`form_finish_pct_decayed` (lower is better), `idm` = jrdb `jrdb_kyi_idm`, `total_index` = jrdb
`jrdb_kyi_total_index`, `jockey_ae` and `trainer_ae` = connections (`INPUTS`). The race facts come
from the frame's `card` block (`race_class`, `weight_type`, `actual_wt_kg`, `is_scratched`).

A race's holders of an input are its runners not scratched in the card whose input value is present
at the decision. Per input `<s>`:

- `field_rank_<s>`: the holder's rank among the holders, 1 the best (the highest; the lowest for
  finish_pct), ties averaged, divided by the number of holders (in (0, 1], the best smallest).
- `field_gap_<s>`: the absolute distance to the best holder's value (0 for the best).
- `field_z_<s>`: (value - the holders' mean) / the holders' population sd (ddof 0), in the input's
  own sign; NaN `structurally_undefined` with one holder or when every holder has the same value.

A runner whose input is missing has the three NaN with the input's own reason (`build_failure`
when the input store has no row for it); a scratched runner has them NaN `structurally_undefined`
and never enters another runner's rank, gap, z or count.

Crossings (race facts only crossed with a runner trait, spec 1.1 "Race-wide flags"):

- `class_x_figure_decayed`: form.CLASS_LEVELS[race_class] * form_figure_decayed.
- `handicap_x_carried_weight`: actual_wt_kg in a handicap (weight_type "handicap"), else 0.0.
- `field_size_x_figure_rank`: the race's runners not scratched * `field_rank_figure_decayed`.

A scratched runner's crossings are NaN `structurally_undefined`; a card fact missing is
`not_published` (`not_yet_available` while the card is not yet known). Every value is a float64.
No live builder: the live row needs the input concepts' live rows first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from horsetrack.countries.japan.features import connections, form, jrdb, pedigree
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import KEYS, add_input

NAME = "field_relative"
# short name -> (input concept, input feature, higher is better)
INPUTS = {
    "figure": ("form", "last1_figure", True),
    "figure_decayed": ("form", "form_figure_decayed", True),
    "finish_pct": ("form", "form_finish_pct_decayed", False),
    "idm": ("jrdb", "jrdb_kyi_idm", True),
    "total_index": ("jrdb", "jrdb_kyi_total_index", True),
    "jockey_ae": ("connections", "jockey_ae", True),
    "trainer_ae": ("connections", "trainer_ae", True),
}
HANDICAP = "handicap"  # the card's weight_type of a handicap (config/race_types.yaml)
CARD_COLUMNS = [
    "race_class", "weight_type", "actual_wt_kg", "is_scratched", "card_avail_utc", "has_card",
]  # fmt: skip
U, NP = Reason.STRUCTURALLY_UNDEFINED, Reason.NOT_PUBLISHED
NY, BF = Reason.NOT_YET_AVAILABLE, Reason.BUILD_FAILURE

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_STORE = (
    "the input concept's store file at the same decision time (its own availability rule); the "
    "card's is_scratched (races and runners rule: 00:00 JST of race_date) marks who never enters "
    "the field"
)
_CARD = (
    "card (races and runners rule: 00:00 JST of race_date) counts only where card_avail_utc is at "
    "or before the decision time, else not_yet_available"
)
_ERA = "inherits the input's era (its own coverage and era note); a within-race scale, era-free"
_ERA_CARD = "card facts printed in every era of the frame"
_HOLDERS = (
    "over the race's holders (runners not scratched in the card whose {input} is present at the "
    "decision)"
)


def _input_name(short: str) -> str:
    concept, name, _ = INPUTS[short]
    return f"features:{concept}/{name}"


def _source_reasons() -> dict[str, frozenset[Reason]]:
    """Each input's own declared reasons."""
    declared = {f.name: f for c in (form, jrdb, connections) for f in c.CONCEPT.features}
    return {short: declared[name].reasons for short, (_, name, _) in INPUTS.items()}


_SOURCE_REASONS = _source_reasons()


def _feature(
    name: str,
    formula: str,
    inputs: tuple[str, ...],
    reasons: frozenset[Reason],
    *,
    availability: str = _STORE,
    transform: str = "none",
    era_note: str = _ERA,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=availability,
        reasons=reasons,
        transform=transform,
        era_note=era_note,
    )


def _declarations() -> tuple[Feature, ...]:
    features = []
    for short, (concept, name, higher) in INPUTS.items():
        inputs = ("frame:spine", "frame:card", _input_name(short))
        reasons = _SOURCE_REASONS[short] | {U, BF}
        holders = _HOLDERS.format(input=f"{concept}.{name}")
        best = "highest" if higher else "lowest"
        missing = (
            "; the input missing: its own reason (build_failure without an input row); a scratched "
            "runner structurally_undefined"
        )
        features += [
            _feature(
                f"field_rank_{short}",
                f"the runner's rank of {name} {holders}, 1 the {best}, ties averaged, divided by "
                f"the number of holders{missing}",
                inputs,
                reasons,
                transform="rank / holders, in (0, 1]",
            ),
            _feature(
                f"field_gap_{short}",
                f"|the best ({best}) holder's {name} - the runner's| {holders}{missing}",
                inputs,
                reasons,
            ),
            _feature(
                f"field_z_{short}",
                f"({name} - the holders' mean) / the holders' population sd (ddof 0) {holders}, "
                f"in the input's own sign; structurally_undefined with one holder or every holder "
                f"equal{missing}",
                inputs,
                reasons,
                transform="within-race z",
            ),
        ]
    fd = _input_name("figure_decayed")
    features += [
        _feature(
            "class_x_figure_decayed",
            "form.CLASS_LEVELS[card race_class] (DEBUT = MAIDEN 0, C1 1, C2 2, C3 3, L = OP 4, "
            "G3 5, G2 6, G1 7) * form_figure_decayed; the figure missing: its reason; a null or "
            "unlisted race_class not_published; a scratched runner structurally_undefined",
            ("frame:spine", "frame:card", fd),
            _SOURCE_REASONS["figure_decayed"] | {U, NP, NY, BF},
            availability=f"{_STORE}; {_CARD}",
            transform="product (class level x figure)",
        ),
        _feature(
            "handicap_x_carried_weight",
            f"the card's actual_wt_kg when its weight_type is {HANDICAP!r}, else 0.0; a null "
            "weight_type (or a handicap without a carried weight) not_published; a scratched "
            "runner structurally_undefined",
            ("frame:spine", "frame:card"),
            frozenset({U, NP, NY}),
            availability=_CARD,
            transform="product (handicap flag x kg)",
            era_note=_ERA_CARD,
        ),
        _feature(
            "field_size_x_figure_rank",
            "the race's runners not scratched in the card * field_rank_figure_decayed; NaN with "
            "that rank's reason",
            ("frame:spine", "frame:card", fd),
            _SOURCE_REASONS["figure_decayed"] | {U, BF},
            transform="product (field size x rank)",
        ),
    ]
    return tuple(features)


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _read_inputs(keys: pd.DataFrame, decision: str, years: set[int]) -> pd.DataFrame:
    """Per input feature its value and `__reason`, aligned to `keys`: each input concept's store
    files of `years` at `decision`, only the keys and its input columns; a row missing from the
    store gets a null value and reason (build_failure downstream)."""
    out = keys.copy()
    for concept in dict.fromkeys(c for c, _, _ in INPUTS.values()):
        names = [n for c, n, _ in INPUTS.values() if c == concept]
        columns = [*KEYS, *(c for n in names for c in (n, n + REASON_SUFFIX))]
        tables = []
        for year in sorted(years):
            path = store_dir() / concept / decision / f"{year}.parquet"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing: `horsetrack japan features build --concept {concept} "
                    f"--decision {decision} --year {year}`"
                )
            add_input(path)
            tables.append(pq.read_table(path, columns=columns).to_pandas())
        found = pd.concat(tables, ignore_index=True).astype({k: str for k in KEYS})
        out = out.merge(found.drop_duplicates(list(KEYS)), on=list(KEYS), how="left")
    return out


def _field(
    value: np.ndarray, why: np.ndarray, scratched: np.ndarray, race: np.ndarray, higher: bool
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Rank, gap and z of `value` within each race over its holders, with their reasons."""
    holder = ~scratched & ~np.isnan(value)
    held = pd.Series(np.where(holder, value, np.nan))
    group = held.groupby(race)
    count = group.transform("count").to_numpy(dtype=float)
    rank = group.rank(method="average", ascending=not higher).to_numpy(dtype=float) / count
    top, low = group.transform("max").to_numpy(float), group.transform("min").to_numpy(float)
    gap = np.abs((top if higher else low) - held.to_numpy(float))
    mean = group.transform("mean").to_numpy(float)
    deviation = pd.Series((held.to_numpy(float) - mean) ** 2)
    sd = np.sqrt(deviation.groupby(race).transform("mean").to_numpy(float))
    flat = holder & ((count < 2) | (top == low))  # z undefined: one holder, or all equal
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(holder & ~flat, (held.to_numpy(float) - mean) / sd, np.nan)
    base = np.where(scratched, U.value, np.where(np.isnan(value), why, None)).astype(object)
    z_why = np.where(flat, U.value, base).astype(object)
    return {"rank": (rank, base), "gap": (gap, base), "z": (z, z_why)}


def build(rows: pd.DataFrame, decision: str) -> pd.DataFrame:
    """The field-relative features of `rows` (keys, race_date, post_utc) at `decision`."""
    rows = rows.reset_index(drop=True)
    n = len(rows)
    keys = rows.loc[:, list(KEYS)].astype(str)
    if n == 0:
        empty = {c: [] for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)}
        return pd.DataFrame({"race_id": [], "horse_id": [], **empty})
    at, _ = pedigree._decision_ns(rows, decision)
    years = form._year_of(keys["race_id"].to_numpy())
    card = form._block_rows("card", CARD_COLUMNS, keys, years, required=True)
    present = form._num(card["has_card"]) == 1
    late = present & (form._utc_ns(card["card_avail_utc"]) > at)
    scratched = present & card["is_scratched"].astype("boolean").fillna(False).to_numpy(bool)
    race = keys["race_id"].to_numpy()
    inputs = _read_inputs(keys, decision, years)
    values: dict[str, np.ndarray] = {}
    reasons: dict[str, np.ndarray] = {}

    for short, (_, name, higher) in INPUTS.items():
        value = form._num(inputs[name])
        stated = inputs[name + REASON_SUFFIX].astype(object).to_numpy()
        why = np.where(pd.isna(stated), BF.value, stated).astype(object)
        for kind, (v, w) in _field(value, why, scratched, race, higher).items():
            values[f"field_{kind}_{short}"], reasons[f"field_{kind}_{short}"] = v, w

    def first_reason(*cases: tuple[np.ndarray, Reason]) -> np.ndarray:
        return pedigree._first_reason(n, *cases)

    # class x the decayed figure
    figure = form._num(inputs["form_figure_decayed"])
    figure_why = reasons["field_rank_figure_decayed"]
    level = form._num(card["race_class"].astype(object).map(form.CLASS_LEVELS))
    known = present & ~late
    why = first_reason((scratched, U), (~present, NP), (late, NY))
    why = np.where(pd.isna(why) & np.isnan(figure), figure_why, why)
    why = np.where(pd.isna(why), first_reason((np.isnan(level), NP)), why)
    values["class_x_figure_decayed"] = np.where(known & ~scratched, level * figure, np.nan)
    reasons["class_x_figure_decayed"] = why

    # handicap x the carried weight
    weight_type = card["weight_type"].astype(object).to_numpy()
    typed = pd.notna(weight_type)
    handicap = typed & (weight_type == HANDICAP)
    kg = form._num(card["actual_wt_kg"])
    values["handicap_x_carried_weight"] = np.where(
        known & ~scratched & typed, np.where(handicap, kg, 0.0), np.nan
    )
    reasons["handicap_x_carried_weight"] = first_reason(
        (scratched, U), (~present, NP), (late, NY), (~typed, NP), (handicap & np.isnan(kg), NP)
    )

    # field size x the decayed figure's rank
    size = pd.Series(~scratched).groupby(race).transform("sum").to_numpy(float)
    values["field_size_x_figure_rank"] = size * values["field_rank_figure_decayed"]
    reasons["field_size_x_figure_rank"] = figure_why

    names = [f.name for f in FEATURES]
    return pd.DataFrame(
        {
            "race_id": keys["race_id"],
            "horse_id": keys["horse_id"],
            **pedigree._out_columns({k: values[k] for k in names}, {k: reasons[k] for k in names}),
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    del year  # the inputs' store files are those of the spine rows' years
    return build(spine, decision)


CONCEPT = Concept(name=NAME, features=FEATURES, history=history, fill=Fill.FOLD_MEAN)
