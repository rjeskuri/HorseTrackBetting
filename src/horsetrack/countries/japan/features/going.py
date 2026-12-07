"""The concept `going` (#1276; docs/feature-spec.md 2.5 "Going and weather", the going and the day
of year; rules 1.1 to 1.5): the announced going crossed with the horse's and its sire's going
record, and the day of year crossed with age and sex. The weather features are #1283's.

No race-level column (owner, 2026-12-07): a race-level term cancels in the within-race model, so
the going and the day of year enter only as products with a runner trait. The race terms:

- `going_off`: 1 when the current race's going (`card_going.going`) is in the off group of
  `pedigree.GOING_GROUPS` (GOOD TO YIELDING, SOFT, HEAVY), 0 for GOOD; it counts only where its
  `card_going_avail_utc` is at or before the decision time d, post_utc minus 3 or 10 minutes
  (00:00 JST of the race day without a post time). `not_published` without a published going
  (`has_card_going` 0, a null or unknown going), `not_yet_available` while its stamp is after d.
- the day of year: theta = 2 pi (day of year of race_date - 1) / (days in its year), `doy_sin` =
  sin theta and `doy_cos` = cos theta, so 31 December and 1 January are neighbours. Never missing.

The runner traits:

- `horse_going_ae`, `horse_going_starts` (stored: the record is selected by the announced going, so
  it is already the going x horse crossing): the current race's cell is (surface, going group), the
  surface from `card` and the going as above (each once its stamp is at or before d). S = the
  horse's own non-scratched JRA starts known at d (runs.avail_utc at or before d, so never a race of
  its own day; holdout days dropped in the scan) whose runs row is in the cell. A start weighs w =
  0.5 ** (days before the row's race date / HALF_LIFE_DAYS); Yp = sum w*win and Ep = sum w*q over
  S's priced starts (q as in `pedigree`); m_win = the weighted win rate of every JRA start in the
  cell known at d. `horse_going_ae` = (Yp + K m_win) / (Ep + K m_win), K = PRIOR_STARTS, 1.0
  without a priced start in S; `horse_going_starts` = the count of S (an unpriced start counts here,
  never in A/E). Missing: the going's reason, then `not_published` / `not_yet_available` for the
  card's surface, then `history_absent` for an unset horse_id.
- `sire_ae` (`pedigree`: the sire's record in the cell surface x distance band x going group) and
  `age_months`, `sex_female`, `sex_gelding` (`attributes`): the neighbour's value and reason for
  the row at d, reused and never rebuilt nor stored again. The history builder reads them from the
  neighbours' store files of the year and decision (built first; a missing file or row is an
  error naming the build), the live builder from the neighbours' live builders on the same card.

The features (float64): `horse_going_ae`, `horse_going_starts` and the products PRODUCTS (race term
x trait). A product is NaN when a factor is, with the race term's reason when the race term is
missing, else the trait's; each declares its race term's reasons and its trait's.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from horsetrack.countries.japan.features import attributes, form, pedigree
from horsetrack.countries.japan.features.read import read_rows
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import KEYS, add_input

NAME = "going"
HALF_LIFE_DAYS = 365.0  # the horse's going record: a start weighs 0.5 ** (days before / this)
PRIOR_STARTS = 20.0  # K: the record's shrinkage prior, in weighted starts
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
GROUPS = tuple(sorted(set(pedigree.GOING_GROUPS.values())))  # ("good", "off")
OFF = "off"
A, NP, NY = Reason.HISTORY_ABSENT, Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE
TRAITS = {
    pedigree.NAME: ("sire_ae",),
    attributes.NAME: ("age_months", "sex_female", "sex_gelding"),
}
PRODUCTS = {
    "going_off_x_horse_going_ae": ("going_off", "horse_going_ae"),
    "going_off_x_sire_ae": ("going_off", "sire_ae"),
    **{
        f"doy_{f}_x_{trait}": (f"doy_{f}", trait)
        for f in ("sin", "cos")
        for trait in TRAITS[attributes.NAME]
    },
}

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_DECISION = (
    "the decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a post "
    "time)"
)
_GOING_KNOWN = (
    f"card_going (the races gate, post_utc - 60 min) counts only where card_going_avail_utc is at "
    f"or before {_DECISION}, else not_yet_available"
)
_GOING_ERA = "card_going from 2003 (the frame's), the going a publication proxy (post_utc - 60 min)"
_RECORD_IN = ("frame:spine", "frame:runs", "frame:card", "frame:card_going")
_TERMS = {
    # name: (formula, reasons, inputs, availability, era note)
    "going_off": (
        "going_off = 1 when the current race's card_going.going is in the off group of "
        "pedigree.GOING_GROUPS (GOOD TO YIELDING, SOFT, HEAVY), 0 for GOOD; not_published without "
        "a published going (has_card_going 0, a null or unknown going), not_yet_available while "
        "its stamp is after the decision time",
        frozenset({NP, NY}),
        ("frame:spine", "frame:card_going"),
        _GOING_KNOWN,
        _GOING_ERA,
    ),
    **{
        f"doy_{f}": (
            f"doy_{f} = {f} theta, theta = 2 pi (day of year of race_date - 1) / (days in its "
            "year): cyclic, 31 December next to 1 January; never missing",
            frozenset(),
            ("frame:spine",),
            "race_date is known at any t",
            "none: the calendar",
        )
        for f in ("sin", "cos")
    },
}


def _feature(
    name: str,
    formula: str,
    reasons: frozenset[Reason],
    *,
    inputs: tuple[str, ...],
    availability: str,
    transform: str,
    era_note: str,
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


def _record() -> tuple[Feature, ...]:
    cell = (
        "S = the horse's own non-scratched JRA starts (jurisdiction jra) known at the decision "
        "time whose runs row has the current race's surface (card) and going group "
        "(card_going.going in pedigree.GOING_GROUPS)"
    )
    missing = (
        "the going's reason (not_published without a published or known going, not_yet_available "
        "while card_going_avail_utc is after the decision time), then not_published without the "
        "card's surface, not_yet_available while card_avail_utc is after it, then history_absent "
        "for an unset horse_id"
    )
    common = {
        "inputs": _RECORD_IN,
        "availability": (
            "runs: a start counts once its avail_utc (00:00 JST of the day after its race_date) is "
            f"at or before {_DECISION}, so never a race of the row's own day; holdout days' runs "
            f"are dropped in the scan; {_GOING_KNOWN}; card (00:00 JST of race_date) likewise"
        ),
        "era_note": (
            f"runs hold JRA starts with their surface and going from 1954; {_GOING_ERA}; the "
            "record decays, so its era is the horse's own recent career"
        ),
    }
    return (
        _feature(
            "horse_going_ae",
            f"(Yp + K m_win) / (Ep + K m_win) over {cell}; Yp = sum w*win and Ep = sum w*q over "
            "S's priced starts, q = (1/win_odds) / the sum of 1/win_odds over the race's priced "
            f"runners; w = 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS), "
            f"K = {PRIOR_STARTS:g} (PRIOR_STARTS), m_win the weighted win rate of every JRA start "
            "in the cell known at the decision time; 1.0 without a priced start in S (a true "
            f"debut too); {missing}",
            frozenset({A, NP, NY}),
            transform="none: a ratio around 1 (ln in the model step where tested)",
            **common,
        ),
        _feature(
            "horse_going_starts",
            f"the number of starts in {cell}, priced or not (the record's exposure; 0 for a true "
            f"debut); {missing}",
            frozenset({A, NP, NY}),
            transform="none: a raw count (log1p in the model step where tested)",
            **common,
        ),
    )


def _products(own: dict[str, Feature]) -> tuple[Feature, ...]:
    neighbours = {f.name: f for f in (*pedigree.FEATURES, *attributes.FEATURES)}
    out = []
    for name, (term, trait) in PRODUCTS.items():
        formula, reasons, inputs, availability, era = _TERMS[term]
        if trait in own:
            source, what, trait_in = own[trait], f"this concept's {trait}", own[trait].inputs
            when = f"as {trait}"
        else:
            source = neighbours[trait]
            what = f"{source.concept}'s {trait}, its value and reason for the row at d"
            trait_in = (f"features:{source.concept}/{trait}",)
            when = (
                f"{source.availability} (the history builder reads the {source.concept} store "
                "built first, the live builder runs its live builder on the same card)"
            )
        out.append(
            _feature(
                name,
                f"{term} x {trait}: {formula}; the trait is {what}; NaN when a factor is, with "
                f"the {term} reason when it is missing, else the trait's",
                reasons | source.reasons,
                inputs=tuple(dict.fromkeys((*inputs, *trait_in))),
                availability=f"{term}: {availability}; {trait}: {when}",
                transform=f"none: the product of {term} and {trait}, never a race-level column",
                era_note=f"{era}; {trait}: {source.era_note}",
            )
        )
    return tuple(out)


def _declarations() -> tuple[Feature, ...]:
    record = _record()
    return (*record, *_products({f.name: f for f in record}))


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _cells(surface: object, going: object, surfaces: list) -> np.ndarray:
    """The (surface, going group) cell code of each pair: -1 where one is missing or unknown."""
    code = pd.Categorical(pd.Series(np.asarray(surface, dtype=object)), categories=surfaces)
    code = code.codes.astype(np.int64)
    group = (
        pd.Series(np.asarray(going, dtype=object))
        .map(pedigree.GOING_GROUPS)
        .map({g: k for k, g in enumerate(GROUPS)})
        .to_numpy(dtype=float, na_value=np.nan)
    )
    ok = (code >= 0) & np.isfinite(group)
    return np.where(ok, code * len(GROUPS) + np.nan_to_num(group), -1).astype(np.int64)


def _theta(race_date: pd.Series) -> np.ndarray:
    """2 pi (day of year - 1) / (days in the year) of each race date."""
    day = pd.to_datetime(race_date.reset_index(drop=True))
    days = np.where(day.dt.is_leap_year, 366.0, 365.0)
    return 2 * np.pi * (day.dt.day_of_year.to_numpy(dtype=float) - 1) / days


def build(rows: pd.DataFrame, decision: str, last_year: int, traits: pd.DataFrame) -> pd.DataFrame:
    """The going features of `rows` (keys, race_date, post_utc) at `decision`, with `traits` (the
    neighbours' values and reasons of TRAITS, aligned to `rows`)."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the going rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    traits = traits.reset_index(drop=True)
    n = len(rows)
    horse_ids = rows["horse_id"].astype(str)
    names = [f.name for f in FEATURES]
    if n == 0:
        empty = {c: [] for name in names for c in (name, name + REASON_SUFFIX)}
        return pd.DataFrame({"race_id": [], "horse_id": [], **empty})
    at, today = pedigree._decision_ns(rows, decision)
    unset = pedigree._unset(horse_ids)
    years = form._year_of(rows["race_id"].to_numpy())

    def current(block: str, columns: list[str]) -> pd.DataFrame:
        return form._block_rows(block, columns, rows, years, required=True)

    card = current("card", ["surface", "card_avail_utc", "has_card"])
    going = current("card_going", ["going", "card_going_avail_utc", "has_card_going"])

    # the race terms: the announced going at d, the day of year
    has_going = (form._num(going["has_card_going"]) == 1) & going["going"].notna().to_numpy()
    going_late = has_going & (form._utc_ns(going["card_going_avail_utc"]) > at)
    group = going["going"].astype(object).map(pedigree.GOING_GROUPS).to_numpy(dtype=object)
    grouped = pd.notna(group)
    term_why = pedigree._first_reason(n, (~has_going, NP), (going_late, NY), (~grouped, NP))
    terms = {"going_off": (np.where(pd.isna(term_why), group == OFF, np.nan), term_why)}
    theta, none = _theta(rows["race_date"]), np.full(n, None, dtype=object)
    terms["doy_sin"], terms["doy_cos"] = (np.sin(theta), none), (np.cos(theta), none)

    # the horse's record in the current race's cell (surface, going group)
    has_card = (form._num(card["has_card"]) == 1) & card["surface"].notna().to_numpy()
    card_late = has_card & (form._utc_ns(card["card_avail_utc"]) > at)
    record_why = pedigree._first_reason(
        n,
        (~has_going, NP),
        (going_late, NY),
        (~grouped, NP),
        (~has_card, NP),
        (card_late, NY),
        (unset, A),
    )
    runs = pedigree._read_runs(last_year, ("surface", "going"))
    starts = runs.frame.loc[runs.frame["jurisdiction"] == "jra"].reset_index(drop=True)
    surfaces = sorted(
        set(starts["surface"].dropna().astype(str)) | set(card["surface"].dropna().astype(str))
    )
    cell_s = _cells(starts["surface"], starts["going"], surfaces)
    cell_r = _cells(card["surface"], going["going"], surfaces)
    cell_r = np.where(pd.isna(record_why), cell_r, -1)
    n_cells = len(surfaces) * len(GROUPS)
    h_s, avail = starts["horse"].to_numpy(), starts["avail"].to_numpy()
    h_r = np.where(unset, -1, runs.horses.get_indexer(horse_ids))
    w = pedigree._weights(starts["day"].to_numpy(), HALF_LIFE_DAYS)
    q = starts["q"].to_numpy()
    priced = np.isfinite(q)
    win = starts["win"].to_numpy()
    values = np.column_stack([w, w * win, w * win * priced, w * np.where(priced, q, 0.0)])
    _, population = pedigree._Prefix(cell_s, avail, values).at(cell_r, at)
    count, own = pedigree._Prefix(pedigree._combine(h_s, cell_s, n_cells), avail, values).at(
        pedigree._combine(h_r, cell_r, n_cells), at
    )
    k, scale = PRIOR_STARTS, pedigree._scale(today, HALF_LIFE_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_win = population[:, 1] / population[:, 0]
        ae = (own[:, 2] * scale + k * m_win) / (own[:, 3] * scale + k * m_win)
    ae = np.where(np.isnan(ae) & (own[:, 3] == 0), 1.0, ae)  # no priced start: the prior, 1.0
    known = pd.isna(record_why)
    out_values = {
        "horse_going_ae": np.where(known, ae, np.nan),
        "horse_going_starts": np.where(known, count, np.nan).astype(float),
    }
    out_reasons = {"horse_going_ae": record_why, "horse_going_starts": record_why}

    # the products: race term x runner trait
    trait = {"horse_going_ae": (out_values["horse_going_ae"], record_why)}
    for concept_names in TRAITS.values():
        for name in concept_names:
            why = traits[name + REASON_SUFFIX].astype(object).to_numpy()
            trait[name] = (form._num(traits[name]), np.where(pd.isna(why), None, why))
    for name, (term_name, trait_name) in PRODUCTS.items():
        (t, t_why), (x, x_why) = terms[term_name], trait[trait_name]
        out_values[name] = np.asarray(t, dtype=float) * x
        out_reasons[name] = np.where(pd.isna(t_why), x_why, t_why)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse_ids,
            **pedigree._out_columns(
                {k: out_values[k] for k in names}, {k: out_reasons[k] for k in names}
            ),
        }
    )


def _traits(rows: pd.DataFrame, found: dict[str, pd.DataFrame], where: str) -> pd.DataFrame:
    """The neighbours' TRAITS values and reasons aligned to `rows`; a row a neighbour lacks is a
    ValueError naming its build (`where`)."""
    keys = rows.loc[:, list(KEYS)].astype(str).reset_index(drop=True)
    out = keys
    for concept, names in TRAITS.items():
        columns = [c for name in names for c in (name, name + REASON_SUFFIX)]
        frame = found[concept].loc[:, [*KEYS, *columns]].astype({k: str for k in KEYS})
        frame = frame.assign(**{f"_{concept}": True})
        out = out.merge(frame, on=list(KEYS), how="left", validate="one_to_one")
        lacking = int(out[f"_{concept}"].isna().sum())
        if lacking:
            raise ValueError(
                f"the {concept} rows lack {lacking} of the {len(keys)} going rows: build "
                f"`horsetrack japan features build --concept {concept} {where}` first"
            )
    return out.drop(columns=[*KEYS, *(f"_{c}" for c in TRAITS)])


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out; the
    neighbours' traits from their store files of the year and decision."""
    found = {}
    for concept, names in TRAITS.items():
        found[concept] = read_rows(concept, decision, names, years=[year])
        add_input(store_dir() / concept / decision / f"{year}.parquet")
    where = f"--decision {decision} --year {year}"
    return build(spine, decision, year, _traits(spine, found, where))


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in; the runs and
    blocks known at the decision time read from the frame, the neighbours' traits from their live
    builders on the same card."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the going live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    found = {
        pedigree.NAME: pedigree.live({"card": card}, decision),
        attributes.NAME: attributes.live({"card": card}, decision),
    }
    where = f"--decision {decision} (live)"
    return build(card, decision, last_year, _traits(card, found, where))


# fill: the owner's wave-3 rule (2026-12-07), fold mean from the start
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
