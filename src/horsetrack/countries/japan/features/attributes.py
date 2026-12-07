"""The concept `attributes` (#1239; docs/feature-spec.md 2.6): age, sex, career, owner and stable,
origin.

A run is a non-scratched row of the frame's long block `runs` (JRA, NAR or overseas), counted for
a row once known: its `avail_utc` (00:00 JST of the day after its race_date) at or before the
decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a post time), so
no run of the row's own race day counts and every feature but those read from the card or
runner_extra is the same at T-3 and T-10. Holdout days' runs are dropped in the scan; a JRA start
is a run with jurisdiction "jra", its q as in `pedigree` (1/win_odds over the race's sum).

- `age_months`: completed calendar months from horse_static's birth date to the race date.
- `sex_female`, `sex_gelding`: the card's printed sex code (M, G), never horse_static's sex.
- `career_starts`, `career_wins`: the horse's runs and wins in any jurisdiction;
  `career_class_reached`: the highest `form.CLASS_LEVELS` level of its JRA starts;
  `career_win_prize_log`: log1p of the winner's prize (runs.prize) summed over its JRA wins.
- `owner_win_rate`, `owner_ae`, `owner_starts`, `owner_size`: the owner the runner's runner_extra
  row names; its starts are the JRA starts whose own runner_extra row names it (the runner's
  earlier starts included), weighted w = 0.5 ** (days before the race / HALF_LIFE_DAYS) and shrunk
  with K = PRIOR_STARTS toward the population win rate over every JRA start known at the decision
  time; `owner_size` the distinct horses with an owner's start at most SIZE_WINDOW_DAYS days
  before.
- `stable_size`: the distinct horses with a JRA start for the card's trainer at most
  SIZE_WINDOW_DAYS days before the race (the trainer's rates and A/E belong to the connections
  concept, #1236).
- `origin_imported`: horse_static's import type code in IMPORTED_CODES (foaled abroad);
  `origin_nar_history`, `origin_overseas_history`: a known NAR / overseas run.

A start counts toward a size from its avail_utc until 00:00 JST of the day after its race_date
plus SIZE_WINDOW_DAYS, which for a decision time on its race's JST day is the window of at most
SIZE_WINDOW_DAYS days before the race date. Every value is a float64; a missing one is NaN with
one of its declared reasons (spec 1.2). An unset horse_id (JV-Data's all zeros) has `age_months`,
the career and the origin features `history_absent`.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from horsetrack.countries.japan.features import form, pedigree
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.frame.spec import KEYS

NAME = "attributes"
HALF_LIFE_DAYS = 365.0  # the owner record: a start weighs 0.5 ** (days before the race / this)
PRIOR_STARTS = 20.0  # K: the owner record's shrinkage prior, in weighted starts
SIZE_WINDOW_DAYS = 365  # the owner's and the stable's size: starts at most this many days before
IMPORTED_CODES = frozenset({"2", "3"})  # 産駒持込区分: 2 輸入内国産扱い, 3 輸入 (foaled abroad)
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
U, A = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT
NP, NY = Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE
_NS_PER_DAY = 86_400 * 10**9
_JST_OFFSET_NS = 9 * 3_600 * 10**9

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_KNOWN = (
    "runs: a run counts once its avail_utc (horse_runs: 00:00 JST of the day after its race_date) "
    "is at or before the decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day "
    "without a post time); holdout days' runs are dropped in the scan"
)
_STATIC = "horse_static is static (produce: known at any t); the runner's own row"
_CARD = (
    "card (races and runners rule: 00:00 JST of race_date) counts only where card_avail_utc is at "
    "or before the decision time, else not_yet_available"
)
_EXTRA = (
    f"{_KNOWN}; the runner's runner_extra row (runner_extras rule: 00:00 JST of race_date) counts "
    "only where runner_extra_avail_utc is at or before the decision time, else not_yet_available; "
    "a past start's owner is its own runner_extra row's"
)
_ERA_RUNS = (
    "runs hold JRA-VAN runs of every jurisdiction from 1954; a NAR or overseas run missing from "
    "JRA-VAN's form tables is not seen"
)
_ERA_EXTRA = (
    "runner_extra starts in 2003, so an owner's record holds its starts from 2003 only and burns "
    "in over its first years"
)
_RUNS_IN = ("frame:spine", "frame:runs")


def _feature(
    name: str,
    formula: str,
    reasons: frozenset[Reason],
    *,
    inputs: tuple[str, ...] = _RUNS_IN,
    availability: str = _KNOWN,
    transform: str = "none",
    era_note: str = _ERA_RUNS,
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
    hist = frozenset({A})
    decay = (
        f"w = 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS), K = "
        f"{PRIOR_STARTS:g} (PRIOR_STARTS), m_win the weighted win rate of every JRA start known at "
        "the decision time"
    )
    owner = {
        "inputs": ("frame:spine", "frame:runs", "frame:runner_extra"),
        "availability": _EXTRA,
        "era_note": _ERA_EXTRA,
    }
    owner_missing = (
        "not_published without a runner_extra row or owner code, not_yet_available while its "
        "runner_extra_avail_utc is after the decision time"
    )
    owner_starts = (
        "the JRA starts whose own runner_extra row names the owner of the runner's runner_extra "
        "row (runner_extra_owner_code), the runner's earlier starts included"
    )
    sex = {"inputs": ("frame:spine", "frame:card"), "availability": _CARD,
           "transform": "none: 0 or 1", "era_note": "the card's sex code: H, M or G"}  # fmt: skip
    static = {"inputs": ("frame:spine", "frame:horse_static"), "availability": _STATIC,
              "era_note": "horse_static (produce) holds a birth date and import code for nearly "
              "every registered horse"}  # fmt: skip
    return (
        _feature(
            "age_months",
            "completed calendar months from horse_static's horse_birth_date to the race date: "
            "(y2 - y1) * 12 + (m2 - m1), less 1 when the race's day of month is before the "
            "birth's; history_absent without a birth date (no horse_static row) or for an unset "
            "horse_id",
            hist,
            transform="none: months",
            **static,
        ),
        _feature(
            "sex_female",
            "1 when the card's sex code (the race's printed sex) is M, else 0; not_published "
            "without a card row or sex code",
            frozenset({NP, NY}),
            **sex,
        ),
        _feature(
            "sex_gelding",
            "1 when the card's sex code is G, else 0 (never horse_static's current sex: a horse "
            "gelded later is not a gelding before); not_published without a card row or sex code",
            frozenset({NP, NY}),
            **sex,
        ),
        _feature(
            "career_starts",
            "the horse's known runs in any jurisdiction (0 for a true debut); history_absent for "
            "an unset horse_id",
            hist,
            transform="none: a count (log1p in the model step where tested)",
        ),
        _feature(
            "career_wins",
            "the horse's known wins (finish_pos 1) in any jurisdiction; history_absent for an "
            "unset horse_id",
            hist,
            transform="none: a count",
        ),
        _feature(
            "career_class_reached",
            "the highest form.CLASS_LEVELS level (DEBUT = MAIDEN 0, C1 1, C2 2, C3 3, L = OP 4, G3 "
            "5, G2 6, G1 7) among the horse's known JRA starts' race_class; structurally_undefined "
            "with no run, history_absent when its runs are all NAR or overseas (or an unset "
            "horse_id), not_published when no JRA start's class is on the ladder",
            frozenset({U, A, NP}),
            transform="ordinal 0 to 7",
        ),
        _feature(
            "career_win_prize_log",
            "log1p of the sum of runs.prize (the winner's prize, yen; a win without a prize adds "
            "0) over the horse's known JRA wins; 0.0 with no JRA win, a true debut included; "
            "history_absent when its runs are all NAR or overseas, or for an unset horse_id",
            hist,
            transform="log1p of yen",
        ),
        _feature(
            "owner_win_rate",
            f"(Y + K m_win) / (W + K) over the owner's starts: {owner_starts}; Y = sum w*win, W "
            f"= sum w; {decay}; an owner without a start reads m_win; {owner_missing}",
            frozenset({NP, NY}),
            transform="none: a shrunk rate, 0 to 1",
            **owner,
        ),
        _feature(
            "owner_ae",
            f"(Yp + K m_win) / (Ep + K m_win) over the owner's priced starts ({owner_starts}); Yp "
            "= sum w*win, Ep = sum w*q, q = (1/win_odds) / the race's sum of 1/win_odds: actual "
            f"over market-expected wins, pulled to 1; {decay}; an owner without a start reads "
            f"1.0; {owner_missing}",
            frozenset({NP, NY}),
            transform="none: a ratio around 1",
            **owner,
        ),
        _feature(
            "owner_starts",
            f"the number of the owner's starts ({owner_starts}): the record's exposure; "
            f"{owner_missing}",
            frozenset({NP, NY}),
            transform="none: a raw count (log1p in the model step where tested)",
            **owner,
        ),
        _feature(
            "owner_size",
            "the distinct horses with an owner's start at most SIZE_WINDOW_DAYS "
            f"({SIZE_WINDOW_DAYS}) days before the race date; 0 for an owner without one; "
            f"{owner_missing}",
            frozenset({NP, NY}),
            transform="none: a count (log1p in the model step where tested)",
            **owner,
        ),
        _feature(
            "stable_size",
            "the distinct horses with a known JRA start for the card's trainer_code (a start's "
            f"runs.trainer_code) at most SIZE_WINDOW_DAYS ({SIZE_WINDOW_DAYS}) days before the "
            "race date, the runner included when it has one; 0 for a trainer without one; "
            "not_published without a card trainer code, not_yet_available while the card is not "
            "yet known (the trainer's rates and A/E belong to the connections concept, #1236)",
            frozenset({NP, NY}),
            inputs=("frame:spine", "frame:runs", "frame:card"),
            availability=f"{_KNOWN}; {_CARD}",
            transform="none: a count (log1p in the model step where tested)",
        ),
        _feature(
            "origin_imported",
            "1 when horse_static's horse_import_type_code is in IMPORTED_CODES ("
            f"{', '.join(sorted(IMPORTED_CODES))}: foaled abroad), 0 for another code ('0' "
            "domestic, '1' imported in foal and foaled in Japan); not_published for a null code, "
            "history_absent without a horse_static row or for an unset horse_id",
            frozenset({A, NP}),
            transform="none: 0 or 1",
            **static,
        ),
        _feature(
            "origin_nar_history",
            "1 when the horse has a known NAR run, else 0; history_absent for an unset horse_id",
            hist,
            transform="none: 0 or 1",
        ),
        _feature(
            "origin_overseas_history",
            "1 when the horse has a known overseas run, else 0; history_absent for an unset "
            "horse_id",
            hist,
            transform="none: 0 or 1",
        ),
    )


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _sizes(
    group_s: np.ndarray,
    horse_s: np.ndarray,
    avail_s: np.ndarray,
    day_s: np.ndarray,
    group_r: np.ndarray,
    at: np.ndarray,
) -> np.ndarray:
    """Per row, the distinct horses with a start of the row's group counting at its decision
    time: a start counts from its avail_utc until 00:00 JST of the day after race_date +
    SIZE_WINDOW_DAYS. Each (group, horse)'s starts are merged into disjoint spans, so a horse
    counts once: the spans begun by `at` less those ended by it."""
    keep = (group_s >= 0) & (horse_s >= 0)
    g, h, begin = group_s[keep], horse_s[keep], avail_s[keep]
    end = (day_s[keep] + SIZE_WINDOW_DAYS + 1) * _NS_PER_DAY - _JST_OFFSET_NS
    order = np.lexsort((begin, h, g))
    g, h, begin, end = g[order], h[order], begin[order], end[order]
    first = np.ones(len(g), dtype=bool)
    first[1:] = (g[1:] != g[:-1]) | (h[1:] != h[:-1])
    pair = np.cumsum(first) - 1
    reach = pd.Series(end).groupby(pair).cummax().to_numpy() if len(g) else end
    new = first.copy()
    new[1:] |= begin[1:] > reach[:-1]
    span = np.cumsum(new) - 1
    stop = np.full(int(new.sum()), np.iinfo(np.int64).min)
    np.maximum.at(stop, span, end)
    none = np.empty((len(span[new]), 0))
    begun = pedigree._Prefix(g[new], begin[new], none).at(group_r, at)[0]
    ended = pedigree._Prefix(g[new], stop, np.empty((len(stop), 0))).at(group_r, at)[0]
    return (begun - ended).astype(float)


def _months(born: np.ndarray, today: pd.Series) -> np.ndarray:
    """Completed calendar months from `born` (dates, NaT missing) to `today`."""
    birth = pd.to_datetime(pd.Series(born), errors="coerce")
    race = pd.to_datetime(today.reset_index(drop=True))
    months = (race.dt.year - birth.dt.year) * 12 + (race.dt.month - birth.dt.month)
    months = months - (race.dt.day < birth.dt.day).astype(int)
    return months.to_numpy(dtype=float, na_value=np.nan)


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The attribute features of `rows` (keys, race_date, post_utc) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the attributes rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    horse_ids = rows["horse_id"].astype(str)
    if n == 0:
        empty = {c: [] for f in FEATURES for c in (f.name, f.name + REASON_SUFFIX)}
        return pd.DataFrame({"race_id": [], "horse_id": [], **empty})
    at, today = pedigree._decision_ns(rows, decision)
    unset = pedigree._unset(horse_ids)
    years = form._year_of(rows["race_id"].to_numpy())

    def current(block: str, columns: list[str]) -> pd.DataFrame:
        return form._block_rows(block, columns, rows, years, required=True)

    card = current("card", ["sex", "trainer_code", "card_avail_utc", "has_card"])
    static = current("horse_static", ["horse_birth_date", "horse_import_type_code",
                                      "has_horse_static"])  # fmt: skip
    extra = current("runner_extra", ["runner_extra_owner_code", "runner_extra_avail_utc",
                                     "has_runner_extra"])  # fmt: skip
    runs = pedigree._read_runs(last_year, ("race_class", "prize", "trainer_code"))
    frame = runs.frame
    h_r = np.where(unset, -1, runs.horses.get_indexer(horse_ids))
    values: dict[str, np.ndarray] = {}
    reasons: dict[str, np.ndarray] = {}

    def put(name: str, value: np.ndarray, why: np.ndarray) -> None:
        values[name], reasons[name] = np.asarray(value, dtype=float), why

    def first_reason(*cases: tuple[np.ndarray, Reason]) -> np.ndarray:
        return pedigree._first_reason(n, *cases)

    # the horse's own runs (any jurisdiction)
    where = frame["jurisdiction"].astype(object).to_numpy()
    jra = where == "jra"
    win = frame["win"].to_numpy()
    prize = np.nan_to_num(form._num(frame["prize"]))
    career = np.column_stack(
        [np.ones(len(frame)), win, where == "nar", where == "overseas", jra, win * jra * prize]
    )
    avail, horse = frame["avail"].to_numpy(), frame["horse"].to_numpy()
    count, sums = pedigree._Prefix(horse, avail, career).at(h_r, at)
    level = form._num(frame["race_class"].astype(object).map(form.CLASS_LEVELS))
    ladder = np.where(jra & np.isfinite(level), level, -1.0)
    _, best = pedigree._Prefix(horse, avail, ladder, how="cummax").at(h_r, at)
    best = np.where(count > 0, best[:, 0], -1.0)
    ran, ran_jra = count > 0, sums[:, 4] > 0
    hist = first_reason((unset, A))
    put("career_starts", np.where(unset, np.nan, count), hist)
    put("career_wins", np.where(unset, np.nan, sums[:, 1]), hist)
    put("career_class_reached", np.where(ran_jra & (best >= 0), best, np.nan),
        first_reason((unset, A), (~ran, U), (~ran_jra, A), (best < 0, NP)))  # fmt: skip
    put("career_win_prize_log", np.where(unset | (ran & ~ran_jra), np.nan, np.log1p(sums[:, 5])),
        first_reason((unset, A), (ran & ~ran_jra, A)))  # fmt: skip
    put("origin_nar_history", np.where(unset, np.nan, sums[:, 2] > 0), hist)
    put("origin_overseas_history", np.where(unset, np.nan, sums[:, 3] > 0), hist)

    # horse_static: the birth date and the import type code
    has_static = ~unset & (form._num(static["has_horse_static"]) == 1)
    born = np.where(has_static, static["horse_birth_date"].to_numpy(dtype=object), None)
    put("age_months", _months(born, rows["race_date"]), first_reason((unset, A)))
    code = static["horse_import_type_code"].astype(object).to_numpy()
    coded = has_static & pd.notna(code)
    imported = np.isin(code.astype(str), sorted(IMPORTED_CODES))
    put("origin_imported", np.where(coded, imported, np.nan),
        first_reason((~has_static, A), (~coded, NP)))  # fmt: skip

    # the card: sex and trainer
    has_card = form._num(card["has_card"]) == 1
    card_late = has_card & (form._utc_ns(card["card_avail_utc"]) > at)
    sex = card["sex"].astype(object).to_numpy()
    sexed = has_card & ~card_late & pd.notna(sex)
    why = first_reason((card_late, NY), (~sexed, NP))
    put("sex_female", np.where(sexed, sex == "M", np.nan), why)
    put("sex_gelding", np.where(sexed, sex == "G", np.nan), why)

    # the owner's record and size, the stable's size (JRA starts, unset horses never counted)
    starts = np.flatnonzero(jra)
    h_s, day_s, avail_s = horse[starts], frame["day"].to_numpy()[starts], avail[starts]
    counted_horse = np.where(pedigree._unset(pd.Series(runs.horses))[h_s], -1, h_s)
    trainer_s, trainer_r = pedigree._codes(
        frame["trainer_code"].astype(object).to_numpy()[starts],
        np.where(has_card & ~card_late, card["trainer_code"].astype(object).to_numpy(), None),
    )
    trained = trainer_r >= 0
    size = _sizes(trainer_s, counted_horse, avail_s, day_s, trainer_r, at)
    put(
        "stable_size",
        np.where(trained, size, np.nan),
        first_reason((card_late, NY), (~trained, NP)),
    )

    owner_runs = _owners(runs, starts, last_year)
    has_extra = form._num(extra["has_runner_extra"]) == 1
    extra_late = has_extra & (form._utc_ns(extra["runner_extra_avail_utc"]) > at)
    owner_code = extra["runner_extra_owner_code"].astype(object).to_numpy()
    owned = has_extra & ~extra_late & pd.notna(owner_code)
    owner_s, owner_r = pedigree._codes(owner_runs, np.where(owned, owner_code, None))
    w = pedigree._weights(day_s, HALF_LIFE_DAYS)
    q = frame["q"].to_numpy()[starts]
    priced = np.isfinite(q)
    win_s = win[starts]
    record = np.column_stack([w, w * win_s, w * win_s * priced, w * np.where(priced, q, 0.0)])
    owner_count, owner_sums = pedigree._Prefix(owner_s, avail_s, record).at(owner_r, at)
    _, pop = pedigree._Prefix(np.zeros(len(starts), np.int64), avail_s, record).at(
        np.zeros(n, np.int64), at
    )
    k, scale = PRIOR_STARTS, pedigree._scale(today, HALF_LIFE_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_win = pop[:, 1] / pop[:, 0]
    weight, wins, priced_wins, expected = (owner_sums[:, j] * scale for j in range(4))
    why = first_reason((extra_late, NY), (~owned, NP))
    put("owner_win_rate", np.where(owned, (wins + k * m_win) / (weight + k), np.nan), why)
    put("owner_ae", np.where(owned, (priced_wins + k * m_win) / (expected + k * m_win), np.nan),
        why)  # fmt: skip
    put("owner_starts", np.where(owned, owner_count, np.nan), why)
    owner_size = _sizes(owner_s, counted_horse, avail_s, day_s, owner_r, at)
    put("owner_size", np.where(owned, owner_size, np.nan), why)

    names = [f.name for f in FEATURES]
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse_ids,
            **pedigree._out_columns({k: values[k] for k in names}, {k: reasons[k] for k in names}),
        }
    )


def _owners(runs: pedigree._Runs, starts: np.ndarray, last_year: int) -> np.ndarray:
    """The owner code of each JRA start (`starts`, run indices) from its own runner_extra row
    (None without one)."""
    found = pedigree._static_rows(
        "runner_extra", ["runner_extra_owner_code", "has_runner_extra"], last_year
    )
    found = found.loc[form._num(found["has_runner_extra"]) == 1]
    race = runs.races.get_indexer(found["race_id"].astype(str))
    horse = runs.horses.get_indexer(found["horse_id"].astype(str))
    size = max(len(runs.horses), 1)
    keys = pd.Index(
        runs.frame["race"].to_numpy()[starts] * size + runs.frame["horse"].to_numpy()[starts]
    )
    at = keys.get_indexer(np.where((race >= 0) & (horse >= 0), race * size + horse, -1))
    out = np.full(len(starts), None, dtype=object)
    hit = at >= 0
    out[at[hit]] = found["runner_extra_owner_code"].astype(object).to_numpy()[hit]
    return out


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the runs and
    blocks known at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the attributes live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study, wave 2
# (#1240, docs/experiments/missing-values-wave2-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.RACE_MEAN)
