"""Market-relative jockey and trainer form, the form member's features (#811; epic #790).

A subject's form is its shrunk A/E against the crowd: (wins + prior) / (sum of q_final + prior)
over its runs in a window strictly before the race day, q_final the final Win chance (1/win_odds
normalised over the race's starters). Affiliation comes from the runs themselves (the jockey and
trainer of each run), never from the jockey or trainer masters' current values.

- `load_runs(start, end)`: one row per starter of the jravan `runners` joined to the jravan `races`
  (race_class, surface), read through `models.v0.store.read_store_table` with `source="jravan"`
  and `full_era=True` (D10 as amended: the era term `era_pre_reform`, `with_era`); a runner without
  final odds (scratched) is not a run; holdout days are dropped by the reader (D14). meeting_id
  falls back to the race id's `jra:<date>:<venue>` where the store has none.
- `load_entries(start, end)` (#1067): the other card rows of the jravan `runners` (no final odds,
  or scratched), never a run: the card data of a runner scratched after a decision time.
- `ae_table(runs, *, subject, as_of, window_days, prior, by=())`: per subject ("jockey",
  "trainer" or "pair") and `by` split, the runs with `as_of - window_days <= race_date < as_of`
  that are not on a holdout day (results count from the next day): n_runs, wins, expected (the
  q_final sum), ae.
- `form_features(card, runs, *, race_date, prior)`: per card row, `FEATURES` as of race_date (a
  subject with no run in the window gets 1.0, the prior's own value): the jockey, trainer and pair
  A/E over 30, 90 and 365 days; the jockey change since the horse's last run before race_date and
  the 365-day A/E change it brings; the first run for a new trainer; the weight carried against the
  race's standard (its card's most common weight, a tie to the heavier); and the trainer's 365-day
  A/E with runners off a layoff of 60 days or more and with debut runners (a run's layoff and debut
  are read from the horse's previous development run in `runs`, of any age).

`history(runs)` prepares the runs once (holdout days dropped, sorted by day, integer codes) and
`features_at(card, history, race_date, prior)` is `form_features` on it, so a frame of many race
days does not re-sort the runs per day.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.models.v0.store import read_store_table, with_era

COUNTRY = "japan"
SOURCE = "jravan"
WINDOWS = (30, 90, 365)
SUBJECTS = {
    "jockey": ("jockey_code",),
    "trainer": ("trainer_code",),
    "pair": ("jockey_code", "trainer_code"),
}
LONG = 365  # the window of jockey_ae_delta and the trainer's layoff and debut A/E
LAYOFF_DAYS = 60
FEATURES = (
    *(f"{s}_ae_{w}" for s in SUBJECTS for w in WINDOWS),
    "jockey_changed",
    "jockey_ae_delta",
    "new_trainer",
    "weight_vs_standard_kg",
    "trainer_layoff_ae",
    "trainer_debut_ae",
)
RUNNER_COLUMNS = [
    "race_id",
    "race_date",
    "meeting_id",
    "horse_id",
    "horse_no",
    "jockey_code",
    "trainer_code",
    "actual_wt_kg",
    "win_odds",
    "finish_pos",
    "is_scratched",
]
RACE_COLUMNS = ["race_id", "race_class", "surface"]
_EPOCH = np.datetime64("1900-01-01", "D")
_SPAN = np.int64(1 << 17)  # day numbers from _EPOCH stay below this (to 2258)


# --------------------------------------------------------------------------- runs


def _runners(start: date, end: date) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The jravan runners with `start <= race_date <= end`, their final Win odds and whether
    each is a run (final odds, not scratched)."""
    runners = read_store_table(
        "runners",
        columns=RUNNER_COLUMNS,
        touches_price=True,
        start=start,
        end=end,
        source=SOURCE,
        full_era=True,
    ).to_pandas()
    odds = pd.to_numeric(runners["win_odds"], errors="coerce").to_numpy(dtype=float)
    starter = np.isfinite(odds) & (odds > 0) & ~runners["is_scratched"].eq(True).to_numpy()
    return runners, odds, starter


def _meeting(rows: pd.DataFrame) -> pd.Series:
    fallback = rows["race_id"].str.rsplit(":", n=1).str[0]
    return rows["meeting_id"].where(rows["meeting_id"].notna(), fallback)


def load_runs(start: date, end: date) -> pd.DataFrame:
    """The development runs with `start <= race_date <= end` (module docstring)."""
    runners, odds, starter = _runners(start, end)
    races = read_store_table(
        "races",
        columns=RACE_COLUMNS,
        touches_price=False,
        start=start,
        end=end,
        source=SOURCE,
        full_era=True,
    ).to_pandas()
    runs = runners.loc[starter].reset_index(drop=True)
    inverse = pd.Series(1.0 / odds[starter])
    total = inverse.groupby(runs["race_id"].to_numpy()).transform("sum")
    runs = runs.merge(races.drop_duplicates("race_id"), on="race_id", how="left")
    runs = runs.assign(
        race_date=pd.to_datetime(runs["race_date"]),
        meeting_id=_meeting(runs),
        won=runs["finish_pos"].eq(1).astype("int8"),
        q_final=(inverse / total).to_numpy(),
    )
    runs = with_era(runs)
    return runs.drop(columns=["win_odds", "finish_pos", "is_scratched"])


def load_entries(start: date, end: date) -> pd.DataFrame:
    """The development card rows with `start <= race_date <= end` that are not runs (no final Win
    odds, or scratched; #1067): race_id, race_date, meeting_id, horse_id, horse_no, jockey_code,
    trainer_code, actual_wt_kg and era_pre_reform, won 0 and q_final NaN. They are no run of
    anyone's form; a runner scratched after a decision time is still on that time's card."""
    runners, _, starter = _runners(start, end)
    rows = runners.loc[~starter].reset_index(drop=True)
    rows = rows.assign(
        race_date=pd.to_datetime(rows["race_date"]),
        meeting_id=_meeting(rows),
        won=np.zeros(len(rows), dtype="int8"),
        q_final=np.full(len(rows), np.nan),
    )
    return with_era(rows).drop(columns=["win_odds", "finish_pos", "is_scratched"])


def _day_numbers(values) -> np.ndarray:
    days = pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[D]")
    return (days - _EPOCH).astype(np.int64)


def _day_number(day) -> np.int64:
    return _day_numbers([day])[0]


def _held(days: np.ndarray) -> np.ndarray:
    """Whether each day number is a holdout day (the committed definition)."""
    uniq, inverse = np.unique(days, return_inverse=True)
    flags = [is_holdout_day(COUNTRY, (_EPOCH + np.timedelta64(int(d), "D")).item()) for d in uniq]
    return np.asarray(flags, dtype=bool)[inverse.reshape(-1)]


def _keys(subject: str) -> tuple[str, ...]:
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be one of {sorted(SUBJECTS)}, got {subject!r}")
    return SUBJECTS[subject]


def ae_table(
    runs: pd.DataFrame,
    *,
    subject: str,
    as_of: date,
    window_days: int,
    prior: float,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """One row per subject key (and `by` split) with a run in the window (module docstring)."""
    keys = [*_keys(subject), *by]
    days = _day_numbers(runs["race_date"])
    now = _day_number(as_of)
    sel = (days >= now - int(window_days)) & (days < now)
    sel[sel] = ~_held(days[sel])
    table = (
        runs.loc[sel, [*keys, "won", "q_final"]]
        .groupby(keys, sort=True, dropna=True, observed=True)
        .agg(n_runs=("won", "size"), wins=("won", "sum"), expected=("q_final", "sum"))
        .reset_index()
    )
    return table.assign(ae=(table["wins"] + prior) / (table["expected"] + prior))


# --------------------------------------------------------------------------- features


@dataclass(frozen=True)
class History:
    """The development runs sorted by day with integer subject codes (-1 where missing), each run's
    layoff and debut flags, and the sorted (horse, day) and (horse, trainer, day) keys."""

    days: np.ndarray
    won: np.ndarray
    q: np.ndarray
    codes: dict[str, np.ndarray]
    index: dict[str, pd.Index]
    layoff: np.ndarray
    debut: np.ndarray
    horses: pd.Index
    horse_key: np.ndarray
    horse_jockey: np.ndarray
    trainer_key: np.ndarray


def _codes(values) -> tuple[np.ndarray, pd.Index]:
    codes, uniques = pd.factorize(pd.Series(values).to_numpy(dtype=object))
    return codes.astype(np.int64), pd.Index(uniques, dtype=object)


def _pair_raw(jockey: np.ndarray, trainer: np.ndarray, n_trainers: int) -> np.ndarray:
    return np.where((jockey >= 0) & (trainer >= 0), jockey * n_trainers + trainer, -1)


def history(runs: pd.DataFrame) -> History:
    """`runs` prepared for `features_at` (holdout days dropped first, D14)."""
    days = _day_numbers(runs["race_date"])
    keep = np.flatnonzero(~_held(days))
    keep = keep[np.argsort(days[keep], kind="stable")]
    rows = runs.iloc[keep]
    days = days[keep]
    jockey, jockeys = _codes(rows["jockey_code"])
    trainer, trainers = _codes(rows["trainer_code"])
    horse, horses = _codes(rows["horse_id"])
    raw = _pair_raw(jockey, trainer, len(trainers))
    pair = np.full(len(raw), -1, dtype=np.int64)
    valid = raw >= 0
    pair_codes, pairs = pd.factorize(raw[valid])
    pair[valid] = pair_codes

    has_horse = np.flatnonzero(horse >= 0)
    hkey = horse[has_horse] * _SPAN + days[has_horse]
    order = np.argsort(hkey, kind="stable")
    hkey, at = hkey[order], has_horse[order]
    first = np.ones(len(hkey), dtype=bool)
    first[1:] = (hkey[1:] // _SPAN) != (hkey[:-1] // _SPAN)
    gap = np.zeros(len(hkey), dtype=np.int64)
    gap[1:] = np.diff(hkey)
    debut = np.zeros(len(days), dtype=bool)
    layoff = np.zeros(len(days), dtype=bool)
    debut[at] = first
    layoff[at] = ~first & (gap >= LAYOFF_DAYS)

    has_trainer = np.flatnonzero((horse >= 0) & (trainer >= 0))
    tkey = (horse[has_trainer] * len(trainers) + trainer[has_trainer]) * _SPAN + days[has_trainer]
    return History(
        days=days,
        won=rows["won"].to_numpy(dtype=float),
        q=rows["q_final"].to_numpy(dtype=float),
        codes={"jockey": jockey, "trainer": trainer, "pair": pair},
        index={"jockey": jockeys, "trainer": trainers, "pair": pd.Index(pairs)},
        layoff=layoff,
        debut=debut,
        horses=horses,
        horse_key=hkey,
        horse_jockey=jockey[at],
        trainer_key=np.sort(tkey),
    )


def _card_codes(card: pd.DataFrame, hist: History) -> dict[str, np.ndarray]:
    def look(subject: str, column: str) -> np.ndarray:
        values = card[column].to_numpy(dtype=object)
        return hist.index[subject].get_indexer(values).astype(np.int64)

    jockey, trainer = look("jockey", "jockey_code"), look("trainer", "trainer_code")
    raw = _pair_raw(jockey, trainer, len(hist.index["trainer"]))
    pair = np.full(len(raw), -1, dtype=np.int64)
    pair[raw >= 0] = hist.index["pair"].get_indexer(raw[raw >= 0])
    return {"jockey": jockey, "trainer": trainer, "pair": pair}


def _ae(code: np.ndarray, codes: np.ndarray, won, q, prior: float) -> np.ndarray:
    """Each card code's shrunk A/E over the runs given (codes, won, q); 1.0 without a run."""
    size = int(max(codes.max(initial=-1), code.max(initial=-1))) + 1
    ok = codes >= 0
    n = np.bincount(codes[ok], minlength=size)
    wins = np.bincount(codes[ok], weights=won[ok], minlength=size)
    expected = np.bincount(codes[ok], weights=q[ok], minlength=size)
    out = np.ones(len(code))
    seen = code >= 0
    seen[seen] = n[code[seen]] > 0
    c = code[seen]
    out[seen] = (wins[c] + prior) / (expected[c] + prior)
    return out


def _last_lookup(keys: np.ndarray, target: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The position in sorted `keys` of each target's latest key before it in its group, or -1."""
    pos = np.searchsorted(keys, target, side="left") - 1
    found = (group >= 0) & (pos >= 0)
    found[found] = keys[pos[found]] // _SPAN == group[found]
    return np.where(found, pos, -1)


def _standard_weight(card: pd.DataFrame) -> np.ndarray:
    weight = pd.to_numeric(card["actual_wt_kg"], errors="coerce").to_numpy(dtype=float)
    race = card["race_id"].to_numpy(dtype=object)
    counts = (
        pd.DataFrame({"race_id": race, "wt": weight})
        .dropna()
        .groupby(["race_id", "wt"])
        .size()
        .reset_index(name="n")
        .sort_values(["race_id", "n", "wt"], ascending=[True, False, False])
        .drop_duplicates("race_id")
    )
    standard = pd.Series(counts["wt"].to_numpy(), index=counts["race_id"].to_numpy())
    return weight - pd.Series(race).map(standard).to_numpy(dtype=float)


def features_at(card: pd.DataFrame, hist: History, race_date: date, prior: float) -> pd.DataFrame:
    """`form_features` on prepared runs."""
    now = _day_number(race_date)
    hi = int(np.searchsorted(hist.days, now, side="left"))
    code = _card_codes(card, hist)
    out: dict[str, np.ndarray] = {}
    for w in WINDOWS:
        lo = int(np.searchsorted(hist.days, now - w, side="left"))
        won, q = hist.won[lo:hi], hist.q[lo:hi]
        for subject in SUBJECTS:
            codes = hist.codes[subject][lo:hi]
            out[f"{subject}_ae_{w}"] = _ae(code[subject], codes, won, q, prior)

    lo = int(np.searchsorted(hist.days, now - LONG, side="left"))
    won, q, trainers = hist.won[lo:hi], hist.q[lo:hi], hist.codes["trainer"][lo:hi]
    for name, flag in (("trainer_layoff_ae", hist.layoff), ("trainer_debut_ae", hist.debut)):
        codes = np.where(flag[lo:hi], trainers, -1)
        out[name] = _ae(code["trainer"], codes, won, q, prior)

    horse = hist.horses.get_indexer(card["horse_id"].to_numpy(dtype=object)).astype(np.int64)
    last = _last_lookup(hist.horse_key, horse * _SPAN + now, horse)
    ran = last >= 0
    last_jockey = np.where(ran, hist.horse_jockey[last], -1)
    changed = ran & (last_jockey != code["jockey"])
    before = _ae(last_jockey, hist.codes["jockey"][lo:hi], won, q, prior)
    delta = out[f"jockey_ae_{LONG}"] - before
    out["jockey_changed"] = changed.astype(float)
    out["jockey_ae_delta"] = np.where(changed, delta, 0.0)

    trainer = code["trainer"]
    group = np.where(
        (horse >= 0) & (trainer >= 0), horse * len(hist.index["trainer"]) + trainer, -1
    )
    former = _last_lookup(hist.trainer_key, group * _SPAN + now, group) >= 0
    out["new_trainer"] = (ran & ~former).astype(float)
    out["weight_vs_standard_kg"] = _standard_weight(card)

    result = pd.DataFrame(
        {
            "race_id": card["race_id"].to_numpy(),
            "horse_id": card["horse_id"].to_numpy(),
        }
    )
    return result.assign(**{name: out[name] for name in FEATURES})


def form_features(
    card: pd.DataFrame, runs: pd.DataFrame, *, race_date: date, prior: float
) -> pd.DataFrame:
    """One row per card row: race_id, horse_id and `FEATURES` as of race_date (module docstring)."""
    return features_at(card, history(runs), race_date, prior)
