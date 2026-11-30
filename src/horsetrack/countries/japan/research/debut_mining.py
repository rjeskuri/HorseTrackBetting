"""The debut and maiden pack, the form member `debut_v1` (#827; epic #790, owner's decision 4): a
mining family run through `research/mining.py` (#807, #808) on the DEBUT and MAIDEN races.

`debut_features(card, history, *, race_date, at, pedigree, ...)` reads a race day's card against
the full form history (the frame's `runs` block, #907: JRA, NAR and overseas runs) and the
pedigree (horse_id, sire_id, dam_id, dam_sire_id, birth_date; optional breeder_code). A horse's
debut is its first run in `history` of any jurisdiction, never a race class: a later run is no
debut, and a horse that debuted in NAR has no JRA debut. A run counts from 00:00 JST of the day
after its race, so only debuts with race_date before the race day are read; a scratched entry
(`is_scratched`) is not a run and a holdout day is dropped (D14). A debut's A/E terms are
market_form's: won (finish_pos 1) and q_final (1/win_odds normalised over its race's priced runs
in `history`, layoff_mining's `_ae_runs`); a debut without a price adds nothing. The A/E of a cell
is (wins + prior) / (sum q_final + prior), 1.0 for a cell with no earlier debut and null where the
runner's key is unknown. Per card row, `FEATURES`:

- `sire_debut_ae`, `dam_debut_ae`, `dam_sire_debut_ae`: the debuts of the earlier foals of the
  runner's sire, dam and dam sire (by the foal's `sire_id`, `dam_id`, `dam_sire_id`) in the card
  race's surface and distance band (`studies.debut_members.distance_band`), with no time window;
- `first_crop_sire`: 1 when no foal of the runner's sire in `pedigree` (raced or not) was foaled in
  a year before the runner's, else 0; null without the sire, the birth date or a pedigree row;
- `age_days`: race_date less the birth date;
- `ln_sale_price`, `has_sale`: ln of the card's `sale_price_yen` (the frame's `sale` block, #914:
  the latest HOSN sale known by 00:00 JST of race_date) and 1 when the card has a price, else 0;
  both null without the column;
- `owner_debut_ae`, `breeder_debut_ae`: the debuts of the earlier horses of the card's owner
  (`card.owner_code`; a debut's owner from `owners`: race_id, horse_id, owner_code) and of the
  runner's breeder (`pedigree.breeder_code`, a debut's horse's too), any surface and distance;
  null without the inputs;
- `trainer_debut_ae`: the debuts of the card trainer's runners over the 365 days before race_date
  (market_form's window), the debut read from the full form;
- `workouts_before`, `workout_best_3f_s`, `days_since_workout`: the horse's hill (坂路) workouts
  after the day of its latest earlier run and within WORKOUT_WINDOW_DAYS before race_date (a
  workout counts from the end of its training day, #229): their count, the best 3-furlong total
  (`split_mid_s`) and the days from the latest to race_date; null without a `workouts` input;
- `dm_time_s`, `tm_score`: the runner's DM and TM `value` in the latest version of its race and
  kind with `created_utc <= at` (`mining_versions`, every version of #826's
  `mining_prediction_versions.parquet`; the owner's rule C, as `jravan.mining.mining_at`); null
  when no version qualifies, when the latest that does is a deletion and when it lacks the horse.

The private variant (D21): a `jrdb` input (race_id, horse_id and JRDB KYI's `kyi_idm`, the IDM
JRDB rates unraced horses with) appends `JRDB_FEATURES`. The family does not mine it: the harness
records its sources as JRA-VAN only.

`mining_spec`, `FAMILY`, `MEMBER`, `SEGMENTS` and `confirm` pin the family; `real_frame` builds the
harness frame a year at a time from the master frame (spine, card, runner_extra, sale, y_price,
y_result and the board_t11 / board_t6 Win prices through `money_flow.harness_frame`), the DEBUT and
MAIDEN races only, every null feature filled per checkpoint with its race's mean
(`layoff_mining.fill_unknown`); the construction is frozen on `<FAMILY>-frame` (`frame_spec`)
before any row is read. The command `horsetrack japan mining debut discover|freeze|confirm` runs it.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.research import layoff_mining as layoff
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow
from horsetrack.countries.japan.studies.debut_members import distance_band

FAMILY = "japan-mining-debut-v1"
FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "debut_v1"
TICKET = 827
CHECKPOINTS = (11, 6)
SEGMENTS = ("DEBUT", "MAIDEN")
AE_PRIOR = 10.0  # #811's prior: expected wins added to both sides of the A/E
TRAINER_WINDOW_DAYS = mf.LONG  # market_form's trainer debut A/E window
WORKOUT_COURSE = layoff.WORKOUT_COURSE
WORKOUT_WINDOW_DAYS = 180  # the workouts read: a debutant's preparation, from 2003-01-02 on
RUNS_FIRST_YEAR = 1954  # the runs block's first year: every debut of the form is read
PEDIGREE_SLOTS = {"sire_id": 0, "dam_id": 1, "dam_sire_id": 4}  # JV-Data SK's 3-generation order
FEATURES = (
    "sire_debut_ae",
    "dam_debut_ae",
    "dam_sire_debut_ae",
    "first_crop_sire",
    "age_days",
    "ln_sale_price",
    "has_sale",
    "owner_debut_ae",
    "breeder_debut_ae",
    "trainer_debut_ae",
    "workouts_before",
    "workout_best_3f_s",
    "days_since_workout",
    "dm_time_s",
    "tm_score",
)
WORKOUT_FEATURES = ("workouts_before", "workout_best_3f_s", "days_since_workout")
JRDB_FEATURES = ("jrdb_idm",)
HISTORY_COLUMNS = (
    "horse_id",
    "race_id",
    "race_date",
    "jurisdiction",
    "surface",
    "distance_m",
    "trainer_code",
    "finish_pos",
    "win_odds",
    "is_scratched",
)
_PARENTS = ("sire", "dam", "dam_sire")
_SPAN = mf._SPAN
_SEP = "\x1f"


def _num(values) -> np.ndarray:
    return layoff._num(values)


def _at(values: np.ndarray, pos: np.ndarray, fill) -> np.ndarray:
    return layoff._at(values, pos, fill)


def _objects(values) -> np.ndarray:
    """`values` as an object array, every missing value None."""
    series = pd.Series(values).reset_index(drop=True).astype(object)
    return series.where(series.notna(), None).to_numpy(dtype=object)


def _days(values) -> tuple[np.ndarray, np.ndarray]:
    """Day numbers from market_form's epoch and whether each is known."""
    stamps = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce")
    known = stamps.notna().to_numpy(dtype=bool)
    days = np.zeros(len(stamps), dtype=np.int64)
    if known.any():
        days[known] = mf._day_numbers(stamps[known])
    return days, known


def _join(*parts) -> np.ndarray:
    """One cell key per row from `parts` (object arrays), None where any part is missing."""
    n = len(parts[0])
    missing = np.zeros(n, dtype=bool)
    key = pd.Series([""] * n, dtype=object)
    for part in parts:
        values = pd.Series(_objects(part), dtype=object)
        missing |= values.isna().to_numpy(dtype=bool)
        key = key + _SEP + values.fillna("").astype(str).astype(object)
    return np.where(missing, None, key.to_numpy(dtype=object))


# --------------------------------------------------------------------------- the debut cells


@dataclass(frozen=True)
class Cells:
    """Debuts grouped by a cell key: sorted keys (cell code x day) and cumulative wins and q."""

    index: pd.Index
    key: np.ndarray
    won: np.ndarray
    q: np.ndarray


def _cells(keys: np.ndarray, days: np.ndarray, won: np.ndarray, q: np.ndarray) -> Cells:
    ok = np.asarray(pd.notna(keys), dtype=bool)
    code, index = mf._codes(keys[ok])
    key = code * _SPAN + days[ok]
    order = np.argsort(key, kind="stable")
    return Cells(
        index=index,
        key=key[order],
        won=np.concatenate([[0.0], np.cumsum(won[ok][order])]),
        q=np.concatenate([[0.0], np.cumsum(q[ok][order])]),
    )


def _cell_ae(
    cells: Cells, keys: np.ndarray, days: np.ndarray, prior: float, window: int | None = None
) -> np.ndarray:
    """Each key's shrunk A/E over its cell's debuts before its day (within `window` days when
    given): 1.0 without a debut, null where the key is unknown."""
    known = np.asarray(pd.notna(keys), dtype=bool)
    out = np.where(known, 1.0, np.nan)
    code = np.full(len(keys), -1, dtype=np.int64)
    if known.any() and len(cells.index):
        code[known] = cells.index.get_indexer(keys[known])
    hit = code >= 0
    c, d = code[hit], days[hit]
    hi = np.searchsorted(cells.key, c * _SPAN + d, side="left")
    lo = np.searchsorted(cells.key, c * _SPAN + (d - window if window else 0), side="left")
    wins = cells.won[hi] - cells.won[lo]
    expected = cells.q[hi] - cells.q[lo]
    out[hit] = (wins + prior) / (expected + prior)
    return out


@dataclass(frozen=True)
class Prepared:
    """The history and pedigree prepared once: the debut cells, the pedigree lookup, each sire's
    first foaling year and the sorted run keys (horse x day) for the latest earlier run."""

    cells: dict[str, Cells]
    pedigree: pd.Index
    parents: dict[str, np.ndarray]
    breeder: np.ndarray | None
    birth: np.ndarray
    birth_year: np.ndarray
    birth_known: np.ndarray
    first_crop: pd.Series
    run_horses: pd.Index
    run_key: np.ndarray


def _pedigree(pedigree: pd.DataFrame) -> pd.DataFrame:
    rows = pedigree.loc[pedigree["horse_id"].notna().to_numpy(dtype=bool)]
    return rows.drop_duplicates("horse_id").reset_index(drop=True)


def prepare(
    history: pd.DataFrame, pedigree: pd.DataFrame, *, owners: pd.DataFrame | None = None
) -> Prepared:
    """`history` and `pedigree` (and the debut owners) prepared for `features_at`."""
    rows = history
    if "is_scratched" in rows:
        rows = rows.loc[~rows["is_scratched"].eq(True).to_numpy(dtype=bool, na_value=False)]
    rows = rows.loc[rows["horse_id"].notna().to_numpy(dtype=bool)]
    days = mf._day_numbers(rows["race_date"]) if len(rows) else np.zeros(0, np.int64)
    keep = ~mf._held(days) if len(rows) else np.zeros(0, dtype=bool)
    rows, days = rows.loc[keep].reset_index(drop=True), days[keep]
    ae = layoff._ae_runs(rows) if len(rows) else None

    code, run_horses = mf._codes(rows["horse_id"])
    key = code * _SPAN + days
    order = np.argsort(key, kind="stable")
    run_key = key[order]
    first = np.ones(len(run_key), dtype=bool)
    first[1:] = (run_key[1:] // _SPAN) != (run_key[:-1] // _SPAN)
    at = order[first]  # each horse's first run: its debut

    ped = _pedigree(pedigree)
    index = pd.Index(_objects(ped["horse_id"]), dtype=object)
    parents = {p: _objects(ped[f"{p}_id"]) for p in _PARENTS}
    breeder = _objects(ped["breeder_code"]) if "breeder_code" in ped else None
    birth, birth_known = _days(ped["birth_date"])

    debut_ids = _objects(rows["horse_id"].iloc[at])
    debut_days = days[at]
    won = ae["won"].to_numpy(dtype=float)[at] if ae is not None else np.zeros(0)
    q = ae["q_final"].to_numpy(dtype=float)[at] if ae is not None else np.zeros(0)
    surface = _objects(rows["surface"].iloc[at])
    band = _objects(distance_band(rows["distance_m"].iloc[at].reset_index(drop=True)))
    pos = index.get_indexer(debut_ids) if len(index) else np.full(len(at), -1)

    def of(values: np.ndarray | None) -> np.ndarray:
        if values is None or not len(values):
            return np.full(len(at), None, dtype=object)
        return np.where(pos >= 0, values[np.maximum(pos, 0)], None)

    cells = {
        f"{p}_debut_ae": _cells(_join(of(parents[p]), surface, band), debut_days, won, q)
        for p in _PARENTS
    }
    trainers = _objects(rows["trainer_code"].iloc[at])
    cells["trainer_debut_ae"] = _cells(_join(trainers), debut_days, won, q)
    if breeder is not None:
        cells["breeder_debut_ae"] = _cells(_join(of(breeder)), debut_days, won, q)
    if owners is not None:
        found = pd.DataFrame(
            {
                "race_id": _objects(rows["race_id"].iloc[at]).astype(str),
                "horse_id": debut_ids.astype(str),
            }
        ).merge(
            pd.DataFrame(
                {
                    "race_id": _objects(owners["race_id"]).astype(str),
                    "horse_id": _objects(owners["horse_id"]).astype(str),
                    "owner_code": _objects(owners["owner_code"]),
                }
            ).drop_duplicates(["race_id", "horse_id"]),
            on=["race_id", "horse_id"],
            how="left",
            validate="many_to_one",
        )
        cells["owner_debut_ae"] = _cells(_join(_objects(found["owner_code"])), debut_days, won, q)

    stamps = pd.to_datetime(pd.Series(ped["birth_date"]), errors="coerce")
    year = stamps.dt.year.to_numpy(dtype=float, na_value=np.nan)
    crops = pd.DataFrame({"sire": parents["sire"], "year": year})
    crops = crops.loc[crops["sire"].notna().to_numpy(dtype=bool) & birth_known]
    return Prepared(
        cells=cells,
        pedigree=index,
        parents=parents,
        breeder=breeder,
        birth=birth,
        birth_year=year,
        birth_known=birth_known,
        first_crop=crops.groupby("sire")["year"].min(),
        run_horses=run_horses,
        run_key=run_key,
    )


# --------------------------------------------------------------------------- features


def _utc_micros(values) -> np.ndarray:
    """Microseconds since the epoch of aware times (NaN where missing)."""
    stamps = pd.to_datetime(pd.Series(values).reset_index(drop=True), utc=True, errors="coerce")
    delta = stamps - pd.Timestamp(0, tz="UTC")
    return (delta / pd.Timedelta(microseconds=1)).to_numpy(dtype=float, na_value=np.nan)


def _mining(card: pd.DataFrame, versions: pd.DataFrame | None, at) -> dict[str, np.ndarray]:
    """dm_time_s and tm_score: each runner's value in the latest version of its race and kind
    created by `at` (one time or one per card row); a null stamp never qualifies."""
    out = {"dm_time_s": np.full(len(card), np.nan), "tm_score": np.full(len(card), np.nan)}
    if versions is None or not len(versions):
        return out
    stamp = _utc_micros(versions["created_utc"])
    v = pd.DataFrame(
        {
            "race_id": _objects(versions["race_id"]).astype(str),
            "kind": _objects(versions["kind"]).astype(str),
            "created": stamp,
            "horse_no": _num(versions["horse_no"]),
            "value": _num(versions["value"]),
            "deleted": pd.Series(_objects(versions["data_kubun"])).eq("0").to_numpy(dtype=bool),
        }
    )
    v = v.loc[np.isfinite(stamp)]
    when = _utc_micros([at] * len(card) if np.ndim(at) == 0 else at)
    left = pd.DataFrame(
        {
            "row": np.arange(len(card)),
            "race_id": _objects(card["race_id"]).astype(str),
            "horse_no": _num(card["horse_no"]),
            "at": when,
        }
    )
    for kind, name in (("DM", "dm_time_s"), ("TM", "tm_score")):
        mine = v.loc[v["kind"].eq(kind).to_numpy(dtype=bool)]
        stamps = mine[["race_id", "created"]].drop_duplicates().sort_values("created")
        probe = left.assign(kind=kind).sort_values("at", kind="stable")
        latest = pd.merge_asof(
            probe, stamps, left_on="at", right_on="created", by="race_id", direction="backward"
        )
        slots = mine.loc[~mine["deleted"].to_numpy(dtype=bool) & mine["horse_no"].notna()]
        slots = slots.drop_duplicates(["race_id", "created", "horse_no"], keep="last")
        got = latest.merge(
            slots[["race_id", "created", "horse_no", "value"]],
            on=["race_id", "created", "horse_no"],
            how="left",
            validate="many_to_one",
        )
        out[name][got["row"].to_numpy(dtype=np.int64)] = got["value"].to_numpy(dtype=float)
    return out


def _workouts(
    horses: np.ndarray, days: np.ndarray, last_day: np.ndarray, ran: np.ndarray, workouts
) -> dict[str, np.ndarray]:
    n = len(horses)
    out = {name: np.full(n, np.nan) for name in WORKOUT_FEATURES}
    if workouts is None:
        return out
    rows = workouts
    if "course" in rows:
        rows = rows.loc[rows["course"].eq(WORKOUT_COURSE).to_numpy(dtype=bool, na_value=False)]
    rows = rows.loc[rows["horse_id"].notna().to_numpy(dtype=bool)]
    wday, known = _days(rows["workout_date"])
    code, index = mf._codes(rows["horse_id"])
    times = _num(rows["split_mid_s"]) if "split_mid_s" in rows else np.full(len(rows), np.nan)
    key = (code * _SPAN + wday)[known]
    order = np.argsort(key, kind="stable")
    key, times = key[order], times[known][order]
    horse = index.get_indexer(horses).astype(np.int64) if len(index) else np.full(n, -1)
    start = days - WORKOUT_WINDOW_DAYS
    start = np.where(ran, np.maximum(start, last_day + 1), start)
    lo = np.searchsorted(key, horse * _SPAN + start, side="left")
    hi = np.searchsorted(key, horse * _SPAN + days, side="left")
    count = np.where(horse >= 0, hi - lo, 0)
    out["workouts_before"] = count.astype(float)
    for i in np.flatnonzero(count > 0):
        out["workout_best_3f_s"][i] = np.fmin.reduce(times[lo[i] : hi[i]])
        out["days_since_workout"][i] = days[i] - key[hi[i] - 1] % _SPAN
    return out


def _jrdb(card: pd.DataFrame, jrdb: pd.DataFrame) -> dict[str, np.ndarray]:
    keys = ["race_id", "horse_id"]
    rows = pd.DataFrame({k: _objects(card[k]).astype(str) for k in keys})
    found = pd.DataFrame(
        {
            **{k: _objects(jrdb[k]).astype(str) for k in keys},
            "jrdb_idm": _num(jrdb["kyi_idm"]),
        }
    ).drop_duplicates(keys)
    rows = rows.merge(found, on=keys, how="left", validate="many_to_one")
    return {"jrdb_idm": rows["jrdb_idm"].to_numpy(dtype=float)}


def features_at(
    card: pd.DataFrame,
    prepared: Prepared,
    *,
    at,
    race_date: date | None = None,
    mining_versions: pd.DataFrame | None = None,
    workouts: pd.DataFrame | None = None,
    jrdb: pd.DataFrame | None = None,
    prior: float = AE_PRIOR,
) -> pd.DataFrame:
    """`debut_features` on a prepared history; each card row's own race_date when `race_date` is
    None, and `at` one time or one per card row."""
    n = len(card)
    days = (
        np.full(n, mf._day_number(race_date), dtype=np.int64)
        if race_date is not None
        else mf._day_numbers(card["race_date"])
    )
    horses = _objects(card["horse_id"])
    pos = prepared.pedigree.get_indexer(horses) if len(prepared.pedigree) else np.full(n, -1)
    found = pos >= 0

    def of(values: np.ndarray | None) -> np.ndarray:
        if values is None or not len(values):
            return np.full(n, None, dtype=object)
        return np.where(found, values[np.maximum(pos, 0)], None)

    surface = _objects(card["surface"])
    band = _objects(distance_band(pd.Series(_num(card["distance_m"]))))
    out: dict[str, np.ndarray] = {}
    for p in _PARENTS:
        name = f"{p}_debut_ae"
        keys = _join(of(prepared.parents[p]), surface, band)
        out[name] = _cell_ae(prepared.cells[name], keys, days, prior)

    birth_known = found & _at(prepared.birth_known, pos, False).astype(bool)
    birth = _at(prepared.birth, pos, 0)
    sire = of(prepared.parents["sire"])
    year = _at(prepared.birth_year, pos, np.nan)
    first = pd.Series(sire, dtype=object).map(prepared.first_crop).to_numpy(dtype=float)
    crop = (year <= first).astype(float)
    out["first_crop_sire"] = np.where(birth_known & pd.notna(sire).astype(bool), crop, np.nan)
    out["age_days"] = np.where(birth_known, (days - birth).astype(float), np.nan)

    if "sale_price_yen" in card:
        price = _num(card["sale_price_yen"])
        sold = np.isfinite(price) & (price > 0)
        out["ln_sale_price"] = np.where(sold, np.log(np.where(sold, price, 1.0)), np.nan)
        out["has_sale"] = sold.astype(float)
    else:
        out["ln_sale_price"] = out["has_sale"] = np.full(n, np.nan)

    owner = prepared.cells.get("owner_debut_ae")
    out["owner_debut_ae"] = (
        _cell_ae(owner, _join(_objects(card["owner_code"])), days, prior)
        if owner is not None and "owner_code" in card
        else np.full(n, np.nan)
    )
    breeder = prepared.cells.get("breeder_debut_ae")
    out["breeder_debut_ae"] = (
        _cell_ae(breeder, _join(of(prepared.breeder)), days, prior)
        if breeder is not None
        else np.full(n, np.nan)
    )
    trainers = _join(_objects(card["trainer_code"]))
    out["trainer_debut_ae"] = _cell_ae(
        prepared.cells["trainer_debut_ae"], trainers, days, prior, window=TRAINER_WINDOW_DAYS
    )

    run = prepared.run_horses.get_indexer(horses).astype(np.int64)
    last = mf._last_lookup(prepared.run_key, run * _SPAN + days, run)
    ran = last >= 0
    last_day = _at(prepared.run_key, last, 0) % _SPAN
    out |= _workouts(horses, days, last_day, ran, workouts)
    out |= _mining(card, mining_versions, at)

    names = list(FEATURES)
    if jrdb is not None:
        out |= _jrdb(card, jrdb)
        names += JRDB_FEATURES
    result = pd.DataFrame(
        {"race_id": card["race_id"].to_numpy(), "horse_id": card["horse_id"].to_numpy()}
    )
    return result.assign(**{name: out[name] for name in names})


def debut_features(
    card: pd.DataFrame,
    history: pd.DataFrame,
    *,
    race_date: date,
    at,
    pedigree: pd.DataFrame,
    mining_versions: pd.DataFrame | None = None,
    prior: float = AE_PRIOR,
    owners: pd.DataFrame | None = None,
    workouts: pd.DataFrame | None = None,
    jrdb: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per card row: race_id, horse_id and `FEATURES` (with `JRDB_FEATURES` when `jrdb`
    is given) as known at `at` on race_date (module docstring)."""
    prepared = prepare(history, pedigree, owners=owners)
    return features_at(
        card,
        prepared,
        at=at,
        race_date=race_date,
        mining_versions=mining_versions,
        workouts=workouts,
        jrdb=jrdb,
        prior=prior,
    )


# --------------------------------------------------------------------------- the family


def mining_spec(**overrides) -> mining.MiningSpec:
    """The family's pre-registered mining spec; `overrides` replace its fields."""
    fields = {
        "family_id": FAMILY,
        "ticket": TICKET,
        "features": FEATURES,
        "checkpoints": CHECKPOINTS,
        "discovery_end": date(2019, 12, 31),
        "seed": TICKET,
        "member": MEMBER,
    }
    return mining.MiningSpec(**(fields | overrides))


def confirm(
    frame: pd.DataFrame,
    spec: mining.MiningSpec,
    discovery: mining.Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> mining.Confirmation:
    """`mining.confirm` of `spec` with its members named `debut_v1-t<k>` and
    `debut_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)


def frame_spec() -> dict:
    """The harness frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": FAMILY,
        "member": MEMBER,
        "features": list(FEATURES),
        "segments": list(SEGMENTS),
        "debut": f"a horse's first run in the frame's runs block from {RUNS_FIRST_YEAR} (JRA, NAR, "
        "overseas), counted from 00:00 JST of the next day; scratched entries and holdout days "
        "dropped; won and q_final from its race's priced runs (layoff_mining._ae_runs)",
        "ae": f"(wins + prior) / (sum q_final + prior), prior {AE_PRIOR}; 1.0 for no earlier debut",
        "pedigree": "jravan produce: sire, dam and dam sire as pedigree_breeding_ids "
        f"{PEDIGREE_SLOTS}, birth_date and breeder_code; every produce row (raced or not)",
        "parent_cells": "surface x studies.debut_members.distance_band, no time window",
        "owner": "the card's runner_extra_owner_code once its avail_utc <= t; a debut's owner "
        "from jravan runner_extras.owner_code",
        "trainer_debut_ae": f"the trainer's debuts over {TRAINER_WINDOW_DAYS} days",
        "sale": "the frame's sale block, sale_price_yen (known by 00:00 JST of race_date)",
        "workouts": f"jravan workouts, course {WORKOUT_COURSE}, after the last run's day and "
        f"within {WORKOUT_WINDOW_DAYS} days before race_date; best split_mid_s",
        "dm_tm": "jravan mining_prediction_versions: the latest version created by t, rule C",
        "fill": "each null feature: its race's mean at the same checkpoint, else 0",
        "rows": "the frame's spine from FRAME_START, race_class in segments; labels y_price, "
        "y_result; ln_q_proj from board_t11 / board_t6 Win prices by money_flow.harness_frame",
        "checkpoints": list(CHECKPOINTS),
        "nowcast_variant": flow.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame

_FRAME_COLUMNS = (
    "race_class",
    "surface",
    "distance_m",
    "trainer_code",
    "runner_extra_owner_code",
    "sale_price_yen",
)


def load_pedigree() -> pd.DataFrame:
    """Every jravan `produce` row as the pedigree: horse_id, sire_id, dam_id, dam_sire_id,
    birth_date, breeder_code."""
    path = paths.processed_dir("jravan") / "produce.parquet"
    table = pq.read_table(
        path, columns=["horse_id", "birth_date", "breeder_code", "pedigree_breeding_ids"]
    )
    ids = table.column("pedigree_breeding_ids")
    columns = {"horse_id": table.column("horse_id")}
    columns |= {name: pc.list_element(ids, slot) for name, slot in PEDIGREE_SLOTS.items()}
    columns |= {c: table.column(c) for c in ("birth_date", "breeder_code")}
    return pa.table(columns).to_pandas()


def load_prepared(last_year: int) -> Prepared:
    """The runs block from RUNS_FIRST_YEAR to `last_year`, the pedigree and the debut owners,
    prepared."""
    from horsetrack.countries.japan.frame.blocks.runs import load_runs
    from horsetrack.countries.japan.models.v0.store import read_store_table

    runs = load_runs(range(RUNS_FIRST_YEAR, last_year + 1), columns=list(HISTORY_COLUMNS))
    owners = read_store_table(
        "runner_extras",
        columns=["race_id", "horse_id", "owner_code"],
        start=date(RUNS_FIRST_YEAR, 1, 1),
        end=date(last_year, 12, 31),
        touches_price=False,
        source="jravan",
    ).to_pandas()
    return prepare(runs, load_pedigree(), owners=owners)


def _versions(year: int) -> pd.DataFrame:
    from horsetrack.countries.japan.jravan.mining import VERSIONS_FILENAME

    path = paths.processed_dir("jravan") / VERSIONS_FILENAME
    columns = ["race_id", "kind", "horse_no", "value", "data_kubun", "created_utc"]
    span = [("race_date", ">=", date(year, 1, 1)), ("race_date", "<=", date(year, 12, 31))]
    return pq.read_table(path, columns=columns, filters=span).to_pandas()


def _year_workouts(year: int, horses: Sequence[str]) -> pd.DataFrame:
    from horsetrack.countries.japan.models.v0.store import read_store_table

    where = (ds.field("course") == WORKOUT_COURSE) & ds.field("horse_id").isin(
        pa.array(sorted(set(horses)), pa.string())
    )
    return read_store_table(
        "workouts",
        columns=["horse_id", "workout_date", "split_mid_s"],
        start=date(year, 1, 1) - timedelta(days=WORKOUT_WINDOW_DAYS),
        end=date(year, 12, 31),
        touches_price=False,
        where=where,
        source="jravan",
    ).to_pandas()


def real_frame(
    years: Iterable[int],
    *,
    prepared: Prepared,
    nowcasts,
    echo=print,
    keep: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The harness frame of the real master frame's DEBUT and MAIDEN races, a year at a time
    (module docstring); only `keep` of the features when given, as float32."""
    from horsetrack.countries.japan.frame.load import load_frame

    names = list(FEATURES) if keep is None else list(dict.fromkeys(keep))
    parts = []
    for year in years:
        rows = load_frame([year], columns=[*flow.FRAME_LABEL_COLUMNS, *_FRAME_COLUMNS])
        segment = rows["race_class"].isin(SEGMENTS).to_numpy(dtype=bool, na_value=False)
        rows = rows.loc[segment & rows["horse_id"].notna().to_numpy(dtype=bool)]
        rows = rows.reset_index(drop=True)
        labels, boards = flow.labels_and_boards(rows)
        post = pd.to_datetime(rows["post_utc"], utc=True).reset_index(drop=True)
        owner_avail = pd.to_datetime(rows["runner_extra_avail_utc"], utc=True)
        card = pd.DataFrame(
            {
                "race_id": labels["race_id"],
                "race_date": labels["race_date"],
                "horse_id": labels["horse_id"],
                "horse_no": _num(rows["horse_no"]),
                "surface": _objects(rows["surface"]),
                "distance_m": _num(rows["distance_m"]),
                "trainer_code": _objects(rows["trainer_code"]),
                "sale_price_yen": _num(rows["sale_price_yen"]),
                "post_utc": post,
            }
        )
        owner = _objects(rows["runner_extra_owner_code"])
        horse_no = pd.Series(card["horse_no"]).fillna(-1).astype("int64")
        del rows
        versions = _versions(year)
        workouts = _year_workouts(year, card["horse_id"].tolist())
        feats = []
        for k in CHECKPOINTS:
            at = post - pd.Timedelta(minutes=k)
            known = (owner_avail.reset_index(drop=True) <= at).to_numpy(dtype=bool)
            made = features_at(
                card.assign(owner_code=np.where(known, owner, None)),
                prepared,
                at=at,
                mining_versions=versions,
                workouts=workouts,
            )
            made = made.assign(race_id=made["race_id"].astype(str))
            made = layoff.fill_unknown(made, names)[["race_id", "horse_id", *names]]
            feats.append(made.assign(horse_no=horse_no.to_numpy(), checkpoint=np.int64(k)))
        feats = pd.concat(feats, ignore_index=True).astype(dict.fromkeys(names, "float32"))
        part = flow.harness_frame(feats, boards=boards, labels=labels, nowcasts=nowcasts)
        echo(f"{year}: {len(part)} rows, {part['race_id'].nunique()} races")
        parts.append(part)
    if not parts:
        raise ValueError("no year to build")
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- the command


def _out_dir() -> Path:
    return paths.reports_dir() / "mining"


def _discovery_path() -> Path:
    return _out_dir() / f"{FAMILY}-discovery.json"


def _failed(registry: Registry, stage: str, error: str) -> None:
    registry.append(
        RunRecord(
            hypothesis_id=f"P{TICKET}",
            family_id=FRAME_FAMILY,
            variant=f"run:{stage}",
            ticket=TICKET,
            git_sha=mining._commit(),
            data_builds={},
            sources=mining.SOURCES,
            fold_scheme="none",
            components={"harness": "research/debut_mining.py"},
            params={"stage": stage, "spec_hash": _spec_hash(frame_spec())},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
    )


def _frame(registry: Registry, stage: str, years: list[int], keep=None) -> pd.DataFrame:
    """The frame spec frozen, then the harness frame of `years`; a failure is a failed record."""
    registry.freeze_family(FRAME_FAMILY, frame_spec())
    try:
        prepared = load_prepared(years[-1])
        return real_frame(
            years, prepared=prepared, nowcasts=flow._nowcasts(), echo=typer.echo, keep=keep
        )
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}")
        raise


debut_app = typer.Typer(
    no_args_is_help=True, help="#827: the debut and maiden pack, the member debut_v1."
)


@debut_app.command("discover")
def discover_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
) -> None:
    """Discovery on the development days to 2019-12-31 (registry records, private report)."""
    spec, registry = mining_spec(), default_registry("japan")
    frame = _frame(registry, "discovery", flow._years(first_year, spec.discovery_end.year))
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = mining.discover(
        frame.reset_index(drop=True), spec, registry=registry, out_dir=_out_dir()
    )
    body = {
        "family_id": FAMILY,
        "survivors": [dataclasses.asdict(s) for s in discovery.survivors],
        "tested": int(discovery.tested),
        "placebo_survivors": int(discovery.placebo_survivors),
        "table": json.loads(discovery.table.to_json(orient="records")),
    }
    path = write_report(_discovery_path(), json.dumps(body, indent=2) + "\n", sources=flow.SOURCES)
    typer.echo(
        f"tested {discovery.tested}, survivors {len(discovery.survivors)}, placebo survivors "
        f"{discovery.placebo_survivors}; discovery saved to {path}"
    )


@debut_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    discovery = flow.load_discovery(_discovery_path())
    body = mining.confirmation_spec(mining_spec(), discovery, n_boot=n_boot)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@debut_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files
    debut_v1-t<k> and debut_v1-placebo-t<k> and the committed registry summary."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    spec, registry = mining_spec(), default_registry("japan")
    discovery = flow.load_discovery(_discovery_path())
    keep = [s.feature for s in discovery.survivors]
    frame = _frame(registry, "confirmation", flow._years(first_year, last_year), keep=keep)
    result = confirm(frame, spec, discovery, registry=registry, out_dir=_out_dir(), n_boot=n_boot)
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    stages = ("discovery", "placebo-discovery", mining.CONFIRMATION, "frame")
    write_committed_summary(registry, families=tuple(f"{FAMILY}-{s}" for s in stages))
    typer.echo(f"{len(result.table)} rows; report {result.report}")
