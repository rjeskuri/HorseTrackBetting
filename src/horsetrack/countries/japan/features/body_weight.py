"""The concept `body_weight` (#1238; docs/feature-spec.md 2.4): the announced body weight, its
change from the last run, its deviation from the horse's own decayed normal and that deviation in
units of the horse's spread, and `first_weigh_in` for a true debut.

The announcement is the frame's runners block `card_weights` (`horse_wt_kg`, read with its own
availability column, spec 1.1). It counts for a row only where `card_weights_avail_utc` (the
runners rule's stamp, read from the block, never recomputed from the post time) is at or before the
decision time, post_utc minus 3 or 10 minutes; a null stamp or a row without a post time never
counts. Until then every feature of the row is NaN, `not_yet_available`, even where the history
alone would give a value.

A past weight is the `horse_wt_kg` of a row of the frame's long block `runs` (JRA-VAN: JRA, NAR and
overseas runs) that is not scratched and is known at the decision time (its `avail_utc`, 00:00 JST
of the day after its race_date, at or before it, so no run of the row's own day ever counts); a run
without a weight is skipped. Holdout days' runs are dropped in the scan. Every value is a float64 in
raw kilograms (spec 1.3: signed differences kept in their units); a missing one is NaN with one of
its declared reasons (spec 1.2):

- announced without a weight (`horse_wt_kg` null): the kilogram features `not_published`;
- a true debut (no known run in any jurisdiction, spec 1.5): the change, deviation and z
  `structurally_undefined`, `first_weigh_in` 1; a horse whose known runs carry no weight: the
  change, deviation and z `not_published`; fewer than two known weights or a zero spread: z
  `structurally_undefined`;
- an unset horse_id (JV-Data's all zeros: no run of it in the block): the history features and
  `first_weigh_in` `history_absent`; the announced weight is still present.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`); it reads the runs files up to the rows' last
year, column-scoped and narrowed to the rows' horses in the scan, and the card_weights files of the
rows' years narrowed to their races.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    decision_utc,
    development_days,
    year_files,
)
from horsetrack.countries.japan.frame.blocks.card import BLOCKS as CARD_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import BLOCKS as RUNS_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import RUNS_FIRST_YEAR, SCHEMA, UNSET_HORSE_ID
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, frame_dir

NAME = "body_weight"
HALF_LIFE_DAYS = 180.0  # the horse's normal: weight 0.5 ** (days before the race / this)
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
TOKYO = "Asia/Tokyo"
WEIGHTS_BLOCK = next(b for b in CARD_BLOCKS if b.name == "card_weights")
STAMP = "card_weights_avail_utc"
U, A = Reason.STRUCTURALLY_UNDEFINED, Reason.HISTORY_ABSENT
NP, NY = Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_CARD_IN = ("frame:spine", "frame:card_weights")
_HIST_IN = ("frame:spine", "frame:card_weights", "frame:runs")
_ANNOUNCED = (
    "card_weights (runners rule: the body-weight announcement) counts only where its "
    "card_weights_avail_utc, read from the block, is at or before the decision time, post_utc "
    "minus 3 or 10 minutes; a null stamp or no post time never counts; else not_yet_available"
)
_KNOWN = (
    f"{_ANNOUNCED}; runs: a past run counts once its avail_utc (horse_runs: 00:00 JST of the day "
    "after its race_date) is at or before the decision time; holdout days' runs are dropped in "
    "the scan"
)
_ERA = (
    "card_weights covers the frame's years (2003 on); a past run without a published weight (an "
    "overseas run, most often) is skipped"
)
_KG = "none: kilograms (spec 1.3, signed differences kept in their units)"
_DECAY = f"weights 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS)"
_HISTORY_REASONS = frozenset({U, A, NP, NY})


def _feature(
    name: str,
    formula: str,
    reasons: frozenset[Reason],
    *,
    inputs: tuple[str, ...] = _HIST_IN,
    availability: str = _KNOWN,
    transform: str = _KG,
) -> Feature:
    return Feature(
        name=name,
        concept=NAME,
        formula=formula,
        inputs=inputs,
        availability=availability,
        reasons=reasons,
        transform=transform,
        era_note=_ERA,
    )


BODY_WT_KG = _feature(
    "body_wt_kg",
    "the announced body weight (card_weights' horse_wt_kg); not_published when announced without "
    "one",
    frozenset({NP, NY}),
    inputs=_CARD_IN,
    availability=_ANNOUNCED,
    transform="none: kilograms",
)
BODY_WT_CHANGE_KG = _feature(
    "body_wt_change_kg",
    "the announced weight minus the newest known past weight (any jurisdiction; not the card's "
    "horse_wt_change_kg); not_published when no known run carries a weight",
    _HISTORY_REASONS,
)
BODY_WT_DEV_KG = _feature(
    "body_wt_dev_kg",
    "the announced weight minus the horse's decayed normal m = sum(w x) / sum(w) over its known "
    f"past weights x; {_DECAY}",
    _HISTORY_REASONS,
)
BODY_WT_Z = _feature(
    "body_wt_z",
    "body_wt_dev_kg / s, s = sqrt(sum(w (x - m)^2) / sum(w)) over the same weights; "
    "structurally_undefined with fewer than two known past weights or a zero spread",
    _HISTORY_REASONS,
    transform="none: a z-score within the horse",
)
FIRST_WEIGH_IN = _feature(
    "first_weigh_in",
    "1 for a true debut (no known run in any jurisdiction, a scratched entry being no run; spec "
    "1.5), else 0",
    frozenset({A, NY}),
    transform="none: 0 or 1",
)
FEATURES = (BODY_WT_KG, BODY_WT_CHANGE_KG, BODY_WT_DEV_KG, BODY_WT_Z, FIRST_WEIGH_IN)

# ---------------------------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------------------------


def _utc_ns(values: pd.Series) -> np.ndarray:
    """Aware times as int64 nanoseconds since the epoch (NaT: the largest int64, never known)."""
    stamps = pd.to_datetime(values, utc=True).dt.tz_localize(None)
    out = stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return np.where(stamps.isna().to_numpy(), np.iinfo(np.int64).max, out)


def _days(values: pd.Series) -> np.ndarray:
    return pd.to_datetime(values).to_numpy("datetime64[D]").astype(np.int64)


def _past_runs(horse_ids: Iterable[str], last_year: int) -> pd.DataFrame:
    """The non-scratched runs of `horse_ids` (horse_id, day, avail, kg) over the runs files up to
    `last_year` without holdout days; kg NaN where the run has no weight."""
    ids = sorted(set(horse_ids))
    folder = frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent
    files = year_files(folder, last_year)
    for path in files:
        add_input(path)
    columns = ["horse_id", "race_date", "avail_utc", "horse_wt_kg"]
    if ids and files:
        scratched = ds.field("is_scratched")
        keep = (
            development_days(date(RUNS_FIRST_YEAR, 1, 1), date(last_year, 12, 31))
            & ds.field("horse_id").isin(pa.array(ids, pa.string()))
            & (scratched.is_null() | ~scratched)
        )
        dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
        runs = dataset.to_table(columns=columns, filter=keep).to_pandas()
    else:
        runs = SCHEMA.empty_table().select(columns).to_pandas()
    return pd.DataFrame(
        {
            "horse_id": runs["horse_id"].astype(str),
            "day": _days(runs["race_date"]),
            "avail": _utc_ns(runs["avail_utc"]),
            "kg": pd.to_numeric(runs["horse_wt_kg"]).to_numpy(dtype=float, na_value=np.nan),
        }
    )


def _announcements(rows: pd.DataFrame) -> pd.DataFrame:
    """The card_weights rows (horse_wt_kg and its stamp) aligned to `rows` (missing: null), from
    the files of the rows' years narrowed to their races."""
    from horsetrack.countries.japan.features import form as form_feat

    keys = rows.loc[:, list(KEYS)].astype(str).reset_index(drop=True)
    wanted = pa.array(sorted(set(keys["race_id"])), pa.string())
    years = sorted({int(r.split(":")[1][:4]) for r in keys["race_id"]})
    overlay = form_feat.get_live_block_overlay(WEIGHTS_BLOCK.name)
    tables = []
    for year in years:
        path = frame_dir() / block_file(WEIGHTS_BLOCK, year)
        if not path.is_file():
            if overlay is None:
                build = f"horsetrack japan frame build --year {year} --block {WEIGHTS_BLOCK.name}"
                raise FileNotFoundError(f"{path} is missing: `{build}`")
            continue
        add_input(path)
        found = pq.read_table(
            path, columns=[*KEYS, "horse_wt_kg", STAMP], filters=ds.field("race_id").isin(wanted)
        )
        tables.append(found.to_pandas())
    if overlay is not None and not overlay.empty:
        ov = overlay.copy().astype({k: str for k in KEYS if k in overlay.columns})
        for col_req in [*KEYS, "horse_wt_kg", STAMP]:
            if col_req not in ov.columns:
                ov[col_req] = np.nan
        tables.append(ov[[*KEYS, "horse_wt_kg", STAMP]])
    if not tables:
        return keys.reindex(columns=[*KEYS, "horse_wt_kg", STAMP])
    found = pd.concat(tables, ignore_index=True).astype({k: str for k in KEYS})
    return keys.merge(found.drop_duplicates(list(KEYS), keep="last"), on=list(KEYS), how="left")


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _with_reason(values: np.ndarray, reason: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    return values, np.where(np.isnan(values), reason, None)


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The body-weight features of `rows` (keys, race_date, post_utc) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the body_weight rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    horse = rows["horse_id"].astype(str)
    unset = horse.str.contains(UNSET_HORSE_ID, regex=True).to_numpy(dtype=bool)
    at = decision_utc(rows, decision).reset_index(drop=True)
    day_start = pd.to_datetime(rows["race_date"]).dt.tz_localize(TOKYO).dt.tz_convert("UTC")
    at_ns = _utc_ns(at.where(at.notna(), day_start))
    today = _days(rows["race_date"])

    # the announcement: only where its stamp is at or before d (no post time: never)
    card = _announcements(rows)
    stamp = pd.to_datetime(card[STAMP], utc=True)
    announced = (stamp.notna() & at.notna() & (stamp <= at)).to_numpy(dtype=bool)
    kg = pd.to_numeric(card["horse_wt_kg"]).to_numpy(dtype=float, na_value=np.nan)
    kg = np.where(announced, kg, np.nan)

    # every (row, known past run) pair
    runs = _past_runs(horse[~unset], last_year)
    pairs = (
        pd.DataFrame({"row": np.flatnonzero(~unset), "horse_id": horse[~unset].to_numpy()})
        .merge(runs, on="horse_id", how="inner")
        .drop(columns="horse_id")
    )
    pairs = pairs[pairs["avail"].to_numpy() <= at_ns[pairs["row"].to_numpy(dtype=np.int64)]]
    debut = ~unset & (np.bincount(pairs["row"].to_numpy(dtype=np.int64), minlength=n) == 0)
    weighed = pairs[np.isfinite(pairs["kg"].to_numpy())].sort_values(["row", "day", "avail"])
    r = weighed["row"].to_numpy(dtype=np.int64)
    day, x = weighed["day"].to_numpy(dtype=np.int64), weighed["kg"].to_numpy(dtype=float)
    count = np.bincount(r, minlength=n)
    last = np.append(r[1:] != r[:-1], True) if len(r) else np.zeros(0, dtype=bool)
    newest = np.full(n, np.nan)
    newest[r[last]] = x[last]  # each row's pairs run oldest first: its last is the newest
    # the decayed normal and spread, centred on the newest weight (equal weights: exactly 0)
    w = 0.5 ** ((today[r] - day) / HALF_LIFE_DAYS)
    shifted = x - newest[r]
    mass = np.bincount(r, weights=w, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(r, weights=w * shifted, minlength=n) / mass
        var = np.bincount(r, weights=w * (shifted - mean[r]) ** 2, minlength=n) / mass
        spread = np.sqrt(var)
        change = kg - newest
        dev = change - mean
        z = np.where((count >= 2) & (spread > 0), dev / spread, np.nan)

    def why(*cases: tuple[np.ndarray, Reason], default: Reason) -> np.ndarray:
        conditions = [~announced, *(c for c, _ in cases)]
        choices = [NY.value, *(reason.value for _, reason in cases)]
        return np.select(conditions, choices, default.value).astype(object)

    history = ((unset, A), (debut, U), (np.isnan(kg), NP))
    columns = {
        BODY_WT_KG.name: _with_reason(kg, why(default=NP)),
        BODY_WT_CHANGE_KG.name: _with_reason(change, why(*history, default=NP)),
        BODY_WT_DEV_KG.name: _with_reason(dev, why(*history, default=NP)),
        BODY_WT_Z.name: _with_reason(z, why(*history, (count == 0, NP), default=U)),
        FIRST_WEIGH_IN.name: _with_reason(
            np.where(announced & ~unset, debut.astype(float), np.nan), why(default=A)
        ),
    }
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse,
            **{
                c: column
                for name, (values, reasons) in columns.items()
                for c, column in ((name, values), (name + REASON_SUFFIX, reasons))
            },
        }
    )


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the
    announcement and the runs known at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the body_weight live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study, wave 2
# (#1240, docs/experiments/missing-values-wave2-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
