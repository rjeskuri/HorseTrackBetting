"""The JRDB curated concept `jrdb` (#1213; docs/feature-spec.md 1.1, 1.2, 1.3, 1.5, 2.7).

Inputs: the frame blocks `jrdb_kyi`, `jrdb_cyb`, `jrdb_kka` (#910: `jrdb_<fam>_*` with
`jrdb_<fam>_avail_utc` and `has_jrdb_<fam>`) and `board_<cp>` for each cp of
`frame.checkpoints.CHECKPOINTS` that is built (#1199's grid and the legacy t11, t6; a tie in
avail_utc goes to the later name in that order), read column-scoped and joined to the spine on
(race_id, horse_id); and the JRDB year-pack check's excluded-field list (`jrdb.yearpack`). JOA is
the concept `jrdb_joa` (`jrdb_joa.py`, #1225), which shares this module's helpers; CHA is wave 2
and TYB a label: neither is read here.

Availability (spec 1.1): a JRDB item counts only where `jrdb_<fam>_avail_utc` is at or before the
decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a post time).
A missing item's reason, first match: a field the year-pack check excluded (or one the block lacks)
`build_failure`; a race day before `COVERAGE[<fam>]` `source_not_yet_existing`; the family did not
print the runner `not_published`; printed after the decision `not_yet_available`; a blank item
`not_published`.

- `INDICES`: frame columns kept as numbers (feature name = column name), KYI's seven marks
  (`MARKS`) among them: the mark code read as printed, a lower code a stronger mark (spec 2.7).
- `CODES`: code and letter fields kept as native categorical strings (a code the parser read as a
  number, 1.0, is "1"), never as numbers (spec 1.3: no ordinal reading without an established
  order). The two lists are explicit and disjoint, never inferred from the parser's kind.
- `KKA_GROUPS`: per KKA condition group g, `jrdb_kka_<g>_starts` (1st+2nd+3rd+out),
  `jrdb_kka_<g>_win_rate` and `jrdb_kka_<g>_top3_rate`, each rate (k + M p) / (n + M) with
  M = SHRINK_STARTS pseudo-starts and p the group's population rate on the race day: the pooled
  rate of every development KKA row of the race days strictly before it (all years), itself
  shrunk by BASE_STARTS pseudo-starts toward 1/FIELD_SIZE (win) and 3/FIELD_SIZE (top 3). So a
  later race day never changes an earlier row, and exposure 0 gives p.
- `jrdb_printed`: 1 where KYI printed the runner and it is available, 0 where KYI did not print it.
- `jrdb_base_odds_log_ratio`: ln(KYI base odds / the win odds of the runner's board row whose
  avail_utc is the latest at or before the decision time, over the built `board_<cp>` blocks);
  no eligible board: `not_yet_available`.
- `jrdb_idm_rank_gap`, `jrdb_total_index_rank_gap`: the index's rank in the race (1 = highest)
  minus the price rank (1 = lowest eligible board odds), over the race's runners with both.

No live builder yet: the frame holds no race-day JRDB rows (a follow-up). D21: every value built
here stays under the data dir.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import horsetrack.core.eval.holdout as holdout
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import decision_utc, year_files
from horsetrack.countries.japan.frame.checkpoints import CHECKPOINTS
from horsetrack.countries.japan.frame.spec import KEYS, add_input, frame_dir
from horsetrack.countries.japan.jrdb import yearpack

NAME = "jrdb"
COUNTRY = "japan"
PANEL = "runners"
TOKYO = "Asia/Tokyo"
FAMILIES = ("kyi", "cyb", "kka")
# The first race day of each family's member files (raw/jrdb year packs, #923).
COVERAGE: dict[str, date] = {
    "kyi": date(1999, 1, 5),
    "cyb": date(2000, 1, 5),
    "kka": date(2002, 4, 13),
}
# KYI's marks (spec 2.7: main indices as numbers): the mark code read as printed, a lower code a
# stronger mark. Members of INDICES only, never of CODES.
MARKS = tuple(
    f"jrdb_kyi_mark_{f}"
    for f in ("overall", "idm", "info", "jockey", "stable", "training", "upset")
)
INDICES = (
    *MARKS,
    *(
        f"jrdb_kyi_{f}"
        for f in (
            "idm",
            "jockey_index",
            "info_index",
            "total_index",
            "popularity_index",
            "training_index",
            "stable_index",
            "upset_index",
            "longshot_index",
            "ten_index",
            "pace_index",
            "agari_index",
            "position_index",
            "start_index",
            "late_start_rate",
            "jockey_exp_win_rate",
            "jockey_exp_top2_rate",
            "jockey_exp_top3_rate",
            "days_since_stabled",
            "runs_since_stabled",
        )
    ),
    "jrdb_cyb_workout_index",
    "jrdb_cyb_fitness_index",
    "jrdb_cyb_week_before_workout_index",
    *(
        f"jrdb_kka_{f}"
        for f in (
            "sire_turf_top2_pct",
            "sire_dirt_top2_pct",
            "sire_top2_avg_distance",
            "damsire_turf_top2_pct",
            "damsire_dirt_top2_pct",
            "damsire_top2_avg_distance",
        )
    ),
)
CODES = (
    *(
        f"jrdb_kyi_{f}"
        for f in (
            "running_style",
            "distance_aptitude",
            "improvement",
            "training_arrow_code",
            "stable_eval_code",
            "hoof_code",
            "heavy_aptitude_code",
            "class_code",
            "apprentice_code",
            "condition_class",
            "sex_code",
            "pace_forecast",
            "grazing_farm_rank",
        )
    ),
    *(
        f"jrdb_cyb_{f}"
        for f in (
            "fitness_change",
            "training_eval",
            "training_volume",
            "training_type",
            "training_focus",
        )
    ),
)
KKA_GROUPS = (
    "jra",
    "exchange",
    "other",
    "surface",
    "surface_distance",
    "track_distance",
    "rotation",
    "turn",
    "jockey",
    "going_good",
    "going_yielding",
    "going_heavy",
    "pace_slow",
    "pace_mid",
    "pace_high",
    "season",
    "draw",
    "jockey_distance",
    "jockey_track_distance",
    "jockey_trainer",
    "jockey_owner",
    "jockey_blinkers",
    "trainer_owner",
)
PLACES = ("1st", "2nd", "3rd", "out")
SHRINK_STARTS = 10.0  # M: the pseudo-starts a KKA rate is shrunk with (#1213 ruling)
BASE_STARTS = 100.0  # the pseudo-starts the population rate is shrunk with toward the base
FIELD_SIZE = 14.0  # a JRA field's typical size: base rates 1/14 (win) and 3/14 (top 3)
BASE_ODDS = "jrdb_kyi_base_odds"
PRINTED = "jrdb_printed"
RATIO = "jrdb_base_odds_log_ratio"
RANK_GAPS = {
    "jrdb_kyi_idm": "jrdb_idm_rank_gap",
    "jrdb_kyi_total_index": "jrdb_total_index_rank_gap",
}
BOARDS = tuple(f"board_{cp}" for cp in CHECKPOINTS)

_ITEM_REASONS = frozenset(
    {
        Reason.NOT_PUBLISHED,
        Reason.NOT_YET_AVAILABLE,
        Reason.SOURCE_NOT_YET_EXISTING,
        Reason.BUILD_FAILURE,
    }
)
_EXCLUDED_INPUT = "jrdb:yearpack excluded-field list"
_AVAIL = (
    "block: jrdb_{fam} (jrdb_pre_race rule, availability.yaml): an item counts only where "
    "jrdb_{fam}_avail_utc is at or before the decision time, post_utc - 3 or 10 minutes"
)
_REASONS_TEXT = (
    "build_failure for a field the year-pack check excluded; source_not_yet_existing before "
    "COVERAGE; not_published when not printed or blank; not_yet_available when printed after "
    "the decision"
)
_ERA = "JRDB member files from 1999 (KYI), 2000 (CYB), 2002 (KKA); the frame from 2003-10-04"


def _family(column: str) -> str:
    return column.split("_")[1]


def _declare(name: str, formula: str, inputs: tuple[str, ...], availability: str, **kw) -> Feature:
    fields = {
        "name": name,
        "concept": NAME,
        "formula": formula,
        "inputs": ("frame:spine", *inputs, _EXCLUDED_INPUT),
        "availability": availability,
        "reasons": _ITEM_REASONS,
        "transform": "none",
        "era_note": _ERA,
    }
    fields.update(kw)
    return Feature(**fields)


def _number_feature(column: str, formula: str = "", **kw) -> Feature:
    """A frame column kept as a number."""
    fam = _family(column)
    formula = formula or f"the {column} frame column as printed ({_REASONS_TEXT})"
    kw.setdefault("transform", "none: the block's number")
    return _declare(column, formula, (f"frame:jrdb_{fam}",), _AVAIL.format(fam=fam), **kw)


def _code_feature(column: str, **kw) -> Feature:
    """A code or letter field kept as a string."""
    fam = _family(column)
    return _declare(
        column,
        f"the {column} code as a string, 1.0 -> '1' ({_REASONS_TEXT})",
        (f"frame:jrdb_{fam}",),
        _AVAIL.format(fam=fam),
        transform="native categorical string (one-hot in a linear model); never a number",
        **kw,
    )


def _market_features(
    fam: str, printed: str, base_odds: str, ratio: str, gaps: dict[str, str], **kw
) -> list[Feature]:
    """One family's printed flag, base odds against the board and index rank against price rank."""
    source = f"frame:jrdb_{fam}"
    inputs = (source, *(f"frame:{b}" for b in BOARDS))
    board_rule = (
        _AVAIL.format(fam=fam) + "; the board row (board_<cp>) whose avail_utc is the latest at "
        "or before the decision time (board/availability, stamp + lag)"
    )
    out = [
        _declare(
            printed,
            f"1 where {fam.upper()} printed the runner and it is available, 0 where "
            f"{fam.upper()} did not print it",
            (source,),
            _AVAIL.format(fam=fam),
            reasons=frozenset({Reason.NOT_YET_AVAILABLE, Reason.SOURCE_NOT_YET_EXISTING}),
            transform="none: 0 or 1",
            **kw,
        ),
        _declare(
            ratio,
            f"ln({base_odds} / win odds of the latest eligible board row)",
            inputs,
            board_rule,
            transform="log ratio",
            **kw,
        ),
    ]
    for index, gap in gaps.items():
        out.append(
            _declare(
                gap,
                f"rank of {index} in the race (1 = highest) minus the rank of the latest eligible "
                "board win odds (1 = lowest), over the race's runners with both",
                inputs,
                board_rule,
                transform="signed rank difference",
                **kw,
            )
        )
    return out


def _features() -> tuple[Feature, ...]:
    out = []
    for column in INDICES:
        if column in MARKS:
            out.append(
                _number_feature(
                    column,
                    f"JRDB's {column} mark code read as printed, a number (a lower code is a "
                    f"stronger mark; spec 2.7) ({_REASONS_TEXT})",
                    transform="none: the mark code as printed, a number (lower = stronger mark, "
                    "spec 2.7)",
                )
            )
        else:
            out.append(_number_feature(column))
    out.extend(_code_feature(column) for column in CODES)
    kka = ("frame:jrdb_kka",)
    for g in KKA_GROUPS:
        counts = "+".join(f"jrdb_kka_{g}_{p}" for p in PLACES)
        out.append(
            _declare(
                f"jrdb_kka_{g}_starts",
                f"exposure: {counts}",
                kka,
                _AVAIL.format(fam="kka"),
                transform="none: a count (log1p in a linear model)",
            )
        )
        for suffix, k in (("win_rate", f"jrdb_kka_{g}_1st"), ("top3_rate", "1st+2nd+3rd")):
            out.append(
                _declare(
                    f"jrdb_kka_{g}_{suffix}",
                    f"({k} + M p) / (starts + M), M = {SHRINK_STARTS:g}, p the group's pooled "
                    "rate over the KKA rows of earlier race days",
                    kka,
                    _AVAIL.format(fam="kka"),
                    transform="shrunk rate toward the population mean, no future leakage",
                )
            )
    out.extend(_market_features("kyi", PRINTED, BASE_ODDS, RATIO, RANK_GAPS))
    return tuple(out)


# ------------------------------------------------------------------------------------------------
# Reading the frame blocks
# ------------------------------------------------------------------------------------------------


def _block_path(block: str, year: int) -> Path:
    return frame_dir() / PANEL / block / f"{year}.parquet"


def _read_block(
    block: str, year: int, columns: list[str], index: pd.MultiIndex, *, required: bool
) -> pd.DataFrame | None:
    """`columns` of `block`'s year file (those it has) aligned to the spine keys `index`."""
    path = _block_path(block, year)
    if not path.is_file():
        if required:
            raise FileNotFoundError(
                f"{path} is missing: `horsetrack japan frame build --year {year} --block {block}`"
            )
        return None
    add_input(path)
    names = set(pq.read_schema(path).names)
    take = [c for c in dict.fromkeys([*KEYS, *columns]) if c in names]
    frame = pq.read_table(path, columns=take).to_pandas()
    keys = pd.MultiIndex.from_frame(frame[list(KEYS)].astype(str))
    frame = frame.drop(columns=list(KEYS)).set_axis(keys)
    frame = frame.loc[~frame.index.duplicated(keep="first")]
    return frame.reindex(index).reset_index(drop=True)


@dataclass
class _Source:
    """A JRDB family's block on the spine rows: printed, available at the decision, early."""

    frame: pd.DataFrame
    printed: np.ndarray
    known: np.ndarray
    early: np.ndarray
    excluded: frozenset[str]


@dataclass
class _Item:
    value: pd.Series  # NaN / NA where missing
    ok: np.ndarray
    reason: np.ndarray  # object: None where present


def _source(
    fam: str,
    year: int,
    columns: list[str],
    index: pd.MultiIndex,
    at: pd.Series,
    day: pd.Series,
    excluded: frozenset[str],
    since: date,
) -> _Source:
    avail, has = f"jrdb_{fam}_avail_utc", f"has_jrdb_{fam}"
    frame = _read_block(f"jrdb_{fam}", year, [*columns, avail, has], index, required=True)
    assert frame is not None
    printed = (pd.to_numeric(frame[has], errors="coerce").fillna(0) == 1).to_numpy()
    if avail in frame:
        stamp = pd.to_datetime(frame[avail], utc=True)
    else:  # no avail column: nothing is known
        stamp = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[us, UTC]")
    on_time = (stamp <= at).to_numpy(bool)
    early = (day < pd.Timestamp(since)).to_numpy()
    return _Source(frame, printed, printed & on_time, early, excluded)


def _item(src: _Source, column: str) -> _Item:
    n = len(src.frame)
    broken = column in src.excluded or column not in src.frame
    raw = src.frame[column] if column in src.frame else pd.Series([np.nan] * n)
    blank = raw.isna().to_numpy()
    ok = src.known & ~blank & (not broken)
    reason = np.full(n, Reason.NOT_PUBLISHED.value, dtype=object)
    reason[src.printed & ~src.known] = Reason.NOT_YET_AVAILABLE.value
    reason[~src.printed] = Reason.NOT_PUBLISHED.value
    reason[src.early] = Reason.SOURCE_NOT_YET_EXISTING.value
    if broken:
        reason[:] = Reason.BUILD_FAILURE.value
    reason[ok] = None
    return _Item(raw, ok, reason)


def _number(item: _Item) -> pd.Series:
    return pd.to_numeric(item.value, errors="coerce").astype("float64").where(item.ok)


def _code(item: _Item) -> pd.Series:
    """The code as text: a number the parser read (1.0) as "1", a text as is; NA where missing."""
    numeric = pd.api.types.is_numeric_dtype(item.value)
    texts = []
    for value, ok in zip(item.value.tolist(), item.ok, strict=True):
        if not ok:
            texts.append(None)
        elif numeric:
            v = float(value)
            texts.append(str(int(v)) if v.is_integer() else repr(v))
        else:
            texts.append(str(value))
    return pd.Series(texts, dtype="string")


# ------------------------------------------------------------------------------------------------
# KKA: the population rate of earlier race days
# ------------------------------------------------------------------------------------------------


def _kka_columns(g: str) -> list[str]:
    return [f"jrdb_kka_{g}_{p}" for p in PLACES]


def _kka_daily(last_year: int) -> pd.DataFrame:
    """Per race day (all years to `last_year`, holdout days dropped), per group the summed starts
    (`<g>:n`), wins (`<g>:w`) and top-3 finishes (`<g>:t`) of the printed KKA rows."""
    folder = frame_dir() / PANEL / "jrdb_kka"
    wanted = [c for g in KKA_GROUPS for c in _kka_columns(g)]
    parts = []
    for path in year_files(folder, last_year):
        add_input(path)
        names = set(pq.read_schema(path).names)
        take = ["race_id", "has_jrdb_kka", *(c for c in wanted if c in names)]
        frame = pq.read_table(path, columns=take).to_pandas()
        frame = frame.loc[pd.to_numeric(frame["has_jrdb_kka"], errors="coerce").fillna(0) == 1]
        day = pd.to_datetime(frame["race_id"].astype(str).str.split(":").str[1])
        held = [d for d in day.drop_duplicates() if holdout.is_holdout_day(COUNTRY, d.date())]
        keep = ~day.isin(held)
        sums = {}
        for g in KKA_GROUPS:
            cols = _kka_columns(g)
            if not all(c in frame for c in cols):
                continue
            counts = frame[cols].astype("float64")
            valid = counts.notna().all(axis=1) & keep
            sums[f"{g}:n"] = counts.sum(axis=1).where(valid, 0.0)
            sums[f"{g}:w"] = counts[cols[0]].where(valid, 0.0)
            sums[f"{g}:t"] = counts[cols[:3]].sum(axis=1).where(valid, 0.0)
        if sums:
            parts.append(pd.DataFrame(sums).set_axis(day.to_numpy()).groupby(level=0).sum())
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).groupby(level=0).sum().sort_index()


def _kka_priors(daily: pd.DataFrame, day: pd.Series, g: str) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the group's population win and top-3 rates over the race days before its own."""
    base_w, base_t = 1.0 / FIELD_SIZE, 3.0 / FIELD_SIZE
    names = [f"{g}:n", f"{g}:w", f"{g}:t"]
    if daily.empty or not all(c in daily for c in names):
        sums = np.zeros((len(day), 3))
    else:
        cumulative = np.vstack([np.zeros((1, 3)), daily[names].cumsum().to_numpy()])
        before = np.searchsorted(daily.index.to_numpy(), day.to_numpy(), side="left")
        sums = cumulative[before]
    n, w, t = sums[:, 0], sums[:, 1], sums[:, 2]
    return (w + BASE_STARTS * base_w) / (n + BASE_STARTS), (t + BASE_STARTS * base_t) / (
        n + BASE_STARTS
    )


# ------------------------------------------------------------------------------------------------
# The board: the latest eligible row by avail
# ------------------------------------------------------------------------------------------------


def _board_odds(year: int, index: pd.MultiIndex, at: pd.Series) -> pd.Series:
    """Per row, the win odds of the board row with the latest avail_utc at or before `at`."""
    best_odds = pd.Series(np.nan, index=range(len(at)))
    best_avail = pd.Series(pd.NaT, index=range(len(at)), dtype="datetime64[us, UTC]")
    for b in BOARDS:
        odds_col, avail_col, has_col = f"{b}_win_odds", f"{b}_avail_utc", f"has_{b}"
        frame = _read_block(b, year, [odds_col, avail_col, has_col], index, required=False)
        if frame is None or not all(c in frame for c in (odds_col, avail_col, has_col)):
            continue
        odds = pd.to_numeric(frame[odds_col], errors="coerce").astype("float64")
        avail = pd.to_datetime(frame[avail_col], utc=True).astype("datetime64[us, UTC]")
        has = pd.to_numeric(frame[has_col], errors="coerce").fillna(0) == 1
        eligible = has & (odds > 0) & avail.notna() & (avail <= at)
        better = eligible & (best_avail.isna() | (avail >= best_avail))
        best_odds = odds.where(better, best_odds)
        best_avail = avail.where(better, best_avail)
    return best_odds


# ------------------------------------------------------------------------------------------------
# The build
# ------------------------------------------------------------------------------------------------


def _excluded_columns() -> frozenset[str]:
    add_input(yearpack.excluded_path())
    return frozenset(f"jrdb_{fam.lower()}_{field}" for fam, field in yearpack.read_excluded())


def _columns_of(fam: str) -> list[str]:
    named = [c for c in (*INDICES, *CODES) if _family(c) == fam]
    if fam == "kyi":
        named.append(BASE_ODDS)
    if fam == "kka":
        named += [c for g in KKA_GROUPS for c in _kka_columns(g)]
    return named


@dataclass
class _Spine:
    """The spine rows of a build, at their decision times, and the columns built for them."""

    rows: pd.DataFrame
    index: pd.MultiIndex
    day: pd.Series
    at: pd.Series
    out: dict[str, object]

    def put(self, name: str, values: pd.Series | np.ndarray, reason: np.ndarray) -> None:
        self.out[name] = values
        self.out[name + REASON_SUFFIX] = pd.Series(reason, dtype=object)


def _spine(rows: pd.DataFrame, decision: str) -> _Spine:
    rows = rows.reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[list(KEYS)].astype(str))
    day = pd.to_datetime(rows["race_date"])
    at = decision_utc(rows, decision)
    at = at.where(at.notna(), day.dt.tz_localize(TOKYO).dt.tz_convert("UTC"))
    return _Spine(rows, index, day, at, {k: rows[k].astype(str) for k in KEYS})


def _put_columns(
    sp: _Spine, src: dict[str, _Source], indices: tuple[str, ...], codes: tuple[str, ...]
) -> None:
    """The indices as numbers and the codes as strings, each from its family's block."""
    for column in indices:
        it = _item(src[_family(column)], column)
        sp.put(column, _number(it), it.reason)
    for column in codes:
        it = _item(src[_family(column)], column)
        sp.put(column, _code(it), it.reason)


def _put_market(
    sp: _Spine,
    src: _Source,
    year: int,
    printed: str,
    base_odds: str,
    ratio: str,
    gaps: dict[str, str],
) -> None:
    """One family's `_market_features`: printed flag, base odds ratio, index-price rank gaps."""
    flag = np.where(src.known, 1.0, np.where(src.printed, np.nan, 0.0))
    flag_reason = np.full(len(sp.rows), None, dtype=object)
    flag_reason[src.printed & ~src.known] = Reason.NOT_YET_AVAILABLE.value
    early = src.early & ~src.known
    flag[early] = np.nan
    flag_reason[early] = Reason.SOURCE_NOT_YET_EXISTING.value
    sp.put(printed, flag, flag_reason)

    odds = _board_odds(year, sp.index, sp.at).to_numpy()
    priced = ~np.isnan(odds)
    base_item = _item(src, base_odds)
    base = _number(base_item).to_numpy()
    base_ok = base_item.ok & (np.nan_to_num(base, nan=0.0) > 0)
    reason = base_item.reason.copy()
    reason[base_item.ok & ~base_ok] = Reason.NOT_PUBLISHED.value
    reason[base_ok & ~priced] = Reason.NOT_YET_AVAILABLE.value
    both = base_ok & priced
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(both, np.log(np.where(both, base / odds, 1.0)), np.nan)
    sp.put(ratio, log_ratio, reason)

    races = sp.rows["race_id"].astype(str)
    for column, gap in gaps.items():
        it = _item(src, column)
        value = _number(it)
        valid = it.ok & priced
        index_rank = value.where(valid).groupby(races).rank(ascending=False, method="min")
        price_rank = pd.Series(odds).where(valid).groupby(races).rank(method="min")
        reason = it.reason.copy()
        reason[it.ok & ~priced] = Reason.NOT_YET_AVAILABLE.value
        sp.put(gap, (index_rank - price_rank).where(valid).astype("float64").to_numpy(), reason)


def build(rows: pd.DataFrame, decision: str, year: int) -> pd.DataFrame:
    """Every feature of the concept for `rows` (keys, race_date, post_utc) of `year`."""
    sp = _spine(rows, decision)
    excluded = _excluded_columns()
    src = {
        f: _source(f, year, _columns_of(f), sp.index, sp.at, sp.day, excluded, COVERAGE[f])
        for f in FAMILIES
    }
    _put_columns(sp, src, INDICES, CODES)

    daily = _kka_daily(year)
    for g in KKA_GROUPS:
        items = [_item(src["kka"], c) for c in _kka_columns(g)]
        ok = np.logical_and.reduce([it.ok for it in items])
        reason = np.full(len(sp.rows), None, dtype=object)
        for it in reversed(items):  # the first count's reason wins, a build failure above all
            reason = np.where(pd.notna(it.reason), it.reason, reason)
        failed = np.logical_or.reduce([it.reason == Reason.BUILD_FAILURE.value for it in items])
        reason[failed] = Reason.BUILD_FAILURE.value
        reason[ok] = None
        first, second, third, rest = (_number(it).to_numpy() for it in items)
        starts = first + second + third + rest
        prior_w, prior_t = _kka_priors(daily, sp.day, g)
        sp.put(f"jrdb_kka_{g}_starts", np.where(ok, starts, np.nan), reason)
        win = (first + SHRINK_STARTS * prior_w) / (starts + SHRINK_STARTS)
        top3 = (first + second + third + SHRINK_STARTS * prior_t) / (starts + SHRINK_STARTS)
        sp.put(f"jrdb_kka_{g}_win_rate", np.where(ok, win, np.nan), reason.copy())
        sp.put(f"jrdb_kka_{g}_top3_rate", np.where(ok, top3, np.nan), reason.copy())

    _put_market(sp, src["kyi"], year, PRINTED, BASE_ODDS, RATIO, RANK_GAPS)
    return pd.DataFrame(sp.out)


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


FEATURES = _features()
# fill: chosen by the missing-value study (#1215, docs/experiments/missing-values-japan.md) at
# T-10; at T-3 its rerun chose otherwise (#1272, docs/experiments/missing-values-t3-japan.md)
CONCEPT = Concept(
    name=NAME,
    features=FEATURES,
    history=history,
    live=None,
    fill=Fill.RACE_MEAN,
    fill_by_decision={"T-3": Fill.FOLD_MEAN},
)
if not set(INDICES).isdisjoint(CODES):
    raise ValueError("jrdb: INDICES and CODES must be disjoint")
