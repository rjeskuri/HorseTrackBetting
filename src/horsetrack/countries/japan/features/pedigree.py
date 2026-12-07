"""The concept `pedigree` (#1239; docs/feature-spec.md 2.6, 1.5): sire and dam-sire aptitude, the
precocity of the sire's and the dam's offspring, the dam's produce record, the breeder's record and
the sale price relative to its sale.

A start is a non-scratched JRA row (jurisdiction "jra") of the frame's long block `runs`, counted
for a row once known: its `avail_utc` (00:00 JST of the day after its race_date) at or before the
decision time, post_utc minus 3 or 10 minutes (00:00 JST of the race day without a post time), so
no start of the row's own race day counts. Holdout days' runs are dropped in the scan. A start is a
win when finish_pos is 1 and a top 3 when finish_pos <= 3; its market probability q = (1 /
win_odds) / (the sum of 1 / win_odds over its race's non-scratched rows with a price); a start
without a price has no q. Its career position counts the horse's non-scratched runs in any
jurisdiction (holdout days dropped) in (race_date, race_id) order: 0 for its debut, below
FIRST_RUNS for its first 3 runs.

Each horse's sire, dam, dam sire and the lineage ids of its sire and dam sire come from the frame's
`pedigree` block, its birth date and breeder code from `horse_static`: the runner's own row for the
runner, and for every other horse its latest development row with the block's flag set among the
spine years up to the row's year. The tables, over the starts S that count for the runner:

- `sire` / `dam_sire`: the starts of the horses with the runner's sire / dam sire in the current
  race's cell: (surface, distance band, going group), the band the number of DISTANCE_BOUNDS the
  distance exceeds, the group GOING_GROUPS'; the current race's from `card` (surface,
  distance_m) and `card_going` (going), each counted once its avail stamp is at or before the
  decision time; a past start's from its own runs row;
- `sire_debut` / `sire_first3`: the sire's offspring's starts at career position 0 / below
  FIRST_RUNS, in any cell;
- `dam_produce`, `dam_debut`, `dam_first3`: the dam's earlier foals' (birth date before the
  runner's) starts, debut starts and first-3 starts;
- `breeder`: the starts of the other horses with the runner's breeder code.

Leave-one-out: no start of the runner itself ever counts in its tables. A start weighs w = 0.5 **
(days from its race date to the row's / HALF_LIFE_DAYS). Per table, W, Y and T3 are the weighted
starts, wins and top 3s of S, Yp and Ep the weighted wins and q of its priced starts, and m_win
and m_top3 the population's weighted rates over every JRA start of the table's kind known at the
decision time, the runner's own included (the cell's for `sire` and `dam_sire`, every debut or
first-3 start for the precocity tables, every start for `dam_produce` and `breeder`); with K =
PRIOR_STARTS: `<table>_win_rate` = (Y + K m_win) / (W + K), `<table>_top3_rate` = (T3 + K
m_top3) / (W + K), `<table>_ae` = (Yp + K m_win) / (Ep + K m_win) and `<table>_starts` = the
count of S, so a table without a start reads (m_win, m_top3, 1.0) with exposure 0. The population
floor (#1296): a cell with fewer than THIN_STARTS starts (raw, the runner's own included) is thin,
and `sire` and `dam_sire` then take m_win and m_top3 from every JRA start (the global JRA rates)
instead of the cell's; the other populations are JRA-wide and need no floor. The level rule
(`sire`, `dam_sire`): a parent with fewer than THIN_STARTS starts in the cell takes its line's
values there (every horse whose parent in the same role carries the parent's lineage id, the
runner excluded), its own count kept as `<table>_starts`; a parent without a lineage id keeps its
own values however thin.

`sale_price_rel` = ln(sale_price_yen / the median price of its sale): the sale (sale_code,
sale_date) of the runner's `sale` row, counted once its sale_avail_utc is at or before the decision
time; the median (numpy's) over the distinct horses carrying that sale on a development sale row of
a race day on or before the row's, the runner included.

Every value is a float64; a missing one is NaN with one of its declared reasons (spec 1.2): an
unset horse_id (JV-Data's all zeros), a horse without a pedigree row or a null parent id has every
table of that parent `history_absent`, as do the dam tables without the runner's birth date and
`breeder` without its breeder code; `sire_*` and `dam_sire_*` are `not_published` without the
current race's going (or card) and `not_yet_available` while its stamp is after the decision
time; `sale_price_rel` is `observed_absence` without a sale on the row, `not_yet_available` while
its sale is not yet known, `not_published` for a sale without a positive price and
`history_absent` for an unset horse_id.

History and live are one function: the history builder hands it the year's spine, the live builder
the day's card (`{"card": <the day's spine rows>}`); both read the runs files and the blocks' spine
years up to the rows' last year, column-scoped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.countries.japan.features import form
from horsetrack.countries.japan.features.registry import (
    REASON_SUFFIX,
    Concept,
    Feature,
    Fill,
    Reason,
)
from horsetrack.countries.japan.features.store import (
    SPINE,
    decision_utc,
    development_days,
    year_files,
)
from horsetrack.countries.japan.frame.blocks.runs import BLOCKS as RUNS_BLOCKS
from horsetrack.countries.japan.frame.blocks.runs import RUNS_FIRST_YEAR, SCHEMA, UNSET_HORSE_ID
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, frame_dir

NAME = "pedigree"
HALF_LIFE_DAYS = 730.0  # a start weighs 0.5 ** (days before the row's race date / this)
PRIOR_STARTS = 20.0  # K: the shrinkage prior's strength, in weighted starts
THIN_STARTS = 20  # the level rule: a parent with fewer starts in the cell takes its line's values
FIRST_RUNS = 3  # the first-3 tables: career positions 0, 1 and 2
DISTANCE_BOUNDS = (1300, 1899, 2100, 2700)  # form's bands: the number of bounds a distance exceeds
GOING_GROUPS = {"GOOD": "good", "GOOD TO YIELDING": "off", "SOFT": "off", "HEAVY": "off"}
TABLES = (
    "sire", "dam_sire", "sire_debut", "sire_first3", "dam_produce", "dam_debut", "dam_first3",
    "breeder",
)  # fmt: skip
CELL_TABLES = ("sire", "dam_sire")
STATS = ("win_rate", "top3_rate", "ae", "starts")
ROW_COLUMNS = (*KEYS, "race_date", "post_utc")
TOKYO = "Asia/Tokyo"
EPOCH_DAY = 10957  # 2000-01-01 (days since 1970): the decay's fixed reference, cancelled in values
A, NP, NY = Reason.HISTORY_ABSENT, Reason.NOT_PUBLISHED, Reason.NOT_YET_AVAILABLE
OA = Reason.OBSERVED_ABSENCE
_PED = ("ped_sire_id", "ped_dam_id", "ped_dam_sire_id", "ped_sire_lineage_id")
_PED += ("ped_dam_sire_lineage_id",)

# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------

_KNOWN = (
    "runs: a start counts once its avail_utc (horse_runs: 00:00 JST of the day after its "
    "race_date) is at or before the decision time, post_utc minus 3 or 10 minutes (00:00 JST of "
    "the race day without a post time); holdout days' runs are dropped in the scan; pedigree and "
    "horse_static are static (known at any t), read on the development rows of the spine years up "
    "to the row's"
)
_CELL_KNOWN = (
    f"{_KNOWN}; the current race's cell from card (00:00 JST of race_date) and card_going (the "
    "races gate, card_going_avail_utc), each only where its stamp is at or before the decision "
    "time, else not_yet_available"
)
_ERA = (
    "the frame's pedigree and horse_static blocks start in 2003, so a JRA start counts in a "
    "parent's or breeder's table only for a horse with a spine row from 2003 to the row's year "
    "(earlier starts of horses retired before 2003 are not seen; the tables burn in over 2003 to "
    "about 2005, the decay fading the gap); runs hold JRA starts from 1954"
)
_ERA_LINE = f"{_ERA}; lineage ids are null for most sires and dam sires, so the level rule is rare"
_CELL_IN = ("frame:spine", "frame:runs", "frame:pedigree", "frame:card", "frame:card_going")
_SIRE_IN = ("frame:spine", "frame:runs", "frame:pedigree")
_DAM_IN = ("frame:spine", "frame:runs", "frame:pedigree", "frame:horse_static")
_BREEDER_IN = ("frame:spine", "frame:runs", "frame:horse_static")
_SCOPE = {
    "sire": (
        "the starts of the sire's other offspring (ped_sire_id) in the current race's cell "
        "(surface, distance band, going group); the level rule: below THIN_STARTS of them, the "
        "values of the sire's line (horses whose ped_sire_lineage_id is the runner's), starts kept",
        _CELL_IN,
    ),
    "dam_sire": (
        "the starts of the other horses with the runner's dam sire (ped_dam_sire_id) in the "
        "current race's cell; the level rule: below THIN_STARTS of them, the values of the "
        "dam-sire line (horses whose ped_dam_sire_lineage_id is the runner's), starts kept",
        _CELL_IN,
    ),
    "sire_debut": (
        "the sire's other offspring's starts that were that horse's debut (career position 0, "
        "its runs counted in any jurisdiction), in any cell",
        _SIRE_IN,
    ),
    "sire_first3": (
        "the sire's other offspring's starts among that horse's first FIRST_RUNS runs (any "
        "jurisdiction), in any cell",
        _SIRE_IN,
    ),
    "dam_produce": (
        "every start of the dam's earlier foals (ped_dam_id, horse_birth_date before the runner's)",
        _DAM_IN,
    ),
    "dam_debut": ("the dam's earlier foals' debut starts", _DAM_IN),
    "dam_first3": ("the dam's earlier foals' starts among their first FIRST_RUNS runs", _DAM_IN),
    "breeder": (
        "every start of the other horses with the runner's breeder code (horse_breeder_code)",
        _BREEDER_IN,
    ),
}
_POPULATION = {
    "sire": "every JRA start in the cell (every JRA start when the cell has fewer than "
    "THIN_STARTS)",
    "dam_sire": "every JRA start in the cell (every JRA start when the cell has fewer than "
    "THIN_STARTS)",
    "sire_debut": "every debut JRA start",
    "sire_first3": "every first-3 JRA start",
    "dam_produce": "every JRA start",
    "dam_debut": "every debut JRA start",
    "dam_first3": "every first-3 JRA start",
    "breeder": "every JRA start",
}
_ABSENT = {
    "sire": "an unset horse_id, no pedigree row or no sire id",
    "dam_sire": "an unset horse_id, no pedigree row or no dam sire id",
    "sire_debut": "an unset horse_id, no pedigree row or no sire id",
    "sire_first3": "an unset horse_id, no pedigree row or no sire id",
    "dam_produce": "an unset horse_id, no pedigree row, no dam id or no birth date",
    "dam_debut": "an unset horse_id, no pedigree row, no dam id or no birth date",
    "dam_first3": "an unset horse_id, no pedigree row, no dam id or no birth date",
    "breeder": "an unset horse_id, no horse_static row or no breeder code",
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


def _declarations() -> tuple[Feature, ...]:
    decay = (
        f"w = 0.5 ** (days before the race / {HALF_LIFE_DAYS:g}) (HALF_LIFE_DAYS), K = "
        f"{PRIOR_STARTS:g} (PRIOR_STARTS), m_win and m_top3 the weighted rates of"
    )
    loo = "never a start of the runner itself (leave-one-out)"
    out = []
    for table in TABLES:
        scope, inputs = _SCOPE[table]
        cell = table in CELL_TABLES
        reasons = frozenset({A, NP, NY}) if cell else frozenset({A})
        missing = f"history_absent for {_ABSENT[table]}"
        if cell:
            missing += (
                "; not_published without the current race's going (card_going) or card, "
                "not_yet_available while its stamp is after the decision time"
            )
        common = {
            "inputs": inputs,
            "availability": _CELL_KNOWN if cell else _KNOWN,
            "era_note": _ERA_LINE if cell else _ERA,
        }
        population = f"{decay} {_POPULATION[table]} known at the decision time"
        texts = {
            "win_rate": (
                f"(Y + K m_win) / (W + K) over S = {scope}, {loo}; Y = sum w*win, W = sum w; "
                f"{population}; {missing}",
                "none: a shrunk rate, 0 to 1",
            ),
            "top3_rate": (
                f"(T3 + K m_top3) / (W + K) over S = {scope}, {loo}; T3 = sum w*(finish_pos <= "
                f"3); {population}; {missing}",
                "none: a shrunk rate, 0 to 1",
            ),
            "ae": (
                f"(Yp + K m_win) / (Ep + K m_win) over S = {scope}, {loo}; Yp = sum w*win and Ep "
                "= sum w*q over S's priced starts, q = (1/win_odds) / the sum of 1/win_odds over "
                f"the race's priced runners: actual over market-expected wins, pulled to 1; "
                f"{population}; {missing}",
                "none: a ratio around 1 (ln in the model step where tested)",
            ),
            "starts": (
                f"the number of starts in S = {scope}, {loo} (the exposure; the parent's own "
                f"count under the level rule); {missing}",
                "none: a raw count (log1p in the model step where tested)",
            ),
        }
        for stat in STATS:
            formula, transform = texts[stat]
            out.append(_feature(f"{table}_{stat}", formula, reasons, transform=transform, **common))
    out.append(
        _feature(
            "sale_price_rel",
            "ln(sale_price_yen / the median price of the runner's sale (sale_code, sale_date)), "
            "the median (numpy's) over the distinct horses carrying that sale on a sale row of a "
            "race day on or before the row's, the runner included; observed_absence without a "
            "sale on the row (never sold at a market), not_yet_available while its "
            "sale_avail_utc is after the decision time, not_published without a positive price, "
            "history_absent for an unset horse_id",
            frozenset({A, OA, NY, NP}),
            inputs=("frame:spine", "frame:sale"),
            availability=(
                "sale: the runner's sale counts once its sale_avail_utc (00:00 JST of the day "
                "after the sale's last day) is at or before the decision time; the median reads "
                "the development sale rows of race days on or before the row's"
            ),
            transform="ln of a price ratio",
            era_note=(
                "the sale block holds JRA-VAN's HOSN market sales (no private sales); the "
                "frame's sale rows start in 2003, so a sale's median grows with its lots' races"
            ),
        )
    )
    return tuple(out)


FEATURES = _declarations()

# ---------------------------------------------------------------------------------------------
# The runs and the frame's static blocks (shared with `attributes`)
# ---------------------------------------------------------------------------------------------

_RUN_BASE = ("horse_id", "race_id", "race_date", "jurisdiction", "finish_pos", "win_odds")
_RUN_BASE += ("avail_utc",)


@dataclass(frozen=True)
class _Runs:
    """The development days' non-scratched runs of the runs files up to a year, sorted by
    (horse_id, race_date, race_id): `frame` holds per run `horse` and `race` (codes into `horses`
    and `races`), `day` (days since 1970), `avail` (UTC ns), `jurisdiction`, `win`, `top3`, `q`
    (NaN without a price), `pos` (the career position), the extra columns read and, when asked
    for, `first_call` (form's first position of running_positions, NaN without one)."""

    frame: pd.DataFrame
    horses: pd.Index
    races: pd.Index


def _read_runs(last_year: int, extra: Sequence[str] = (), *, first_call: bool = False) -> _Runs:
    folder = frame_dir() / block_file(RUNS_BLOCKS[0], 0).parent
    files = year_files(folder, last_year)
    calls = ["running_positions"] if first_call else []
    wanted = list(dict.fromkeys([*_RUN_BASE, *extra, *calls]))
    if files:
        for path in files:
            add_input(path)
        scratched = ds.field("is_scratched")
        keep = development_days(date(RUNS_FIRST_YEAR, 1, 1), date(last_year, 12, 31)) & (
            scratched.is_null() | ~scratched
        )
        dataset = ds.dataset([str(p) for p in files], schema=SCHEMA, format="parquet")
        table = dataset.to_table(columns=wanted, filter=keep)
    else:
        table = SCHEMA.empty_table().select(wanted)
    order = pc.sort_indices(table, [(k, "ascending") for k in ("horse_id", "race_date", "race_id")])
    table = table.take(order)
    first = form._first_call(table.column("running_positions")) if first_call else None
    table = table.drop_columns(calls)
    codes = {}
    for key in ("horse_id", "race_id"):
        encoded = pc.dictionary_encode(table.column(key).combine_chunks())
        codes[key] = (
            encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64),
            pd.Index(encoded.dictionary.to_pylist(), dtype=object),
        )
    frame = table.drop_columns(["horse_id", "race_id"]).to_pandas(
        strings_to_categorical=True, date_as_object=False
    )
    del table
    horse, horses = codes["horse_id"]
    race, races = codes["race_id"]
    finish, odds = form._num(frame["finish_pos"]), form._num(frame["win_odds"])
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.where(odds > 0, 1.0 / odds, np.nan)
    priced = np.isfinite(inverse)
    total = np.bincount(race, weights=np.where(priced, inverse, 0.0), minlength=len(races))
    out = pd.DataFrame(
        {
            "horse": horse,
            "race": race,
            "day": pd.to_datetime(frame["race_date"]).to_numpy("datetime64[D]").astype(np.int64),
            "avail": form._utc_ns(frame["avail_utc"]),
            "jurisdiction": frame["jurisdiction"],
            "win": (finish == 1).astype(float),
            "top3": (finish <= 3).astype(float),
            "q": np.where(priced, inverse / np.where(priced, total[race], 1.0), np.nan),
            "pos": form._group_rank(horse),
        }
    )
    for column in extra:
        out[column] = frame[column].to_numpy()
    if first is not None:
        out["first_call"] = first
    return _Runs(out, horses, races)


def _static_rows(block: str, columns: Sequence[str], last_year: int) -> pd.DataFrame:
    """The block's rows (keys and `columns`) on the development days of every spine year up to
    `last_year`, in year order; a missing file is a FileNotFoundError."""
    spine_folder = frame_dir() / block_file(SPINE, 0).parent
    frames = []
    for spine_path in year_files(spine_folder, last_year):
        year = int(spine_path.stem)
        path = frame_dir() / "runners" / block / f"{year}.parquet"
        if not path.is_file():
            build = f"horsetrack japan frame build --year {year} --block {block}"
            raise FileNotFoundError(f"{path} is missing: `{build}`")
        add_input(spine_path)
        add_input(path)
        days = development_days(date(year, 1, 1), date(year, 12, 31))
        races = pc.unique(pq.read_table(spine_path, columns=["race_id"], filters=days)["race_id"])
        found = pq.read_table(
            path, columns=[*KEYS, *columns], filters=ds.field("race_id").isin(races)
        )
        frames.append(found.to_pandas())
    if not frames:
        return pd.DataFrame(columns=[*KEYS, *columns])
    return pd.concat(frames, ignore_index=True)


def _horse_map(block: str, columns: Sequence[str], flag: str, last_year: int) -> pd.DataFrame:
    """Per horse_id (not unset), `columns` of its latest development row with `flag` 1."""
    found = _static_rows(block, [*columns, flag], last_year)
    keep = (form._num(found[flag]) == 1) & ~_unset(found["horse_id"])
    found = found.loc[keep, ["horse_id", *columns]].astype({"horse_id": str})
    return found.drop_duplicates("horse_id", keep="last").set_index("horse_id")


def _unset(horse_ids: pd.Series) -> np.ndarray:
    return horse_ids.astype(str).str.fullmatch(UNSET_HORSE_ID.strip("^$")).to_numpy(dtype=bool)


def _codes(*arrays: object) -> list[np.ndarray]:
    """Shared integer codes of the values of `arrays` (missing: -1)."""
    parts = [np.asarray(a, dtype=object) for a in arrays]
    codes, _ = pd.factorize(pd.Series(np.concatenate(parts) if parts else [], dtype=object))
    bounds = np.cumsum([len(p) for p in parts])[:-1]
    return [c.astype(np.int64) for c in np.split(codes, bounds)]


def _combine(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """One code per (a, b) with b in 0..size-1; -1 where either is missing."""
    return np.where((a >= 0) & (b >= 0), a * size + b, -1)


def _first_reason(n: int, *cases: tuple[np.ndarray, Reason]) -> np.ndarray:
    """Per row, the reason of the first case that holds (None where none does)."""
    why = np.full(n, None, dtype=object)
    for holds, reason in reversed(cases):
        why[np.asarray(holds, dtype=bool)] = reason.value
    return why


def _day_numbers(values: object) -> np.ndarray:
    """Dates as days since 1970 (float; NaN where missing)."""
    stamps = pd.to_datetime(pd.Series(np.asarray(values, dtype=object)), errors="coerce")
    return (stamps - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=float, na_value=np.nan)


def _decision_ns(rows: pd.DataFrame, decision: str) -> tuple[np.ndarray, np.ndarray]:
    """Each row's decision time (UTC ns; 00:00 JST of the race day without a post time) and its
    race date (days since 1970)."""
    at = decision_utc(rows, decision).reset_index(drop=True)
    day = pd.to_datetime(rows["race_date"]).reset_index(drop=True)
    day_start = day.dt.tz_localize(TOKYO).dt.tz_convert("UTC")
    at_ns = form._utc_ns(at.where(at.notna(), day_start))
    return at_ns, day.to_numpy("datetime64[D]").astype(np.int64)


class _Prefix:
    """Running sums (or maxima) of start quantities per group, in the order the starts become
    known: `at(group, time)` gives, per query, the starts of its group known at its time (avail
    at or before it) and their sums. Each group's running values depend only on its own starts
    in (avail, input) order, so a value never changes with starts known later."""

    def __init__(
        self, group: np.ndarray, avail: np.ndarray, values: np.ndarray, how: str = "cumsum"
    ) -> None:
        keep = group >= 0
        g, t = group[keep].astype(np.int64), avail[keep]
        order = np.lexsort((t, g))
        g, t = g[order], t[order]
        self.times = np.unique(t)
        self.span = len(self.times) + 1
        self.key = g * self.span + np.searchsorted(self.times, t)
        values = np.asarray(values, dtype=float)
        values = (values[:, None] if values.ndim == 1 else values)[keep][order]
        if values.shape[1] and len(g):
            grouped = pd.DataFrame(values).groupby(g, sort=False)
            self.sums = getattr(grouped, how)().to_numpy(dtype=float)
        else:
            self.sums = values

    def at(self, group: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok = group >= 0
        g = np.where(ok, group, 0).astype(np.int64) * self.span
        lo = np.searchsorted(self.key, g, "left")
        hi = np.searchsorted(self.key, g + np.searchsorted(self.times, time, "right"), "left")
        count = np.where(ok, hi - lo, 0)
        sums = np.zeros((len(group), self.sums.shape[1]))
        has = count > 0
        sums[has] = self.sums[hi[has] - 1]
        return count, sums


def _weights(day: np.ndarray, half_life: float) -> np.ndarray:
    """A start's weight relative to EPOCH_DAY; times _scale(row's day) it is the row's weight."""
    return np.exp2((day - EPOCH_DAY) / half_life)


def _scale(today: np.ndarray, half_life: float) -> np.ndarray:
    return np.exp2((EPOCH_DAY - today) / half_life)


def _out_columns(values: dict[str, np.ndarray], reasons: dict[str, np.ndarray]) -> dict:
    """Value and reason columns: the reason only where the value is NaN (history_absent where a
    value is NaN without a stated reason)."""
    out = {}
    for name, value in values.items():
        value = np.asarray(value, dtype=float)
        why = np.asarray(reasons[name], dtype=object)
        why = np.where(pd.isna(why), A.value, why)
        out[name] = value
        out[name + REASON_SUFFIX] = np.where(np.isnan(value), why, None)
    return out


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _cells(surface: object, distance: object, going: object, surfaces: list) -> np.ndarray:
    """The cell code of each (surface, distance, going): -1 where one is missing or unknown."""
    surface = pd.Series(np.asarray(surface, dtype=object))
    code = pd.Categorical(surface, categories=surfaces).codes.astype(np.int64)
    distance = np.asarray(distance, dtype=float)
    band = np.searchsorted(DISTANCE_BOUNDS, np.where(np.isfinite(distance), distance, 0), "left")
    groups = sorted(set(GOING_GROUPS.values()))
    group = (
        pd.Series(np.asarray(going, dtype=object))
        .map(GOING_GROUPS)
        .map({g: k for k, g in enumerate(groups)})
    )
    group = group.to_numpy(dtype=float, na_value=np.nan)
    ok = (code >= 0) & np.isfinite(distance) & np.isfinite(group)
    cell = (code * (len(DISTANCE_BOUNDS) + 1) + band) * len(groups) + np.nan_to_num(group)
    return np.where(ok, cell, -1).astype(np.int64)


def _rates(
    sums: np.ndarray,
    count: np.ndarray,
    scale: np.ndarray,
    population: np.ndarray,
    k: float = PRIOR_STARTS,
) -> dict[str, np.ndarray]:
    """The four stats of a table from its sums (w, w*win, w*top3, w*win priced, w*q priced),
    relative to EPOCH_DAY, and its population's sums; K = `k`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m_win = population[:, 1] / population[:, 0]
        m_top3 = population[:, 2] / population[:, 0]
    weight, wins, top3, priced_wins, expected = (sums[:, j] * scale for j in range(5))
    return {
        "win_rate": (wins + k * m_win) / (weight + k),
        "top3_rate": (top3 + k * m_top3) / (weight + k),
        "ae": (priced_wins + k * m_win) / (expected + k * m_win),
        "starts": count.astype(float),
    }


def build(rows: pd.DataFrame, decision: str, last_year: int) -> pd.DataFrame:
    """The pedigree features of `rows` (keys, race_date, post_utc) at `decision`."""
    missing = [c for c in ROW_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"the pedigree rows need the columns {missing}")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    horse_ids = rows["horse_id"].astype(str)
    names = [f"{t}_{s}" for t in TABLES for s in STATS] + ["sale_price_rel"]
    if n == 0:
        empty = {c: [] for name in names for c in (name, name + REASON_SUFFIX)}
        return pd.DataFrame({"race_id": [], "horse_id": [], **empty})
    at, today = _decision_ns(rows, decision)
    unset = _unset(horse_ids)
    years = form._year_of(rows["race_id"].to_numpy())

    def current(block: str, columns: list[str]) -> pd.DataFrame:
        return form._block_rows(block, columns, rows, years, required=True)

    ped = current("pedigree", [*_PED, "has_pedigree"])
    static = current("horse_static", ["horse_birth_date", "horse_breeder_code", "has_horse_static"])
    card = current("card", ["surface", "distance_m", "card_avail_utc", "has_card"])
    going = current("card_going", ["going", "card_going_avail_utc", "has_card_going"])
    sale = current(
        "sale", ["sale_price_yen", "sale_date", "sale_code", "sale_avail_utc", "has_sale"]
    )

    runs = _read_runs(last_year, ("surface", "distance_m", "going"))
    parents = _horse_map("pedigree", _PED, "has_pedigree", last_year).reindex(runs.horses)
    born = _horse_map("horse_static", ["horse_birth_date", "horse_breeder_code"],
                      "has_horse_static", last_year).reindex(runs.horses)  # fmt: skip
    starts = runs.frame.loc[runs.frame["jurisdiction"] == "jra"].reset_index(drop=True)
    h_s = starts["horse"].to_numpy()
    avail = starts["avail"].to_numpy()
    h_r = runs.horses.get_indexer(horse_ids)
    h_r = np.where(unset, -1, h_r)

    # the cells: the current race's from card and card_going, each once its stamp is known
    has_card = (form._num(card["has_card"]) == 1) & card["surface"].notna().to_numpy()
    has_card &= np.isfinite(form._num(card["distance_m"]))
    card_late = has_card & (form._utc_ns(card["card_avail_utc"]) > at)
    has_going = (form._num(going["has_card_going"]) == 1) & going["going"].notna().to_numpy()
    going_late = has_going & (form._utc_ns(going["card_going_avail_utc"]) > at)
    grouped = going["going"].astype(object).isin(list(GOING_GROUPS)).to_numpy()
    cell_why = _first_reason(
        n, (~has_going, NP), (going_late, NY), (~grouped, NP), (~has_card, NP), (card_late, NY)
    )
    surfaces = sorted(
        set(starts["surface"].dropna().astype(str)) | set(card["surface"].dropna().astype(str))
    )
    cell_s = _cells(starts["surface"], form._num(starts["distance_m"]), starts["going"], surfaces)
    cell_r = _cells(card["surface"], form._num(card["distance_m"]), going["going"], surfaces)
    cell_r = np.where(pd.isna(cell_why), cell_r, -1)
    n_cells = int(max(cell_s.max(initial=-1), cell_r.max(initial=-1))) + 1

    # each start's quantities, relative to EPOCH_DAY
    w = _weights(starts["day"].to_numpy(), HALF_LIFE_DAYS)
    q = starts["q"].to_numpy()
    priced = np.isfinite(q)
    win, top3 = starts["win"].to_numpy(), starts["top3"].to_numpy()
    values = np.column_stack([w, w * win, w * top3, w * win * priced, w * np.where(priced, q, 0)])
    pos = starts["pos"].to_numpy()
    debut, first3 = pos == 0, pos < FIRST_RUNS
    scale = _scale(today, HALF_LIFE_DAYS)

    def table(group_s: np.ndarray, group_r: np.ndarray, subset: np.ndarray | None = None):
        group_s = group_s if subset is None else np.where(subset, group_s, -1)
        return _Prefix(group_s, avail, values).at(group_r, at)

    zero_s, zero_r = np.zeros(len(starts), np.int64), np.zeros(n, np.int64)
    cell_count, cell_sums = table(cell_s, cell_r)
    all_sums = table(zero_s, zero_r)[1]
    population = {
        # the population floor (#1296): a thin cell shrinks to the global JRA rates
        "cell": np.where((cell_count < THIN_STARTS)[:, None], all_sums, cell_sums),
        "all": all_sums,
        "debut": table(zero_s, zero_r, debut)[1],
        "first3": table(zero_s, zero_r, first3)[1],
    }
    kinds = {"all": np.ones(len(starts), dtype=bool), "debut": debut, "first3": first3}
    per_horse = {k: _Prefix(np.where(s, h_s, -1), avail, values) for k, s in kinds.items()}
    own = {k: per_horse[k].at(h_r, at) for k in kinds}
    own["cell"] = table(_combine(h_s, cell_s, n_cells), _combine(h_r, cell_r, n_cells))

    def of_starts(column: str, frame: pd.DataFrame = parents) -> np.ndarray:
        return frame[column].to_numpy(dtype=object)[h_s]

    def runner_in(by_horse: np.ndarray, code_r: np.ndarray) -> np.ndarray:
        """Whether the runner's own starts are in the table of `code_r` (its map value)."""
        if not len(by_horse):
            return np.zeros(n, dtype=bool)
        mine = np.where(h_r >= 0, by_horse[np.maximum(h_r, 0)], -2)
        return (mine == code_r) & (code_r >= 0)

    def less_own(found: tuple, inside: np.ndarray, mine: tuple) -> tuple[np.ndarray, np.ndarray]:
        count, sums = found
        return count - inside * mine[0], sums - inside[:, None] * mine[1]

    ped_ok = ~unset & (form._num(ped["has_pedigree"]) == 1)
    static_ok = ~unset & (form._num(static["has_horse_static"]) == 1)
    values_out: dict[str, np.ndarray] = {}
    reasons_out: dict[str, np.ndarray] = {}

    def put(prefix: str, stats: dict[str, np.ndarray], why: np.ndarray) -> None:
        for stat in STATS:
            name = f"{prefix}_{stat}"
            values_out[name] = np.where(pd.isna(why), stats[stat], np.nan)
            reasons_out[name] = why

    # the cell tables, with the level rule
    for role, line in (("sire", "ped_sire_lineage_id"), ("dam_sire", "ped_dam_sire_lineage_id")):
        column = f"ped_{role}_id"
        horse_parent = parents[column].to_numpy(dtype=object)
        horse_line = parents[line].to_numpy(dtype=object)
        row_parent = np.where(ped_ok, ped[column].to_numpy(dtype=object), None)
        row_line = np.where(ped_ok, ped[line].to_numpy(dtype=object), None)
        p_s, p_r, p_h = _codes(of_starts(column), row_parent, horse_parent)
        l_s, l_r, l_h = _codes(of_starts(line), row_line, horse_line)
        mine = own["cell"]
        own_count, own_sums = less_own(
            table(_combine(p_s, cell_s, n_cells), _combine(p_r, cell_r, n_cells)),
            runner_in(p_h, p_r),
            mine,
        )
        _, line_sums = less_own(
            table(_combine(l_s, cell_s, n_cells), _combine(l_r, cell_r, n_cells)),
            runner_in(l_h, l_r),
            mine,
        )
        thin = (own_count < THIN_STARTS) & (l_r >= 0)
        stats = _rates(np.where(thin[:, None], line_sums, own_sums), own_count, scale,
                       population["cell"])  # fmt: skip
        why = np.where(p_r < 0, A.value, cell_why).astype(object)
        put(role, stats, why)

    # the sire's offspring's debut and first-3 starts
    horse_sire = parents["ped_sire_id"].to_numpy(dtype=object)
    row_sire = np.where(ped_ok, ped["ped_sire_id"].to_numpy(dtype=object), None)
    s_s, s_r, s_h = _codes(of_starts("ped_sire_id"), row_sire, horse_sire)
    sire_in = runner_in(s_h, s_r)
    for kind, subset in (("debut", debut), ("first3", first3)):
        count, sums = less_own(table(s_s, s_r, subset), sire_in, own[kind])
        why = np.where(s_r < 0, A.value, None).astype(object)
        put(f"sire_{kind}", _rates(sums, count, scale, population[kind]), why)

    # the dam's earlier foals
    birth_h = _day_numbers(born["horse_birth_date"])
    birth_r = np.where(static_ok, _day_numbers(static["horse_birth_date"]), np.nan)
    row_dam = np.where(
        ped_ok & np.isfinite(birth_r), ped["ped_dam_id"].to_numpy(dtype=object), None
    )
    foal = np.flatnonzero(parents["ped_dam_id"].notna().to_numpy() & np.isfinite(birth_h))
    d_f, d_r = _codes(parents["ped_dam_id"].to_numpy(dtype=object)[foal], row_dam)
    pairs = pd.DataFrame({"dam": d_r, "row": np.arange(n), "born": birth_r, "self": h_r})
    pairs = pairs.loc[d_r >= 0].merge(
        pd.DataFrame({"dam": d_f, "foal": foal, "foal_born": birth_h[foal]}), on="dam"
    )
    pairs = pairs.loc[(pairs["foal_born"] < pairs["born"]) & (pairs["foal"] != pairs["self"])]
    pairs = pairs.sort_values(["row", "foal"], kind="stable")
    p_row, p_foal = pairs["row"].to_numpy(), pairs["foal"].to_numpy(dtype=np.int64)
    why = np.where(d_r < 0, A.value, None).astype(object)
    for table_name, kind in (("dam_produce", "all"), ("dam_debut", "debut"),
                             ("dam_first3", "first3")):  # fmt: skip
        count, sums = per_horse[kind].at(p_foal, at[p_row])
        per_row = np.column_stack(
            [np.bincount(p_row, weights=sums[:, j], minlength=n) for j in range(5)]
        )
        total = np.bincount(p_row, weights=count, minlength=n).astype(np.int64)
        put(table_name, _rates(per_row, total, scale, population[kind]), why)

    # the breeder's other horses
    horse_breeder = born["horse_breeder_code"].to_numpy(dtype=object)
    row_breeder = np.where(static_ok, static["horse_breeder_code"].to_numpy(dtype=object), None)
    b_s, b_r, b_h = _codes(horse_breeder[h_s], row_breeder, horse_breeder)
    count, sums = less_own(table(b_s, b_r), runner_in(b_h, b_r), own["all"])
    put("breeder", _rates(sums, count, scale, population["all"]),
        np.where(b_r < 0, A.value, None).astype(object))  # fmt: skip

    values_out["sale_price_rel"], reasons_out["sale_price_rel"] = _sale(
        sale, rows, at, today, unset, last_year
    )
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": horse_ids,
            **_out_columns({k: values_out[k] for k in names}, {k: reasons_out[k] for k in names}),
        }
    )


def _sale(
    sale: pd.DataFrame,
    rows: pd.DataFrame,
    at: np.ndarray,
    today: np.ndarray,
    unset: np.ndarray,
    last_year: int,
) -> tuple[np.ndarray, np.ndarray]:
    """sale_price_rel and its reasons."""
    has = form._num(sale["has_sale"]) == 1
    late = has & (form._utc_ns(sale["sale_avail_utc"]) > at)
    price = form._num(sale["sale_price_yen"])
    why = _first_reason(len(rows), (unset, A), (~has, OA), (late, NY), (~(price > 0), NP))
    value = np.full(len(rows), np.nan)
    wanted = np.flatnonzero(pd.isna(why))
    if not len(wanted):
        return value, why
    lots = _static_rows("sale", ["sale_code", "sale_date", "sale_price_yen", "has_sale"], last_year)
    keep = (form._num(lots["has_sale"]) == 1) & (form._num(lots["sale_price_yen"]) > 0)
    lots = lots.loc[keep].copy()
    lots["day"] = (
        pd.to_datetime(lots["race_id"].astype(str).str.split(":").str[1])
        .to_numpy("datetime64[D]")
        .astype(np.int64)
    )
    lots["sale_date"] = pd.to_datetime(lots["sale_date"]).to_numpy("datetime64[D]").astype(np.int64)
    lots = lots.sort_values("day", kind="stable").drop_duplicates(
        ["sale_code", "sale_date", "horse_id"], keep="first"
    )
    groups = {
        key: (part["day"].to_numpy(), part["sale_price_yen"].to_numpy(dtype=float))
        for key, part in lots.groupby(["sale_code", "sale_date"], sort=False)
    }
    code = sale["sale_code"].astype(object).to_numpy()
    sold = pd.to_datetime(sale["sale_date"]).to_numpy("datetime64[D]").astype(np.int64)
    medians: dict[tuple, float] = {}
    for i in wanted:
        key = (code[i], int(sold[i]))
        days, prices = groups.get(key, (np.empty(0, np.int64), np.empty(0)))
        taken = int(np.searchsorted(days, today[i], "right"))
        if (key, taken) not in medians:
            medians[(key, taken)] = float(np.median(prices[:taken])) if taken else np.nan
        value[i] = np.log(price[i] / medians[(key, taken)])
    return value, why


def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    """The history builder: the year's spine (holdout days dropped) in, its rows out."""
    return build(spine, decision, year)


def live(inputs: dict, decision: str) -> pd.DataFrame:
    """The live builder: `{"card": <the day's runners in the spine's columns>}` in, the runs and
    blocks known at the decision time read from the frame."""
    card = inputs.get("card")
    if not isinstance(card, pd.DataFrame):
        raise ValueError("the pedigree live builder takes {'card': <the day's spine rows>}")
    last_year = int(pd.to_datetime(card["race_date"]).dt.year.max()) if len(card) else 0
    return build(card, decision, last_year)


# fill: chosen by the missing-value study, wave 2
# (#1240, docs/experiments/missing-values-wave2-japan.md)
CONCEPT = Concept(name=NAME, features=FEATURES, history=history, live=live, fill=Fill.FOLD_MEAN)
