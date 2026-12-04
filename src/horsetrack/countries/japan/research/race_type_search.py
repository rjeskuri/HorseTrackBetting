"""The race-type search's discovery stage (#1031, epic #1022, task 9).

The owner's aim (2026-11-30) is not an edge on every race but the race types where a bet beats the
final price. The search scores each option of the private bet ledgers (`research/bet_ledger.py`) by
the race type known at decision time (`research/race_types.py`): it discovers on each option's
early quarters and confirms on its later ones (task 10, #1032); this module is the discovery half.

`SearchSpec` is the family's pre-registration: the ledger options searched, the segment columns
(`race_types.SEGMENT_COLUMNS` by default) and whether pairs of them are crossed (race class x the
favourite's odds band among them, as the owner asked), the minimum races and meetings for a cell to
be tested, the discovery share, the BH level, the confirmation bar's name (`break_even`,
`beats_all_races` or `both`; discovery only freezes it) and the label placebo's seed.

`split_quarters(bets, share)`: per option, its scored quarters (the calendar quarters of race_date
holding one of its bets) in date order; the first max(1, floor(share x n)) are "discovery", the
rest "confirmation". Each option splits its own quarters.

`discover(bets, labels, spec, *, registry, out_dir)`:

- refuses before anything is frozen, recorded or written: a missing ledger column, or labels
  without race_id, checkpoint or a searched column (KeyError); a bet on a holdout day in either
  window (D14), a spec option without a bet, a discovery bet without a label at its (race_id,
  checkpoint) or with a missing stake, paid or label value (ValueError); an `out_dir` inside the
  repository (`LicensedOutputInRepo`, D21: the ledgers are built on JRA-VAN boards and dividends);
- keeps only the spec's options and drops their confirmation-window bets before any statistic;
  the tickets of each (option, race) are summed to one stake and one paid;
- lists, per option, every cell with a race in its window: each level of each column and, with
  crossings, each pair of levels of two different columns, named by #1033's segment convention
  ('column:level' pairs joined by '&'). A cell is tested only with at least `min_races` races and
  `min_meetings` meetings; one under the minimum is listed as not tested, with its counts;
- per tested (option, cell): the return per ¥100 over the cell's races, its meeting-clustered SE
  (the ratio estimator's cluster-robust variance), the one-sided normal p of H0 return <= 100 and
  of H0 return <= the option's return on its other races in the window (the clustered variance of
  the difference); Benjamini-Hochberg at `fdr_q` over every tested (option, cell) of the run,
  separately for each p (`core.eval.fdr`; a reported screen under D17, it gates no row);
- placebos: (1) the same pipeline with each option's segment labels permuted jointly among its
  races of each race day (`shuffle_within_race` by race day, a seed per option derived from
  `spec.seed`), the run "label_placebo"; (2) a ledger's within-race placebo twin (its rows placebo
  True) listed in `spec.options` is searched as its own option and its survivors are counted
  beside the real ones, never among them;
- freezes `<family_id>-discovery` (the real run) and `<family_id>-placebo-discovery` (the label
  placebo) and appends one record per tested (option, cell), its params naming the option, the cell
  and the option's tested count in that run, so each family's `variant_count` is its tested count;
  and writes the private report through `write_report`.

A survivor passes either screen (BH on either p); task 10's confirmation applies the frozen bar.

The confirmation half (#1032; the owner's tiered bar, epic #1022's second-round answers):

- `confirmation_spec(spec, discovery, *, n_boot)`: the plain-JSON body frozen on
  `<family_id>-confirmation` before any confirmation-window read: the real run's tested cells per
  option, the survivors with their screens, the bar and its tiers, the minimums (`min_races`,
  `min_meetings`) and the bootstrap (meeting, D7's level, one-sided, n_boot, the spec's seed);
- `confirm(bets, labels, spec, discovery, *, registry, out_dir, n_boot, stacks)`: `discover`'s
  refusals, an option without an entry in `stacks` (the stack member it reads, None for no model)
  and a family not frozen with exactly that body (`mining.FamilyNotFrozen`) refused before
  anything is recorded or written; per option its confirmation-window races only, per tested cell
  the return per ¥100, the meeting-clustered SE, and one meeting bootstrap per option for the
  return's one-sided bounds and the paired bounds of the cell less the option's other races; one
  record per option (`return_per_100[<cell>]`, `se_per_100[<cell>]`, `n_meetings[<cell>]`,
  `gain_per_100[<cell>]`); each survivor's status ('provisional' under a minimum, else
  'confirmed' when the bar freezes the break-even tier and the lower bound is above 100, else
  'promising' when it freezes the paired tier and the paired lower bound is above 0, else
  'not_confirmed') and `live` (no model, or the stack is the 'member' of the live fit current.json's
  'ensemble' entry names); the short list `out_dir/short-list-<hash12>.json`, the private report
  and current.json's 'race_types' entry {file, spec_hash}, its other entries untouched.
- `stack_win_bets(stack, frame, *, ks)`: a stack export's Win rows as ledger bets
  (`mining.win_bets` at each k), one option `japan-<stack>-win/k<k>@T-<checkpoint>` per k.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.leaderboard import PREDICTED_FINAL_SELECTIONS
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _canonical, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.research import mining, race_types
from horsetrack.countries.japan.research.bet_ledger import LEDGER_COLUMNS

COUNTRY = "japan"
SOURCES = ("jravan",)  # the ledgers are settled on JRA-VAN boards and dividends (D21)
FOLD = "discovery"
DISCOVERY, CONFIRMATION = "discovery", "confirmation"
REAL, LABEL_PLACEBO = "real", "label_placebo"
BARS = ("break_even", "beats_all_races", "both")
LABEL_KEYS = ("race_id", "checkpoint")
TABLE_COLUMNS = (
    "run",
    "option_id",
    "placebo",
    "cell",
    "tested",
    "n_races",
    "n_meetings",
    "return_per_100",
    "se_per_100",
    "p_break_even",
    "p_beats_all_races",
    "bh_break_even",
    "bh_beats_all_races",
)
_STATS = ("return_per_100", "se_per_100", "p_break_even", "p_beats_all_races")
METHOD = (
    "per option, its discovery quarters' races (tickets summed per race); per cell (each level of "
    "each column and, with crossings, each pair of levels of two columns) with at least min_races "
    "races and min_meetings meetings: the return per 100 yen, its meeting-clustered SE (the ratio "
    "estimator's cluster-robust variance), one-sided normal p of H0 return <= 100 and of H0 "
    "return <= the option's other races in the window; Benjamini-Hochberg at fdr_q over every "
    "tested (option, cell), each p separately (a reported screen, D17)"
)
SPLIT = (
    "per option, the calendar quarters of race_date holding one of its bets in date order: the "
    "first max(1, floor(discovery_share x n)) are discovery, the rest confirmation"
)
LABEL_PLACEBO_METHOD = (
    "the same pipeline with each option's segment labels permuted jointly among its races of each "
    "race day (shuffle_within_race by race_date, seed per option from the spec's seed)"
)
TWIN_PLACEBO = (
    "a ledger's within-race placebo twin (placebo True) listed in options is searched as its own "
    "option; its survivors are counted beside the real ones, never among them"
)
SURVIVOR = "BH on either p; the confirmation stage (#1032) applies the frozen bar"


@dataclass(frozen=True, kw_only=True)
class SearchSpec:
    """A race-type search family's discovery spec (module docstring)."""

    family_id: str
    ticket: int
    options: tuple[str, ...]
    columns: tuple[str, ...] = race_types.SEGMENT_COLUMNS
    crossings: bool = True
    min_races: int
    min_meetings: int
    discovery_share: float = 0.5
    fdr_q: float = 0.10
    bar: str
    seed: int


@dataclass(frozen=True)
class Survivor:
    """A real option's (option, cell) kept by either BH screen."""

    option_id: str
    cell: str
    n_races: int
    return_per_100: float
    bh_break_even: bool
    bh_beats_all_races: bool


@dataclass(frozen=True)
class SearchDiscovery:
    """The table of every listed (run, option, cell), the real options' survivors, the number of
    tested (option, cell) of the real run, the placebos' survivor counts and the report's path."""

    table: pd.DataFrame
    survivors: list[Survivor]
    tested: int
    placebo_survivors: dict[str, int]
    report: Path | None = field(default=None)


# --------------------------------------------------------------------------- the split


def _quarter_index(race_date: pd.Series) -> np.ndarray:
    """year x 4 + quarter - 1 of each race day; ValueError for a missing race day."""
    stamps = pd.to_datetime(race_date)
    if stamps.isna().any():
        raise ValueError("a bet has no race_date")
    return (stamps.dt.year * 4 + (stamps.dt.month - 1) // 3).to_numpy(dtype=np.int64)


def _check_share(share: float) -> None:
    if not (isinstance(share, (int, float)) and 0 < float(share) <= 1):
        raise ValueError(f"the discovery share must be in (0, 1], got {share!r}")


def split_quarters(bets: pd.DataFrame, share: float) -> pd.Series:
    """Each bet's window, "discovery" or "confirmation", on `bets.index` (module docstring)."""
    _check_share(share)
    quarter = _quarter_index(bets["race_date"])
    option = bets["option_id"].astype(str).to_numpy()
    cutoff = np.empty(len(bets), dtype=np.int64)
    for positions in pd.Series(option).groupby(option, sort=False).indices.values():
        scored = np.unique(quarter[positions])
        n_early = max(1, math.floor(share * len(scored)))
        cutoff[positions] = scored[n_early - 1]
    window = np.where(quarter <= cutoff, DISCOVERY, CONFIRMATION)
    return pd.Series(window, index=bets.index, dtype=object)


# --------------------------------------------------------------------------- refusals


def _check_spec(spec: SearchSpec) -> None:
    if not spec.options or len(set(spec.options)) < len(spec.options):
        raise ValueError(f"the spec's options are empty or repeat one: {list(spec.options)}")
    if not spec.columns or len(set(spec.columns)) < len(spec.columns):
        raise ValueError(f"the spec's columns are empty or repeat one: {list(spec.columns)}")
    if int(spec.min_races) < 1 or int(spec.min_meetings) < 1:
        raise ValueError("min_races and min_meetings must be at least 1")
    _check_share(spec.discovery_share)
    if not 0 < float(spec.fdr_q) < 1:
        raise ValueError(f"fdr_q must be in (0, 1), got {spec.fdr_q!r}")
    if spec.bar not in BARS:
        raise ValueError(f"bar must be one of {BARS}, got {spec.bar!r}")


def _refuse(bets: pd.DataFrame, labels: pd.DataFrame, spec: SearchSpec, out_dir: Path) -> None:
    """The refusals that read no statistic (module docstring)."""
    missing = [c for c in LEDGER_COLUMNS if c not in bets.columns]
    if missing:
        raise KeyError(f"the bets lack the ledger column(s) {missing}: nothing was written")
    missing = [c for c in (*LABEL_KEYS, *spec.columns) if c not in labels.columns]
    if missing:
        raise KeyError(f"the labels lack the column(s) {missing}: nothing was written")
    days = sorted({mining._as_day(v) for v in pd.unique(bets["race_date"])})
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout day(s) in the bets (first {held[0]}): refused (D14)")
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(
            f"{out_dir} is inside the repository and the report is built on {SOURCES} (D21)"
        )
    absent = sorted(set(spec.options) - set(bets["option_id"].astype(str)))
    if absent:
        raise ValueError(f"no bet of the spec's option(s) {absent}")


def _window_races(
    bets: pd.DataFrame, labels: pd.DataFrame, spec: SearchSpec, window: str = DISCOVERY
) -> pd.DataFrame:
    """One row per (option, race) of each option's `window` (discovery or, #1032, confirmation):
    stake and paid summed over its tickets, its meeting, race day, checkpoint, placebo flag and
    labels. The other window's bets are dropped before any of their stake or paid is read."""
    keep = bets["option_id"].astype(str).isin(set(spec.options)).to_numpy()
    scope = bets.loc[keep, ["option_id", "race_date"]]
    inside = (split_quarters(scope, spec.discovery_share) == window).to_numpy()
    index = scope.index[inside]
    rows = bets.loc[index, ["option_id", "race_id", "race_date", "meeting_id", "checkpoint"]]
    rows = rows.astype({"option_id": str, "race_id": str})
    money = bets.loc[index, ["stake", "paid"]].astype("float64")
    if money.isna().any().any() or rows["meeting_id"].isna().any():
        raise ValueError(f"a {window} bet has no stake, paid or meeting_id")
    if (money["stake"] <= 0).any():
        raise ValueError(f"a {window} bet has a stake that is not positive")
    if rows["checkpoint"].isna().any():
        raise ValueError(f"a {window} bet has no checkpoint")
    frame = rows.assign(
        checkpoint=rows["checkpoint"].astype("int64"),
        race_date=[mining._as_day(v) for v in rows["race_date"]],
        meeting_id=rows["meeting_id"].astype(str),
        stake=money["stake"],
        paid=money["paid"],
        placebo=bets.loc[index, "placebo"].astype(bool),
    )
    per = frame.groupby(["option_id", "race_id"], sort=True).agg(
        stake=("stake", "sum"),
        paid=("paid", "sum"),
        meeting_id=("meeting_id", "first"),
        race_date=("race_date", "first"),
        checkpoint=("checkpoint", "first"),
        n_checkpoints=("checkpoint", "nunique"),
        placebo=("placebo", "any"),
    )
    if (per["n_checkpoints"] > 1).any():
        raise ValueError("an option bets one race at two checkpoints: its race type is ambiguous")
    per = per.drop(columns="n_checkpoints").reset_index()

    known = labels.loc[:, [*LABEL_KEYS, *spec.columns]].astype(
        {"race_id": str, "checkpoint": "int64"}
    )
    if known.duplicated(list(LABEL_KEYS)).any():
        raise ValueError("the labels hold a (race_id, checkpoint) twice")
    joined = per.merge(known, on=list(LABEL_KEYS), how="left", indicator=True)
    unlabelled = joined["_merge"] != "both"
    if unlabelled.any():
        first = joined.loc[unlabelled, ["race_id", "checkpoint"]].iloc[0].tolist()
        raise ValueError(
            f"{int(unlabelled.sum())} {window} race(s) without a label at their checkpoint "
            f"(first {first})"
        )
    joined = joined.drop(columns="_merge")
    if joined[list(spec.columns)].isna().any().any():
        raise ValueError(f"a {window} race has a missing label value")
    for column in spec.columns:
        joined[column] = joined[column].astype(str)
    return joined


# --------------------------------------------------------------------------- statistics


def _upper(z: float) -> float:
    """The standard normal's upper tail at z."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _residuals(stake: np.ndarray, paid: np.ndarray) -> tuple[float, np.ndarray]:
    """The ratio paid / stake and each race's linearised residual (the ratio's influence)."""
    total = float(stake.sum())
    ratio = float(paid.sum()) / total
    return ratio, (paid - ratio * stake) / total


def _cell_stats(
    inside: np.ndarray, stake: np.ndarray, paid: np.ndarray, meeting: np.ndarray, n_meet: int
) -> dict[str, float]:
    """A tested cell's return per 100 yen, clustered SE and its two one-sided p values."""
    ratio, e = _residuals(stake[inside], paid[inside])
    cell = np.bincount(meeting[inside], weights=e, minlength=n_meet)
    se = 100.0 * math.sqrt(float((cell**2).sum()))
    out = {
        "return_per_100": 100.0 * ratio,
        "se_per_100": se,
        "p_break_even": _upper((100.0 * ratio - 100.0) / se) if se > 0 else math.nan,
        "p_beats_all_races": math.nan,
    }
    rest = ~inside
    if rest.any():
        rest_ratio, rest_e = _residuals(stake[rest], paid[rest])
        diff = cell - np.bincount(meeting[rest], weights=rest_e, minlength=n_meet)
        se_d = 100.0 * math.sqrt(float((diff**2).sum()))
        if se_d > 0:
            out["p_beats_all_races"] = _upper(100.0 * (ratio - rest_ratio) / se_d)
    return out


def _cells(races: pd.DataFrame, spec: SearchSpec):
    """(name, positions) of every cell with a race among `races`, singles then crossings."""
    for column in spec.columns:
        for level, positions in races.groupby(column, sort=True).indices.items():
            yield f"{column}:{level}", positions
    if spec.crossings:
        for a, b in itertools.combinations(spec.columns, 2):
            for (la, lb), positions in races.groupby([a, b], sort=True).indices.items():
                yield f"{a}:{la}&{b}:{lb}", positions


def _option_seed(seed: int, option: str) -> int:
    """The label placebo's seed for one option, derived from the spec's."""
    digest = hashlib.sha256(f"{int(seed)}:{option}".encode()).hexdigest()
    return int(digest[:16], 16)


def _run(races: pd.DataFrame, spec: SearchSpec, *, run: str) -> pd.DataFrame:
    """Every listed (option, cell) of one run with its statistics and BH screens."""
    rows = []
    columns = list(spec.columns)
    for option in spec.options:
        sub = races[races["option_id"] == option].reset_index(drop=True)
        if run == LABEL_PLACEBO:
            seed = _option_seed(spec.seed, option)
            sub = shuffle_within_race(sub, columns, race_col="race_date", seed=seed)
        stake = sub["stake"].to_numpy(dtype=np.float64)
        paid = sub["paid"].to_numpy(dtype=np.float64)
        meeting, meetings = pd.factorize(sub["meeting_id"])
        flag = bool(sub["placebo"].any())
        for name, positions in _cells(sub, spec):
            n_races = len(positions)
            n_meetings = len(np.unique(meeting[positions]))
            tested = n_races >= spec.min_races and n_meetings >= spec.min_meetings
            row = {
                "run": run,
                "option_id": option,
                "placebo": flag,
                "cell": name,
                "tested": tested,
                "n_races": n_races,
                "n_meetings": n_meetings,
                **dict.fromkeys(_STATS, math.nan),
            }
            if tested:
                inside = np.zeros(len(sub), dtype=bool)
                inside[positions] = True
                row |= _cell_stats(inside, stake, paid, meeting, len(meetings))
            rows.append(row)
        del sub
    table = pd.DataFrame(rows, columns=list(TABLE_COLUMNS[:-2]))
    table = table.astype(
        {"placebo": bool, "tested": bool, "n_races": "int64", "n_meetings": "int64"}
        | dict.fromkeys(_STATS, "float64")
    )
    for which in ("break_even", "beats_all_races"):
        p = table[f"p_{which}"].to_numpy(dtype=float)  # NaN off the tested rows: never kept
        table[f"bh_{which}"] = benjamini_hochberg(p, spec.fdr_q) & table["tested"].to_numpy()
    return table


def _kept(table: pd.DataFrame) -> pd.Series:
    return table["bh_break_even"] | table["bh_beats_all_races"]


# --------------------------------------------------------------------------- records, report


def _bands_sha256() -> str:
    """The sha256 of config/race_types.yaml's bands as loaded (the labels' pre-registration)."""
    return hashlib.sha256(_canonical(race_types.bands()).encode()).hexdigest()


def _spec_dict(spec: SearchSpec, stage: str) -> dict:
    return {
        "ticket": int(spec.ticket),
        "stage": stage,
        "options": list(spec.options),
        "columns": list(spec.columns),
        "crossings": bool(spec.crossings),
        "min_races": int(spec.min_races),
        "min_meetings": int(spec.min_meetings),
        "discovery_share": float(spec.discovery_share),
        "fdr_q": float(spec.fdr_q),
        "bar": spec.bar,
        "seed": int(spec.seed),
        "split": SPLIT,
        "method": METHOD,
        "survivor": SURVIVOR,
        "twin_placebo": TWIN_PLACEBO,
        "race_types_bands_sha256": _bands_sha256(),
        **({"placebo": LABEL_PLACEBO_METHOD} if stage == "placebo-discovery" else {}),
    }


def _records(table: pd.DataFrame, spec: SearchSpec, family: str, spec_hash: str, sha: str):
    """One record per tested (option, cell) of one run."""
    tested = table[table["tested"]]
    counts = tested.groupby("option_id").size()
    label = family.endswith("-placebo-discovery")
    for row in tested.itertuples(index=False):
        params = {
            "option_id": str(row.option_id),
            "cell": str(row.cell),
            "n_tested": int(counts[row.option_id]),
            "option_placebo": bool(row.placebo),
            "spec_hash": spec_hash,
        }
        if label:
            params["label_seed"] = int(spec.seed)
        n = int(row.n_races)
        metrics = [
            FoldMetric(FOLD, "return_per_100", float(row.return_per_100), None, None, n),
            FoldMetric(FOLD, "se_per_100", float(row.se_per_100), None, None, n),
            FoldMetric(FOLD, "n_meetings", float(row.n_meetings), None, None, n),
        ]
        for which in ("break_even", "beats_all_races"):
            p = float(getattr(row, f"p_{which}"))
            if math.isfinite(p):
                metrics.append(FoldMetric(FOLD, f"p_{which}", p, None, None, n))
            kept = float(bool(getattr(row, f"bh_{which}")))
            metrics.append(FoldMetric(FOLD, f"bh_{which}", kept, None, None, n))
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=family,
            variant=f"{row.option_id} {row.cell}",
            ticket=int(spec.ticket),
            git_sha=sha,
            data_builds={},
            sources=SOURCES,
            fold_scheme=f"discovery:first-{float(spec.discovery_share)}-of-each-option's-quarters",
            components={"harness": "research/race_type_search.py"},
            params=params,
            metrics=tuple(metrics),
            status="scored",
        )


def _markdown(table: pd.DataFrame) -> list[str]:
    head = "| option | cell | tested | races | meetings | per ¥100 | se | p ≤100 | p others | BH |"
    lines = [head, "|" + "---|" * 10]
    for r in table.itertuples(index=False):
        screens = [n for n, k in (("100", r.bh_break_even), ("others", r.bh_beats_all_races)) if k]
        lines.append(
            f"| {r.option_id}{' (twin)' if r.placebo else ''} | {r.cell} | "
            f"{'yes' if r.tested else 'no'} | {r.n_races} | {r.n_meetings} | "
            f"{mining._fmt(r.return_per_100)} | {mining._fmt(r.se_per_100)} | "
            f"{mining._fmt(r.p_break_even)} | {mining._fmt(r.p_beats_all_races)} | "
            f"{', '.join(screens) or '-'} |"
        )
    return lines


def _best(table: pd.DataFrame) -> str:
    tested = table[table["tested"] & table["p_break_even"].notna()]
    if tested.empty:
        return "none (no tested cell)"
    r = tested.loc[tested["p_break_even"].idxmin()]
    return (
        f"{r['option_id']} {r['cell']}: {mining._fmt(r['return_per_100'])} per ¥100, "
        f"p {mining._fmt(r['p_break_even'])}"
    )


def _report(
    spec: SearchSpec,
    real: pd.DataFrame,
    placebo: pd.DataFrame,
    survivors: list[Survivor],
    placebo_survivors: dict[str, int],
    ids: list[str],
) -> str:
    lines = [
        f"# Race-type search discovery: {spec.family_id} (#{spec.ticket})",
        "",
        f"- split: {SPLIT}; share {spec.discovery_share}",
        f"- method: {METHOD}",
        f"- columns: {', '.join(spec.columns)}; crossings {'yes' if spec.crossings else 'no'}; "
        f"minimum {spec.min_races} races and {spec.min_meetings} meetings; BH q {spec.fdr_q}",
        f"- confirmation bar (frozen, not applied here): {spec.bar}",
        f"- label placebo: {LABEL_PLACEBO_METHOD}, seed {spec.seed}",
        f"- twin placebo: {TWIN_PLACEBO}",
        f"- tested (real run): {int(real['tested'].sum())} of {len(real)} listed "
        f"(option, cell); registry runs {len(ids)}",
        f"- survivors: {len(survivors)}; label placebo survivors "
        f"{placebo_survivors['label_permutation']}; within-race twin survivors "
        f"{placebo_survivors['within_race_twin']}",
        f"- best real: {_best(real[~real['placebo']])}",
        f"- best label placebo: {_best(placebo[~placebo['placebo']])}",
        "",
        "## Options",
        "",
        "| option | twin | cells listed | tested | survivors |",
        "|---|---|---|---|---|",
    ]
    for option in spec.options:
        mine = real[real["option_id"] == option]
        flag = bool(mine["placebo"].any())
        lines.append(
            f"| {option} | {'yes' if flag else 'no'} | {len(mine)} | {int(mine['tested'].sum())} "
            f"| {int((_kept(mine) & mine['tested']).sum())} |"
        )
    lines += ["", "## Survivors", ""]
    if not survivors:
        lines.append("None.")
    for s in survivors:
        screens = [n for n, k in (("100", s.bh_break_even), ("others", s.bh_beats_all_races)) if k]
        lines.append(
            f"- {s.option_id} {s.cell}: {mining._fmt(s.return_per_100)} per ¥100 over "
            f"{s.n_races} races (BH {', '.join(screens)})"
        )
    lines += ["", "## Real run (every listed cell)", "", *_markdown(real)]
    lines += ["", "## Label placebo (tested cells)", "", *_markdown(placebo[placebo["tested"]])]
    return "\n".join(lines) + "\n"


def _append_family(registry: Registry, family: str, records: list[RunRecord]) -> list[str]:
    """Each record's run id, the records the family does not hold yet appended in one batch: two
    reads of the chain whatever the number of records (a rerun appends nothing)."""
    keys = [mining._run_key(r) for r in records]
    held = {mining._run_key(r) for r in registry.records(family)}
    registry.append_many([r for r, key in zip(records, keys, strict=True) if key not in held])
    return keys


# --------------------------------------------------------------------------- the stage


def discover(
    bets: pd.DataFrame,
    labels: pd.DataFrame,
    spec: SearchSpec,
    *,
    registry: Registry,
    out_dir: Path | str,
) -> SearchDiscovery:
    """The discovery stage of `spec` on the ledgers' `bets` and `labels` (module docstring)."""
    out_dir = Path(out_dir)
    _check_spec(spec)
    _refuse(bets, labels, spec, out_dir)
    races = _window_races(bets, labels, spec)

    families = {stage: f"{spec.family_id}-{stage}" for stage in ("discovery", "placebo-discovery")}
    hashes = {}
    for stage, family in families.items():
        body = _spec_dict(spec, stage)
        registry.freeze_family(family, body)
        hashes[stage] = _spec_hash(body)

    real = _run(races, spec, run=REAL)
    placebo = _run(races, spec, run=LABEL_PLACEBO)
    del races

    sha = mining._commit()
    ids: list[str] = []
    for stage, table in (("discovery", real), ("placebo-discovery", placebo)):
        records = list(_records(table, spec, families[stage], hashes[stage], sha))
        ids += _append_family(registry, families[stage], records)

    kept = real[_kept(real) & ~real["placebo"]]
    survivors = [
        Survivor(
            option_id=str(r.option_id),
            cell=str(r.cell),
            n_races=int(r.n_races),
            return_per_100=float(r.return_per_100),
            bh_break_even=bool(r.bh_break_even),
            bh_beats_all_races=bool(r.bh_beats_all_races),
        )
        for r in kept.itertuples(index=False)
    ]
    placebo_survivors = {
        "label_permutation": int((_kept(placebo) & ~placebo["placebo"]).sum()),
        "within_race_twin": int((_kept(real) & real["placebo"]).sum()),
    }

    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    path = out_dir / f"{spec.family_id}-discovery-{stamp}.md"
    text = _report(spec, real, placebo, survivors, placebo_survivors, ids)
    write_report(path, text, sources=SOURCES)

    return SearchDiscovery(
        table=pd.concat([real, placebo], ignore_index=True),
        survivors=survivors,
        tested=int(real["tested"].sum()),
        placebo_survivors=placebo_survivors,
        report=path,
    )


# --------------------------------------------------------------------------- confirmation (#1032)

STATUSES = ("confirmed", "promising", "provisional", "not_confirmed")
TIERS = {
    "break_even": ("confirmed",),
    "beats_all_races": ("promising",),
    "both": ("confirmed", "promising"),
}
STATUS_RULES = {
    "confirmed": "the cell's confirmation return per 100 yen has its one-sided meeting-bootstrap "
    "lower bound (D7's level) above 100; only under a bar freezing the break-even tier",
    "promising": "not confirmed, and the paired lower bound of the cell's confirmation return "
    "less the option's other confirmation races' is above 0; only under a bar freezing the "
    "paired tier",
    "provisional": "fewer confirmation races than min_races or meetings than min_meetings, "
    "whatever its figures",
    "not_confirmed": "any other survivor",
}
CONFIRM_METHOD = (
    "per option, its confirmation quarters' races (tickets summed per race) labelled at its "
    "checkpoint; per tested cell of the discovery's real run: the return per 100 yen over its "
    "races, the meeting-clustered SE, and from one meeting bootstrap per option (multinomial "
    "weights over its confirmation meetings, a seed per option from the spec's) the return's "
    "one-sided bounds and the paired bounds of the cell's return less the option's other races'; "
    "a tested cell with no confirmation race is kept, unmeasured"
)
LIVE = (
    "an option needing no model (stack None) is live; one reading a stack is live only when that "
    "stack is the 'member' of the live fit current.json's 'ensemble' entry names at confirmation"
)
_FIGURES = ("return_per_100", "se_per_100", "ci_lo", "ci_hi", "gain_per_100", "gain_lo", "gain_hi")


@dataclass(frozen=True)
class SearchConfirmation:
    """One row per (option, tested cell) with its confirmation figures, the short list (one
    entry per real survivor), its file, the pointer that names it and the private report."""

    table: pd.DataFrame
    short_list: list[dict]
    path: Path
    pointer: Path
    report: Path


def _tested(discovery: SearchDiscovery) -> pd.DataFrame:
    table = discovery.table
    return table[(table["run"] == REAL) & table["tested"].astype(bool)]


def _check_n_boot(n_boot: int) -> None:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")


def confirmation_spec(spec: SearchSpec, discovery: SearchDiscovery, *, n_boot: int = 1000) -> dict:
    """The confirmation stage's spec (plain JSON), to freeze on `<family_id>-confirmation`."""
    _check_spec(spec)
    _check_n_boot(n_boot)
    tested = _tested(discovery)
    survivors = [
        {
            "option_id": str(s.option_id),
            "cell": str(s.cell),
            "bh_break_even": bool(s.bh_break_even),
            "bh_beats_all_races": bool(s.bh_beats_all_races),
        }
        for s in discovery.survivors
    ]
    return _spec_dict(spec, CONFIRMATION) | {
        "method": CONFIRM_METHOD,
        "discovery_method": METHOD,
        "discovery_spec_hash": _spec_hash(_spec_dict(spec, "discovery")),
        "discovery_tested": int(discovery.tested),
        "cells": {
            o: sorted(str(c) for c in tested.loc[tested["option_id"] == o, "cell"])
            for o in spec.options
        },
        "survivors": sorted(survivors, key=lambda s: (s["option_id"], s["cell"])),
        "window": "each option's confirmation quarters (the split above); its discovery-window "
        "bets are never read",
        "tiers": {tier: tier in TIERS[spec.bar] for tier in ("confirmed", "promising")},
        "statuses": dict(STATUS_RULES),
        "minimums": {"min_races": int(spec.min_races), "min_meetings": int(spec.min_meetings)},
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": n_boot,
            "seed": int(spec.seed),
        },
        "live": LIVE,
        "holdout": "a bet on a holdout day refuses the run (D14); LockedHoldout is never opened",
    }


def _ledger(bets: pd.DataFrame, spec: SearchSpec) -> dict[str, dict]:
    """Each option's ledger identity: family, pool ('+'-joined when several), its one
    checkpoint, the leaderboard selection and whether it is a placebo twin."""
    keep = bets["option_id"].astype(str).isin(set(spec.options)).to_numpy()
    rows = bets.loc[keep, ["option_id", "family_id", "pool", "checkpoint", "placebo"]]
    rows = rows.astype({"option_id": str, "family_id": str, "pool": str}).drop_duplicates()
    out = {}
    for option, mine in rows.groupby("option_id", sort=False):
        families, checkpoints = set(mine["family_id"]), {int(k) for k in mine["checkpoint"]}
        if len(families) != 1 or len(checkpoints) != 1:
            raise ValueError(f"option {option} has several families or checkpoints: refused")
        k = checkpoints.pop()
        selection = f"predicted_final@T-{k}"
        out[str(option)] = {
            "family": families.pop(),
            "pool": "+".join(sorted(set(mine["pool"]))),
            "checkpoint": k,
            "selection": selection if selection in PREDICTED_FINAL_SELECTIONS else "decision_time",
            "placebo": bool(mine["placebo"].astype(bool).any()),
        }
    return out


def _quantiles(values: np.ndarray, level: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return math.nan, math.nan
    lo, hi = np.quantile(finite, [1.0 - level, level])
    return float(lo), float(hi)


def _bounds(inside, stake, paid, meeting, weights: np.ndarray, level: float) -> dict[str, float]:
    """The cell's one-sided bounds and its paired gain over the option's other races with its
    bounds, one set of meeting weights (n_boot x meetings) for both sides."""
    n = weights.shape[1]
    sums = weights @ np.column_stack(
        [
            np.bincount(meeting[mask], weights=x[mask], minlength=n)
            for mask in (inside, ~inside)
            for x in (stake, paid)
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = 100.0 * sums[:, 1] / sums[:, 0]
        gain = ret - 100.0 * sums[:, 3] / sums[:, 2]
    out = dict.fromkeys(("gain_per_100", "gain_lo", "gain_hi"), math.nan)
    out["ci_lo"], out["ci_hi"] = _quantiles(ret, level)
    if (~inside).any():
        cell = float(paid[inside].sum()) / float(stake[inside].sum())
        rest = float(paid[~inside].sum()) / float(stake[~inside].sum())
        out["gain_per_100"] = 100.0 * (cell - rest)
        out["gain_lo"], out["gain_hi"] = _quantiles(gain, level)
    return out


def _confirm_option(
    sub: pd.DataFrame, cells: list[str], spec: SearchSpec, *, n_boot: int, level: float, seed: int
) -> list[dict]:
    """One row per tested cell of one option, on its confirmation races `sub`."""
    stake = sub["stake"].to_numpy(dtype=np.float64)
    paid = sub["paid"].to_numpy(dtype=np.float64)
    meeting, meetings = pd.factorize(sub["meeting_id"], sort=True)
    found = dict(_cells(sub, spec)) if len(sub) else {}
    weights = None
    out = []
    for cell in cells:
        row = {"cell": cell, "n_races": 0, "n_meetings": 0} | dict.fromkeys(_FIGURES, math.nan)
        positions = found.get(cell)
        if positions is not None:
            if weights is None:
                m = len(meetings)
                draws = np.random.default_rng(seed).multinomial(m, np.full(m, 1.0 / m), n_boot)
                weights = draws.astype(np.float64)
            inside = np.zeros(len(sub), dtype=bool)
            inside[positions] = True
            stats = _cell_stats(inside, stake, paid, meeting, len(meetings))
            row |= {
                "n_races": len(positions),
                "n_meetings": len(np.unique(meeting[positions])),
                "return_per_100": stats["return_per_100"],
                "se_per_100": stats["se_per_100"],
            } | _bounds(inside, stake, paid, meeting, weights, level)
        out.append(row)
    return out


def _status(row: Mapping, spec: SearchSpec) -> str:
    """A survivor's status under the frozen bar (module docstring)."""
    if row["n_races"] < spec.min_races or row["n_meetings"] < spec.min_meetings:
        return "provisional"
    tiers = TIERS[spec.bar]
    if "confirmed" in tiers and row["ci_lo"] > 100.0:  # NaN never clears
        return "confirmed"
    if "promising" in tiers and row["gain_lo"] > 0.0:
        return "promising"
    return "not_confirmed"


def _plain(value) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _short_list(table, spec, discovery, ledger, stacks, member) -> list[dict]:
    by_key = {(r["option_id"], r["cell"]): r for r in table.to_dict("records")}
    out = []
    for s in discovery.survivors:
        row, info, stack = by_key[(s.option_id, s.cell)], ledger[s.option_id], stacks[s.option_id]
        out.append(
            {
                "option_id": s.option_id,
                "cell": s.cell,
                **{k: info[k] for k in ("family", "pool", "checkpoint", "selection")},
                "status": _status(row, spec),
                "discovery": {
                    "return_per_100": float(s.return_per_100),
                    "n_races": int(s.n_races),
                    "bh_break_even": bool(s.bh_break_even),
                    "bh_beats_all_races": bool(s.bh_beats_all_races),
                },
                "confirmation": {
                    "n_races": int(row["n_races"]),
                    "n_meetings": int(row["n_meetings"]),
                    **{k: _plain(row[k]) for k in _FIGURES},
                },
                "stack": stack,
                "live": bool(stack is None or stack == member),
            }
        )
    return out


def _confirmation_records(table, spec, discovery, ledger, *, family, spec_hash, sha, level):
    """One record per option of the spec, its metrics per tested cell with a confirmation race."""
    for option in spec.options:
        mine = table[table["option_id"] == option]
        info = ledger[option]
        metrics = []
        for r in mine.itertuples(index=False):
            n = int(r.n_races)
            if n == 0:
                continue
            metrics += [
                FoldMetric(
                    CONFIRMATION,
                    f"return_per_100[{r.cell}]",
                    float(r.return_per_100),
                    _plain(r.ci_lo),
                    _plain(r.ci_hi),
                    n,
                ),
                FoldMetric(
                    CONFIRMATION, f"se_per_100[{r.cell}]", float(r.se_per_100), None, None, n
                ),
                FoldMetric(
                    CONFIRMATION, f"n_meetings[{r.cell}]", float(r.n_meetings), None, None, n
                ),
            ]
            if math.isfinite(r.gain_per_100):
                gain = (float(r.gain_per_100), _plain(r.gain_lo), _plain(r.gain_hi))
                metrics.append(FoldMetric(CONFIRMATION, f"gain_per_100[{r.cell}]", *gain, n))
        params = {
            "option_id": option,
            "option_placebo": info["placebo"],
            "ledger_family": info["family"],
            "pool": info["pool"],
            "checkpoint": info["checkpoint"],
            "selection": info["selection"],
            "cells": [str(c) for c in mine["cell"]],
            "variants_searched": int(discovery.tested),
            "ci_level": level,
            "spec_hash": spec_hash,
        }
        yield RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=family,
            variant=option,
            ticket=int(spec.ticket),
            git_sha=sha,
            data_builds={},
            sources=SOURCES,
            fold_scheme=f"confirmation:after-first-{float(spec.discovery_share)}-of-each-"
            "option's-quarters",
            components={"harness": "research/race_type_search.py", "stage": CONFIRMATION},
            params=params,
            metrics=tuple(metrics),
            status="scored",
        )


def _live_member() -> str | None:
    """The 'member' of the live fit current.json's 'ensemble' entry names; None without a
    pointer, an entry or the fit file."""
    from horsetrack.countries.japan.research.coplacer_refine import live_stack

    try:
        return live_stack()
    except (FileNotFoundError, ValueError):
        return None


def _confirmation_report(spec, table, short_list, ledger, stacks, member, ids) -> str:
    counts = {s: sum(e["status"] == s for e in short_list) for s in STATUSES}
    lines = [
        f"# Race-type search confirmation: {spec.family_id} (#1032)",
        "",
        f"- split: {SPLIT}; share {spec.discovery_share}",
        f"- method: {CONFIRM_METHOD}",
        f"- bar: {spec.bar}, tiers {', '.join(TIERS[spec.bar])}; minimum {spec.min_races} races "
        f"and {spec.min_meetings} meetings",
        f"- live stack (current.json's ensemble member): {member or 'none'}; {LIVE}",
        f"- registry runs {len(ids)}; tested (option, cell) {len(table)}, with a confirmation "
        f"race {int((table['n_races'] > 0).sum())}",
        f"- short list: {len(short_list)} survivors; "
        + ", ".join(f"{s} {n}" for s, n in counts.items()),
        "",
        "## Short list",
        "",
        "| option | cell | status | live | stack | discovery ¥100 | races | confirmation ¥100 | "
        "lo | races | meetings | vs other races | lo |",
        "|" + "---|" * 13,
    ]
    for e in short_list:
        d, c = e["discovery"], e["confirmation"]
        lines.append(
            f"| {e['option_id']} | {e['cell']} | {e['status']} | {'yes' if e['live'] else 'no'} | "
            f"{e['stack'] or '-'} | {mining._fmt(d['return_per_100'])} | {d['n_races']} | "
            f"{mining._fmt(c['return_per_100'])} | {mining._fmt(c['ci_lo'])} | {c['n_races']} | "
            f"{c['n_meetings']} | {mining._fmt(c['gain_per_100'])} | {mining._fmt(c['gain_lo'])} |"
        )
    lines += ["", "## Every tested cell", "", "| option | twin | stack | cell | races | meetings "]
    lines[-1] += "| ¥100 | lo | hi | se | vs other races | lo | hi |"
    lines.append("|" + "---|" * 13)
    for r in table.itertuples(index=False):
        figures = " | ".join(
            mining._fmt(getattr(r, k))
            for k in ("return_per_100", "ci_lo", "ci_hi", "se_per_100", "gain_per_100")
        )
        lines.append(
            f"| {r.option_id} | {'yes' if ledger[r.option_id]['placebo'] else 'no'} | "
            f"{stacks[r.option_id] or '-'} | {r.cell} | {r.n_races} | {r.n_meetings} | {figures} "
            f"| {mining._fmt(r.gain_lo)} | {mining._fmt(r.gain_hi)} |"
        )
    return "\n".join(lines) + "\n"


def _read_pointer() -> tuple[Path, dict]:
    from horsetrack.countries.japan.models.v0.loader import current_pointer

    pointer = current_pointer()
    current = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    if not isinstance(current, dict):
        raise ValueError(f"{pointer}: expected a JSON object naming the fit files")
    return pointer, current


def confirm(
    bets: pd.DataFrame,
    labels: pd.DataFrame,
    spec: SearchSpec,
    discovery: SearchDiscovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
    stacks: Mapping[str, str | None],
) -> SearchConfirmation:
    """The confirmation stage of `spec` and `discovery` on the ledgers (module docstring)."""
    out_dir = Path(out_dir)
    _check_spec(spec)
    unnamed = [o for o in spec.options if o not in stacks]
    if unnamed:
        raise ValueError(f"no stack (or None) named for option(s) {unnamed[:3]}: nothing written")
    _refuse(bets, labels, spec, out_dir)
    family = f"{spec.family_id}-{CONFIRMATION}"
    spec_hash = _spec_hash(confirmation_spec(spec, discovery, n_boot=n_boot))
    frozen = registry.frozen_spec_hash(family)
    if frozen != spec_hash:
        state = "not frozen" if frozen is None else f"frozen with another spec ({frozen})"
        raise mining.FamilyNotFrozen(
            f"family {family!r} is {state}: freeze confirmation_spec(spec, discovery) on it first"
        )
    ledger = _ledger(bets, spec)
    pointer, current = _read_pointer()
    races = _window_races(bets, labels, spec, CONFIRMATION)
    tested = _tested(discovery)
    level = mining._ci_level()
    groups = races.groupby("option_id", sort=False).indices
    rows = []
    for option in spec.options:
        at = groups.get(option)
        sub = races.iloc[at if at is not None else []].reset_index(drop=True)
        cells = sorted(str(c) for c in tested.loc[tested["option_id"] == option, "cell"])
        seed = _option_seed(spec.seed, f"{CONFIRMATION}:{option}")
        made = _confirm_option(sub, cells, spec, n_boot=n_boot, level=level, seed=seed)
        rows += [{"option_id": option} | row for row in made]
    columns = ["option_id", "cell", "n_races", "n_meetings", *_FIGURES]
    table = pd.DataFrame(rows, columns=columns).astype({"n_races": "int64", "n_meetings": "int64"})
    del races

    member = _live_member()
    short_list = _short_list(table, spec, discovery, ledger, stacks, member)
    sha = mining._commit()
    records = _confirmation_records(
        table, spec, discovery, ledger, family=family, spec_hash=spec_hash, sha=sha, level=level
    )
    ids = _append_family(registry, family, list(records))
    body = {
        "family_id": family,
        "spec_hash": spec_hash,
        "bar": spec.bar,
        "live_stack": member,
        "git_sha": sha,
        "statuses": dict(STATUS_RULES),
        "entries": short_list,
    }
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    path = write_report(out_dir / f"short-list-{digest}.json", text, sources=SOURCES)
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{family}-{stamp}.md",
        _confirmation_report(spec, table, short_list, ledger, stacks, member, ids),
        sources=SOURCES,
    )
    where = os.path.relpath(path.resolve(), pointer.parent.resolve())
    current["race_types"] = {"file": where, "spec_hash": spec_hash}
    write_report(pointer, json.dumps(current, indent=2) + "\n", sources=())
    return SearchConfirmation(
        table=table, short_list=short_list, path=path, pointer=pointer, report=report
    )


# --------------------------------------------------------------------------- the stack's Win rows

STACK_FRAME = (
    "race_id",
    "horse_id",
    "horse_no",
    "race_date",
    "meeting_id",
    "checkpoint",
    "won",
    "win_dividend",
    "ln_q_proj",
    mining.STARTER,
)


def stack_family(stack: str) -> str:
    """The ledger family of a stack's Win rows, `japan-<stack>-win`."""
    return f"japan-{stack}-win"


def stack_win_bets(
    stack: pd.DataFrame, frame: pd.DataFrame, *, ks: Sequence[float]
) -> pd.DataFrame:
    """A stack export's rows (members '<stack>-t<k>') joined to the frame's runners at that
    checkpoint as ledger bets: per k one option '<stack_family>/k<k>@T-<checkpoint>', a Win ticket
    on every runner with p / exp(ln_q_proj) >= k (`mining.win_bets`), combination its horse
    number, paid its win dividend per 100 yen when it won, the stake back when it was scratched
    after the decision, else 0."""
    grid = [float(k) for k in ks]
    if not grid or len(set(grid)) < len(grid) or not all(math.isfinite(k) and k > 0 for k in grid):
        raise ValueError(f"the k grid must be distinct positive numbers, got {ks!r}")
    missing = [c for c in ("race_id", "horse_id", "member", "p") if c not in stack.columns]
    missing += [c for c in STACK_FRAME if c not in frame.columns]
    if missing:
        raise KeyError(f"the stack export or the frame lacks {missing}")
    parsed = stack["member"].astype(str).str.extract(r"^(?P<stem>.+)-t(?P<k>\d+)$")
    if parsed.isna().any().any():
        raise ValueError("a stack row's member is not '<stack>-t<checkpoint>'")
    rows = pd.DataFrame(
        {
            "race_id": stack["race_id"].astype(str).to_numpy(),
            "horse_id": stack["horse_id"].astype(str).to_numpy(),
            "p": stack["p"].to_numpy(dtype=float),
            "stem": parsed["stem"].astype(str).to_numpy(),
            "checkpoint": parsed["k"].astype("int64").to_numpy(),
        }
    )
    runners = frame.loc[:, list(STACK_FRAME)].astype(
        {"race_id": str, "horse_id": str, "checkpoint": "int64"}
    )
    joined = rows.merge(
        runners, on=["race_id", "horse_id", "checkpoint"], how="inner", validate="one_to_one"
    )
    parts = []
    for (stem, cp), sub in joined.groupby(["stem", "checkpoint"], sort=True):
        family = stack_family(str(stem))
        for k in grid:
            bets = mining.win_bets(sub.reset_index(drop=True), k=k)
            parts.append(
                pd.DataFrame(
                    {
                        "family_id": family,
                        "option_id": f"{family}/k{k:g}@T-{int(cp)}",
                        "race_id": bets["race_id"].to_numpy(),
                        "race_date": bets["race_date"].to_numpy(),
                        "meeting_id": bets["meeting_id"].astype(str).to_numpy(),
                        "checkpoint": int(cp),
                        "pool": "WIN",
                        "combination": [str(int(n)) for n in bets["horse_no"]],
                        "stake": bets["stake"].to_numpy(dtype=float),
                        "paid": bets["payout"].to_numpy(dtype=float),
                        "placebo": False,
                    }
                )
            )
    if not parts:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    return pd.concat(parts, ignore_index=True).loc[:, list(LEDGER_COLUMNS)]


# --------------------------------------------------------------------------- the command

DEFAULT_FAMILY = "japan-race-type-search-v1"

race_types_app = typer.Typer(
    no_args_is_help=True,
    help="#1031: the race-type search, every ledger option scored by the race type known at t.",
)


def _split_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _years(days: Sequence[date]) -> list[int]:
    return sorted({d.year for d in days})


def _read_bets(ledgers: str, options: Sequence[str] | None) -> pd.DataFrame:
    """The ledgers' rows (`--ledgers`, default every ledger under reports/ledgers), kept to
    `options` when given; exit 1 without a ledger."""
    from horsetrack.countries.japan.research.bet_ledger import read_ledgers

    files = [Path(p) for p in _split_list(ledgers)] or sorted(
        (paths.reports_dir() / "ledgers").glob("*.parquet")
    )
    if not files:
        typer.echo("stopped: no bet ledger found", err=True)
        raise typer.Exit(1)
    return read_ledgers(files, options=options)


def search_spec(registry: Registry, family: str) -> SearchSpec:
    """The search's spec as `<family>-discovery` froze it; `mining.FamilyNotFrozen` unless that
    family is frozen with exactly the spec this code writes for it."""
    frozen = registry.frozen_spec(f"{family}-discovery")
    if frozen is None:
        raise mining.FamilyNotFrozen(f"{family}-discovery is not frozen: run `race-types discover`")
    keys = ("min_races", "min_meetings", "discovery_share", "fdr_q", "bar", "seed", "crossings")
    spec = SearchSpec(
        family_id=family,
        ticket=int(frozen["ticket"]),
        options=tuple(frozen["options"]),
        columns=tuple(frozen["columns"]),
        **{k: frozen[k] for k in keys},
    )
    if _spec_hash(_spec_dict(spec, "discovery")) != _spec_hash(frozen):
        raise mining.FamilyNotFrozen(f"{family}-discovery is frozen with a spec this code differs")
    return spec


def discovery_from_registry(registry: Registry, spec: SearchSpec) -> SearchDiscovery:
    """The discovery as its records of `spec` hold it: every tested (option, cell) of both runs,
    the real run's survivors, its tested count and the placebos' survivor counts (no report)."""
    tables = {}
    for stage, run in (("discovery", REAL), ("placebo-discovery", LABEL_PLACEBO)):
        digest = _spec_hash(_spec_dict(spec, stage))
        rows = {}
        for record in registry.records(f"{spec.family_id}-{stage}"):
            params = record.params
            if params.get("spec_hash") != digest:
                continue
            m = {x.metric: x for x in record.metrics if x.fold == FOLD}
            rows[(params["option_id"], params["cell"])] = {
                "run": run,
                "option_id": str(params["option_id"]),
                "placebo": bool(params["option_placebo"]),
                "cell": str(params["cell"]),
                "tested": True,
                "n_races": int(m["return_per_100"].n),
                "n_meetings": int(m["n_meetings"].value),
                **{s: float(m[s].value) if s in m else math.nan for s in _STATS},
                "bh_break_even": bool(m["bh_break_even"].value),
                "bh_beats_all_races": bool(m["bh_beats_all_races"].value),
            }
        tables[stage] = pd.DataFrame(list(rows.values()), columns=list(TABLE_COLUMNS))
    real, placebo = tables["discovery"], tables["placebo-discovery"]
    if real.empty:
        raise ValueError(f"{spec.family_id}-discovery holds no record of its frozen spec")
    kept = real[_kept(real) & ~real["placebo"].astype(bool)]
    return SearchDiscovery(
        table=pd.concat([real, placebo], ignore_index=True),
        survivors=[
            Survivor(
                option_id=r.option_id,
                cell=r.cell,
                n_races=int(r.n_races),
                return_per_100=float(r.return_per_100),
                bh_break_even=bool(r.bh_break_even),
                bh_beats_all_races=bool(r.bh_beats_all_races),
            )
            for r in kept.itertuples(index=False)
        ],
        tested=len(real),
        placebo_survivors={
            "label_permutation": int((_kept(placebo) & ~placebo["placebo"].astype(bool)).sum()),
            "within_race_twin": int((_kept(real) & real["placebo"].astype(bool)).sum()),
        },
    )


def option_stacks(bets: pd.DataFrame, registry: Registry) -> dict[str, str | None]:
    """The stack member each ledger option reads, None for one needing no model: a plan family's
    stack (`plans_run.FAMILIES`); none for a co-placer variant without a stack filter ('|k-@') or
    a hedge's cover alone ('cover|'); else the 'stack' member its family's frozen spec names
    (the co-placer, the hedge, a stack's Win rows); ValueError for a family naming none."""
    from horsetrack.countries.japan.research import plans_run

    out: dict[str, str | None] = {}
    pairs = bets.loc[:, ["option_id", "family_id"]].astype(str).drop_duplicates()
    for option, family in zip(pairs["option_id"], pairs["family_id"], strict=True):
        variant = option.removeprefix(f"{family}/")
        if family in plans_run.FAMILIES:
            out[option] = plans_run.PlanFamily(**plans_run.FAMILIES[family]).stack
            continue
        if (family.startswith("japan-coplacer-refine-") and "|k-@" in variant) or (
            family.startswith("japan-hedge-same-race-") and variant.startswith("cover|")
        ):
            out[option] = None
            continue
        named = (registry.frozen_spec(family) or {}).get("stack")
        stack = named.get("member") if isinstance(named, dict) else None
        if not isinstance(stack, str) or not stack:
            raise ValueError(f"option {option}: its family {family} names no stack")
        out[option] = stack
    return out


def _labels(bets: pd.DataFrame, labels: str, share: float | None = None) -> pd.DataFrame:
    """`--labels`' parquet, else race_types.history_labels for the years of the bets (with
    `share`, of their confirmation window only) at their checkpoints, after `_refuse_unboarded`."""
    if labels:
        return pd.read_parquet(labels)
    _refuse_unboarded(bets)
    if share is not None:
        window = split_quarters(bets.loc[:, ["option_id", "race_date"]], share)
        bets = bets.loc[(window == CONFIRMATION).to_numpy()]
    days = [mining._as_day(v) for v in pd.unique(bets["race_date"])]
    checkpoints = sorted({int(k) for k in pd.unique(bets["checkpoint"])})
    return race_types.history_labels(_years(days), checkpoints=checkpoints)


def _refuse_unboarded(bets: pd.DataFrame) -> None:
    """Stop (exit 1) before any label is built when a ledger row's checkpoint has no T-k board in
    the master frame (`frame.checkpoints.MINUTES`, the board_t<k> blocks), naming each such
    checkpoint with its families and options."""
    from horsetrack.countries.japan.frame.checkpoints import MINUTES

    boarded = set(MINUTES.values())
    rows = bets[~bets["checkpoint"].astype(int).isin(boarded)]
    if rows.empty:
        return
    lines = []
    for k, group in rows.groupby(rows["checkpoint"].astype(int), sort=True):
        families = ", ".join(sorted(set(group["family_id"].astype(str))))
        options = ", ".join(sorted(set(group["option_id"].astype(str))))
        lines.append(f"  T-{k}: family {families}; options {options}")
    known = ", ".join(f"T-{k}" for k in sorted(boarded))
    typer.echo(
        f"stopped: ledger checkpoints with no frame board (the boarded ones are {known}):\n"
        + "\n".join(lines)
        + "\nleave those ledgers or options out with --ledgers or --options, or pass --labels "
        "with labels at those checkpoints",
        err=True,
    )
    raise typer.Exit(1)


@race_types_app.command("discover")
def discover_command(
    family: str = typer.Option(DEFAULT_FAMILY, help="The search family's id."),
    ledgers: str = typer.Option(
        "", help="Comma-separated ledger paths; default every ledger under reports/ledgers."
    ),
    options: str = typer.Option(
        "", help="Comma-separated option ids to search; default every option in the ledgers."
    ),
    labels: str = typer.Option(
        "",
        help="A parquet of race_types.history_labels; default built from the master frame for "
        "the ledgers' years and checkpoints.",
    ),
    min_races: int = typer.Option(30, help="A cell's minimum races in discovery."),
    min_meetings: int = typer.Option(10, help="A cell's minimum meetings in discovery."),
    share: float = typer.Option(0.5, help="Each option's discovery share of its quarters."),
    fdr_q: float = typer.Option(0.10, help="The Benjamini-Hochberg level (a reported screen)."),
    bar: str = typer.Option("both", help=f"The confirmation bar frozen for #1032: {BARS}."),
    seed: int = typer.Option(1031, help="The label placebo's seed."),
    crossings: bool = typer.Option(True, "--crossings/--no-crossings", help="Cross two columns."),
) -> None:
    """Freeze and run the discovery stage on the private bet ledgers: every option's early
    quarters by race type, both placebos, the registry records and the private report."""
    from horsetrack.core.eval.registry import default_registry

    wanted = _split_list(options) or None
    bets = _read_bets(ledgers, wanted)
    chosen = tuple(wanted or sorted(set(bets["option_id"].astype(str))))
    known = _labels(bets, labels)
    spec = SearchSpec(
        family_id=family,
        ticket=1031,
        options=chosen,
        crossings=crossings,
        min_races=min_races,
        min_meetings=min_meetings,
        discovery_share=share,
        fdr_q=fdr_q,
        bar=bar,
        seed=seed,
    )
    result = discover(
        bets,
        known,
        spec,
        registry=default_registry(COUNTRY),
        out_dir=paths.reports_dir() / "race-types",
    )
    typer.echo(f"options {len(chosen)}; tested (option, cell) {result.tested}")
    typer.echo(f"survivors {len(result.survivors)}; placebo survivors {result.placebo_survivors}")
    typer.echo(f"report {result.report}")


FAMILY_OPTION = typer.Option(DEFAULT_FAMILY, help="The search family's id.")


@race_types_app.command("freeze")
def freeze_command(
    family: str = FAMILY_OPTION,
    n_boot: int = typer.Option(1000, help="Bootstrap replicates of the confirmation bounds."),
) -> None:
    """#1032: freeze `<family>-confirmation` on the frozen discovery's records (the survivors,
    every tested cell, the bar, the minimums and the bootstrap) before any confirmation read."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    try:
        spec = search_spec(registry, family)
        discovery = discovery_from_registry(registry, spec)
        body = confirmation_spec(spec, discovery, n_boot=n_boot)
        digest = registry.freeze_family(f"{family}-{CONFIRMATION}", body)
    except (ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {family}-{CONFIRMATION} {digest}; bar {spec.bar}")
    typer.echo(f"survivors {len(discovery.survivors)} of {discovery.tested} tested (option, cell)")


@race_types_app.command("confirm")
def confirm_command(
    family: str = FAMILY_OPTION,
    ledgers: str = typer.Option("", help="Comma-separated ledger paths; default every ledger."),
    labels: str = typer.Option(
        "", help="A parquet of race_types.history_labels; default built for the confirmation years."
    ),
) -> None:
    """#1032: confirm the frozen discovery on each option's later quarters: the registry records,
    the private short list and report, and current.json's 'race_types' entry."""
    from horsetrack.core.eval.registry import default_registry

    registry = default_registry(COUNTRY)
    try:
        spec = search_spec(registry, family)
        discovery = discovery_from_registry(registry, spec)
        frozen = registry.frozen_spec(f"{family}-{CONFIRMATION}")
        if frozen is None:
            raise mining.FamilyNotFrozen(f"{family}-{CONFIRMATION} is not frozen: run `freeze`")
        bets = _read_bets(ledgers, spec.options)
        result = confirm(
            bets,
            _labels(bets, labels, spec.discovery_share),
            spec,
            discovery,
            registry=registry,
            out_dir=paths.reports_dir() / "race-types",
            n_boot=int(frozen["bootstrap"]["n_boot"]),
            stacks=option_stacks(bets, registry),
        )
    except (ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    counts = {s: sum(e["status"] == s for e in result.short_list) for s in STATUSES}
    live = sum(bool(e["live"]) for e in result.short_list)
    typer.echo(f"tested (option, cell) {len(result.table)}; short list {len(result.short_list)}")
    typer.echo(f"statuses {counts}; live {live}")
    typer.echo(f"short list {result.path}\npointer {result.pointer}\nreport {result.report}")


@race_types_app.command("stack-ledger")
def stack_ledger_command(
    stack: str = typer.Option(..., help="The stack's member stem, e.g. stack_c4_v2."),
    ks: str = typer.Option("1.1,1.25,1.5,2", help="The k grid (the stacks' own, ensemble.py)."),
    end: str = typer.Option("", help="The mining frame's last day (YYYY-MM-DD); default today."),
) -> None:
    """#1032: freeze `japan-<stack>-win` (the stack, the k grid, the bets) and write the private
    ledger of the stack's Win rows (`stack_win_bets` on its export and #811's mining frame)."""
    from horsetrack.core.eval.registry import default_registry
    from horsetrack.countries.japan.research import market_form_run, plans_run
    from horsetrack.countries.japan.research.bet_ledger import write_ledger

    grid = [float(k) for k in _split_list(ks)]
    family = stack_family(stack)
    body = {
        "ticket": 1032,
        "family_id": family,
        "stack": {
            "member": stack,
            "read": "plans_run.load_stack: <member>-t11 and -t6, numbered from the store's runners",
        },
        "frame": "market_form_run.load_frame: #811's mining frame (holdout days left out)",
        "ks": grid,
        "bets": mining.BETS + "; the stake back on a runner scratched after the decision",
        "options": f"{family}/k<k>@T-<checkpoint>, pool WIN, combination the horse number",
    }
    registry = default_registry(COUNTRY)
    digest = registry.freeze_family(family, body)
    export, unnumbered = plans_run.load_stack(stack)
    frame, _ = market_form_run.load_frame(end=date.fromisoformat(end) if end else date.today())
    numbers = export.loc[:, ["race_id", "horse_id", "horse_no"]].drop_duplicates()
    columns = [c for c in STACK_FRAME if c != "horse_no"]
    frame = frame.loc[:, columns].merge(numbers, on=["race_id", "horse_id"], how="inner")
    bets = stack_win_bets(export, frame, ks=grid)
    del frame
    path = write_ledger(bets, family_id=family, spec_hash=digest)
    typer.echo(f"frozen {family} {digest}; stack rows without a store runner {unnumbered}")
    typer.echo(f"options {bets['option_id'].nunique()}; tickets {len(bets)}; ledger {path}")
