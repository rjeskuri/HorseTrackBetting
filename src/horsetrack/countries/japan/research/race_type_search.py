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
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.fdr import benjamini_hochberg, shuffle_within_race
from horsetrack.core.eval.holdout import is_holdout_day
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


def _discovery_races(bets: pd.DataFrame, labels: pd.DataFrame, spec: SearchSpec) -> pd.DataFrame:
    """One row per (option, race) of each option's discovery window: stake and paid summed over
    its tickets, its meeting, race day, checkpoint, placebo flag and labels. The confirmation
    window's bets are dropped before any of their stake or paid is read."""
    keep = bets["option_id"].astype(str).isin(set(spec.options)).to_numpy()
    scope = bets.loc[keep, ["option_id", "race_date"]]
    early = (split_quarters(scope, spec.discovery_share) == DISCOVERY).to_numpy()
    index = scope.index[early]
    rows = bets.loc[index, ["option_id", "race_id", "race_date", "meeting_id", "checkpoint"]]
    rows = rows.astype({"option_id": str, "race_id": str})
    money = bets.loc[index, ["stake", "paid"]].astype("float64")
    if money.isna().any().any() or rows["meeting_id"].isna().any():
        raise ValueError("a discovery bet has no stake, paid or meeting_id")
    if (money["stake"] <= 0).any():
        raise ValueError("a discovery bet has a stake that is not positive")
    if rows["checkpoint"].isna().any():
        raise ValueError("a discovery bet has no checkpoint")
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
            f"{int(unlabelled.sum())} discovery race(s) without a label at their checkpoint "
            f"(first {first})"
        )
    joined = joined.drop(columns="_merge")
    if joined[list(spec.columns)].isna().any().any():
        raise ValueError("a discovery race has a missing label value")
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
    races = _discovery_races(bets, labels, spec)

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
    from horsetrack.countries.japan.research.bet_ledger import read_ledgers

    files = [Path(p) for p in _split_list(ledgers)] or sorted(
        (paths.reports_dir() / "ledgers").glob("*.parquet")
    )
    if not files:
        typer.echo("stopped: no bet ledger found", err=True)
        raise typer.Exit(1)
    wanted = _split_list(options) or None
    bets = read_ledgers(files, options=wanted)
    chosen = tuple(wanted or sorted(set(bets["option_id"].astype(str))))
    if labels:
        known = pd.read_parquet(labels)
    else:
        _refuse_unboarded(bets)
        days = [mining._as_day(v) for v in pd.unique(bets["race_date"])]
        checkpoints = sorted({int(k) for k in pd.unique(bets["checkpoint"])})
        known = race_types.history_labels(_years(days), checkpoints=checkpoints)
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
