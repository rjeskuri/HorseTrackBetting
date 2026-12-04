"""The day-level hedge, pre-registered: E15's bets beside the strongest upside (#1030; epic #1022).

The owner's variant (b), 2026-11-30: E15 bets across the day steady the bankroll while the upside
bets go where the model is strongest. Each variant (pool, k, T-c) pairs plain E15
(`coplacer_refine.PLAIN` at T-c, read from the frozen `japan-coplacer-refine-v1` family's bet
ledger) with one upside source, the upside-only plan (pool, None, k) at T-c of the plan family on
the stack the live pointer named at freeze (read from that family's bet ledger), for every pool of
`PLAN_GRID` and k in `KS`. Nothing is re-scored: each ticket pays what its ledger row paid, as
`100 x paid / stake` per 100 yen.

The scored universe is the upside source's: a race x checkpoint the plan family could score, any row
of its ledger at that checkpoint (any option, placebo twins included; `scored_races`). An E15 ticket
outside it is dropped from the portfolio and both comparators and counted (`keep_scored`): E15's
ledger starts years before the stack's out-of-fold p, and a flat plan family never scores a jump
race, so its ledger holds none and E15's jump-race tickets drop with them.

`day_portfolio(cover, upside, *, stake_yen, cap_yen)`: three sides through `hedge_run.day_metrics`
at the flat stake under the race-day cap, if any (None: no cap), the portfolio (both sources'
tickets), the upside alone and the cover alone. Each race day's tickets in post-time order across
venues, at one post time the cover's tickets first, then the upside's, each in its own order; a
ticket that would take the day past the cap skipped and counted. One row per race day either
source bets (the comparators on the portfolio's days, 0 where a side has no ticket).
`compare_days`: the mean per-day P&L difference portfolio less upside alone with a seeded race-day
bootstrap (D7's level; a cap acts per day, so the day is the unit), and the ratio of the daily P&L
SDs.

`freeze` (family `FAMILY`): the E15 source and the plan family of `plans_run.FAMILIES` on the live
pointer's stack, flat only as its live fit is (`hedge_run.live_flat_only`), each with the spec hash
it is frozen with; it refuses while either is not frozen. `run_study` refuses (`FamilyNotFrozen`)
before it reads anything unless `FAMILY` is frozen with its spec, reads only those two ledgers at
those hashes (wherever the pointer has moved since), betting.yaml's flat stake at every run
(`bets.log.load_limits`, never in the spec); the cap is the frozen spec's (none under amended D19:
its `research_day_cap_yen`, betting.yaml's at the freeze, `day_cap.cap_record`, read back with
`day_cap.frozen_cap`; neither betting.yaml's later research cap nor its played `day_cap_yen` sets
it). It appends one licensed record per variant x role
(a side without a ticket a failed record; a run that breaks after the freeze one failed 'run'
record) and writes a private report through `write_report`. `leaderboard_backfill` reads each
record as one return row (the portfolio a rule, the upside and the cover comparators) and each
measured record's daily P&L SD and max drawdown as descriptive rows.

`horsetrack japan hedge-day freeze|run`. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, write_report
from horsetrack.countries.japan.bets.log import load_limits
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.betting.plans import PLAN_GRID, PlanSpec
from horsetrack.countries.japan.research import bet_ledger, coplacer_refine, hedge_run, plans_run
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research import predicted_final_inputs as pfi
from horsetrack.countries.japan.research.hedge_run import DayMetrics, day_metrics

COUNTRY, TICKET, HYPOTHESIS_ID, STUDY = "japan", 1030, "P1030", "hedge-day"
FAMILY = "japan-hedge-day-v1"
CHECKPOINTS = (11, 6)
KS = (1.25, 1.5, 2.0)
SOURCES = pf.SOURCES  # the ledgers are built on JRA-VAN boards and dividends
FOLD_SCHEME = pf.V2_FOLD_SCHEME
DEFAULT_SEED, DEFAULT_N_BOOT = 20261202, 1000
SIDES = ("portfolio", "upside", "cover")
DAY_COLUMNS = ("staked_yen", "returned_yen", "pnl_yen", "n_tickets", "n_skipped")
TICKET_COLUMNS = ("race_id", "race_date", "post_time", "meeting_id", "paid_per_100")
UPSIDE_ONLY = tuple(s for s in PLAN_GRID if s.cover_n is None and s.k in KS)
POOLS = tuple(dict.fromkeys(s.pool for s in UPSIDE_ONLY))
COVER_POOL = coplacer_refine.POOL
NO_BET = "no bet: the source has no ticket on these days"


class FamilyNotFrozen(pf.FamilyNotFrozen):
    """The family is not frozen with its spec: nothing was read or written."""


# --------------------------------------------------------------------------- the day portfolio


def _tickets(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [c for c in TICKET_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"the {name} tickets lack the column(s) {missing}")
    out = frame.loc[:, list(TICKET_COLUMNS)].reset_index(drop=True)
    post = pd.to_datetime(out["post_time"], utc=True)
    if post.isna().any():
        raise ValueError(f"a {name} ticket has no post time")
    return out.assign(post_time=post, paid_per_100=out["paid_per_100"].astype(float))


def keep_scored(
    cover: pd.DataFrame, scored: Iterable[tuple[str, int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cover's ledger rows split on the upside source's scored universe, (race_id,
    checkpoint) pairs (`scored_races`): the rows inside it and the rows dropped."""
    universe = {(str(r), int(c)) for r, c in scored}
    keys = zip(cover["race_id"].astype(str), cover["checkpoint"].astype(int), strict=True)
    inside = np.asarray([key in universe for key in keys], dtype=bool)
    return (
        cover.loc[inside].reset_index(drop=True),
        cover.loc[~inside].reset_index(drop=True),
    )


def _sides(
    cover: pd.DataFrame,
    upside: pd.DataFrame,
    *,
    stake_yen: float,
    cap_yen: float | None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[dict[str, pd.DataFrame], dict[str, DayMetrics]]:
    """Each side's candidate tickets (the portfolio's the cover's, then the upside's: the stable
    post-time sort of `day_metrics` puts a race's cover first) and its `DayMetrics`."""
    cover_t, upside_t = _tickets(cover, "cover"), _tickets(upside, "upside")
    parts = [t for t in (cover_t, upside_t) if len(t)] or [cover_t]
    both = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    bets = {"portfolio": both, "upside": upside_t, "cover": cover_t}
    boot = {"seed": seed, "n_boot": n_boot}
    metrics = {
        side: day_metrics(frame, stake_yen=stake_yen, cap_yen=cap_yen, **boot)
        for side, frame in bets.items()
    }
    return bets, metrics


def _day_frame(metrics: Mapping[str, DayMetrics]) -> pd.DataFrame:
    """One row per race day any side has a ticket on, every side's day columns, 0 where none."""
    days = sorted({d for m in metrics.values() for d in m.days["race_date"]})
    out = pd.DataFrame({"race_date": pd.Series(days, dtype=object)})
    for side in SIDES:
        frame = metrics[side].days.set_index("race_date")
        for column in DAY_COLUMNS:
            values = frame[column].reindex(days, fill_value=0) if len(days) else frame[column]
            dtype = "int64" if column.startswith("n_") else "float64"
            out[f"{side}_{column}"] = values.to_numpy().astype(dtype)
    return out


def day_portfolio(
    cover: pd.DataFrame, upside: pd.DataFrame, *, stake_yen: float, cap_yen: float | None
) -> pd.DataFrame:
    """The portfolio, the upside alone and the cover alone per race day (module docstring):
    race_date and `<side>_<column>` for every side and `DAY_COLUMNS`. ValueError for a ticket
    without a post time."""
    _, metrics = _sides(cover, upside, stake_yen=stake_yen, cap_yen=cap_yen)
    return _day_frame(metrics)


@dataclass(frozen=True)
class Comparison:
    """The portfolio against the upside alone over the same days (`compare_days`)."""

    n_days: int
    diff_per_day_yen: float | None
    ci_lo: float | None
    ci_hi: float | None
    sd_ratio: float | None


def compare_days(days: pd.DataFrame, *, seed: int, n_boot: int) -> Comparison:
    """The mean per-day difference portfolio P&L less upside P&L with its seeded race-day
    bootstrap bounds at D7's level (none under two days), and the ratio of the sample SDs of the
    two daily P&Ls (none under two days or when the upside's SD is 0)."""
    port = [float(x) for x in days["portfolio_pnl_yen"]]
    up = [float(x) for x in days["upside_pnl_yen"]]
    diff = np.asarray(port, dtype=float) - np.asarray(up, dtype=float)
    n = len(diff)
    mean = float(statistics.fmean(diff.tolist())) if n else None
    lo = hi = ratio = None
    if n >= 2:
        level = pf._level()
        draws = np.random.default_rng(seed).integers(0, n, size=(int(n_boot), n))
        means = diff[draws].mean(axis=1)
        lo, hi = (float(x) for x in np.quantile(means, [1 - level, level]))
        up_sd = statistics.stdev(up)
        ratio = statistics.stdev(port) / up_sd if up_sd > 0 else None
    return Comparison(n, mean, lo, hi, ratio)


# --------------------------------------------------------------------------- the variants


@dataclass(frozen=True)
class Variant:
    """Plain E15 at T-`checkpoint` beside the upside-only plan (`pool`, None, `k`) at that
    checkpoint."""

    pool: str
    k: float
    checkpoint: int

    @property
    def plan(self) -> PlanSpec:
        return PlanSpec(self.pool, None, self.k)

    def variant_id(self, role: str) -> str:
        """'<role>|<pool>|k<k>@T-<c>': the portfolio, the upside alone, the cover alone."""
        return f"{role}|{self.pool}|k{self.k:g}@T-{self.checkpoint}"

    def cover_option(self, family: str) -> str:
        return f"{family}/{coplacer_refine.variant_id(coplacer_refine.PLAIN, self.checkpoint)}"

    def upside_option(self, family: str) -> str:
        return f"{family}/{plans_run.variant_id(self.plan, self.checkpoint)}"

    def rule(self, role: str) -> str:
        cover = "E15: Place on the Win ranks 2 and 3 behind a favourite at or under 1.5"
        upside = f"{plans_run.POOL_NAMES[self.pool]} upside only at model >= {self.k:g} x crowd"
        at = f"T-{self.checkpoint}, each race day in post-time order under the day cap"
        if role == "portfolio":
            return f"{cover}, plus {upside}, {at}"
        alone, other = (cover, upside) if role == "cover" else (upside, cover)
        return f"{alone}, alone on the days of the portfolio with {other}, {at}"


VARIANTS: tuple[Variant, ...] = tuple(
    Variant(s.pool, s.k, c) for s in UPSIDE_ONLY for c in CHECKPOINTS
)


# --------------------------------------------------------------------------- the pre-registration


def family_spec(
    *,
    cover_family: str,
    cover_hash: str,
    upside_family: str,
    upside_hash: str,
    record: Mapping | None = None,
) -> dict:
    """The family's plain-JSON spec on the two source families and the spec hashes they are
    frozen with, frozen before any read. The flat stake is not in it: betting.yaml is read at
    every run. `record` is its day-cap record (`day_cap.cap_record`), betting.yaml's research cap
    without; an empty one gives the body as built before #1162, capped at betting.yaml's
    `day_cap_yen`."""
    for name, value in (("cover family", cover_family), ("upside family", upside_family)):
        if not isinstance(value, str) or not value.strip() or "/" in value:
            raise ValueError(f"the {name} must be a family id, got {value!r}")
    for name, value in (("cover hash", cover_hash), ("upside hash", upside_hash)):
        if not isinstance(value, str) or len(value) < 12:
            raise ValueError(f"the {name} must be a spec hash, got {value!r}")
    if upside_family not in plans_run.FAMILIES:
        raise ValueError(f"{upside_family!r} is no plan family of plans_run.FAMILIES")
    plan = plans_run.PlanFamily(**plans_run.FAMILIES[upside_family])
    record = day_cap.cap_record() if record is None else record
    past = (  # frozen before #1162: its text, byte for byte
        "betting.yaml's cap skipped and counted (hedge_run.day_metrics)"
        if day_cap.KEY not in record
        else "the family's race-day cap, if any, skipped and counted (hedge_run.day_metrics); "
        "the cap is research_day_cap_yen, betting.yaml's at the freeze (D19 as amended "
        "2026-12-05; null: no cap, no ticket skipped)"
    )
    spec = {
        "family_id": FAMILY,
        "study": STUDY,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "sources": list(SOURCES),
        "cover": {
            "family_id": cover_family,
            "spec_hash": cover_hash,
            "variant": coplacer_refine._name(coplacer_refine.PLAIN),
            "options": [
                f"{cover_family}/{coplacer_refine.variant_id(coplacer_refine.PLAIN, c)}"
                for c in CHECKPOINTS
            ],
        },
        "upside": {
            "family_id": upside_family,
            "spec_hash": upside_hash,
            "stack": plan.stack,
            "flat_only": plan.flat_only,
            "plans": [{"pool": v.pool, "cover_n": None, "k": v.k} for v in UPSIDE_ONLY],
        },
        "checkpoints": list(CHECKPOINTS),
        "variants": [v.variant_id("portfolio") for v in VARIANTS],
        "reads": "only the two sources' bet ledgers (bet_ledger.ledger_path at the hashes above), "
        "only the options above, placebo twins never; nothing re-scored: a ticket pays 100 x "
        "paid / stake per 100 yen",
        "universe": "the upside source's scored races: a race x checkpoint with any row of the "
        "plan family's ledger at that checkpoint (any option, placebo twins included, race_id "
        "and checkpoint only); an E15 ticket outside it is dropped from the portfolio and both "
        "comparators and counted on every record and in the report. A flat plan family's ledger "
        "holds no jump race, so E15's jump-race tickets drop too",
        "order": "each race day's tickets in post-time order across venues, at one post time the "
        "cover's first, then the upside's, each in its ledger order; a ticket that would take the "
        "day past " + past,
        "comparators": "the upside alone and the cover alone on the portfolio's days (the union "
        "of the days either source bets within the universe), 0 on a day a side has no ticket",
        "metrics": "return per 100 yen with D7's meeting bootstrap; per side the daily P&L's "
        "sample SD and the max drawdown of the cumulative daily P&L; the portfolio's mean per-day "
        "P&L less the upside alone's with a seeded race-day bootstrap at D7's level, and the "
        "ratio of the daily P&L SDs",
        "hypothesis": "adding E15's Place bets to the day steadies the daily P&L (an SD ratio "
        "under 1, a smaller max drawdown) at little cost in return against the upside alone; the "
        "null, the starting point: no portfolio returns more than its stake",
        "leaderboard": "one row per record '<family>/<role>|<pool>|k<k>@T-<c>', the portfolio a "
        "rule, the upside and the cover comparators, selection predicted_final@T-<c>, withheld "
        "(D21); descriptive rows '<option>/pnl_sd_yen' and '<option>/max_drawdown_yen'",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
        **record,
    }
    return coplacer_refine._plain(spec)


def upside_family(stack: str, *, flat_only: bool) -> str:
    """The plan family of `plans_run.FAMILIES` on `stack` (all races), flat only as given."""
    found = [
        family
        for family, names in plans_run.FAMILIES.items()
        if (fam := plans_run.PlanFamily(**names)).stack == stack
        and fam.flat_only == flat_only
        and fam.segment is None
    ]
    if len(found) != 1:
        raise ValueError(
            f"no single plan family on {stack} (flat only {flat_only}): {found or 'none'}"
        )
    return found[0]


def freeze(registry: Registry) -> str:
    """Freeze the family on the E15 source and the plan family on the stack whose live fit
    current.json's "ensemble" entry names, flat only when that fit is; refused (RuntimeError,
    ValueError) while either source family is not frozen."""
    stack = coplacer_refine.live_stack()
    flat = hedge_run.live_flat_only(registry)
    plans = upside_family(stack, flat_only=flat)
    coplacer_refine.frozen_stack(registry)  # FamilyNotFrozen unless frozen with its spec
    plans_run._check_frozen(registry, plans_run.PlanFamily(**plans_run.FAMILIES[plans]))
    spec = family_spec(
        cover_family=coplacer_refine.FAMILY,
        cover_hash=str(registry.frozen_spec_hash(coplacer_refine.FAMILY)),
        upside_family=plans,
        upside_hash=str(registry.frozen_spec_hash(plans)),
    )
    return registry.freeze_family(FAMILY, spec)


@dataclass(frozen=True)
class Frozen:
    cover_family: str
    cover_hash: str
    upside_family: str
    upside_hash: str
    spec_hash: str


def frozen_sources(registry: Registry) -> Frozen:
    """The sources the family's frozen spec names; FamilyNotFrozen unless it is frozen with
    exactly `family_spec` of them."""
    spec = registry.frozen_spec(FAMILY)
    try:
        cover, upside = spec["cover"], spec["upside"]
        names = {
            "cover_family": cover["family_id"],
            "cover_hash": cover["spec_hash"],
            "upside_family": upside["family_id"],
            "upside_hash": upside["spec_hash"],
        }
        held = registry.frozen_spec_hash(FAMILY)
        record = day_cap.cap_record(spec)  # the frozen body's own (#1162)
        same = held is not None and held == _spec_hash(family_spec(**names, record=record))
    except (TypeError, KeyError, ValueError):
        same = False
    if not same:
        raise FamilyNotFrozen(
            f"{FAMILY} is not frozen with its spec: run `horsetrack japan hedge-day freeze` "
            "first; nothing was read"
        )
    return Frozen(**names, spec_hash=str(held))


# --------------------------------------------------------------------------- the sources


PostTimes = Callable[[Iterable[str]], Mapping[str, Any]]


def store_post_times(race_ids: Iterable[str]) -> dict[str, pd.Timestamp]:
    """race_id -> post time (UTC) from the JRA-VAN store's races (post_time_local on the
    Asia/Tokyo clock of race_date), development rows only."""
    from horsetrack.countries.japan.research.tyb_lag import post_utc

    path = paths.processed_dir(pfi.JRAVAN) / "races.parquet"
    columns = ["race_id", "race_date", "post_time_local"]
    ids = pa.array(sorted({str(r) for r in race_ids}), pa.string())
    table = pfi._development(pq.read_table(path, columns=columns))
    frame = table.filter(pc.is_in(table["race_id"], value_set=ids)).to_pandas()
    posts = post_utc(frame["race_date"], frame["post_time_local"])
    return {
        str(r): pd.Timestamp(p)
        for r, p in zip(frame["race_id"], posts, strict=True)
        if not pd.isna(p)
    }


def _ledger_file(family: str, digest: str) -> Path:
    path = bet_ledger.ledger_path(family, digest)
    if not path.is_file():
        raise FileNotFoundError(f"no bet ledger {path} for the frozen {family}")
    return path


def _read(family: str, digest: str, options: list[str]) -> pd.DataFrame:
    frame = bet_ledger.read_ledgers([_ledger_file(family, digest)], options=options)
    return frame.loc[~frame["placebo"].astype(bool)].reset_index(drop=True)


def scored_races(family: str, digest: str) -> set[tuple[str, int]]:
    """The (race_id, checkpoint) pairs with any row of the frozen family's ledger: every option,
    placebo twins included (only those two columns read)."""
    table = pq.read_table(_ledger_file(family, digest), columns=["race_id", "checkpoint"])
    races, checkpoints = table["race_id"].to_pylist(), table["checkpoint"].to_pylist()
    return {(str(r), int(c)) for r, c in zip(races, checkpoints, strict=True)}


def _with_posts(rows: pd.DataFrame, posts: Mapping[str, Any]) -> pd.DataFrame:
    stake = rows["stake"].astype(float)
    if (stake <= 0).any():
        raise ValueError("a ledger row stakes nothing: its paid per 100 yen is undefined")
    return pd.DataFrame(
        {
            "option_id": rows["option_id"].astype(str).to_numpy(),
            "race_id": rows["race_id"].astype(str).to_numpy(),
            "race_date": [pd.Timestamp(d).date() for d in rows["race_date"]],
            "post_time": pd.to_datetime([posts[r] for r in rows["race_id"].astype(str)], utc=True),
            "meeting_id": rows["meeting_id"].astype(str).to_numpy(),
            "pool": rows["pool"].astype(str).to_numpy(),
            "combination": rows["combination"].astype(str).to_numpy(),
            "paid_per_100": (100.0 * rows["paid"].astype(float) / stake).to_numpy(),
        }
    )


# --------------------------------------------------------------------------- records


def _drawdown(values: Iterable[float]) -> float:
    return hedge_run._drawdown(values)


def _side_metrics(
    side: str,
    bets: pd.DataFrame,
    m: DayMetrics,
    days: pd.DataFrame,
    comparison: Comparison,
) -> tuple[FoldMetric, ...]:
    dev = pf.DEVELOPMENT
    races = len({bets["race_id"].iloc[i] for i in m.placed})
    n_days = len(days)
    pnl = [float(x) for x in days[f"{side}_pnl_yen"]]
    out = []
    if m.return_per_100 is not None:
        out.append(FoldMetric(dev, "return_per_100", m.return_per_100, m.ci_lo, m.ci_hi, races))
    counts = {
        "n_meetings": m.n_meetings,
        "n_tickets": m.n_tickets,
        "n_skipped": m.n_skipped,
        "staked_yen": m.staked_yen,
        "returned_yen": m.returned_yen,
    }
    out += [FoldMetric(dev, k, float(v), None, None, races) for k, v in counts.items()]
    out.append(FoldMetric(dev, "n_days", float(n_days), None, None, n_days))
    if n_days >= 2:
        out.append(FoldMetric(dev, "pnl_sd_yen", statistics.stdev(pnl), None, None, n_days))
    out.append(FoldMetric(dev, "max_drawdown_yen", _drawdown(pnl), None, None, n_days))
    if side == "portfolio":
        c = comparison
        if c.diff_per_day_yen is not None:
            out.append(
                FoldMetric(dev, "diff_per_day_yen", c.diff_per_day_yen, c.ci_lo, c.ci_hi, n_days)
            )
        if c.sd_ratio is not None:
            out.append(FoldMetric(dev, "sd_ratio", c.sd_ratio, None, None, n_days))
    return tuple(out)


def _record(variant: Variant, side: str, metrics, *, params, builds, notes) -> RunRecord:
    scored = any(m.metric == "return_per_100" for m in metrics)
    pool = None if side == "portfolio" else COVER_POOL if side == "cover" else variant.pool
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY,
        variant=variant.variant_id(side),
        ticket=TICKET,
        git_sha=_git_sha() or "unknown",
        data_builds=dict(builds),
        sources=tuple(SOURCES),
        fold_scheme=FOLD_SCHEME,
        components={
            "day_metrics": "research.hedge_run.day_metrics",
            "ledgers": "research.bet_ledger.read_ledgers",
        },
        params={
            "role": side,
            "upside_pool": variant.pool,
            "k": variant.k,
            "checkpoint_min": variant.checkpoint,
            "selection": pf.selection_label(variant.checkpoint),
            "kind": "rule" if side == "portfolio" else "comparator",
            "rule": variant.rule(side),
            "pool": pool,
            **({} if scored else {"note": NO_BET}),
            **params,
        },
        metrics=metrics,
        status="scored" if scored else "failed",
        notes=dict(notes),
    )


def _failed(registry: Registry, error: str) -> None:
    """One failed record 'run' for a run that broke after the freeze check."""
    registry.append(
        RunRecord(
            hypothesis_id=HYPOTHESIS_ID,
            family_id=FAMILY,
            variant="run",
            ticket=TICKET,
            git_sha=_git_sha() or "unknown",
            data_builds={},
            sources=tuple(SOURCES),
            fold_scheme=FOLD_SCHEME,
            components={},
            params={"error": error},
            metrics=(),
            status="failed",
            notes={"run_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")},
        )
    )


# --------------------------------------------------------------------------- the run


@dataclass
class StudyResult:
    rows: list[dict[str, Any]]
    report_path: Path
    run_ids: dict[str, str]
    counts: dict[str, Any]


def run_study(
    *,
    registry: Registry,
    out_dir: Path | str,
    post_times: PostTimes,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> StudyResult:
    """Score every variant's portfolio and both comparators from the frozen sources' ledgers
    (module docstring)."""
    frozen = frozen_sources(registry)
    out_dir = coplacer_refine._refuse_repo(out_dir)
    try:
        limits = load_limits()  # betting.yaml, at every run
        if limits.flat_stake_yen is None:
            raise ValueError("betting.yaml has no flat_stake_yen: the hedge stakes the flat stake")
        stake = limits.flat_stake_yen
        # the frozen spec's research cap; one frozen before #1162 keeps betting.yaml's day cap
        cap = day_cap.frozen_cap(registry.frozen_spec(FAMILY), legacy=limits.day_cap_yen)
        cover_options = sorted({v.cover_option(frozen.cover_family) for v in VARIANTS})
        upside_options = sorted({v.upside_option(frozen.upside_family) for v in VARIANTS})
        cover_rows = _read(frozen.cover_family, frozen.cover_hash, cover_options)
        upside_rows = _read(frozen.upside_family, frozen.upside_hash, upside_options)
        scored = scored_races(frozen.upside_family, frozen.upside_hash)
        cover_rows, dropped = keep_scored(cover_rows, scored)
        dropped_by_option = dropped["option_id"].astype(str).value_counts()
        race_ids = sorted(set(cover_rows["race_id"].astype(str)) | set(upside_rows["race_id"]))
        posts = dict(post_times(race_ids))
        missing = [r for r in race_ids if r not in posts or pd.isna(posts[r])]
        if missing:
            raise ValueError(f"{len(missing)} race(s) have no post time (first {missing[0]})")
        cover_t, upside_t = _with_posts(cover_rows, posts), _with_posts(upside_rows, posts)
        rows = []
        for variant in VARIANTS:
            cover = cover_t.loc[cover_t["option_id"] == variant.cover_option(frozen.cover_family)]
            option = variant.upside_option(frozen.upside_family)
            upside = upside_t.loc[upside_t["option_id"] == option]
            bets, metrics = _sides(
                cover, upside, stake_yen=stake, cap_yen=cap, seed=seed, n_boot=n_boot
            )
            days = _day_frame(metrics)
            comparison = compare_days(days, seed=seed, n_boot=n_boot)
            rows.append(
                {
                    "variant": variant,
                    "metrics": {
                        side: _side_metrics(side, bets[side], metrics[side], days, comparison)
                        for side in SIDES
                    },
                    "days": days,
                    "comparison": comparison,
                }
            )
        counts = {
            "cover ledger tickets read": len(cover_t) + len(dropped),
            "cover tickets outside the upside source's scored races (dropped)": len(dropped),
            "upside ledger tickets read": len(upside_t),
            "upside source's scored race x checkpoints": len(scored),
            "races": len(race_ids),
        }
        for row in rows:
            option = row["variant"].cover_option(frozen.cover_family)
            row["cover_dropped"] = int(dropped_by_option.get(option, 0))
        result = _finish(rows, frozen, registry, out_dir, counts, stake, cap, seed, n_boot)
    except (FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, f"{type(exc).__name__}: {exc}")
        raise
    return result


def _finish(rows, frozen: Frozen, registry, out_dir, counts, stake, cap, seed, n_boot):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = Path(out_dir) / f"{FAMILY}-{frozen.spec_hash[:12]}-{stamp}.md"
    text = _report(rows, frozen, counts, stake, cap, seed, n_boot)
    write_report(report_path, text, sources=SOURCES)
    builds = {
        "cover_ledger": f"{frozen.cover_family}@{frozen.cover_hash[:12]}",
        "upside_ledger": f"{frozen.upside_family}@{frozen.upside_hash[:12]}",
        pf.REPORT_BUILD: f"hedge-day-report@{report_path.name}",
    }
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}
    params = {
        "stake_yen": stake,
        "cap_yen": cap,
        "ci_level": pf._level(),
        "cover_family": frozen.cover_family,
        "upside_family": frozen.upside_family,
        "spec_hash": frozen.spec_hash,
    }
    run_ids = {}
    for row in rows:
        variant: Variant = row["variant"]
        options = {
            "cover_option": variant.cover_option(frozen.cover_family),
            "upside_option": variant.upside_option(frozen.upside_family),
            "cover_tickets_dropped": row["cover_dropped"],
        }
        for side in SIDES:
            record = _record(
                variant,
                side,
                row["metrics"][side],
                params={**params, **options},
                builds=builds,
                notes=notes,
            )
            run_ids[record.variant] = registry.append(record)
    return StudyResult(rows, report_path, run_ids, counts)


# --------------------------------------------------------------------------- the report


def _value(metrics: Iterable[FoldMetric], name: str) -> FoldMetric | None:
    return next((m for m in metrics if m.metric == name), None)


def _num(metric: FoldMetric | None, digits: int = 0) -> str:
    return pf._num(None if metric is None else metric.value, digits)


def _report(rows, frozen: Frozen, counts, stake, cap, seed, n_boot) -> str:
    lines = [
        f"# The day-level hedge (Japan, #{TICKET}): `{FAMILY}`",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- spec hash `{frozen.spec_hash}`; seed {seed}, {n_boot} bootstrap replicates",
        f"- E15 source `{frozen.cover_family}` @ `{frozen.cover_hash[:12]}`; upside source "
        f"`{frozen.upside_family}` @ `{frozen.upside_hash[:12]}`",
        f"- flat stake ¥{stake} (betting.yaml as read); {day_cap.cap_text(cap)} (the frozen spec)",
        *(f"- {name}: {value}" for name, value in sorted(counts.items())),
        "",
        f"## Every variant ({len(rows)}, three records each)",
        "",
        "Return per ¥100 at the final dividends (the ledgers' paid) under "
        f"{day_cap.cap_text(cap)}; the per-day difference is the portfolio's daily P&L less the "
        "upside alone's, with its race-day bootstrap bounds; yen at the flat stake.",
        "",
        "E15 dropped: the variant's E15 tickets outside the upside source's scored races, in no "
        "side.",
        "",
        "| Variant | Days | Portfolio /100 | Upside /100 | E15 /100 | Skipped | E15 dropped | "
        "Diff/day | CI | SD ratio | SD port. | SD upside | SD E15 | DD port. | DD upside | "
        "DD E15 |",
        "|" + " --- |" * 16,
    ]
    for row in rows:
        variant: Variant = row["variant"]
        m = row["metrics"]
        c: Comparison = row["comparison"]
        ci = "—" if c.ci_lo is None else f"[{pf._num(c.ci_lo, 0)}, {pf._num(c.ci_hi, 0)}]"
        cells = [
            f"`{variant.variant_id('portfolio')}`",
            str(len(row["days"])),
            *(_num(_value(m[s], "return_per_100"), 1) for s in SIDES),
            _num(_value(m["portfolio"], "n_skipped")),
            str(row.get("cover_dropped", 0)),
            pf._num(c.diff_per_day_yen, 0),
            ci,
            pf._num(c.sd_ratio, 3),
            *(_num(_value(m[s], "pnl_sd_yen")) for s in SIDES),
            *(_num(_value(m[s], "max_drawdown_yen")) for s in SIDES),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Nothing is adopted or rejected (D19): every record is a leaderboard row.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

hedge_day_app = typer.Typer(
    no_args_is_help=True, help="#1030: the day-level hedge, E15 beside the strongest upside."
)


@hedge_day_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry on the E15 family and the plan family the
    live pointer names (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze(default_registry(COUNTRY))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY} {spec_hash}")


@hedge_day_app.command("run")
def run_command() -> None:
    """Score every portfolio and its comparators from the frozen sources' ledgers at
    betting.yaml's flat stake under the frozen spec's cap, if any: one record each and the
    private report; `freeze` first."""
    try:
        result = run_study(
            registry=default_registry(COUNTRY),
            out_dir=paths.reports_dir() / STUDY,
            post_times=store_post_times,
        )
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    for name, value in sorted(result.counts.items()):
        typer.echo(f"{name}: {value}")
    typer.echo(f"records={len(result.run_ids)} report={result.report_path}")
