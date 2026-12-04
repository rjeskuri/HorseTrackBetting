"""The same-race hedge family, pre-registered: E15's Place cover plus an upside (#1029; epic #1022).

`betting.hedge` builds each hedge: E15's Place on the projected Win ranks 2 and 3 behind a
favourite at or under 1.5, plus the Quinella or Wide pairs around the favourite whose model chance
is at least k x the crowd's (`HEDGE_GRID`). `run_study` (family `FAMILY`, rows
`predicted_final@T-k`) reads #798's races at T-11 and T-6, each board projected by its own fold's
nowcast (`predicted_final.project_board`). The model's chances come from the frozen stack's
out-of-fold p (`<stem>-t<k>`), the crowd's from the projected Quinella board and the projected Win
q, all through the fold's ordering fit. Beside each hedge, on the same races: the cover alone (once
per checkpoint: it is every hedge's cover), the upside alone, and a placebo (the hedge on the
stack's p shuffled within the race). The Forecast hedges are recorded unmeasured: no projected
exacta board until #833.

Every ticket stakes betting.yaml's flat stake (`bets.log.load_limits`, read at every run, never in
the spec), settled at the final dividends as #713 settles them (`spread_scan._settle`). The day cap
is the frozen spec's `research_day_cap_yen` (#1162: none for a family frozen since; one frozen
before, its spec without the key, keeps betting.yaml's `day_cap_yen`, read at every run): under a
cap each record's tickets per race day in post-time order across venues, a ticket that would pass
it skipped and counted (`day_metrics`). Per record: the return per ¥100 with D7's meeting
bootstrap, the SD of the daily P&L, the max drawdown of the cumulative daily P&L, the worst day and
the median and worst intra-day drawdown.

`run_study` refuses (`FamilyNotFrozen`) before it reads anything unless the family is frozen with
its spec (`freeze`: on the stack whose live fit current.json's "ensemble" entry names), refuses an
out_dir inside the repository, drops holdout days (the holdout is never opened), appends one
licensed record per variant (a variant without a bet a failed record; a run that breaks after the
freeze one failed 'run' record), writes a private report through `write_report` and the bet
ledger (#1023) of every placed ticket. `leaderboard_backfill` reads each record as one return row
and each measured record's day metrics as descriptive rows '<option>/<metric>'.

#1065, flat only (owner 2026-12-01, "get jumps out of the ensemble"): `freeze` fixes in the spec
whether the live fit it freezes on is flat only (`live_flat_only`: its family's frozen spec has
"flat_only": true, `ensemble.flat_family`'s `-flat` family), adding "flat_only": true only then, so
the spec of a stack that is not flat is unchanged. The run reads the export through
`plans_run.load_stack(flat_only=<the frozen flag>)`: a flat hedge never reads a stack fitted on
jump races, nor the other way round (`StackExportMismatch`, one failed 'run' record), wherever the
pointer has moved since. A flat hedge scores no race on surface "jump": counted
(`plans_run.JUMPS_DROPPED`) and on every record's notes (`ensemble.JUMP_NOTE`), the cover, the
upside alone and the placebo on the same races as the hedge.

`horsetrack japan hedge freeze|run`. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _sha256,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, write_report
from horsetrack.countries.japan.bets.log import load_limits
from horsetrack.countries.japan.betting import day_cap, hedge, plans
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.betting.hedge import FORECAST, QUINELLA, WIDE, HedgeSpec
from horsetrack.countries.japan.board.snapshot import PLACE
from horsetrack.countries.japan.models.v0.nowcast import NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.research import bet_ledger, coplacer_refine, plans_run, spread_scan
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research.ensemble import FLAT, JUMP, JUMP_NOTE

COUNTRY, TICKET, HYPOTHESIS_ID, STUDY = "japan", 1029, "P1029", "hedge"
FAMILY = "japan-hedge-same-race-v1"
CHECKPOINTS = (11, 6)
SOURCES = pf.SOURCES  # JRA-VAN boards and dividends, our logged days
FOLD_SCHEME = pf.V2_FOLD_SCHEME
DEFAULT_SEED, DEFAULT_N_BOOT = 20261201, 1000
E15_RULE = "e15:PLACE:ranks2-3:fav-le1.5"
MEASURED = tuple(s for s in hedge.HEDGE_GRID if s.upside_pool != FORECAST)
UNMEASURED = "unmeasured: no projected exacta board until #833"
PLACEBO = "placebo: the stack's p shuffled among the runners of each race"
DAY_METRICS = (
    "pnl_sd_yen",
    "max_drawdown_yen",
    "worst_day_yen",
    "median_intraday_drawdown_yen",
    "worst_intraday_drawdown_yen",
)
POOL_NAMES = {QUINELLA: "Quinella", WIDE: "Wide", FORECAST: "Exacta"}


class FamilyNotFrozen(pf.FamilyNotFrozen):
    """The family is not frozen with its spec: nothing was read or written."""


# --------------------------------------------------------------------------- the day metrics


@dataclass(frozen=True, eq=False)
class DayMetrics:
    """One record's tickets under the flat stake and the run's race-day cap, if any
    (`day_metrics`); `placed` the positions in the bets of the placed tickets, in post-time
    order."""

    days: pd.DataFrame
    placed: tuple[int, ...]
    n_tickets: int
    n_skipped: int
    staked_yen: float
    returned_yen: float
    return_per_100: float | None
    ci_lo: float | None
    ci_hi: float | None
    n_meetings: int
    pnl_sd_yen: float | None
    max_drawdown_yen: float
    worst_day_yen: float | None
    median_intraday_drawdown_yen: float | None
    worst_intraday_drawdown_yen: float | None


def _drawdown(steps: Iterable[float]) -> float:
    """The largest fall of the running sum of `steps` from its running peak, the peak from 0."""
    peak = total = worst = 0.0
    for step in steps:
        total += step
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return worst


def day_metrics(
    bets: pd.DataFrame,
    *,
    stake_yen: float,
    cap_yen: float | None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> DayMetrics:
    """Every candidate ticket of `bets` (race_date, post_time, meeting_id, paid_per_100) at the
    flat `stake_yen`, each race day's tickets in post-time order (a stable sort), a ticket that
    would take the day's stake past `cap_yen` skipped (None: no cap, none skipped); the totals,
    D7's meeting bootstrap of the return and the day metrics (module docstring). A day's drawdown
    runs over its settlement steps: the placed tickets sharing a post time settle at once and form
    one step, their P&L summed."""
    stake = float(stake_yen)
    cap = math.inf if cap_yen is None else float(cap_yen)
    bounded = cap_yen is None or math.isfinite(cap)
    if not (math.isfinite(stake) and stake > 0 and bounded and cap >= 0):
        raise ValueError(
            f"the stake must be positive and the cap finite, got {stake_yen}, {cap_yen}"
        )
    n = len(bets)
    days = pd.to_datetime(bets["race_date"]).dt.date.tolist() if n else []
    posts = pd.to_datetime(bets["post_time"], utc=True) if n else pd.Series(dtype=object)
    if n and posts.isna().any():
        raise ValueError("a ticket has no post time")
    posts = posts.tolist()
    meetings = bets["meeting_id"].astype(str).tolist()
    paid = bets["paid_per_100"].astype(float).tolist()

    per_day: dict[date, dict[str, Any]] = {}
    by_meeting: dict[str, list[float]] = {}
    placed: list[int] = []
    for i in sorted(range(n), key=lambda i: (days[i], posts[i])):
        day = per_day.setdefault(
            days[i], {"staked": 0.0, "returned": 0.0, "steps": {}, "n": 0, "skip": 0}
        )
        if day["staked"] + stake > cap:
            day["skip"] += 1
            continue
        back = paid[i] * stake / 100.0
        day["staked"] += stake
        day["returned"] += back
        day["n"] += 1
        # tickets come in post-time order, so the steps' insertion order is the settlement order
        day["steps"][posts[i]] = day["steps"].get(posts[i], 0.0) + (back - stake)
        acc = by_meeting.setdefault(meetings[i], [0.0, 0.0])
        acc[0], acc[1] = acc[0] + stake, acc[1] + back
        placed.append(i)

    rows = [
        {
            "race_date": d,
            "staked_yen": v["staked"],
            "returned_yen": v["returned"],
            "pnl_yen": v["returned"] - v["staked"],
            "n_tickets": v["n"],
            "n_skipped": v["skip"],
            "drawdown_yen": _drawdown(v["steps"].values()),
        }
        for d, v in sorted(per_day.items())
    ]
    columns = ["race_date", "staked_yen", "returned_yen", "pnl_yen", "n_tickets", "n_skipped"]
    frame = pd.DataFrame(rows, columns=[*columns, "drawdown_yen"])
    staked = math.fsum(r["staked_yen"] for r in rows)
    returned = math.fsum(r["returned_yen"] for r in rows)
    lo, hi = pf._bootstrap(by_meeting, seed=seed, n_boot=n_boot, level=pf._level())
    pnl = [r["pnl_yen"] for r in rows]
    intra = [r["drawdown_yen"] for r in rows]
    return DayMetrics(
        days=frame,
        placed=tuple(placed),
        n_tickets=len(placed),
        n_skipped=sum(r["n_skipped"] for r in rows),
        staked_yen=staked,
        returned_yen=returned,
        return_per_100=100.0 * returned / staked if staked > 0 else None,
        ci_lo=lo,
        ci_hi=hi,
        n_meetings=len(by_meeting),
        pnl_sd_yen=statistics.stdev(pnl) if len(pnl) >= 2 else None,
        max_drawdown_yen=_drawdown(pnl),
        worst_day_yen=min(pnl) if pnl else None,
        median_intraday_drawdown_yen=statistics.median(intra) if intra else None,
        worst_intraday_drawdown_yen=max(intra) if intra else None,
    )


# --------------------------------------------------------------------------- the variants


@dataclass(frozen=True)
class Variant:
    """One record: its role (hedge, cover, upside or placebo), the hedge it belongs to (None for
    the cover, shared by every hedge) and its checkpoint."""

    role: str
    spec: HedgeSpec | None
    checkpoint: int

    @property
    def measured(self) -> bool:
        return self.spec is None or self.spec.upside_pool != FORECAST

    @property
    def variant_id(self) -> str:
        """'hedge|<pool>|k<k>@T-<k>', 'cover|e15@T-<k>', 'upside|<pool>|k<k>@T-<k>' and the
        placebo 'placebo:hedge|<pool>|k<k>@T-<k>'."""
        at = f"@T-{self.checkpoint}"
        if self.spec is None:
            return f"cover|e15{at}"
        base = f"{self.spec.upside_pool}|k{self.spec.k:g}{at}"
        return f"placebo:hedge|{base}" if self.role == "placebo" else f"{self.role}|{base}"

    @property
    def pool(self) -> str | None:
        """The row's pool: Place for the cover, the upside's for the upside alone, none for a
        hedge or placebo (two pools)."""
        if self.role == "cover":
            return PLACE
        return self.spec.upside_pool if self.role == "upside" else None

    @property
    def rule(self) -> str:
        cover = "Place on the projected Win ranks 2 and 3 behind a favourite at or under 1.5 (E15)"
        if self.spec is None:
            return f"{cover}, the cover alone"
        name, k = POOL_NAMES[self.spec.upside_pool], f"{self.spec.k:g}"
        upside = f"{name} pairs around the favourite at model >= {k} x the crowd's chance"
        if self.role == "upside":
            return f"{upside} where E15 fires, the upside alone"
        text = f"{cover}, plus {upside}"
        return (
            f"placebo, the stack's p shuffled within the race: {text}"
            if self.role == "placebo"
            else text
        )


VARIANTS: tuple[Variant, ...] = tuple(
    v
    for k in CHECKPOINTS
    for v in (
        *(Variant("hedge", s, k) for s in hedge.HEDGE_GRID),
        Variant("cover", None, k),
        *(Variant("upside", s, k) for s in MEASURED),
        *(Variant("placebo", s, k) for s in MEASURED),
    )
)


# --------------------------------------------------------------------------- the pre-registration


def family_spec(stack: str, *, flat_only: bool = False, record: Mapping | None = None) -> dict:
    """The family's plain-JSON spec on the stack whose member stem is `stack` (its export's
    members `<stack>-t11` and `<stack>-t6`), frozen before any scored read; `flat_only` (#1065)
    adds "flat_only": true and how a flat run reads the stack and leaves jump races out. The flat
    stake is not in it: betting.yaml is read at every run. `record` is its day-cap record
    (`day_cap.cap_record`), betting.yaml's research cap without; an empty one gives the body as
    built before #1162, capped at betting.yaml's `day_cap_yen`."""
    if not isinstance(stack, str) or not stack.strip() or "/" in stack:
        raise ValueError(f"the stack must be a member stem, got {stack!r}")
    record = day_cap.cap_record() if record is None else record
    before = day_cap.KEY not in record  # frozen before #1162: its text, byte for byte
    capped = "the race-day cap" if before else "the family's race-day cap, if any"
    read = "flat_stake_yen and day_cap_yen" if before else "flat_stake_yen"
    which = (
        ""
        if before
        else "the cap is research_day_cap_yen, betting.yaml's at the freeze (D19 as amended "
        "2026-12-05; null: no cap, no ticket skipped); under one, "
    )
    spec = {
        "family_id": FAMILY,
        "study": STUDY,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "sources": list(SOURCES),
        "hypothesis": "E15's Place cover plus an upside around the favourite where the stack "
        "rates it at least k x the crowd, read on its walk-forward fold's predicted final board "
        "at T-11 or T-6, returns more than its stake at the real final dividends under the flat "
        f"stake and {capped}, with a smaller daily spread and drawdown than the upside "
        "alone and more than the same hedge on a shuffled p; the null, the starting point: no "
        "hedge beats the takeout, the cover alone or its placebo",
        "grid": [{"upside_pool": s.upside_pool, "k": s.k} for s in hedge.HEDGE_GRID],
        "unmeasured": {"pools": [FORECAST], "why": UNMEASURED},
        "cover": f"E15, #798's rule {E15_RULE}: the projected Win board's runners by ascending "
        "price, ties to the lower horse number; fires when at least three are priced and the "
        "favourite is at or under 1.5; Place on ranks 2 and 3. No E15, no hedge",
        "upside": "every pair of the spec's pool holding the favourite and another runner priced "
        "on the T-k board whose model and crowd chances both exist and model >= k x crowd; "
        "Quinella and Wide pairs ascending, Forecast pairs in finishing order, (fav, x) and "
        "(x, fav) each on its own chances (betting.hedge.build_hedge)",
        "stack": {
            "member": stack,
            "rows": [f"{stack}-t{k}" for k in CHECKPOINTS],
            "chosen": "the export of the family whose live fit current.json's 'ensemble' entry "
            "names at freeze (the fit file's 'member'); a later pointer does not move this "
            "family: a rerun on another stack is a new family",
            "read": "plans_run.load_stack: features/japan/members/<member>-t<k>.parquet numbered "
            "from processed/jravan/runners.parquet; only <member>-t<k> at T-k",
            "out_of_fold": "every stack row of a race read has member_fold and a "
            "member_train_end before the race day, else the run is refused "
            "(stacking.InvalidProvenance)",
            "runners": "the stack's p (finite, positive) of the runners on the T-k board, "
            "renormalised by shadow_values.model_probabilities",
        },
        "chances": {
            "model": "Quinella plans.model_chances('QUINELLA', p, ordering, starters=priced plus "
            "scratched on the T-k board, brackets=the race's); Wide hedge.wide_chances(p, "
            "ordering, starters=the same)",
            "crowd": "Quinella plans.crowd_chances('QUINELLA', projected board, ordering): the "
            "projected Quinella board's normalised 1/odds (the v0 nowcast has no Quinella cell, "
            "so the T-k board's); Wide hedge.wide_chances(q, ordering, starters=the same), q the "
            "projected Win board's normalised 1/odds",
            "ordering": "OrderingFolds.for_date of #797's per-fold fits "
            "(plans_run.load_ordering_folds: the manifest created last), never the in-sample "
            "fit behind current.json",
        },
        "nowcast": {
            "variant": pf.V2_NOWCAST_VARIANT,
            "per_race": "FoldNowcasts.nowcast_for: the fit of the fold whose test window holds "
            "the race day",
        },
        "projection": "predicted_final.project_board of the board named T-k with the race's "
        "fold fit (#798's)",
        "checkpoints_min": list(CHECKPOINTS),
        "selection_labels": [pf.selection_label(k) for k in CHECKPOINTS],
        "races": "#798's: predicted_final_inputs.race_inputs over v2_day_files from the first "
        "nowcast fold's test start with the Quinella and bracket rows (plans_run.race_inputs), "
        "under the lag file; a race is scored at T-k when its fold has a nowcast and an ordering "
        "fit (a KeyError from either: not scored), it has a PLACE dividends row, a T-k board and "
        "the stack's p for a runner on that board; races without an ordering fit are not scored",
        "comparators": {
            "cover": "E15's Place tickets alone, once per checkpoint: every hedge's cover, on "
            "exactly the scored races where E15 fires",
            "upside": "each measured hedge's upside alone, on the same races (a race whose plan "
            "has no upside: no bet)",
            "placebo": "each measured hedge with the model's chances from the stack's p permuted "
            "among the T-k runners of each race (plans_run._shuffled: numpy default_rng([seed, "
            "first 8 bytes of sha256(race_id), k])), the crowd's unchanged, on the same races",
        },
        "stake": f"betting.yaml's {read} (bets.log.load_limits), read at "
        "every run and recorded on each record; never in this spec. Every ticket stakes the flat "
        "stake; nothing here sizes or places a bet (D19)",
        "cap": f"{which}per record and race day (every venue together) the tickets in post-time "
        "order, a stable sort keeping each race's cover before its upside; a ticket that would "
        "take the day's stake past the cap is skipped and counted, one that reaches it exactly "
        "is placed",
        "settlement": "each ticket returns its paying dividends row per 100 yen, the stake on an "
        "is_refund row, else 0 (spread_scan._settle, as #713)",
        "metrics": {
            "return_per_100": "100 x returned / staked over the record's placed tickets; none "
            "without one (an unmeasured row, a failed record); n in races",
            "ci": "D7 meeting bootstrap (predicted_final._bootstrap): one-sided, none under two "
            "meetings",
            "level": pf._level(),
            "days": "per race day staked, returned, P&L, tickets placed and skipped and the "
            "intra-day drawdown (the largest fall of the day's cumulative P&L over its settlement "
            "steps in post-time order from its running peak, the peak from 0; a step is the day's "
            "placed tickets sharing a post time, their P&L summed, so a race's cover and upside "
            "and races at one post settle together; a skipped ticket is in no step)",
            "pnl_sd_yen": "the sample SD (ddof 1) of the daily P&L; none under two days",
            "max_drawdown_yen": "the largest fall of the cumulative daily P&L in date order from "
            "its running peak, the peak from 0",
            "worst_day_yen": "the lowest daily P&L",
            "intraday": "the median and the largest of the days' intra-day drawdowns",
            "run_of_record": {"seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT},
        },
        "ledger": f"every placed ticket of every measured record, #1023's columns "
        f"{list(bet_ledger.LEDGER_COLUMNS)}, at reports/ledgers/<family_id>-<spec_hash[:12]>"
        ".parquet under the data directory; option_id '<family>/<variant>', checkpoint k, pool "
        "PLACE for a cover ticket and the upside's for an upside one",
        "holdout": "is_holdout_day days are dropped before their fold is asked; LockedHoldout is "
        "never opened",
        "failures": "a variant without a bet is a failed record and an unmeasured row; a run that "
        "breaks after the freeze appends one failed record 'run'",
        "leaderboard": "one row per record '<family>/<variant>' (kind rule for a hedge, "
        "comparator for the cover, upside and placebo), selection predicted_final@T-k, withheld "
        f"(D21); one descriptive row '<family>/<variant>/<metric>' per day metric {DAY_METRICS} "
        "of each measured record",
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }
    spec["folds"] = asdict(load_country_scheme(COUNTRY))
    spec["fold_scheme"] = FOLD_SCHEME
    if flat_only:  # #1065; absent otherwise, so the spec of a stack that is not flat is unchanged
        spec["flat_only"] = True
        spec["stack"]["read"] = (
            "plans_run.load_stack(flat_only=True): features/japan/members/<member>-t<k>.parquet "
            "numbered from processed/jravan/runners.parquet; only <member>-t<k> at T-k; an "
            "export not marked flat only by its writer (ensemble.export_provenance) is refused "
            "(StackExportMismatch, a failed record 'run'), wherever the pointer has moved since"
        )
        spec["jumps"] = (
            "a race on surface 'jump' is not scored: counted (plans_run.JUMPS_DROPPED) and on "
            "every record's notes (ensemble.JUMP_NOTE); the cover, the upside alone and the "
            "placebo on the same races as the hedge"
        )
    return json.loads(json.dumps(spec | record))  # tuples to lists: what the registry stores


def live_flat_only(registry: Registry) -> bool:
    """#1065: whether the live fit current.json's "ensemble" entry names is flat only: its
    family's frozen spec in `registry` has "flat_only": true (`ensemble.spec_body`); a family not
    frozen there, by its id's suffix `ensemble.FLAT` (`ensemble.flat_family`)."""
    pointer = coplacer_refine.current_pointer()
    entry = json.loads(pointer.read_text(encoding="utf-8"))["ensemble"]
    fit = json.loads((pointer.parent / Path(entry["fit"]).name).read_text(encoding="utf-8"))
    family = fit.get("family_id") if isinstance(fit, dict) else None
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"the live fit {entry['fit']} names no family_id")
    frozen = registry.frozen_spec(family)
    return frozen.get("flat_only") is True if frozen is not None else family.endswith(FLAT)


def freeze(registry: Registry) -> str:
    """Freeze the family on the stack whose live fit current.json's "ensemble" entry names, flat
    only when that fit is (`live_flat_only`)."""
    stack = coplacer_refine.live_stack()  # checks the pointer, its entry and the fit's member
    spec = family_spec(stack, flat_only=live_flat_only(registry))
    return registry.freeze_family(FAMILY, spec)


def frozen_stack(registry: Registry) -> tuple[str, bool]:
    """The stack the family's frozen spec names and whether it is flat only (#1065);
    FamilyNotFrozen unless it is frozen with exactly `family_spec` of that stack and flag."""
    spec = registry.frozen_spec(FAMILY)
    named = spec.get("stack") if isinstance(spec, dict) else None
    stack = named.get("member") if isinstance(named, dict) else None
    flat = isinstance(spec, dict) and spec.get("flat_only") is True
    try:
        record = day_cap.cap_record(spec)  # the frozen body's own (#1162)
        body = family_spec(stack, flat_only=flat, record=record)
        same = registry.frozen_spec_hash(FAMILY) == _spec_hash(body)
    except ValueError:
        same = False
    if not same:
        raise FamilyNotFrozen(
            f"{FAMILY} is not frozen with its spec: run `horsetrack japan hedge freeze` first; "
            "nothing was read"
        )
    return stack, flat


# --------------------------------------------------------------------------- the scoring


@dataclass
class _Tally:
    """Each variant's candidate tickets (race_id, race_date, meeting_id, post_time, pool,
    combination, paid_per_100) in race order, each race's cover first; counts and fits."""

    tickets: dict[Variant, list[tuple]] = field(default_factory=lambda: defaultdict(list))
    counts: Counter = field(default_factory=Counter)
    scored: set[str] = field(default_factory=set)
    nowcast_fits: set[str] = field(default_factory=set)
    ordering_fits: set[str] = field(default_factory=set)
    used_p: Any = field(default_factory=hashlib.sha256)


def _chances(
    p: Mapping[int, float], ordering: OrderingFit, *, drawn: int, brackets: Mapping[int, int]
) -> dict[str, dict]:
    return {
        QUINELLA: plans.model_chances(QUINELLA, p, ordering, starters=drawn, brackets=brackets),
        WIDE: hedge.wide_chances(p, ordering, starters=drawn),
    }


def _crowd(projected, ordering: OrderingFit, *, drawn: int) -> dict[str, dict]:
    inv = {h: 1.0 / o for h, o in projected.win.items()}
    total = math.fsum(inv.values())
    q = {h: v / total for h, v in inv.items()}
    return {
        QUINELLA: plans.crowd_chances(QUINELLA, projected, ordering),
        WIDE: hedge.wide_chances(q, ordering, starters=drawn),
    }


def _score(
    races: Iterable[pf.RaceInput],
    stack: Mapping[str, list[tuple]],
    stem: str,
    *,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    seed: int,
    flat_only: bool = False,
) -> _Tally:
    tally = _Tally()
    counts = tally.counts
    for race in races:
        if is_holdout_day(COUNTRY, race.race_date):
            counts["race: holdout day, dropped"] += 1
            continue
        if flat_only and race.surface == JUMP:  # #1065, before any variant: all on the same races
            counts[plans_run.JUMPS_DROPPED] += 1
            continue
        own = stack.get(race.race_id, [])
        plans_run._check_out_of_fold(race, own, stem)
        try:
            nowcast = nowcast_for(race.race_date)
        except KeyError:
            counts[pf.NO_FOLD] += 1
            continue
        try:
            ordering = ordering_for(race.race_date)
        except KeyError:
            counts["race: no ordering fit for its fold, not scored"] += 1
            continue
        paid = spread_scan._paid(race.paid.loc[race.paid["race_id"].to_numpy() == race.race_id])
        if PLACE not in paid:
            counts["race: no Place dividend row, no bet"] += 1
            continue

        def settle(pool: str, combo: tuple[int, ...], paid=paid) -> float:
            ret = spread_scan._settle(TicketSet(pool, (combo,)), paid).ret
            return float(ret) * 100.0 / spread_scan.STAKE

        for k in CHECKPOINTS:
            board = race.boards.get(k)
            if board is None:
                counts[f"race: no board at T-{k}"] += 1
                continue
            p = {
                h: v
                for kk, h, v, _, _ in own
                if kk == k and h in board.win and math.isfinite(v) and v > 0
            }
            if not p:
                counts[f"race: no stack p at T-{k}, not scored"] += 1
                continue
            projected = pf.project_board(board, nowcast=nowcast, checkpoint_min=k)
            tally.nowcast_fits.add(nowcast.fit_id or "unidentified")
            tally.ordering_fits.add(ordering.fit_id)
            tally.scored.add(race.race_id)
            if hedge.e15(projected.win) is None:
                counts[f"race: no E15 on the T-{k} projection, no bet"] += 1
                continue
            counts[f"race: E15 at T-{k}"] += 1
            tally.used_p.update(
                _canonical([race.race_id, k, sorted([h, repr(v)] for h, v in p.items())]).encode()
            )
            drawn = len(set(board.win) | set(board.scratched))
            model = _chances(p, ordering, drawn=drawn, brackets=race.brackets)
            shuffled = plans_run._shuffled(p, seed=seed, race_id=race.race_id, k=k)
            twin = _chances(shuffled, ordering, drawn=drawn, brackets=race.brackets)
            crowd = _crowd(projected, ordering, drawn=drawn)
            runners = sorted(board.win)
            key = (race.race_id, race.race_date, race.meeting_id, board.post_utc)

            def add(variant: Variant, *sets: TicketSet | None, key=key) -> None:
                for tickets in filter(None, sets):
                    for combo in tickets.combinations:
                        text = ",".join(str(h) for h in combo)
                        value = settle(tickets.pool, combo)
                        tally.tickets[variant].append((*key, tickets.pool, text, value))

            cover = None
            for spec in MEASURED:
                plan = hedge.build_hedge(
                    spec, board=projected, model=model, crowd=crowd, starters=runners
                )
                placebo = hedge.build_hedge(
                    spec, board=projected, model=twin, crowd=crowd, starters=runners
                )
                cover = plan.cover
                add(Variant("hedge", spec, k), plan.cover, plan.upside)
                add(Variant("upside", spec, k), plan.upside)
                add(Variant("placebo", spec, k), placebo.cover, placebo.upside)
            add(Variant("cover", None, k), cover)
    counts["race: scored"] = len(tally.scored)
    return tally


# --------------------------------------------------------------------------- records and rows

TICKET_COLUMNS = ("race_id", "race_date", "meeting_id", "post_time", "pool", "combination")


def _row(variant: Variant, tickets: list[tuple], stake: float, cap: float, **boot) -> dict:
    """The variant's DayMetrics on its tickets and its placed tickets' ledger rows."""
    if not variant.measured:
        return {"variant": variant, "metrics": None, "n_races": 0, "ledger": []}
    bets = pd.DataFrame(tickets, columns=[*TICKET_COLUMNS, "paid_per_100"])
    metrics = day_metrics(bets, stake_yen=stake, cap_yen=cap, **boot)
    option = f"{FAMILY}/{variant.variant_id}"
    placebo = variant.role == "placebo"
    ledger = []
    for i in metrics.placed:
        race_id, day, meeting, _, pool, combo, value = tickets[i]
        row = (race_id, day, meeting, variant.checkpoint, pool, combo, stake, value * stake / 100)
        ledger.append((FAMILY, option, *row, placebo))
    n_races = len({tickets[i][0] for i in metrics.placed})
    return {"variant": variant, "metrics": metrics, "n_races": n_races, "ledger": ledger}


def _metrics(row: Mapping[str, Any]) -> tuple[FoldMetric, ...]:
    m: DayMetrics | None = row["metrics"]
    if m is None:
        return ()
    races, n_days = row["n_races"], len(m.days)
    out = []
    if m.return_per_100 is not None:
        out.append(
            FoldMetric(pf.DEVELOPMENT, "return_per_100", m.return_per_100, m.ci_lo, m.ci_hi, races)
        )
    counts = {
        "n_meetings": m.n_meetings,
        "n_tickets": m.n_tickets,
        "n_skipped": m.n_skipped,
        "staked_yen": m.staked_yen,
        "returned_yen": m.returned_yen,
    }
    out += [FoldMetric(pf.DEVELOPMENT, k, float(v), None, None, races) for k, v in counts.items()]
    out.append(FoldMetric(pf.DEVELOPMENT, "n_days", float(n_days), None, None, n_days))
    for name in DAY_METRICS:
        value = getattr(m, name)
        if value is not None:
            out.append(FoldMetric(pf.DEVELOPMENT, name, float(value), None, None, n_days))
    return tuple(out)


def _record(row, *, params, builds, components, notes) -> RunRecord:
    variant: Variant = row["variant"]
    spec = variant.spec
    note = UNMEASURED if not variant.measured else PLACEBO if variant.role == "placebo" else None
    metrics = _metrics(row)
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY,
        variant=variant.variant_id,
        ticket=TICKET,
        git_sha=_git_sha() or "unknown",
        data_builds=dict(builds),
        sources=tuple(SOURCES),
        fold_scheme=FOLD_SCHEME,
        components=dict(components),
        params={
            "role": variant.role,
            "upside_pool": None if spec is None else spec.upside_pool,
            "k": None if spec is None else spec.k,
            "checkpoint_min": variant.checkpoint,
            "selection": pf.selection_label(variant.checkpoint),
            "kind": "rule" if variant.role == "hedge" else "comparator",
            "rule": variant.rule,
            "pool": variant.pool,
            "placebo": variant.role == "placebo",
            **({"note": note} if note else {}),
            **params,
        },
        metrics=metrics,
        status="scored" if any(m.metric == "return_per_100" for m in metrics) else "failed",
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


@dataclass
class StudyResult:
    rows: list[dict[str, Any]]
    report_path: Path
    ledger_path: Path
    run_ids: dict[str, str]
    counts: dict[str, Any]


# --------------------------------------------------------------------------- the run


def run_study(
    *,
    races: Iterable[pf.RaceInput],
    stack: pd.DataFrame,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    registry: Registry,
    out_dir: Path | str,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> StudyResult:
    """Score every variant at T-11 and T-6 on #798's races (module docstring)."""
    stem, flat = frozen_stack(registry)
    out_dir = coplacer_refine._refuse_repo(out_dir)
    spec_hash = registry.frozen_spec_hash(FAMILY)
    try:
        limits = load_limits()  # betting.yaml, at every run
        if limits.flat_stake_yen is None:
            raise ValueError("betting.yaml has no flat_stake_yen: the hedge stakes the flat stake")
        stake = limits.flat_stake_yen
        # the frozen spec's research cap; one frozen before #1162 keeps betting.yaml's day cap
        cap = day_cap.frozen_cap(registry.frozen_spec(FAMILY), legacy=limits.day_cap_yen)
        rows = plans_run._stack_rows(stack, plans_run.PlanFamily(stack=stem))
        tally = _score(
            races,
            rows,
            stem,
            nowcast_for=nowcast_for,
            ordering_for=ordering_for,
            seed=seed,
            flat_only=flat,
        )
        with bet_ledger.open_ledger(family_id=FAMILY, spec_hash=spec_hash) as writer:
            boot = {"seed": seed, "n_boot": n_boot}
            results = []
            for variant in VARIANTS:
                row = _row(variant, tally.tickets.get(variant, []), stake, cap, **boot)
                if row["ledger"]:
                    columns = list(bet_ledger.LEDGER_COLUMNS)
                    writer.add(pd.DataFrame(row["ledger"], columns=columns))
                results.append(row)
            result = _finish(
                tally,
                results,
                stem,
                spec_hash,
                registry,
                out_dir,
                writer,
                stake=stake,
                cap=cap,
                seed=seed,
                n_boot=n_boot,
                flat_only=flat,
            )
    except (FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, f"{type(exc).__name__}: {exc}")
        raise
    return result


def _finish(
    tally,
    results,
    stem,
    spec_hash,
    registry,
    out_dir,
    writer,
    *,
    stake,
    cap,
    seed,
    n_boot,
    flat_only,
):
    fits = {"nowcast": sorted(tally.nowcast_fits), "ordering": sorted(tally.ordering_fits)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = out_dir / f"{FAMILY}-{spec_hash[:12]}-{stamp}.md"
    counts = {**dict(tally.counts), "ledger tickets": writer.rows}
    if flat_only:  # #1065: a flat run reports its jump races left out, none included
        counts[plans_run.JUMPS_DROPPED] = tally.counts[plans_run.JUMPS_DROPPED]
    text = _report(stem, results, counts, fits, spec_hash, seed, n_boot, writer.path, stake, cap)
    write_report(report_path, text, sources=SOURCES)
    builds = {
        "nowcast": f"nowcast-v0-folds@{_sha256(_canonical(fits['nowcast']))[:16]}",
        "ordering": f"ordering-folds@{_sha256(_canonical(fits['ordering']))[:16]}",
        "races": f"race-inputs@{_sha256(_canonical(sorted(tally.scored)))[:16]}",
        "model": f"{stem}@{tally.used_p.hexdigest()[:16]}",
        pf.REPORT_BUILD: f"hedge-report@{report_path.name}",
    }
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}
    if flat_only:  # #1065, as plans_run notes its flat families
        notes[JUMP_NOTE] = str(tally.counts[plans_run.JUMPS_DROPPED])
    run_ids = {}
    for row in results:
        k = row["variant"].checkpoint
        record = _record(
            row,
            params={
                "stake_yen": stake,
                "cap_yen": cap,
                "model": f"{stem}-t{k}",
                "ci_level": pf._level(),
                "nowcast_fit_ids": fits["nowcast"],
                "ordering_fit_ids": fits["ordering"],
                "spec_hash": spec_hash,
            },
            builds=builds,
            components={
                "projector": "research.predicted_final.project_board",
                "nowcast": "models.v0.nowcast_folds.FoldNowcasts.nowcast_for",
                "ordering": "models.v0.ordering.OrderingFolds.for_date",
                "hedge": "betting.hedge.build_hedge, wide_chances",
                "chances": "betting.plans.model_chances, crowd_chances",
                "day_metrics": "research.hedge_run.day_metrics",
                "model": stem,
            },
            notes=notes,
        )
        run_ids[record.variant] = registry.append(record)
    return StudyResult(results, report_path, writer.path, run_ids, counts)


def run_history(
    *,
    registry: Registry | None = None,
    out_dir: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[StudyResult, dict[str, Any]]:
    """The run of record on the local store: #798's day files with the Quinella rows, the
    per-fold nowcasts, #797's per-fold ordering fits and the frozen stack's export, read as flat
    only as the frozen spec says (#1065)."""
    from horsetrack.countries.japan.board.snapshot import load_board_lag
    from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds
    from horsetrack.countries.japan.research import predicted_final_inputs as pfi

    registry = default_registry(COUNTRY) if registry is None else registry
    stem, flat = frozen_stack(registry)
    out_dir = paths.reports_dir() / STUDY if out_dir is None else out_dir
    coplacer_refine._refuse_repo(out_dir)
    try:
        lag = load_board_lag()
        nowcasts = load_folds(pf.V2_NOWCAST_VARIANT)
        orderings, manifest = plans_run.load_ordering_folds()
        stack, unnumbered = plans_run.load_stack(stem, flat_only=flat)
        files, held = pfi.v2_day_files(min(fold.test_start for fold in nowcasts.folds))
    except Exception as exc:
        _failed(registry, f"{type(exc).__name__}: {exc}")
        raise
    result = run_study(
        races=(race for path in files for race in plans_run.race_inputs(path, lag=lag)),
        stack=stack,
        nowcast_for=nowcasts.nowcast_for,
        ordering_for=orderings.for_date,
        registry=registry,
        out_dir=out_dir,
        seed=seed,
        n_boot=n_boot,
    )
    inputs = {
        "day files": len(files),
        "holdout days left out": held,
        "ordering folds manifest": manifest,
        "stack rows without a store runner, left out": unnumbered,
    }
    return result, inputs


# --------------------------------------------------------------------------- the report


def _yen(value: float | None) -> str:
    return pf._num(value, 0)


def _report(stem, results, counts, fits, spec_hash, seed, n_boot, ledger, stake, cap) -> str:
    measured = [r for r in results if r["metrics"] is not None]
    lines = [
        f"# The same-race hedge (Japan, #{TICKET}): `{FAMILY}`",
        "",
        "Private: built on licensed sources (D21). Never commit this file.",
        "",
        f"- spec hash `{spec_hash}`; stack `{stem}`; {len(fits['nowcast'])} nowcast and "
        f"{len(fits['ordering'])} ordering fold fits (ids on the records); seed {seed}, "
        f"{n_boot} bootstrap replicates",
        f"- flat stake ¥{stake} (betting.yaml as read); {day_cap.cap_text(cap)} (the frozen spec)",
        f"- ledger: {ledger}",
        *(f"- {name}: {value}" for name, value in sorted(counts.items())),
        "",
        f"## Every record ({len(results)}, {len(measured)} measured)",
        "",
        "Return per ¥100 at the final dividends with D7's one-sided meeting-bootstrap bounds; "
        f"yen at the flat stake under {day_cap.cap_text(cap)}. The Forecast hedges are unmeasured "
        f"({UNMEASURED}).",
        "",
        "| Variant | Races | Tickets | Skipped | Days | Meetings | Staked | Returned | Per 100 | "
        "CI | Daily P&L SD | Max drawdown | Worst day | Median intra-day DD | Worst intra-day DD |",
        "|" + " --- |" * 15,
    ]
    for r in results:
        m: DayMetrics | None = r["metrics"]
        name = f"`{r['variant'].variant_id}`"
        if m is None:
            lines.append(f"| {name} | unmeasured |" + " |" * 13)
            continue
        ci = "—" if m.ci_lo is None else f"[{pf._num(m.ci_lo)}, {pf._num(m.ci_hi)}]"
        lines.append(
            f"| {name} | {r['n_races']} | {m.n_tickets} | {m.n_skipped} | {len(m.days)} | "
            f"{m.n_meetings} | {m.staked_yen:.0f} | {m.returned_yen:.0f} | "
            f"{pf._num(m.return_per_100)} | {ci} | {_yen(m.pnl_sd_yen)} | "
            f"{_yen(m.max_drawdown_yen)} | {_yen(m.worst_day_yen)} | "
            f"{_yen(m.median_intraday_drawdown_yen)} | {_yen(m.worst_intraday_drawdown_yen)} |"
        )
    lines += ["", "Nothing is adopted or rejected (D19): every row is a leaderboard row.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

hedge_app = typer.Typer(
    no_args_is_help=True, help="#1029: the same-race hedge, E15's Place cover plus an upside."
)


@hedge_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry on the stack the live pointer names
    (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze(default_registry(COUNTRY))
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY} {spec_hash}")


@hedge_app.command("run")
def run_command() -> None:
    """Score every hedge, comparator and placebo at T-11 and T-6 on the local store at
    betting.yaml's flat stake under the frozen spec's day cap: one record each, the private report
    and the bet ledger; `freeze` first."""
    try:
        result, inputs = run_history()
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    for name, value in sorted({**inputs, **result.counts}.items()):
        typer.echo(f"{name}: {value}")
    typer.echo(f"records={len(result.run_ids)} report={result.report_path}")
    typer.echo(f"ledger={result.ledger_path}")
