"""#815's plan family scored on history per walk-forward fold (#816, provisional).

`FAMILY` (`japan-plans-v1-provisional`) holds every `betting.plans.PLAN_GRID` variant at the
history checkpoints T-11 and T-6 (`CHECKPOINTS`). Per race and checkpoint k, `run_study` reads its
own fold's fits: the T-k board projected to the final by the fold's nowcast
(`predicted_final.project_board`, Win, Quinella and bracket prices), the crowd's chances on that
projection (`plans.crowd_chances`) and the model's from the stack's out-of-fold p
(`plans.model_chances` of member `stack_c4_v1-t<k>`), both with the fold's ordering fit
(`OrderingFolds.for_date`). It builds every plan (`plans.build_plan`, the runners on the T-k board
as starters) and settles 100 yen per ticket at the race's final dividends as #713 does
(`spread_scan._settle`). Beside each variant: a placebo twin with the stack's p shuffled among the
runners of each race, and for each cover + upside plan the paired gain over upside only on the
races upside only bet, one meeting bootstrap for both sides (`member_filter.paired_gain`).

`run_study` refuses (`FamilyNotFrozen`) before it reads a race unless `FAMILY` is frozen with
`family_spec()`; drops a holdout day before asking its fold (the holdout is never opened); refuses
(`stacking.InvalidProvenance`) a stack row of a race it reads that has no member_fold or
member_train_end, or a member_train_end on or after the race day, before anything is written. It
writes the private report through `write_report` and appends one record per (variant, checkpoint),
the placebo's included; `leaderboard_backfill` reads each as one `predicted_final@T-k` row and each
pairing as a descriptive row. D21: the boards are JRA-VAN, so every figure stays under the data
directory.

`run_history` (`horsetrack japan plans-run run`) is the run of record on the local store: it
refuses before it reads anything unless `FAMILY` is frozen, then feeds `run_study` #798's day
files from the first nowcast fold's test start (`predicted_final_inputs.v2_day_files`, holdout
days left out by name) through `race_inputs` (#798's reader with the Quinella and bracket rows)
under the lag file, the per-fold nowcasts (`nowcast_folds.load_folds`), #797's per-fold ordering
fits (`load_ordering_folds`, never the in-sample fit behind current.json) and the stack's export
numbered from the store's runners (`load_stack`). A run that breaks after the freeze, an input
missing included, appends one failed record per checkpoint.

#835's v2: `V2`, the keywords `family_spec`, `run_study`, `run_history` and `load_stack` take for
`japan-plans-v2`, the same grid and checkpoints on the full stack `stack_c4_v2` (`ensemble.V2`),
frozen and recorded under its own family beside v1's (`horsetrack japan plans-run freeze|run --v2`).

#1065, flat only (owner 2026-12-01, "get jumps out of the ensemble"): `PlanFamily(flat_only=True)`
scores no race whose `RaceInput.surface` is "jump" (counted, and on every record's notes as
`ensemble.JUMP_NOTE`) and its frozen spec carries "flat_only": true; left False, v1's and v2's
specs are byte for byte as frozen. `freeze|run|ledger` are flat only by default, the families
`<family_id>-flat` on the same stack member (`stack_c4_v1`, `stack_c4_v2`: `ensemble stack`'s
flat-only export); `--no-flat-only` runs the base family. Both stack runs write that one member,
so `load_stack(flat_only=...)` reads the export's writer (`ensemble.export_provenance`) and
refuses one that was not flat only as the family is (`StackExportMismatch`, a failed record
after the freeze): a flat family never scores on a stack fitted on jump races, nor a historical
family (or #1028's co-placer refinement, `load_stack`'s default) on a flat-only one.

#1066's day cap, a family's frozen spec's `research_day_cap_yen` (#1162: none for a family frozen
since; ¥30,000 for one frozen before, its spec without the key): under a cap, per variant, a race
day's tickets (the races of a day come together) are capped over every venue before they are
scored or written (`betting.day_cap`: decided at the T-k board's post_utc - k, then venue and race
number from the race_id, a race's tickets by model / crowd chance, then the combination's first
number); `return_per_100` and its counts are the kept
tickets', `return_per_100_uncapped`, `cap_days_bound` and `cap_tickets_dropped` descriptive
beside them, on the row and the record's params with `day_cap`. A #1033 segment family is capped
the same way over the races it scores. The pairings and the against comparison (below) stay
uncapped: both are paired per race, which capping each side apart would break.

#1023's ledger: `run_study(ledger=...)` hands each race day's kept tickets, one row per ticket
in `bet_ledger.LEDGER_COLUMNS`, to the callable; `write_family_ledger` (`horsetrack japan
plans-run ledger --family <id>`) recomputes a frozen family's bets on `run_history`'s inputs with
the run of record's seed and writes its private ledger, appending no record and writing no report.

#1033's segment families: `SEGMENTS["debut_maiden"]`, the keywords of
`japan-plans-seg-debut-maiden-v1` on the segment stack `stack_seg_debut_maiden_v1`
(`ensemble.SEGMENTS`). A family with a `segment` scores a race at T-k only when
`race_types.segment_labels` of its card (race_class, surface) and its T-k board labels every pair;
one with an `against` stack (here v2's `stack_c4_v2`, the pointer's all-race stack) builds every
grid variant again from that stack's p (`<against>-t<k>`) on exactly the races the family scored
at T-k, its return per 100 yen and the family's gain over it (one meeting bootstrap for both
sides, `member_filter.paired_gain`) in `StudyResult.against` and on the variant's record
(`gain_vs_against_per_100`). Each variant's record carries the segment as params['segment']
({column: value}), so its leaderboard rows name the race type and /best offers them only for a race
in it (`board.plans_live`). `horsetrack japan plans-run freeze|run --segment debut_maiden`. Flat
only by default as above (#1065): `japan-plans-seg-debut-maiden-v1-flat`, its stack and its
against stack read flat only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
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
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap, plans
from horsetrack.countries.japan.betting.formations import TicketSet
from horsetrack.countries.japan.betting.plans import PLAN_GRID, PlanSpec
from horsetrack.countries.japan.board.snapshot import BRACKET, QUINELLA, BoardLag, load_board_lag
from horsetrack.countries.japan.models.stacking import PROVENANCE, InvalidProvenance
from horsetrack.countries.japan.models.v0.nowcast import NowcastV0
from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds
from horsetrack.countries.japan.models.v0.ordering import OrderingFit, OrderingFolds
from horsetrack.countries.japan.research import bet_ledger, ensemble, race_types, spread_scan
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research import predicted_final_inputs as pfi
from horsetrack.countries.japan.research.ensemble import (
    FLAT,
    JUMP,
    JUMP_NOTE,
    export_provenance,
    read_members,
)
from horsetrack.countries.japan.research.member_filter import paired_gain

COUNTRY, TICKET, HYPOTHESIS_ID, STUDY = "japan", 816, "P816", "plans-run"
FAMILY = "japan-plans-v1-provisional"
CHECKPOINTS = (11, 6)
STACK = "stack_c4_v1"
SOURCES = pf.SOURCES
FOLD_SCHEME = pf.V2_FOLD_SCHEME
STAKE = pf.STAKE
DEFAULT_SEED, DEFAULT_N_BOOT = 20261130, 1000
PROVISIONAL = "provisional: board and form members"
PLACEBO = "placebo: the stack's p shuffled among the runners of each race"
NO_BET = "no bet on the projected boards"
JUMPS_DROPPED = "race: jump, dropped (flat only)"  # #1065
POOL_NAMES = {
    "WIN": "Win",
    "PLACE": "Place",
    "QUINELLA": "Quinella",
    "BRACKET_QUINELLA": "Bracket quinella",
}
V2_LABEL = (
    "v2: stack_c4_v2, every member with an out-of-fold export (a missing one is a failed record "
    "of japan-ensemble-c4-v2)"
)
V2 = {"family_id": "japan-plans-v2", "stack": "stack_c4_v2", "ticket": 835, "label": V2_LABEL}
# #1033: a segment stack's plans on its races, each variant paired with the all-race stack's
SEGMENTS = {
    "debut_maiden": {
        "family_id": "japan-plans-seg-debut-maiden-v1",
        "stack": ensemble.SEGMENTS["debut_maiden"]["stack"],
        "ticket": 1033,
        "label": "segment: debut and maiden races on stack_seg_debut_maiden_v1, each variant "
        f"paired with {ensemble.V2['stack']}'s on the same races",
        "against": ensemble.V2["stack"],
        "segment": ensemble.SEGMENTS["debut_maiden"]["segment"],
    }
}
READ_POOLS = (*pfi.POOLS, QUINELLA, BRACKET)  # #798's pools and the plans' pair pools
ORDERING_MANIFESTS = "manifest-ordering_folds-*.json"  # ordering.run_folds' (#797)
# each cover + upside plan against upside only at its k
PAIRINGS = tuple(
    (s, PlanSpec(s.pool, None, s.k)) for s in PLAN_GRID if s.cover_n is not None and s.k is not None
)


class FamilyNotFrozen(pf.FamilyNotFrozen):
    """`FAMILY` is not frozen with `family_spec`: nothing was read or written."""


@dataclass(frozen=True)
class PlanFamily:
    """Which plan family runs on which stack: v1 by default, `PlanFamily(**V2)` for #835,
    `PlanFamily(**SEGMENTS[name])` for a #1033 segment (its races and its all-race stack)."""

    family_id: str = FAMILY
    stack: str = STACK
    ticket: int = TICKET
    label: str = PROVISIONAL
    against: str | None = None  # #1033: the stack each variant is paired with on the same races
    segment: tuple[tuple[str, str], ...] | None = None  # #1033: race_types' (column, value) pairs
    flat_only: bool = False  # #1065: no jump race scored
    members: dict[str, int] = field(init=False, compare=False)  # member name -> checkpoint

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", {f"{self.stack}-t{k}": k for k in CHECKPOINTS})

    @property
    def hypothesis_id(self) -> str:
        return f"P{self.ticket}"


def variant_id(spec: PlanSpec, k: int, *, placebo: bool = False) -> str:
    """'<pool>|cover<n>|k<k>@T-<k>', '-' for no cover or no upside; 'placebo:' before a twin."""
    n = "-" if spec.cover_n is None else str(spec.cover_n)
    x = "-" if spec.k is None else f"{spec.k:g}"
    base = f"{spec.pool}|cover{n}|k{x}@T-{k}"
    return f"placebo:{base}" if placebo else base


def rule_text(spec: PlanSpec, *, placebo: bool = False) -> str:
    cover = "no cover" if spec.cover_n is None else f"cover the model's top {spec.cover_n}"
    upside = "no upside" if spec.k is None else f"upside at model >= {spec.k:g} x crowd chance"
    text = f"{POOL_NAMES[spec.pool]} ({spec.pool}): {cover}, {upside}; 100 yen a ticket"
    return f"placebo, the stack's p shuffled within the race: {text}" if placebo else text


def pairing_text(spec: PlanSpec) -> str:
    return (
        f"{rule_text(spec)}, less upside only at k {spec.k:g}, per 100 yen on the races "
        "where upside only bet"
    )


# --------------------------------------------------------------------------- the pre-registration


def family_spec(**names: Any) -> dict[str, Any]:
    """The plain-JSON spec the family (`FAMILY`; `**V2`, #835's) is frozen with before any
    scored read."""
    return _spec(PlanFamily(**names))


def _spec(fam: PlanFamily, record: Mapping | None = None) -> dict[str, Any]:
    """`fam`'s spec; `record` is its day-cap record (`day_cap.cap_record`), betting.yaml's
    research cap without."""
    family, stack = fam.family_id, fam.stack
    spec = {
        "family_id": family,
        "study": STUDY,
        "ticket": fam.ticket,
        "hypothesis_id": fam.hypothesis_id,
        "sources": list(SOURCES),
        "label": fam.label,
        "hypothesis": "some plan of #815's grid, built at T-11 or T-6 from the stack's "
        "out-of-fold p and its fold's projected board, returns more than its stake at the real "
        "final dividends, and cover raises a plan's return over upside alone on the same races; "
        "the null, the starting point: no plan beats the takeout and cover adds nothing",
        "grid": [{"pool": s.pool, "cover_n": s.cover_n, "k": s.k} for s in PLAN_GRID],
        "plan": "betting/plans.py build_plan (#815): the cover, the top cover_n starters by model "
        "Win chance (ties to the lower horse number) as singles (Win, Place), their pairs "
        "(Quinella) or their pairs' brackets (Bracket quinella), plus the upside, every "
        "combination with model chance >= k x crowd chance; starters the runners on the T-k "
        "board, brackets the race's",
        "checkpoints_min": list(CHECKPOINTS),
        "selection_labels": [pf.selection_label(k) for k in CHECKPOINTS],
        "model": {
            "member": stack,
            "rows": f"member {stack}-t<k> of the members' export (research/ensemble.py, "
            f"features/japan/members/{stack}-t<k>.parquet) at T-k, no other member and no other "
            "checkpoint, by race_id and horse_no: each row's horse_no the store runner's "
            "(processed/jravan/runners.parquet) of the same race_id and horse_id, a row without "
            "one left out",
            "out_of_fold": "every stack row of a race read has member_fold and a member_train_end "
            "before the race day, else the run is refused (stacking.InvalidProvenance) before "
            "anything is written",
            "runners": "the stack's p of the runners on the T-k board (finite, positive), "
            "renormalised by shadow_values.model_probabilities; a race without the stack's p at "
            "T-k is not scored at T-k",
            "chances": "plans.model_chances with the race's fold's ordering fit; the places Place "
            "pays for the field at the start of sales (runners plus scratched on the T-k board)",
        },
        "crowd_chance": "plans.crowd_chances on the projected T-k board: Win, Quinella and "
        "Bracket quinella the pool's 1/odds normalised to sum 1; Place the fold's ordering fit "
        "on the projected Win q, the places for the field at the start of sales",
        "ordering": "models/v0/ordering.py OrderingFolds.for_date: the fit of the fold whose test "
        "window holds the race day, for both chances; a race without one is not scored. The fits "
        "are #797's per fold (ordering.run_folds' models/japan/v0/manifest-ordering_folds-<id>"
        ".json, the one created last; a scored fold trained to or past its test start refuses "
        "the run), never the in-sample fit behind current.json",
        "nowcast": {
            "variant": pf.V2_NOWCAST_VARIANT,
            "fits": f"models/japan/v0/folds/{pf.V2_NOWCAST_VARIANT}/ as nowcast_folds.load_folds "
            "reads them",
            "per_race": "FoldNowcasts.nowcast_for: the fit of the fold whose test window holds "
            "the race day; a race without one (before 2020-Q1, a fold without a fit) is not scored",
            "cells": "Win, Quinella and bracket cells (#795)",
        },
        "projection": "predicted_final.project_board of the board named T-k with the race's fold "
        "fit: O -> round(max(1.0, exp(ln O + mu(k, b))), 2), b = band_of(O, nowcast.bands); a "
        "price whose cell the fit lacks leaves the projection",
        "fold_scheme": FOLD_SCHEME,
        "folds": asdict(load_country_scheme(COUNTRY)),
        "stake_yen_per_ticket": STAKE,
        "settlement": "each ticket returns its pool's paying dividends of its combination, its "
        "stake on an is_refund row, else 0 (spread_scan._settle, as #713); a race without a "
        "dividends row of the plan's pool is no bet",
        "metrics": {
            "return_per_100": "100 x returned / staked over the plan's bets; none without a bet",
            "n_bets": "races with a ticket; n_tickets their tickets; n_meetings their meetings",
            "ci": "D7 meeting bootstrap over the plan's meetings (predicted_final._bootstrap): "
            "rng.multinomial(m, uniform) per replicate, numpy default_rng(seed) per row, the "
            "ratio's (1 - level) and level quantiles, one-sided each; none under two meetings",
            "level": pf._level(),
            "run_of_record": {"seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT},
        },
        "pairing": "each (pool, cover_n, k) with both set against (pool, None, k) at the same "
        "checkpoint on the races where upside only bet (cover + upside holds its tickets): "
        "100 x returned / staked of cover + upside less upside only's, with one meeting "
        "bootstrap for both sides (member_filter.paired_gain: the same multinomial weights, the "
        "difference's one-sided quantiles, none under two meetings); on the variant's record",
        "placebo": "every grid variant again with the stack's p permuted among the T-k runners of "
        "each race, numpy default_rng([seed, first 8 bytes of sha256(race_id) as an int, k]); "
        "kind comparator, no pairing",
        "data": "development races from the first nowcast fold's test start in the day files "
        "#798's run reads (predicted_final_inputs.v2_day_files: the JRA-VAN file, else a logged "
        "day's), each with its boards named T-11 and T-6 as #798 defines them "
        "(board.snapshot.history_checkpoint under the lag file, no post-close capture) carrying "
        "Win, Quinella and bracket prices (the QUINELLA and BRACKET_QUINELLA rows by the same "
        "rule), its dividends and brackets; is_holdout_day days are dropped by name before "
        "their file is opened or their fold asked, and LockedHoldout is never opened",
        "failures": "a run that breaks after the freeze, an input missing included, appends one "
        "failed record per checkpoint (variant predicted_final@T-k, the error in its params)",
        "leaderboard": "one row per variant x checkpoint, the placebo's included: option "
        f"'{family}/<variant>', selection predicted_final@T-k, note '{fam.label}', withheld "
        "(D21); one descriptive row per pairing, '<variant>/vs-upside-only', value the gain",
        "verdicts": "none: every variant x checkpoint is a ranked row (owner reframe, 2026-11-27)",
    }
    if fam.segment is not None:  # #1033; v1's and v2's specs have no such key
        bands = race_types.bands()
        spec["segment"] = {
            "labels": [list(pair) for pair in fam.segment],
            "rule": "a race is scored at T-k only when research/race_types.py segment_labels of "
            "its card (race_class, surface) and its T-k board labels every (column, value) above; "
            "the other races are not scored there",
            "bands": {
                "class_group": dict(bands["class_group"]),
                "debut_maiden": list(bands["debut_maiden"]),
            },
        }
    if fam.against is not None:
        spec["against"] = {
            "member": f"{fam.against}-t<k>",
            "rule": "every grid variant at T-k built as above from member "
            f"{fam.against}-t<k>'s p on exactly the races this family scored at T-k (a race "
            "without that p there has no bet on that side); this family's return per 100 yen "
            "less that plan's, each over its own bets on those races, with one meeting bootstrap "
            "for both sides over the meetings where either bet (member_filter.paired_gain); on "
            "the variant's record as gain_vs_against_per_100; placebo twins are not paired",
        }
    if fam.flat_only:  # #1065; absent otherwise, so v1's, v2's and #1033's specs are unchanged
        spec["flat_only"] = True
    return spec | (day_cap.cap_record() if record is None else record)


def _check_frozen(registry: Registry, fam: PlanFamily) -> tuple[str, int | None]:
    """The family's frozen spec hash and the race-day cap its frozen body means (#1162), else
    `FamilyNotFrozen`."""
    body = _spec(fam, day_cap.cap_record(registry.frozen_spec(fam.family_id)))
    held = registry.frozen_spec_hash(fam.family_id)
    if held != _spec_hash(body):
        named = [(V2, " --v2"), *((names, f" --segment {n}") for n, names in SEGMENTS.items())]
        flags = {PlanFamily(**k): flag for names, flag in named for k in (names, flat_names(names))}
        flag = flags.get(fam, "") + ("" if fam.flat_only else " --no-flat-only")
        raise FamilyNotFrozen(
            f"{fam.family_id} is not frozen with its spec: run `horsetrack japan plans-run "
            f"freeze{flag}` first; nothing was read"
        )
    return held, day_cap.frozen_cap(body)


# --------------------------------------------------------------------------- the stack's p


def _stack_rows(oof_p: pd.DataFrame, fam: PlanFamily) -> dict[str, list[tuple]]:
    """race_id -> (checkpoint, horse_no, p, member_train_end, member_fold) of the stack's rows."""
    missing = [c for c in ("race_id", "horse_no", "member") if c not in oof_p.columns]
    if missing or not {"p", "logp"} & set(oof_p.columns):
        raise KeyError(f"the members' export lacks {missing or ['p or logp']}")
    lacking = [c for c in PROVENANCE if c not in oof_p.columns]
    if lacking:
        raise InvalidProvenance(f"the members' export has no column(s): {', '.join(lacking)}")
    rows = oof_p.loc[oof_p["member"].isin(list(fam.members)).to_numpy()]
    if rows.duplicated(["race_id", "horse_no", "member"]).any():
        raise ValueError("a (race_id, horse_no, member) of the stack occurs more than once")
    p = rows["p"] if "p" in rows.columns else np.exp(rows["logp"])
    ends = pd.to_datetime(rows["member_train_end"], utc=True).dt.tz_localize(None).dt.normalize()
    out: dict[str, list[tuple]] = defaultdict(list)
    for race_id, member, horse, value, end, fold in zip(
        rows["race_id"].astype(str).tolist(),
        rows["member"].astype(str).tolist(),
        rows["horse_no"].tolist(),
        p.to_numpy(dtype=float).tolist(),
        ends.tolist(),
        rows["member_fold"].tolist(),
        strict=True,
    ):
        out[race_id].append((fam.members[member], int(horse), value, end, fold))
    return out


def _check_out_of_fold(race: pf.RaceInput, rows: list[tuple], stack: str) -> None:
    day = pd.Timestamp(race.race_date)
    for k, horse, _, end, fold in rows:
        where = f"{stack}-t{k} on {race.race_id} horse {horse}"
        if pd.isna(end) or pd.isna(fold) or not str(fold).strip():
            raise InvalidProvenance(f"{where} has no member_fold or member_train_end")
        if end >= day:
            raise InvalidProvenance(f"{where} was trained to {end.date()}, not before the race")


def _shuffled(p: Mapping[int, float], *, seed: int, race_id: str, k: int) -> dict[int, float]:
    horses = sorted(p)
    digest = int.from_bytes(hashlib.sha256(race_id.encode("utf-8")).digest()[:8], "big")
    order = np.random.default_rng([seed, digest, k]).permutation(len(horses)).tolist()
    return {h: p[horses[i]] for h, i in zip(horses, order, strict=True)}


# --------------------------------------------------------------------------- the run


@dataclass
class StudyResult:
    rows: list[dict[str, Any]]
    pairings: list[dict[str, Any]]
    report_path: Path
    run_ids: dict[str, str]
    counts: dict[str, int]
    # #1033: per (variant, checkpoint), the same plan on the against stack on the same races
    against: list[dict[str, Any]] = field(default_factory=list)


def _cap(got: _Scored, key: tuple[PlanSpec, int, bool]) -> dict[str, Any]:
    """A variant's `day_cap.FIGURES`: its uncapped return per 100 yen (None without a ticket),
    the race days the cap bound and the tickets it dropped."""
    staked, returned = got.uncapped.get(key, (0.0, 0.0))
    return {
        "return_per_100_uncapped": 100.0 * returned / staked if staked > 0 else None,
        "cap_days_bound": int(got.days_bound[key]),
        "cap_tickets_dropped": int(got.dropped[key]),
    }


def _row(
    fam: PlanFamily,
    spec: PlanSpec,
    k: int,
    placebo: bool,
    bets: list[tuple],
    cap: Mapping[str, Any],
    **boot,
) -> dict[str, Any]:
    by_meeting: dict[str, list[float]] = {}
    for meeting, cost, ret, _ in bets:
        acc = by_meeting.setdefault(meeting, [0.0, 0.0])
        acc[0], acc[1] = acc[0] + cost, acc[1] + ret
    staked = float(sum(b[1] for b in bets))
    returned = float(sum(b[2] for b in bets))
    lo, hi = pf._bootstrap(by_meeting, **boot)
    note = f"{fam.label}; {PLACEBO}" if placebo else fam.label
    return {
        "family_id": fam.family_id,
        "variant": variant_id(spec, k, placebo=placebo),
        "pool": spec.pool,
        "cover_n": spec.cover_n,
        "k": spec.k,
        "checkpoint_min": k,
        "placebo": placebo,
        "kind": "comparator" if placebo else "rule",
        "selection": pf.selection_label(k),
        "rule": rule_text(spec, placebo=placebo),
        "note": note if bets else f"{note}; {NO_BET}",
        "n_bets": len(bets),
        "n_tickets": int(sum(b[3] for b in bets)),
        "n_meetings": len(by_meeting),
        "staked_yen": staked,
        "returned_yen": returned,
        "return_per_100": 100.0 * returned / staked if staked > 0 else None,
        "ci_lo": lo,
        "ci_hi": hi,
        **cap,
    }


def _settled(
    model: Mapping[str, Mapping],
    crowd: Mapping[str, Mapping],
    *,
    runners: list[int],
    race: pf.RaceInput,
    paid: spread_scan.Paid,
) -> dict[PlanSpec, tuple[float, float, int, TicketSet]]:
    """Each grid plan with a ticket and its pool paid: (staked, returned, tickets, the set)."""
    out = {}
    for spec in PLAN_GRID:
        tickets = plans.build_plan(
            spec, model=model, crowd=crowd, starters=runners, brackets=race.brackets
        )
        if tickets is not None and tickets.pool in paid:
            got = spread_scan._settle(tickets, paid)
            out[spec] = (float(got.cost), float(got.ret), tickets.n_tickets, tickets)
    return out


# One settled ticket of a race day, before the day cap: the day cap's order and its settlement.
_TICKET = (
    "race_id",
    "meeting_id",
    "post_utc",
    "venue",
    "race_no",
    "ratio",
    "horse_no",
    "combination",
    "stake",
    "paid",
)


def _venue_race(race_id: str) -> tuple[str | None, int | None]:
    """The venue code and race number of 'jra:<day>:<venue>:<no>'; (None, None) otherwise."""
    parts = race_id.split(":")
    if len(parts) == 4 and parts[3].isdigit():
        return parts[2], int(parts[3])
    return None, None


def _tickets(
    race: pf.RaceInput,
    post_utc: datetime | None,
    settled: Mapping[PlanSpec, tuple],
    model: Mapping[str, Mapping],
    crowd: Mapping[str, Mapping],
    paid: spread_scan.Paid,
) -> Iterator[tuple[PlanSpec, tuple]]:
    """Each plan's tickets as `_TICKET` rows, each settled alone as `spread_scan._settle` settles
    the set (a refund pays the stake back); its ratio model / crowd chance (NaN without both),
    its horse_no the combination's first number."""
    venue, race_no = _venue_race(race.race_id)
    for spec, (_, _, _, tickets) in settled.items():
        for combo in tickets.combinations:
            one = spread_scan._settle(TicketSet(tickets.pool, (combo,)), paid)
            m, c = model[spec.pool].get(combo), crowd[spec.pool].get(combo)
            ratio = m / c if m is not None and c is not None and c > 0 else math.nan
            text = ",".join(str(int(h)) for h in combo)
            head = (race.race_id, race.meeting_id, post_utc, venue, race_no, ratio)
            yield spec, (*head, int(combo[0]), text, float(one.cost), float(one.ret))


def _close_day(
    got: _Scored,
    fam: PlanFamily,
    day: date,
    buffer: Mapping[tuple[PlanSpec, int, bool], list[tuple]],
    ledger: Callable[[pd.DataFrame], Any] | None,
    cap_yen: int | None,
) -> None:
    """One race day's tickets per variant capped at `cap_yen` (None: no cap; `betting.day_cap`,
    decided at post - k), the kept ones gathered per race into `got.bets` and handed to
    `ledger`."""
    rows = []
    for (spec, k, placebo), tickets in buffer.items():
        key = (spec, k, placebo)
        staked = sum(t[8] for t in tickets)
        acc = got.uncapped[key]
        acc[0], acc[1] = acc[0] + staked, acc[1] + sum(t[9] for t in tickets)
        # under the cap nothing is dropped: skip the frame
        if cap_yen is not None and staked > cap_yen:
            frame = pd.DataFrame(tickets, columns=list(_TICKET)).assign(race_date=day)
            capped = day_cap.cap_bets(frame, checkpoint=k, ratio=frame["ratio"], cap_yen=cap_yen)
            got.dropped[key] += capped.tickets_dropped
            got.days_bound[key] += capped.days_bound
            tickets = [tickets[i] for i in capped.bets.index]
        races: dict[str, list] = {}
        for t in tickets:
            acc = races.setdefault(t[0], [t[1], 0.0, 0.0, 0])
            acc[1], acc[2], acc[3] = acc[1] + t[8], acc[2] + t[9], acc[3] + 1
        got.bets[key].extend(tuple(v) for v in races.values())
        if ledger is not None:
            option = f"{fam.family_id}/{variant_id(spec, k, placebo=placebo)}"
            rows += [
                (fam.family_id, option, t[0], day, t[1], k, spec.pool, t[7], t[8], t[9], placebo)
                for t in tickets
            ]
    if rows:
        ledger(pd.DataFrame(rows, columns=list(bet_ledger.LEDGER_COLUMNS)))


def run_study(
    *,
    races: Iterable[pf.RaceInput],
    oof_p: pd.DataFrame,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    registry: Registry,
    out_dir: Path | str,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
    ledger: Callable[[pd.DataFrame], Any] | None = None,
    **names: Any,
) -> StudyResult:
    """Score every plan at T-11 and T-6 on the development races (module docstring); a race
    `nowcast_for` or `ordering_for` raises KeyError for is not scored. `ledger`, when given, is
    handed each race day's tickets kept by the day cap as a frame of `bet_ledger.LEDGER_COLUMNS`;
    the races of a day must come together (ValueError otherwise); the rows,
    report and records are the same without it. `**names`: the family (`**V2` for #835's), v1
    without."""
    fam = PlanFamily(**names)
    digest, cap_yen = _check_frozen(registry, fam)
    out_dir = Path(out_dir)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository; write under the data dir")
    stack = _stack_rows(oof_p, fam)
    rival = None if fam.against is None else _stack_rows(oof_p, PlanFamily(stack=fam.against))
    level = pf._level()
    boot = {"seed": seed, "n_boot": n_boot, "level": level}
    got = _score(
        races,
        stack,
        fam,
        nowcast_for=nowcast_for,
        ordering_for=ordering_for,
        seed=seed,
        cap_yen=cap_yen,
        ledger=ledger,
        against=rival,
    )
    bets, paired, counts, scored = got.bets, got.paired, got.counts, got.scored
    rows = [
        _row(
            fam,
            spec,
            k,
            placebo,
            bets.get((spec, k, placebo), []),
            _cap(got, (spec, k, placebo)),
            **boot,
        )
        for spec in PLAN_GRID
        for k in CHECKPOINTS
        for placebo in (False, True)
    ]
    pairings = []
    for cover, _ in PAIRINGS:
        for k in CHECKPOINTS:
            races_paired = paired.get((cover, k), [])
            gain = paired_gain(races_paired, **boot)
            pairings.append(
                {
                    "variant": variant_id(cover, k),
                    "pool": cover.pool,
                    "cover_n": cover.cover_n,
                    "k": cover.k,
                    "checkpoint_min": k,
                    "n_races": len(races_paired),
                    "gain": gain.gain,
                    "gain_lo": gain.lo,
                    "gain_hi": gain.hi,
                }
            )
    against = [] if fam.against is None else _against(fam, got.versus, boot)
    fits = {"nowcast": sorted(got.nowcast_fits), "ordering": sorted(got.ordering_fits)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = out_dir / f"plans-run-japan-{digest[:12]}-{stamp}.md"
    text = _report(
        fam, rows, pairings, counts, fits, digest, seed, n_boot, against, cap_yen=cap_yen
    )
    write_report(report_path, text, sources=SOURCES)
    builds = {
        "nowcast": f"nowcast-v0-folds@{_sha256(_canonical(fits['nowcast']))[:16]}",
        "ordering": f"ordering-folds@{_sha256(_canonical(fits['ordering']))[:16]}",
        "races": f"race-inputs@{_sha256(_canonical(sorted(scored)))[:16]}",
        "model": f"{fam.stack}@{got.used_p.hexdigest()[:16]}",
        pf.REPORT_BUILD: f"plans-run-report@{report_path.name}",
    }
    by_variant = {row["variant"]: row for row in rows}
    gains = {p["variant"]: p for p in pairings}
    versus = {v["variant"]: v for v in against}
    git_sha = _git_sha() or "unknown"
    notes = {"run_utc": stamp, "seed": str(seed), "n_boot": str(n_boot)}  # run, not variant
    if fam.flat_only:
        notes[JUMP_NOTE] = str(counts[JUMPS_DROPPED])
    run_ids = {
        variant: registry.append(
            _record(
                fam,
                row,
                gains.get(variant),
                fits,
                builds,
                git_sha,
                level,
                notes,
                versus,
                cap_yen=cap_yen,
            )
        )
        for variant, row in by_variant.items()
    }
    return StudyResult(rows, pairings, report_path, run_ids, dict(counts), against)


def _against(fam: PlanFamily, versus: Mapping, boot: Mapping) -> list[dict[str, Any]]:
    """Per grid variant x checkpoint, the against stack's plan on the races the family scored:
    its return per 100 yen and the family's gain over it (`member_filter.paired_gain`)."""
    out = []
    for spec in PLAN_GRID:
        for k in CHECKPOINTS:
            races = versus.get((spec, k), [])
            staked, returned = sum(r[1] for r in races), sum(r[2] for r in races)
            gain = paired_gain(races, **boot)
            out.append(
                {
                    "variant": variant_id(spec, k),
                    "pool": spec.pool,
                    "cover_n": spec.cover_n,
                    "k": spec.k,
                    "checkpoint_min": k,
                    "stack": fam.against,
                    "n_races": len(races),
                    "against_return_per_100": 100.0 * returned / staked if staked > 0 else None,
                    "gain": gain.gain,
                    "gain_lo": gain.lo,
                    "gain_hi": gain.hi,
                }
            )
    return out


@dataclass
class _Scored:
    """What `_score` gathers over the races: each (plan, k, placebo)'s bets kept by the day cap
    (meeting, staked, returned, tickets per race), its uncapped staked and returned, its tickets
    dropped and days the cap bound; each pairing's races (uncapped), the counts, the scored races,
    the fits used and the hash of the stack's p read."""

    bets: dict[tuple[PlanSpec, int, bool], list[tuple]] = field(
        default_factory=lambda: defaultdict(list)
    )
    uncapped: dict[tuple[PlanSpec, int, bool], list[float]] = field(
        default_factory=lambda: defaultdict(lambda: [0.0, 0.0])
    )
    dropped: Counter = field(default_factory=Counter)
    days_bound: Counter = field(default_factory=Counter)
    paired: dict[tuple[PlanSpec, int], list[tuple]] = field(
        default_factory=lambda: defaultdict(list)
    )
    # #1033: (meeting, against staked, against returned, staked, returned) per race either bet
    versus: dict[tuple[PlanSpec, int], list[tuple]] = field(
        default_factory=lambda: defaultdict(list)
    )
    counts: Counter = field(default_factory=Counter)
    scored: set[str] = field(default_factory=set)
    nowcast_fits: set[str] = field(default_factory=set)
    ordering_fits: set[str] = field(default_factory=set)
    used_p: Any = field(default_factory=hashlib.sha256)


def _p_at(rows: list[tuple], k: int, board) -> dict[int, float]:
    """A stack's p at T-k of the runners on the board, finite and positive."""
    return {
        h: v for kk, h, v, _, _ in rows if kk == k and h in board.win and math.isfinite(v) and v > 0
    }


def _model_chances(model_p: Mapping[int, float], *, ordering, drawn, race) -> dict[str, Mapping]:
    """Each pool's model chances of the race built from `model_p`."""
    return {
        pool: plans.model_chances(pool, model_p, ordering, starters=drawn, brackets=race.brackets)
        for pool in plans.POOLS
    }


def _settle_p(model_p: Mapping[int, float], *, ordering, drawn, race, crowd, runners, paid):
    """Every grid plan of the race built from `model_p` and settled (`_settled`)."""
    model = _model_chances(model_p, ordering=ordering, drawn=drawn, race=race)
    return _settled(model, crowd, runners=runners, race=race, paid=paid)


def _in_segment(race: pf.RaceInput, board, segment) -> bool:
    """Whether the race's card (race_class, surface) and T-k board are labelled every pair."""
    card = {"race_class": race.race_class, "surface": race.surface}
    labels = race_types.segment_labels(card, board)
    return all(labels.get(column) == value for column, value in segment)


def _score(
    races: Iterable[pf.RaceInput],
    stack: Mapping[str, list[tuple]],
    fam: PlanFamily,
    *,
    nowcast_for: Callable[[date], NowcastV0],
    ordering_for: Callable[[date], OrderingFit],
    seed: int,
    cap_yen: int | None,
    ledger: Callable[[pd.DataFrame], Any] | None = None,
    against: Mapping[str, list[tuple]] | None = None,
) -> _Scored:
    """Every plan settled on every race at T-11 and T-6 (module docstring), capped at `cap_yen`
    (None: no cap) per race day and variant once the day's races are read (the races of a day
    come together, else ValueError), each day's kept tickets handed to `ledger` when given; with
    `against` (the against stack's rows), each plan built from them too on the races scored
    (uncapped, as the pairings)."""
    got = _Scored()
    paired, counts, scored = got.paired, got.counts, got.scored
    nowcast_fits, ordering_fits, used_p = got.nowcast_fits, got.ordering_fits, got.used_p
    day, closed = None, set()
    buffer: dict[tuple[PlanSpec, int, bool], list[tuple]] = defaultdict(list)
    for race in races:
        if is_holdout_day(COUNTRY, race.race_date):
            counts["race: holdout day, dropped"] += 1
            continue
        if fam.flat_only and race.surface == JUMP:
            counts[JUMPS_DROPPED] += 1
            continue
        if race.race_date != day:
            if day is not None:
                _close_day(got, fam, day, buffer, ledger, cap_yen)
                closed.add(day)
                buffer.clear()
            if race.race_date in closed:
                raise ValueError(
                    f"{race.race_id}: its race day {race.race_date} came apart from its other "
                    "races; the day cap needs each day's races together"
                )
            day = race.race_date
        own = stack.get(race.race_id, [])
        _check_out_of_fold(race, own, fam.stack)
        rival = [] if against is None else against.get(race.race_id, [])
        _check_out_of_fold(race, rival, str(fam.against))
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
        for k in CHECKPOINTS:
            board = race.boards.get(k)
            if board is None:
                counts[f"race: no board at T-{k}"] += 1
                continue
            if fam.segment is not None and not _in_segment(race, board, fam.segment):
                counts[f"race: not in the segment at T-{k}"] += 1
                continue
            runners = sorted(int(h) for h in board.win)
            p = _p_at(own, k, board)
            if not p:
                counts[f"race: no stack p at T-{k}"] += 1
                continue
            scored.add(race.race_id)
            nowcast_fits.add(nowcast.fit_id or "unidentified")
            ordering_fits.add(ordering.fit_id)
            used_p.update(
                _canonical([race.race_id, k, sorted([h, repr(v)] for h, v in p.items())]).encode()
            )
            drawn = len(set(board.win) | set(board.scratched))
            projected = pf.project_board(board, nowcast=nowcast, checkpoint_min=k)
            crowd = {pool: plans.crowd_chances(pool, projected, ordering) for pool in plans.POOLS}
            twin = _shuffled(p, seed=seed, race_id=race.race_id, k=k)
            given = {"ordering": ordering, "drawn": drawn, "race": race, "crowd": crowd}
            given |= {"runners": runners, "paid": paid}
            theirs: dict = {}
            if against is not None:  # the against stack's plans on the race the family scores
                rival_p = _p_at(rival, k, board)
                if rival_p:
                    theirs = _settle_p(rival_p, **given)
                else:
                    counts[f"race: no {fam.against} p at T-{k}"] += 1
            for placebo, model_p in ((False, p), (True, twin)):
                model = _model_chances(model_p, ordering=ordering, drawn=drawn, race=race)
                settled = _settled(model, crowd, runners=runners, race=race, paid=paid)
                if against is not None and not placebo:
                    for spec in PLAN_GRID:
                        a, b = theirs.get(spec), settled.get(spec)
                        if a is not None or b is not None:
                            a, b = (a or (0.0, 0.0))[:2], (b or (0.0, 0.0))[:2]
                            got.versus[(spec, k)].append((race.meeting_id, *a, *b))
                for spec, ticket in _tickets(race, board.post_utc, settled, model, crowd, paid):
                    buffer[(spec, k, placebo)].append(ticket)
                for cover, upside in () if placebo else PAIRINGS:
                    if upside in settled:  # cover + upside holds upside only's tickets
                        a_cost, a_ret = settled[cover][:2]
                        b_cost, b_ret = settled[upside][:2]
                        paired[(cover, k)].append((race.meeting_id, b_cost, b_ret, a_cost, a_ret))
    if day is not None:
        _close_day(got, fam, day, buffer, ledger, cap_yen)
    counts["race: scored"] = len(scored)
    return got


def _record(
    fam: PlanFamily,
    row: Mapping[str, Any],
    pairing: Mapping[str, Any] | None,
    fits: Mapping[str, list[str]],
    builds: Mapping[str, str],
    git_sha: str,
    level: float,
    notes: dict[str, str],
    versus: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    cap_yen: int | None,
) -> RunRecord:
    n = row["n_bets"]
    vs = (versus or {}).get(row["variant"])  # #1033: the against stack's plan, same races
    metrics = []
    if row["return_per_100"] is not None:
        metrics = [
            FoldMetric(
                pf.DEVELOPMENT,
                "return_per_100",
                row["return_per_100"],
                row["ci_lo"],
                row["ci_hi"],
                n,
            ),
            *(
                FoldMetric(pf.DEVELOPMENT, name, float(row[name]), None, None, n)
                for name in ("n_meetings", "n_tickets", "staked_yen", "returned_yen")
            ),
        ]
    spec = PlanSpec(row["pool"], row["cover_n"], row["k"])
    params: dict[str, Any] = {
        "pool": row["pool"],
        "cover_n": row["cover_n"],
        "k": row["k"],
        "checkpoint_min": row["checkpoint_min"],
        "placebo": row["placebo"],
        "selection": row["selection"],
        "kind": row["kind"],
        "rule": row["rule"],
        "note": f"{fam.label}; {PLACEBO}" if row["placebo"] else fam.label,
        "model": f"{fam.stack}-t{row['checkpoint_min']}",
        "stake_yen": STAKE,
        "ci_level": level,
        "nowcast_fit_ids": list(fits["nowcast"]),
        "ordering_fit_ids": list(fits["ordering"]),
        "day_cap": cap_yen,
        **{name: row[name] for name in day_cap.FIGURES},
    }
    if fam.segment is not None:  # #1033: the leaderboard row's race type; v1's and v2's have none
        params["segment"] = dict(fam.segment)
    if pairing is not None:
        params["pairing"] = {
            "against": variant_id(PlanSpec(spec.pool, None, spec.k), row["checkpoint_min"]),
            "rule": pairing_text(spec),
            "races": "the races where upside only bet",
        }
        if pairing["gain"] is not None:
            metrics.append(
                FoldMetric(
                    pf.DEVELOPMENT,
                    "gain_per_100",
                    pairing["gain"],
                    pairing["gain_lo"],
                    pairing["gain_hi"],
                    pairing["n_races"],
                )
            )
    if vs is not None:
        params["against"] = {
            "member": f"{vs['stack']}-t{row['checkpoint_min']}",
            "races": "the races this family scored at the checkpoint",
            "n_races": vs["n_races"],
            "return_per_100": vs["against_return_per_100"],
        }
        if vs["gain"] is not None:
            metrics.append(
                FoldMetric(
                    pf.DEVELOPMENT,
                    "gain_vs_against_per_100",
                    vs["gain"],
                    vs["gain_lo"],
                    vs["gain_hi"],
                    vs["n_races"],
                )
            )
    return RunRecord(
        hypothesis_id=fam.hypothesis_id,
        family_id=fam.family_id,
        variant=row["variant"],
        ticket=fam.ticket,
        git_sha=git_sha,
        data_builds=dict(builds),
        sources=tuple(SOURCES),
        fold_scheme=FOLD_SCHEME,
        components={
            "projector": "board.shadow_feed._projector",
            "nowcast": "models.v0.nowcast_folds.FoldNowcasts.nowcast_for",
            "ordering": "models.v0.ordering.OrderingFolds.for_date",
            "plans": "betting.plans.build_plan",
            "model": fam.stack,
        },
        params=params,
        metrics=tuple(metrics),
        status="scored" if row["return_per_100"] is not None else "failed",
        notes=dict(notes),
    )


# --------------------------------------------------------------------------- the history run


def race_inputs(day_file: Path | str, *, lag: BoardLag) -> Iterator[pf.RaceInput]:
    """#798's races of the day file (`predicted_final_inputs.race_inputs`) with each checkpoint
    board's Quinella and bracket prices too; a holdout day's file is never opened."""
    return pfi.race_inputs(day_file, lag=lag, checkpoints=CHECKPOINTS, pools=READ_POOLS)


def load_ordering_folds() -> tuple[OrderingFolds, str]:
    """#797's per-fold ordering fits and the id of their manifest: `ordering.run_folds`'
    `models/japan/v0/manifest-ordering_folds-<id>.json`, the one created last. A failed fold has no
    fit (it scores no race). FileNotFoundError without a manifest; ValueError for a scored fold
    trained to or past its test start. The in-sample fit behind current.json is never read."""
    folder = paths.data_dir() / "models" / COUNTRY / "v0"
    found = []
    for path in sorted(folder.glob(ORDERING_MANIFESTS)):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        found.append((str(manifest.get("created_utc") or ""), path.name, manifest))
    if not found:
        raise FileNotFoundError(
            f"no per-fold ordering fits ({ORDERING_MANIFESTS}) under {folder}: run "
            "`horsetrack japan ordering-fit --folds` first"
        )
    _, name, manifest = max(found, key=lambda item: item[:2])
    windows, fits = [], {}
    for entry in manifest["folds"]:
        if entry.get("status") != "scored" or not entry.get("fit"):
            continue
        start, end = date.fromisoformat(entry["test_start"]), date.fromisoformat(entry["test_end"])
        if date.fromisoformat(entry["train_end"]) >= start:
            raise ValueError(
                f"{name}: ordering fold {entry['fold']} was trained to {entry['train_end']}, "
                f"not before its test start {start}"
            )
        fits[entry["fold"]] = OrderingFit.from_json(json.dumps(entry["fit"]))
        windows.append((start, end, entry["fold"]))
    return OrderingFolds(tuple(sorted(windows)), fits), str(manifest.get("id") or name)


def _runners(race_ids: Iterable[str]) -> pd.DataFrame:
    """race_id, horse_id and horse_no of the JRA-VAN store's runners of `race_ids`; holdout
    days' rows are dropped as they are read."""
    path = paths.processed_dir(pfi.JRAVAN) / "runners.parquet"
    table = pfi._development(pq.read_table(path, columns=["race_id", "horse_id", "horse_no"]))
    ids = pa.array(sorted(set(race_ids)), pa.string())
    frame = table.filter(pc.is_in(table["race_id"], value_set=ids)).to_pandas()
    frame = frame.dropna(subset=["horse_id", "horse_no"])
    return frame.assign(
        race_id=frame["race_id"].astype(str),
        horse_id=frame["horse_id"].astype(str),
        horse_no=frame["horse_no"].astype("int64"),
    )


class StackExportMismatch(ValueError):
    """#1065: the stack's export on disk was written by a flat-only run and the family is not flat
    only, or the other way round: nothing was scored."""


def load_stack(stack: str = STACK, *, flat_only: bool = False) -> tuple[pd.DataFrame, int]:
    """The stack's out-of-fold rows at T-11 and T-6 (`features/japan/members/<stack>-t<k>
    .parquet`, `ensemble.stack`'s export: horse_id, no horse_no; `stack_c4_v1` by default), each
    given the horse_no of the store runner of the same race and horse_id (a horse_id recurs across
    races under other numbers); and how many rows had no such runner (left out).
    FileNotFoundError without a checkpoint's file; `StackExportMismatch` (#1065) when a file's
    writer (`ensemble.export_provenance`, unmarked: before #1065, never flat only) was not
    `flat_only` as asked, so a flat family never reads a stack fitted on jump races nor the
    historical families a flat-only stack."""
    folder = paths.data_dir() / "features" / COUNTRY / "members"
    members = PlanFamily(stack=stack).members
    files = [folder / f"{name}.parquet" for name in members]
    flags = {V2["stack"]: " --v2"} | {
        names["stack"]: f" --segment {name}" for name, names in SEGMENTS.items()
    }
    command = "horsetrack japan ensemble stack" + flags.get(stack, "")
    command += "" if flat_only else " --no-flat-only"
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"no {path.name} under {folder}: run `{command}` first")
        mark = export_provenance(path)
        if bool(mark and mark.get("flat_only")) != flat_only:
            writer = mark["family_id"] if mark else "a stack run before #1065"
            raise StackExportMismatch(
                f"{path.name} was written by {writer}, "
                f"{'not ' if flat_only else ''}flat only; this family needs "
                f"{'a' if flat_only else 'no'} flat-only stack: run `{command}` first; "
                "nothing was scored"
            )
    rows = read_members(files, list(members))
    runners = _runners(rows["race_id"])
    numbered = rows.merge(runners, on=["race_id", "horse_id"], how="inner", validate="many_to_one")
    return numbered, len(rows) - len(numbered)


def _failed(registry: Registry, error: str, fam: PlanFamily) -> None:
    """One failed record per checkpoint of a run that broke after the freeze (#798's form)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for k in CHECKPOINTS:
        label = pf.selection_label(k)
        registry.append(
            RunRecord(
                hypothesis_id=fam.hypothesis_id,
                family_id=fam.family_id,
                variant=label,
                ticket=fam.ticket,
                git_sha=_git_sha() or "unknown",
                data_builds={},
                sources=tuple(SOURCES),
                fold_scheme=FOLD_SCHEME,
                components={},
                params={"checkpoint_min": k, "selection": label, "error": error},
                metrics=(),
                status="failed",
                notes={"run_utc": stamp},
            )
        )


def run_history(
    *,
    registry: Registry | None = None,
    out_dir: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
    **names: Any,
) -> tuple[StudyResult, dict[str, Any]]:
    """The run of record over the local store (module docstring), of the family `**names` names
    (v1 without, `**V2` for #835's); returns the result and the inputs' counts (day files,
    holdout days left out, the ordering manifest, unnumbered rows)."""
    registry = default_registry(COUNTRY) if registry is None else registry
    fam = PlanFamily(**names)
    _check_frozen(registry, fam)
    try:
        inputs, inputs_counts = _history_inputs(fam)
        result = run_study(
            **inputs,
            registry=registry,
            out_dir=paths.reports_dir() if out_dir is None else out_dir,
            seed=seed,
            n_boot=n_boot,
            **names,
        )
    except (FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, f"{type(exc).__name__}: {exc}", fam)
        raise
    return result, inputs_counts


def _history_inputs(fam: PlanFamily, *, against: bool = True) -> tuple[dict, dict[str, Any]]:
    """`run_study`'s races, stack rows (the against stack's too, with `against`), nowcasts and
    ordering fits from the local store (module docstring), and the inputs' counts."""
    lag = load_board_lag()
    nowcasts = load_folds(pf.V2_NOWCAST_VARIANT)
    orderings, manifest_id = load_ordering_folds()
    oof_p, unnumbered = load_stack(fam.stack, flat_only=fam.flat_only)
    extra = {}
    if against and fam.against is not None:
        rival, left_out = load_stack(fam.against, flat_only=fam.flat_only)
        oof_p = pd.concat([oof_p, rival], ignore_index=True)
        extra[f"{fam.against} rows without a store runner, left out"] = left_out
    files, held = pfi.v2_day_files(min(fold.test_start for fold in nowcasts.folds))
    inputs = {
        "races": (race for path in files for race in race_inputs(path, lag=lag)),
        "oof_p": oof_p,
        "nowcast_for": nowcasts.nowcast_for,
        "ordering_for": orderings.for_date,
    }
    counts = {
        "day files": len(files),
        "holdout days left out": held,
        "ordering folds manifest": manifest_id,
        "stack rows without a store runner, left out": unnumbered,
        **extra,
    }
    return inputs, counts


def flat_names(names: Mapping[str, Any]) -> dict[str, Any]:
    """#1065: the PlanFamily keywords of `names`' flat-only family, `<family_id>-flat`."""
    family_id = names.get("family_id", FAMILY)
    return {**names, "family_id": f"{family_id}{FLAT}", "flat_only": True}


_BASE_FAMILIES = {  # family id -> the PlanFamily keywords, before #1065's flat-only twins
    FAMILY: {},
    V2["family_id"]: V2,
    **{names["family_id"]: names for names in SEGMENTS.values()},
}
FAMILIES = {  # family id -> the PlanFamily keywords
    **_BASE_FAMILIES,
    **{f"{family}{FLAT}": flat_names(names) for family, names in _BASE_FAMILIES.items()},
}


def write_family_ledger(
    family_id: str, *, registry: Registry | None = None, seed: int = DEFAULT_SEED
) -> tuple[Path, int]:
    """Recompute a frozen plan family's bets on `run_history`'s inputs with the run of record's
    seed and write its ledger (`bet_ledger.write_ledger`'s default path, the spec hash of its
    `family_spec`); returns the path and its rows. No registry record and no report is written.
    ValueError for an unknown family, `FamilyNotFrozen` before anything is read."""
    if family_id not in FAMILIES:
        raise ValueError(f"no plan family {family_id!r} (have {', '.join(FAMILIES)})")
    registry = default_registry(COUNTRY) if registry is None else registry
    fam = PlanFamily(**FAMILIES[family_id])
    spec_hash, cap_yen = _check_frozen(registry, fam)
    inputs, _ = _history_inputs(fam, against=False)  # the family's own tickets only
    stack = _stack_rows(inputs.pop("oof_p"), fam)
    with bet_ledger.open_ledger(family_id=fam.family_id, spec_hash=spec_hash) as writer:
        given = inputs | {"seed": seed, "cap_yen": cap_yen, "ledger": writer.add}
        _score(given.pop("races"), stack, fam, **given)
    return writer.path, writer.rows


# --------------------------------------------------------------------------- the report


def _bounds(lo: float | None, hi: float | None) -> str:
    return "—" if lo is None or hi is None else f"[{pf._num(lo)}, {pf._num(hi)}]"


def _report(fam, rows, pairings, counts, fits, digest, seed, n_boot, against=(), *, cap_yen) -> str:
    measured = [r for r in rows if r["return_per_100"] is not None]
    versus = []
    if against:
        versus = [
            "",
            f"## Against the all-race stack `{fam.against}`",
            "",
            "Each variant less the same plan built from the all-race stack's p, on the races this "
            "family scored at the checkpoint, with one meeting bootstrap for both sides.",
            "",
            "| Variant | Races | Against per 100 | Gain per 100 | Gain CI |",
            "| --- | --- | --- | --- | --- |",
            *(
                f"| `{v['variant']}` | {v['n_races']} | {pf._num(v['against_return_per_100'])} | "
                f"{pf._num(v['gain'])} | {_bounds(v['gain_lo'], v['gain_hi'])} |"
                for v in against
            ),
        ]
    segment = []
    if fam.segment is not None:
        pairs = ", ".join(f"{c} {v}" for c, v in fam.segment)
        segment = [f"- segment: only the races labelled {pairs} at T-k (race_types.segment_labels)"]
    lines = [
        f"# The plan family on history per walk-forward fold (Japan, #{fam.ticket}, {fam.label})",
        "",
        "Private: built on JRA-VAN (D21). Never commit this file.",
        "",
        f"- family `{fam.family_id}` on `{fam.stack}`, spec hash `{digest}`; "
        f"fold scheme `{FOLD_SCHEME}`; "
        f"{len(fits['nowcast'])} nowcast and {len(fits['ordering'])} ordering fold fits (ids on "
        f"the records); seed {seed}, {n_boot} bootstrap replicates",
        *segment,
        *(f"- {name}: {value}" for name, value in sorted(counts.items())),
        "",
        "## Hypothesis",
        "",
        "Some plan of #815's grid, built at T-11 or T-6 from the stack's out-of-fold p and its "
        "fold's projected board, returns more than its stake at the real final dividends, and "
        "cover raises a plan's return over upside alone on the same races. The null (no plan "
        "beats the takeout, cover adds nothing) is the starting point.",
        "",
        "## Variants tried",
        "",
        f"{len(PLAN_GRID)} plans x {len(CHECKPOINTS)} checkpoints, each with its placebo twin "
        f"(the stack's p shuffled within the race) = {len(rows)} rows, {len(measured)} with a "
        f"bet; every row, failures included. The figures are the tickets kept under "
        f"{day_cap.cap_text(cap_yen)} (D19; a cap is per variant over every venue in "
        "decision-time order); the uncapped return, the days a cap bound and the tickets it "
        "dropped are descriptive:",
        "",
        "| Variant | Bets | Tickets | Meetings | Staked | Returned | Per 100 | CI | Uncapped | "
        "Days capped | Dropped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *(
            f"| `{r['variant']}` | {r['n_bets']} | {r['n_tickets']} | {r['n_meetings']} | "
            f"{r['staked_yen']:.0f} | {r['returned_yen']:.0f} | {pf._num(r['return_per_100'])} | "
            f"{_bounds(r['ci_lo'], r['ci_hi'])} | {pf._num(r['return_per_100_uncapped'])} | "
            f"{r['cap_days_bound']} | {r['cap_tickets_dropped']} |"
            for r in rows
        ),
        "",
        "## Cover against upside only",
        "",
        "Cover + upside's return per 100 yen less upside only's, on the races upside only bet, "
        "with one meeting bootstrap for both sides.",
        "",
        "| Variant | Races | Gain per 100 | Gain CI |",
        "| --- | --- | --- | --- |",
        *(
            f"| `{p['variant']}` | {p['n_races']} | {pf._num(p['gain'])} | "
            f"{_bounds(p['gain_lo'], p['gain_hi'])} |"
            for p in pairings
        ),
        *versus,
        "",
        "## Alternatives rejected and why",
        "",
        "One shared nowcast or ordering fit: fitted on the days they would score. The observed "
        "T-k board for the crowd's chances: the plan is read against the predicted final price.",
        "",
        "## What this rules out",
        "",
        "Read the rows above against the null and their placebo twins; nothing is adopted or "
        f"rejected (D19). Label: {fam.label}.",
        "",
        "## Leaderboard rows",
        "",
        "One row per variant x checkpoint (placebo twins as comparators), selection "
        "predicted_final@T-k, withheld (D21); one descriptive row per pairing.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

plans_run_app = typer.Typer(
    no_args_is_help=True, help="#816: the plan family scored per walk-forward fold (provisional)."
)


V2_OPTION = typer.Option(False, "--v2", help="#835: japan-plans-v2 on stack_c4_v2.")
SEGMENT_OPTION = typer.Option(
    "", "--segment", help="#1033: a segment family of plans_run.SEGMENTS, e.g. debut_maiden."
)
FLAT_OPTION = typer.Option(
    True,
    "--flat-only/--no-flat-only",
    help="#1065: the family <family_id>-flat, every jump race left out (default); "
    "--no-flat-only runs the base family.",
)


def _names(v2: bool, segment: str, flat_only: bool = False) -> dict[str, Any]:
    """The PlanFamily keywords of v1, #835's v2 or a #1033 segment's family; with `flat_only`
    (#1065) its flat-only family's."""
    if segment and v2:
        raise typer.BadParameter("--v2 and --segment name different families: give one")
    if segment and segment not in SEGMENTS:
        raise typer.BadParameter(f"no segment {segment!r} (have {', '.join(SEGMENTS)})")
    names = SEGMENTS[segment] if segment else V2 if v2 else {}
    return flat_names(names) if flat_only else dict(names)


@plans_run_app.command("freeze")
def freeze_command(
    v2: bool = V2_OPTION, segment: str = SEGMENT_OPTION, flat_only: bool = FLAT_OPTION
) -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    registry = default_registry(COUNTRY)
    names = _names(v2, segment, flat_only)
    family = PlanFamily(**names).family_id
    typer.echo(f"frozen {family} {registry.freeze_family(family, family_spec(**names))}")


@plans_run_app.command("run")
def run_command(
    v2: bool = V2_OPTION, segment: str = SEGMENT_OPTION, flat_only: bool = FLAT_OPTION
) -> None:
    """Score every plan at T-11 and T-6 on the local store per walk-forward fold, recording one
    run per variant x checkpoint in the japan registry and writing the private report; `freeze`
    first. The seed and replicates are the spec's run of record."""
    names = _names(v2, segment, flat_only)
    try:
        result, inputs = run_history(**names)
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    for name, value in sorted({**inputs, **result.counts}.items()):
        typer.echo(f"{name}: {value}")
    typer.echo(f"records={len(result.run_ids)} report={result.report_path}")


@plans_run_app.command("ledger")
def ledger_command(
    family: str = typer.Option(..., "--family", help="The frozen plan family's id."),
) -> None:
    """Recompute a frozen plan family's bets on the local store and write its private ledger
    under $HORSETRACK_DATA_DIR/reports/ledgers (#1023); no registry record is appended."""
    try:
        path, rows = write_family_ledger(family)
    except (FamilyNotFrozen, FileNotFoundError, ValueError, KeyError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"tickets={rows} ledger={path}")
