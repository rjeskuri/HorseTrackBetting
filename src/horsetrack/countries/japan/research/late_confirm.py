"""Confirming the stack's flag again at T-3 and T-2 on our own logged days (#1073, Astra's test 10;
epic #1022's shared protocol of #1068-#1073): `horsetrack japan late-confirm freeze|run`.

The incumbent is #1045's watch-confirm (the flat member at ridge 100, no quadratic): watch at T-11
on p / q_proj >= k_w (`watch_confirm.walk_forward_k` over every development T-11 row), Win at T-6
on the watched runners whose projected move m = ln q_proj6 - ln q_proj11 exceeds c = 0.02. The
hypothesis: one more look at the already-flagged cohort at T-3 or T-2, on our own logs, improves
it enough to justify the smaller data window. The null, the starting point: it adds nothing.

Boards by fetch time (`update_inputs`, pure): every pool's board at post - k is
`late_window.board_at`'s, the latest capture whose rows of that pool were fetched (fetched_utc,
else snapshot_utc) by post - k, pool by pool; `frame/blocks/logs.py`'s assembled late board, which
takes rows fetched up to the post, is never used. The inputs at an update (`INPUT_COLUMNS`):
`updated` (the Win board at post - k has a later page clock than the T-6 Win board), `innovation`
(ln q_k - ln q_6 on the two Win boards, NaN without an update: no update is never a zero move),
the cross-pool disagreement (`late_panel`'s Place, Quinella and bracket marginals less Win's
Harville ones at k), `pool_growth` (ln of the Win pool total at k over the one at T-6, NaN without
an update) and each pool's page age.

The family (2N + 3 variants, N = len(updates)): per update k an extension, the incumbent's T-6 bets
re-confirmed at T-k (a bet with an update kept when m + innovation > c, the projected T-11 to T-6
move plus the observed T-6 to T-k innovation, two distinct moves summed; a bet without one
standing), and its matched placebo (the innovation permuted among the race's runners at k); the
incumbent; one nested selector (per stack fold the extension with the best earlier-folds return);
one combined C4 (the latest fresh update of all and the cross-pool disagreement together). Every
variant is scored
on the same logged development races (a T-6 Win board and the incumbent's rows at T-11 and T-6),
never on the JRA-VAN history, capped at the ¥30,000 race day before settlement; each extension is
paired with the incumbent. Coverage (`coverage`: races, meetings, updated races and their
meetings, the operational availability) is reported apart; an extension is `resolved` only with
min_updates updated races in min_meetings meetings, and too few is an outcome, never an error.

`run` refuses (`FamilyNotFrozen`) before it reads the rows or the logs unless the family is frozen
with exactly `family_spec(spec)`; drops every holdout day's rows and logs (the holdout is never
opened); appends one licensed record per variant and writes the private report through
`write_report`. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.research import late_panel as lp
from horsetrack.countries.japan.research import late_window as lw
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain

COUNTRY, TICKET = "japan", 1073
FAMILY = "japan-late-confirm-v1"
UPDATES = (3.0, 2.0)
PRIOR = 6.0  # the prior decision, the incumbent's T-6
WIN, PLACE, QN, BQ = lp.WIN, lp.PLACE, lp.QN, lp.BQ
AGE_COLUMNS = {WIN: "win_age_min", PLACE: "place_age_min", QN: "qn_age_min", BQ: "bq_age_min"}
CROSS_COLUMNS = ("place_minus_win", "qn_minus_win", "bq_minus_win")
INPUT_COLUMNS = ("innovation", "updated", *CROSS_COLUMNS, "pool_growth", *AGE_COLUMNS.values())
INPUT_FRAME = ("race_id", "horse_no", "k", "win_odds", *INPUT_COLUMNS)
MOVE_C = 0.02  # the incumbent's confirmation, m > 0.02 (#1045)
INCUMBENT = "stack_c4_v2_flat_r100q0"  # #1045's flat grid member, as #1068's
WATCH, CONFIRM = wc.WATCH, wc.CONFIRM
STAKE, POOL, FOLD = wc.STAKE, wc.POOL, wc.FOLD
FOLD_SCHEME = "walk_forward:stack-folds;logged-races"
ROLE_KIND = {
    "extension": "rule",
    "selector": "rule",
    "c4": "rule",
    "placebo": "comparator",
    "incumbent": "comparator",
}
# the protocol: #1045's rule variants and exploratory reads before c = 0.02 was frozen
INHERITED = wc.rule_variants(wc.watch_spec()) + wc.EXPLORED
INCUMBENT_SELECTION = f"predicted_final@T-{PRIOR:g}"
UPDATE_SELECTION = "decision_time"  # the board at post - k beside the T-6 projection
TOP = 5  # payout concentration: the top payouts' share
HYPOTHESIS = (
    "late information at T-3 or T-2 (the Win share innovation since T-6, cross-pool disagreement, "
    "pool growth, each pool's age) improves the incumbent's already-flagged T-6 cohort on our own "
    "logged races; the null, the starting point: the update adds no return per 100 yen over the "
    "T-6 decision on the same races"
)

FamilyNotFrozen = wc.FamilyNotFrozen


# --------------------------------------------------------------------------- the inputs


def _nan(value) -> float:
    return math.nan if value is None else float(value)


def _total(p: pd.DataFrame, post: datetime, k: float) -> float:
    """The latest Win pool total available by post - k; NaN without one."""
    totals = p[(p["pool"] == WIN) & p["total"] & (p["avail"] <= lw._at(post, k))]
    if totals.empty:
        return math.nan
    return float(totals.sort_values(["avail", "snap"])["investment"].iloc[-1])


def _frame(records: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(INPUT_FRAME))
    types = {c: "float64" for c in INPUT_FRAME if c not in ("race_id", "horse_no", "updated")}
    return frame.astype(types | {"horse_no": "int64", "updated": "bool", "race_id": object})


def _inputs(p: pd.DataFrame, race: lw.RaceLog, k: float, ref: lw.Board | None) -> pd.DataFrame:
    post = race.post_utc
    board = lw._board_at(p, post, k, WIN)
    odds = lp._horses(board)
    if not odds:
        return _frame([])
    horses = sorted(odds)
    ln_q, ln_ref = lp._ln_shares(odds), lp._ln_shares(lp._horses(ref))
    cross = lp._cross(p, post, k, horses, np.exp([ln_q[h] for h in horses]))
    updated = lp._updated(board, ref)
    growth = math.nan
    if updated:
        now, before = _total(p, post, k), _total(p, post, PRIOR)
        if now > 0 and before > 0:
            growth = math.log(now / before)
    records = []
    for i, h in enumerate(horses):
        records.append(
            {
                "race_id": race.race_id,
                "horse_no": h,
                "k": float(k),
                "win_odds": odds[h],
                "innovation": ln_q[h] - ln_ref[h] if updated and h in ln_ref else math.nan,
                "updated": updated,
                **{c: float(cross[c][i]) for c in CROSS_COLUMNS},
                "pool_growth": growth,
                AGE_COLUMNS[WIN]: _nan(board.page_age_min),
                AGE_COLUMNS[PLACE]: float(cross["place_age_min"][i]),
                AGE_COLUMNS[QN]: float(cross["qn_age_min"][i]),
                AGE_COLUMNS[BQ]: float(cross["bq_age_min"][i]),
            }
        )
    return _frame(records)


def update_inputs(race: lw.RaceLog, *, k: float) -> pd.DataFrame:
    """One row per runner priced on the Win board at post - k (module docstring). Pure."""
    p = lw._prepare(race.rows)
    return _inputs(p, race, float(k), lw._board_at(p, race.post_utc, PRIOR, WIN))


@dataclass(frozen=True)
class _RaceState:
    race_id: str
    meeting: tuple[str, str]
    updated: dict[float, bool]
    inputs: dict[float, pd.DataFrame]


def _states(races: Iterable[lw.RaceLog], updates: Iterable[float]) -> list[_RaceState]:
    """The races with a Win board at post - 6, each with its inputs and update flag per k."""
    out = []
    for race in races:
        p = lw._prepare(race.rows)
        ref = lw._board_at(p, race.post_utc, PRIOR, WIN)
        if ref is None:
            continue
        inputs = {float(k): _inputs(p, race, float(k), ref) for k in updates}
        updated = {k: bool(f["updated"].any()) for k, f in inputs.items()}
        day, venue, _ = lp._race_id_parts(race.race_id)
        out.append(_RaceState(race.race_id, (day.isoformat(), venue), updated, inputs))
    return out


def _coverage(states: list[_RaceState], updates: Iterable[float]) -> pd.DataFrame:
    rows = []
    for k in (float(k) for k in updates):
        hit = [s for s in states if s.updated.get(k, False)]
        n = len(states)
        rows.append(
            {
                "k": k,
                "n_races": n,
                "n_meetings": len({s.meeting for s in states}),
                "n_updated": len(hit),
                "n_updated_meetings": len({s.meeting for s in hit}),
                "availability": len(hit) / n if n else math.nan,
            }
        )
    return pd.DataFrame(
        rows, columns=["k", "n_races", "n_meetings", "n_updated", "n_updated_meetings",
                       "availability"],
    )  # fmt: skip


def coverage(races: Iterable[lw.RaceLog], *, updates: Iterable[float] = UPDATES) -> pd.DataFrame:
    """Per k of `updates`, over the races with a Win board at post - 6: races, meetings (race day x
    venue), updated races, their meetings and the availability n_updated / n_races."""
    updates = tuple(float(k) for k in updates)
    return _coverage(_states(races, updates), updates)


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class ConfirmSpec:
    """The family's pre-registered choices."""

    family_id: str = FAMILY
    ticket: int = TICKET
    updates: tuple[float, ...] = UPDATES
    min_meetings: int = 10
    min_updates: int = 100
    move_c: float = MOVE_C
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    n_boot: int = 1000
    seed: int = TICKET
    incumbent: str = INCUMBENT
    sources: tuple[str, ...] = field(default=("jra", "jravan", "jrdb"))

    def __post_init__(self) -> None:
        updates = tuple(float(k) for k in self.updates)
        if not updates or len(set(updates)) != len(updates):
            raise ValueError(f"updates must be distinct minutes, at least one: {updates}")
        if not all(0 < k < PRIOR for k in updates):
            raise ValueError(f"every update must lie after the T-{PRIOR:g} decision: {updates}")
        object.__setattr__(self, "updates", updates)
        object.__setattr__(self, "k_grid", tuple(float(k) for k in self.k_grid))
        for name in ("min_meetings", "min_updates", "n_min", "n_boot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.n_boot < 1 or not str(self.family_id).startswith("japan-"):
            raise ValueError("n_boot must be positive and family_id a japan- id")
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))


def confirm_spec(**overrides) -> ConfirmSpec:
    """The family's default spec; `overrides` replace its fields."""
    return ConfirmSpec(**overrides)


def variant_count(spec: ConfirmSpec) -> int:
    """2N + 3: N extensions, N placebos, the incumbent, one nested selector, one combined C4."""
    return 2 * len(spec.updates) + 3


def _name(k: float) -> str:
    return f"t{k:g}"


def family_spec(spec: ConfirmSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    run = variant_count(spec)
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "incumbent": {
            "family": wc.FLAT_FAMILY,
            "member": f"features/japan/members/{spec.incumbent}-t<k>.parquet (flat only)",
            "rule": "watch at T-11 on p / q_proj >= k_w, k_w each stack fold's walk-forward k "
            "(watch_confirm.walk_forward_k, objective mean, over every development T-11 row); Win "
            f"at T-6 on the watched runners with the projected move > {spec.move_c:g}",
        },
        "updates_min": list(spec.updates),
        "data": "our own logs odds_snapshots/jra/<day>/<VENUE>.jsonl.gz (the VM copy for a venue "
        "the Mac lacks) read raw; never the JRA-VAN history boards",
        "board_at_k": "late_window.board_at per pool: the latest capture whose rows of the pool "
        "were fetched (fetched_utc, else snapshot_utc) at or before post - k; "
        "frame/blocks/logs.py's late board (rows fetched up to the post) never used",
        "inputs": {
            "updated": "the Win board at post - k has a later page clock than the Win board at "
            "post - 6",
            "innovation": "ln q_k - ln q_6, q = 1/O normalised over its own board's priced Win "
            "runners; NaN without an update (never a zero move)",
            "cross_pool": "late_panel's place_minus_win, qn_minus_win, bq_minus_win at k",
            "pool_growth": "ln of the latest Win pool total available by post - k over the one by "
            "post - 6; NaN without an update",
            "ages": "(post - k) - page clock of each pool's board at k, minutes; NaN without one",
        },
        "extension": "per update k: the incumbent's T-6 bets; a bet whose runner has an update and "
        f"an innovation at k is kept when m + innovation > {spec.move_c:g}: m the projected "
        "T-11 to T-6 move (ln q_proj6 - ln q_proj11) plus the observed T-6 to T-k Win share "
        "innovation on the logged boards, two distinct moves summed (not one observed T-11 to "
        "T-k move); else dropped; a bet without one stands (the T-6 decision)",
        "placebo": "per extension: the innovation permuted among the race's runners priced at k "
        "(numpy default_rng(seed + i), i the update's index), then the extension's rule",
        "selector": "per stack fold the extension with the best return per 100 yen over its "
        "earlier folds' uncapped bets on the compared races, among those with at least n_min "
        "of them (the first in update order on a tie); without one the T-6 decision stands",
        "c4": "the combined update: per bet the latest fresh update of all (the smallest k with "
        f"an update and an innovation), kept when m + innovation > {spec.move_c:g} (the projected "
        "T-11 to T-6 move plus the observed T-6 to T-k innovation) and the mean "
        "of its measured cross-pool disagreements is not negative; without an update it stands",
        "compared_races": "the logged development races with a Win board at post - 6 and the "
        "incumbent's rows at T-11 and T-6; every variant scored on all of them",
        "coverage": "per k: n_races, n_meetings (race day x venue), n_updated, "
        "n_updated_meetings, availability = n_updated / n_races, over the logged development "
        "races with a Win board at post - 6; reported apart from the comparison",
        "resolved": "an extension with n_updated >= min_updates and n_updated_meetings >= "
        "min_meetings; else unresolved, an outcome",
        "min_updates": spec.min_updates,
        "min_meetings": spec.min_meetings,
        "move_c": spec.move_c,
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "bets": f"Win {int(STAKE)} yen per bet settled at win_dividend, a runner scratched after "
        "the decision refunded (mining.win_payout)",
        "day_cap": f"betting.day_cap.cap_bets at {day_cap.CAP_YEN} yen per race day before "
        "settlement, decided at post - k, a race's tickets by the higher T-6 ratio",
        "pairings": "variant less against per 100 yen on the compared races, capped bets, one "
        "meeting bootstrap for both sides (member_filter.paired_gain): every extension, the "
        "selector and C4 against the incumbent, each extension against its placebo",
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "variants": {
            "run": run,
            "rule": "2N + 3",
            "exploratory": INHERITED,
            "exploratory_rule": "#1045's rule variants and exploratory reads, inherited with its "
            "frozen incumbent",
            "searched": run + INHERITED,
        },
        "holdout": "is_holdout_day days dropped from the rows and the logs before any read; "
        "LockedHoldout never opened",
        "selection": f"the incumbent {INCUMBENT_SELECTION}; every other variant "
        f"{UPDATE_SELECTION} (the board at post - k beside the T-6 projection)",
        "report": "private, write_report: coverage, per k the incumbent cohort's bets with a fresh "
        "update and those dropped, variants, pairings, the selector's picks, stability by year "
        f"and stack fold, payout concentration (the top {TOP} payouts' share; the return without "
        "them a sensitivity only)",
        "sources": list(spec.sources),
        "seed": spec.seed,
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: ConfirmSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: ConfirmSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan late-confirm "
            "freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the variants


@dataclass(eq=False)
class _Policy:
    variant: str
    role: str
    k: float  # the decision minute
    keep: np.ndarray  # over the cohort (the incumbent's T-6 bets)
    params: dict


def _late(cohort: pd.DataFrame, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(updated with an innovation, innovation, mean cross-pool disagreement) per cohort row."""
    take = frame.assign(_x=frame[list(CROSS_COLUMNS)].mean(axis=1, skipna=True))
    take = take.loc[:, ["race_id", "horse_no", "innovation", "_x"]]
    merged = cohort.loc[:, ["race_id", "horse_no"]].merge(
        take, on=["race_id", "horse_no"], how="left", validate="many_to_one"
    )
    innovation = merged["innovation"].to_numpy(dtype=float)
    return np.isfinite(innovation), innovation, merged["_x"].to_numpy(dtype=float)


def _permuted(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """`frame` with its innovation permuted among each race's runners (sorted order, rng(seed))."""
    if frame.empty:
        return frame
    race = pd.factorize(frame["race_id"].astype(str).to_numpy(dtype=object), sort=True)[0]
    canon = np.lexsort((frame["horse_no"].to_numpy(), race))
    u = np.random.default_rng(seed).random(len(frame))
    moved = canon[np.lexsort((u, race[canon]))]
    values = frame["innovation"].to_numpy(dtype=float)
    new = values.copy()
    new[canon] = values[moved]
    return frame.assign(innovation=new)


def _reconfirm(cohort: pd.DataFrame, late, c: float) -> np.ndarray:
    fresh, innovation, _ = late
    m = cohort["m"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return ~fresh | (m + innovation > c)


def _policies(cohort, inputs: dict[float, pd.DataFrame], spec: ConfirmSpec) -> list[_Policy]:
    c = spec.move_c
    out = [
        _Policy(
            "incumbent|t6",
            "incumbent",
            PRIOR,
            np.ones(len(cohort), dtype=bool),
            {"description": "#1045's watch-confirm: Win ¥100 at T-6 on the watched runners with "
             f"the projected move > {c:g}"},
        )
    ]  # fmt: skip
    for i, k in enumerate(spec.updates):
        late = _late(cohort, inputs[k])
        rule = (
            f"the incumbent's T-6 bets re-confirmed at T-{k:g}: kept when updated and the "
            f"projected T-11 to T-6 move m plus the observed T-6 to T-{k:g} innovation > {c:g}, "
            "standing without an update"
        )
        out.append(
            _Policy(f"extension|{_name(k)}", "extension", k, _reconfirm(cohort, late, c),
                    {"k": k, "description": rule})
        )  # fmt: skip
        fake = _late(cohort, _permuted(inputs[k], spec.seed + i))
        out.append(
            _Policy(f"placebo|{_name(k)}", "placebo", k, _reconfirm(cohort, fake, c),
                    {"k": k, "description": "placebo (innovation permuted within race): " + rule})
        )  # fmt: skip
    keep = np.ones(len(cohort), dtype=bool)
    done = np.zeros(len(cohort), dtype=bool)
    for k in sorted(spec.updates):  # the latest fresh update first
        fresh, innovation, cross = _late(cohort, inputs[k])
        use = fresh & ~done
        with np.errstate(invalid="ignore"):
            ok = (cohort["m"].to_numpy(dtype=float) + innovation > c) & ~(cross < 0)
        keep[use] = ok[use]
        done |= fresh
    out.append(
        _Policy("c4", "c4", min(spec.updates), keep,
                {"description": "combined: the latest fresh update of all, kept when m + "
                 f"innovation > {c:g} and the cross-pool disagreement is not negative"})
    )  # fmt: skip
    return out


def _selector(extensions: list[_Policy], bets: pd.DataFrame, spec: ConfirmSpec) -> _Policy:
    folds = bets["member_fold"].astype(str).to_numpy(dtype=object)
    keep = np.ones(len(bets), dtype=bool)
    picks: dict[str, str | None] = {}
    for fold in sorted(set(folds)):
        best, best_score = None, -math.inf
        for policy in extensions:
            earlier = bets.loc[(folds < fold) & policy.keep]
            if len(earlier) < max(spec.n_min, 1):
                continue
            score = mining.per_100(earlier)
            if math.isfinite(score) and score > best_score:
                best, best_score = policy, score
        picks[fold] = None if best is None else best.variant
        if best is not None:
            at = folds == fold
            keep[at] = best.keep[at]
    k = min(spec.updates)
    params = {
        "candidates": [p.variant for p in extensions],
        "selector_picks": picks,
        "description": "per stack fold the extension with the best return per ¥100 over its "
        f"earlier folds' bets (>= {spec.n_min}); without one the T-6 decision stands",
    }
    return _Policy("selector", "selector", k, keep, params)


# --------------------------------------------------------------------------- scoring


@dataclass(eq=False)
class _Scored:
    policy: _Policy
    kept: pd.DataFrame
    summary: dict
    error: str = ""
    pairings: list[tuple[str, Gain, int]] = field(default_factory=list)


def _score(policy: _Policy, bets: pd.DataFrame, spec: ConfirmSpec, level: float) -> _Scored:
    try:
        mine = bets.loc[policy.keep]
        capped = day_cap.cap_bets(
            mine,
            checkpoint=policy.k,
            ratio=mine["ratio_6"].to_numpy(dtype=float),
            cap_yen=day_cap.CAP_YEN,
        )
        kept = capped.bets.reset_index(drop=True)
        summary = wc._settle(kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
        summary |= mining.cap_figures(mine, capped)
    except Exception as exc:  # a variant that cannot be settled is a failed record
        failed = dict(mining._NO_BET) | mining.NO_CAP
        return _Scored(policy, bets.iloc[0:0], failed, f"{type(exc).__name__}: {exc}")
    return _Scored(policy, kept, summary)


def _pair(a: _Scored, b: _Scored, meetings: pd.Index, spec, level) -> Gain:
    """a less b per 100 yen on the compared races (each side's capped bets)."""
    if a.error or b.error or not len(meetings):
        return Gain(None, None, None)
    sums = []
    for side in (b, a):
        frame = pd.DataFrame(
            {
                "meeting": side.kept["meeting_id"].astype(str).to_numpy(dtype=object),
                "stake": side.kept["stake"].to_numpy(dtype=float),
                "payout": side.kept["payout"].to_numpy(dtype=float),
            }
        )
        sums.append(
            frame.groupby("meeting")[["stake", "payout"]].sum().reindex(meetings, fill_value=0.0)
        )
    rows = zip(
        meetings, sums[0]["stake"], sums[0]["payout"], sums[1]["stake"], sums[1]["payout"],
        strict=True,
    )  # fmt: skip
    return paired_gain(rows, seed=spec.seed, n_boot=spec.n_boot, level=level)


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class ConfirmResult:
    """One row per variant, the coverage table, the pairings, the report and the run's counts."""

    table: pd.DataFrame
    coverage: pd.DataFrame
    pairings: pd.DataFrame
    report: Path
    counts: dict[str, int]


def run(rows, races, *, spec: ConfirmSpec, registry: Registry, out_dir) -> ConfirmResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)  # before the rows or the logs are read
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        return _run(rows, races, spec, registry, out_dir, spec_hash)
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _cohort(dev: pd.DataFrame, states: list[_RaceState], logs: dict, spec: ConfirmSpec):
    """The incumbent's paired runners on the compared races, its k_w picks and the cohort mask."""
    cp = dev["checkpoint"].to_numpy()
    picks = wc.walk_forward_k(
        dev.loc[cp == WATCH], ks=spec.k_grid, n_min=spec.n_min, objective="mean",
        n_boot=spec.n_boot, seed=spec.seed,
    )  # fmt: skip
    both = wc._paired(dev)
    both = both.loc[both["race_id"].isin([s.race_id for s in states])].reset_index(drop=True)
    parts = [lp._race_id_parts(r) for r in both["race_id"]]
    both = both.drop(columns=[c for c in ("post_utc", "venue", "race_no") if c in both.columns])
    both = both.assign(
        horse_no=both["horse_no"].to_numpy(dtype=np.int64),
        post_utc=pd.to_datetime([logs[r].post_utc for r in both["race_id"]], utc=True),
        venue=[v for _, v, _ in parts],
        race_no=np.array([n for _, _, n in parts], dtype=np.int64),
    )
    k_w = wc._fold_k(both["member_fold"], picks)
    watched = both["ratio_11"].to_numpy(dtype=float) >= k_w
    cohort = watched & (both["m"].to_numpy(dtype=float) > spec.move_c)
    return both, picks, cohort


def _run(rows, races, spec, registry, out_dir, spec_hash) -> ConfirmResult:
    dev, held = wc._development(rows)
    dev = dev.loc[np.isin(dev["checkpoint"].to_numpy(), (WATCH, CONFIRM))].reset_index(drop=True)
    every = list(races)
    logs = {r.race_id: r for r in every if not is_holdout_day(COUNTRY, r.race_date)}
    states = _states(logs.values(), spec.updates)
    cover = _coverage(states, spec.updates)
    both, picks, in_cohort = _cohort(dev, states, logs, spec)
    compared = sorted(set(both["race_id"].astype(str)))
    inputs = {}
    for k in spec.updates:
        frames = [s.inputs[k] for s in states if len(s.inputs[k])]
        inputs[k] = pd.concat(frames, ignore_index=True) if frames else _frame([])
    cohort = both.loc[in_cohort].reset_index(drop=True)
    bets = wc._bets(cohort)
    policies = _policies(cohort, inputs, spec)
    extensions = [p for p in policies if p.role == "extension"]
    policies.insert(len(policies) - 1, _selector(extensions, bets, spec))
    level = mining._ci_level()
    scored = {p.variant: _score(p, bets, spec, level) for p in policies}
    meetings = pd.Index(sorted(set(both["meeting_id"].astype(str))))
    pairs = [(p.variant, "incumbent|t6") for p in policies if p.role != "incumbent" and
             p.role != "placebo"]  # fmt: skip
    pairs += [(p.variant, p.variant.replace("extension", "placebo")) for p in extensions]
    out = []
    for variant, against in pairs:
        gain = _pair(scored[variant], scored[against], meetings, spec, level)
        scored[variant].pairings.append((against, gain, len(compared)))
        out.append(
            {"variant": variant, "against": against, "n_races": len(compared), "gain": gain.gain,
             "gain_lo": gain.lo, "gain_hi": gain.hi}
        )  # fmt: skip
    pairings = pd.DataFrame(
        out, columns=["variant", "against", "n_races", "gain", "gain_lo", "gain_hi"]
    )
    fresh = _cohort_updates(cohort, inputs, extensions)
    by_k = {float(r.k): r for r in cover.itertuples()}
    extra = {"n_races": len(compared)}
    for policy in policies:
        if policy.role == "extension":
            row = by_k[policy.k]
            n_up, n_meet = int(row.n_updated), int(row.n_updated_meetings)
            policy.params |= {
                "n_updates": n_up,
                "n_meetings": n_meet,
                "availability": _clean(float(row.availability)),
                "resolved": bool(n_up >= spec.min_updates and n_meet >= spec.min_meetings),
                **fresh[policy.k],
            }
        policy.params |= extra
    sha = mining._commit()
    builds = dict(mining.DECISION_ROWS_BUILD) | {
        "odds_logs": hashlib.sha256("\n".join(compared).encode("utf-8")).hexdigest()[:16]
    }
    records = [_record(s, spec, spec_hash, sha, level, builds) for s in scored.values()]
    ids = mining._append_all(registry, records)
    table = _table(scored)
    counts = {
        "holdout days dropped (rows)": held,
        "holdout races dropped (logs)": len(every) - len(logs),
        "logged development races": len(logs),
        "with a T-6 Win board": len(states),
        "compared races": len(compared),
        "compared meetings": len(meetings),
        "incumbent bets (uncapped)": len(bets),
        "folds": len(set(both["member_fold"].astype(str))),
        "variants": len(scored),
        "variants counted (2N + 3)": variant_count(spec),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(
            spec, spec_hash, cover, fresh, table, pairings, counts, wc._picks_param(picks), scored
        ),
        sources=spec.sources,
    )
    return ConfirmResult(table, cover, pairings, report, counts)


def _cohort_updates(cohort, inputs, extensions: list[_Policy]) -> dict[float, dict[str, int]]:
    """Per update k, over the incumbent's uncapped T-6 bets on the compared races: the bets, those
    with a fresh update (an innovation at k), those the extension dropped and those standing."""
    out = {}
    for policy in extensions:
        fresh = _late(cohort, inputs[policy.k])[0]
        dropped = int((~policy.keep).sum())
        out[policy.k] = {
            "n_cohort_bets": len(cohort),
            "n_cohort_fresh": int(fresh.sum()),
            "n_cohort_dropped": dropped,
            "n_cohort_standing": int((~fresh).sum()),
        }
    return out


def _clean(value):
    """A params value as plain JSON (NaN as None)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _record(s: _Scored, spec, spec_hash, sha, level, builds) -> RunRecord:
    p, summary = s.policy, s.summary
    n = int(summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0:
        metrics += [
            FoldMetric(FOLD, "return_per_100", float(summary["return_per_100"]),
                       _clean(summary["ci_lo"]), _clean(summary["ci_hi"]), n),
            FoldMetric(FOLD, "n_meetings", float(summary["n_meetings"]), None, None, n),
        ]  # fmt: skip
    pairings = []
    for against, gain, races in s.pairings:
        pairings.append(
            {
                "against": against,
                "rule": f"{p.variant} less {against} per ¥100 on the {races} compared logged "
                "races (capped bets, one meeting bootstrap)",
            }
        )
        if gain.gain is not None:
            name = f"gain_per_100:{against}"
            metrics.append(FoldMetric(FOLD, name, float(gain.gain), gain.lo, gain.hi, races))
    params = (
        {
            "role": p.role,
            "checkpoint": float(p.k),
            "kind": ROLE_KIND[p.role],
            "selection": INCUMBENT_SELECTION if p.role == "incumbent" else UPDATE_SELECTION,
            "pool": POOL,
            "stake_yen": int(STAKE),
            "ci_level": level,
            "incumbent_member": spec.incumbent,
            "exploratory_variants": INHERITED,
            "spec_hash": spec_hash,
            "pairings": pairings,
        }
        | p.params
        | mining.cap_params(summary, cap_yen=day_cap.CAP_YEN)
    )
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=p.variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=builds,
        sources=spec.sources,
        fold_scheme=FOLD_SCHEME,
        components={
            "harness": "research/late_confirm.py",
            "incumbent": "research/watch_confirm.py",
        },
        params=_clean(params),
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes={"error": s.error} if s.error else None,
    )


def _failed(registry: Registry, spec: ConfirmSpec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze check."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=spec.sources,
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/late_confirm.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _table(scored: dict[str, _Scored]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"variant": v, "role": s.policy.role, "k": s.policy.k,
             "status": "failed" if s.error else "scored", **s.summary, "error": s.error}
            for v, s in scored.items()
        ]
    )  # fmt: skip


def _num(value, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}" if math.isfinite(number) else "—"


def _by(kept: pd.DataFrame, key: np.ndarray) -> list[tuple[str, int, float]]:
    """(key, bets, return per 100 yen) per key of `kept`'s bets, in key order."""
    if kept.empty:
        return []
    frame = pd.DataFrame(
        {
            "key": key,
            "stake": kept["stake"].to_numpy(float),
            "payout": kept["payout"].to_numpy(float),
        }
    )
    sums = frame.groupby("key", sort=True)[["stake", "payout"]].agg(["sum", "count"])
    return [
        (str(k), int(r[("stake", "count")]), 100.0 * r[("payout", "sum")] / r[("stake", "sum")])
        for k, r in sums.iterrows()
    ]


def _concentration(kept: pd.DataFrame, top: int = TOP) -> tuple[float, float]:
    """The top `top` payouts' share of the payout, and the return per 100 yen without them."""
    if kept.empty:
        return math.nan, math.nan
    pay = np.sort(kept["payout"].to_numpy(dtype=float))[::-1]
    total, stake = pay.sum(), kept["stake"].to_numpy(dtype=float).sum()
    share = float(pay[:top].sum() / total) if total > 0 else math.nan
    return share, 100.0 * float(pay[top:].sum()) / float(stake)


def _stability(scored) -> list[str]:
    lines = [
        "",
        "## Stability by year and by stack fold (return per ¥100, bets)",
        "",
    ]
    for variant, s in scored.items():
        if s.kept.empty:
            lines.append(f"- {variant}: no bet")
            continue
        years = pd.to_datetime(pd.Series(s.kept["race_date"].to_numpy())).dt.year.astype(str)
        folds = s.kept["member_fold"].astype(str).to_numpy(dtype=object)
        by_year = ", ".join(f"{k}: {_num(v)} ({n})" for k, n, v in _by(s.kept, years.to_numpy()))
        by_fold = ", ".join(f"{k}: {_num(v)} ({n})" for k, n, v in _by(s.kept, folds))
        lines += [f"- {variant} by year: {by_year}", f"- {variant} by fold: {by_fold}"]
    lines += [
        "",
        f"## Payout concentration (the top {TOP} payouts; without them a sensitivity only)",
        "",
        f"| variant | top-{TOP} share of payout | return without the top {TOP} |",
        "| --- | --- | --- |",
    ]
    for variant, s in scored.items():
        share, without = _concentration(s.kept)
        lines.append(f"| {variant} | {_num(share, 3)} | {_num(without)} |")
    return lines


def _report(spec, spec_hash, cover, fresh, table, pairings, counts, k_w, scored) -> str:
    lines = [
        f"# Late confirm: the flag confirmed again at T-3 and T-2 (Japan, #{spec.ticket})",
        "",
        f"Family `{spec.family_id}` (spec hash `{spec_hash}`), written by `horsetrack japan "
        "late-confirm run`. Private: built on licensed sources (D21).",
        "",
        "## Hypothesis",
        "",
        HYPOTHESIS + ".",
        "",
        "## Counts",
        "",
        *[f"- {name}: {value}" for name, value in counts.items()],
        "",
        "## Coverage and operational availability (apart from the comparison)",
        "",
        "| k | races | meetings | updated races | updated meetings | availability |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in cover.itertuples():
        lines.append(
            f"| T-{r.k:g} | {r.n_races} | {r.n_meetings} | {r.n_updated} | "
            f"{r.n_updated_meetings} | {_num(r.availability, 3)} |"
        )
    lines += [
        "",
        f"Resolved needs at least {spec.min_updates} updated races in {spec.min_meetings} "
        "meetings; fewer is an outcome (too few to resolve), never an error.",
        "",
        "## The incumbent's cohort at each update (uncapped T-6 bets on the compared races)",
        "",
        "| k | cohort bets | with a fresh update | dropped | standing (no update) |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| T-{k:g} | {f['n_cohort_bets']} | {f['n_cohort_fresh']} | "
            f"{f['n_cohort_dropped']} | {f['n_cohort_standing']} |"
            for k, f in fresh.items()
        ],
        "",
        "## Variants tried (every one a record; capped at the race day)",
        "",
        "| variant | role | bets | meetings | return per ¥100 | CI lo | CI hi | status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.variant} | {r.role} | {r.n_bets} | {r.n_meetings} | {_num(r.return_per_100)} "
            f"| {_num(r.ci_lo)} | {_num(r.ci_hi)} | {r.status} |"
        )
    for s in scored.values():
        if s.policy.role == "extension":
            p = s.policy.params
            verdict = "resolved" if p["resolved"] else "too few to resolve"
            lines.append(
                f"- {s.policy.variant}: {p['n_updates']} updated races in {p['n_meetings']} "
                f"meetings: {verdict}."
            )
        if s.policy.role == "selector":
            lines.append(f"- selector picks by stack fold: {s.policy.params['selector_picks']}.")
    lines += [
        f"- the incumbent's k_w by stack fold: {k_w}.",
        "",
        "## Pairings (variant less against per ¥100, on the same compared races)",
        "",
        "| variant | against | races | gain | lo | hi |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in pairings.itertuples():
        lines.append(
            f"| {r.variant} | {r.against} | {r.n_races} | {_num(r.gain)} | {_num(r.gain_lo)} "
            f"| {_num(r.gain_hi)} |"
        )
    lines += _stability(scored)
    lines += [
        "",
        "## Alternatives rejected and why",
        "",
        "- `frame/blocks/logs.py`'s late board: it takes rows fetched up to the post, so a board "
        "fetched after post - k would count as known at T-k.",
        "- Fitting a stage on the logged races: a handful of logged days cannot fit one out of "
        "fold; the extensions are fixed rules frozen before any read.",
        "- Mixing the JRA-VAN history into the comparison: it has no board after about T-6.",
        "",
        "## What this rules out",
        "",
        "Nothing is adopted or rejected (D19): every variant is a ranked row. An unresolved "
        "extension rules nothing out.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command


def _logged_races() -> list[lw.RaceLog]:
    """Every logged development race with a post time (holdout days dropped by name first)."""
    from horsetrack.countries.japan.board.snapshot import post_times_for

    roots, out = lp._roots(), []
    for day in lp._day_names(roots, None):
        for venue, path in lp._day_logs(roots, day).items():
            posts = post_times_for(day, venue, day_dir=path.parent)
            out += lp._read_races(path, day, posts)[0]
    return out


late_confirm_app = typer.Typer(
    no_args_is_help=True,
    help="#1073: does confirming the flag again at T-3 or T-2 on our logs improve the T-6 bets?",
)


@late_confirm_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    spec = confirm_spec()
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@late_confirm_app.command("run")
def run_command() -> None:
    """Score every extension, placebo, the incumbent, selector and C4 on the logged races, record
    one run per variant and write the private report; `freeze` first."""
    from horsetrack.core.eval.registry import default_registry
    from horsetrack.countries.japan.research import move_interaction as mi

    registry = default_registry(COUNTRY)
    spec = confirm_spec()
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    rows = mi.real_rows(mi.move_spec())
    result = run(
        rows, _logged_races(), spec=spec, registry=registry,
        out_dir=paths.reports_dir() / "late-confirm",
    )  # fmt: skip
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
