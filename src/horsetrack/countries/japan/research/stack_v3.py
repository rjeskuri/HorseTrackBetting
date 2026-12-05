"""Stack v3 with the JRDB and debut members and its Win rule p x Ô_final >= 1 + margin, scored
uncapped against both nulls and cash (#1160, epic #1136): the family `japan-ensemble-c4-v3` and
its member `stack_c4_v3`.

- `V3`, `ensemble.ensemble_spec`'s overrides as `ensemble.V2` is: v2's members (#835) less
  `jrdb_v1` (no export; `jrdb_v2`, #1042, confirms its survivors) plus `jrdb_v2` (jrdb), with
  `debut_v1` (form) already among v2's; `absent` "zero" (#1026) keeps a race a member does not
  cover (debut_v1 covers the debut and maiden races) with that member at logp 0; one grid point,
  v2's exported one (ridge 1, linear).
- `projected_dividend`: Ô_final, 100 x the race's Win payout rate over the projected final share
  q̂ = exp(ln_q_proj), floored to jra.yaml WIN's dividend step (within `formations._EPS` of a
  step is that step) and never under its minimum dividend.
- `rule_bets`: a Win bet of `stake_yen` on every runner with p x Ô_final / 100 >= 1 + margin (p
  as given; a NaN p, q̂ or rate never bets), settled at the final win_dividend, a runner scratched
  after the decision refunded (`mining.win_payout`).
- `run(member_files, *, frame, spec, registry, out_dir)`: refuses before any freeze, record or
  file a frame without `payout_rate` or `win_odds`, a rate of 0 or below and every
  `ensemble.stack` refusal (a holdout day among them); leaves the jump races out
  (`V3Spec.flat_only`, #1051); stacks the members present (`ensemble.present_members`: a missing
  one is a failed record with its reason); freezes `spec_body`; exports `stack_c4_v3-t<k>` out
  of fold (`ensemble._levels`, `_oof`); records each policy x margin on the decision board (T-6):
  the stack's own and its comparators (v2's export `stack_c4_v2`, `jrdb_v2` alone), each on the
  stack's scored runners, every bet at the flat stake with no race-day cap (D19 as amended
  2026-12-05), its meeting-bootstrap CI, p against cash and the bets +5% needs
  (`nulls.cash_and_power`), the return without the top 1 and top 5 payouts and per stack fold,
  and both nulls (`nulls.placebo_full_runs` over T-11 and T-6, `nulls.OddsPool` on the T-6
  runners); D16's leave-one-out deltas at T-6, JRDB's first, in `<family>-loo`; and the late
  board (Team-Nave's latest usable board at T-3/T-2 by `board.availability.board_available`) a
  failed record per margin until a late-board projection exists (#1135). Every record names
  JRA-VAN and JRDB (D21); the report goes through `write_report`.
- `real_inputs` and `horsetrack japan stack-v3 run`: #811's cached mining frame with the card
  surface (`ensemble._real_inputs`), every row kept (the fold calendar starts at its earliest
  day), each decision row's board Win price (`watch_confirm.with_board_odds`) and race's Win
  payout rate (`with_payout_rate`, NaN without a finite ln_q_proj), and the member files under
  `features/japan/members`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import config, paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.betting import day_cap, formations
from horsetrack.countries.japan.research import ensemble, mining, nulls
from horsetrack.countries.japan.research import watch_confirm as wc

COUNTRY = "japan"
TICKET = 1160
FAMILY = "japan-ensemble-c4-v3"
STACK = "stack_c4_v3"
POOL = "WIN"
RATE = "payout_rate"
SOURCES = (*mining.SOURCES, "jrdb")  # the members are built on JRA-VAN and JRDB (D21)
FOLD = mining.WALK_FORWARD
FOLD_SCHEME = "walk_forward:d9-eligible"
MAX_VARIANTS = 6
DECISION = 6  # the decision board, T-6 (JRA-VAN)
LATE = 2  # the late board's decision: Team-Nave's latest usable board at T-3/T-2
COMPARATORS = ("stack_c4_v2", "jrdb_v2")
COMPONENTS = {"harness": "research/stack_v3.py", "stack": "research/ensemble.py"}
V3_GROUPS = (*(g for g in ensemble.V2_GROUPS if g[0] != "jrdb_v1"), ("jrdb_v2", "jrdb"))
V3 = {
    "family_id": FAMILY,
    "ticket": TICKET,
    "stack": STACK,
    "members": tuple(stem for stem, _ in V3_GROUPS),
    "groups": V3_GROUPS,
    "ridge": (1.0,),
    "quadratic": (False,),
    "absent": "zero",
    "seed": TICKET,
}
RULE = (
    "Win stake_yen on every runner with p x O_final / 100 >= 1 + margin, p the policy's "
    "out-of-fold p as exported (never renormalised), O_final = 100 x payout_rate / exp(ln_q_proj) "
    "floored to jra.yaml WIN's dividend_step (a quotient within 1e-9 of a step is that step) and "
    "never under its min_dividend; a NaN p, ln_q_proj or payout_rate never bets; settled at "
    "win_dividend, a runner scratched after the decision refunded; no race-day cap"
)
RATE_TEXT = (
    "the race's Win payout rate, takeout.payout_rate (the boosts of config/takeout_boosts.yaml, "
    "the jravan card's race_class_raw for an age-restricted one; before 2014-06-07 the race's "
    "measured rate from features/japan/payout_rates, D10 as amended); a race without one is "
    "never bet and counted in the report"
)
LATE_REASON = (
    "the late board (Team-Nave's latest usable Win board at T-3/T-2 by "
    "board.availability.board_available, from 2020-09-26) has no projected final share: the "
    "nowcasts project from T-6 (#1050, #1091) and the late-board forecast is #1135, so this "
    "variant is declared and recorded failed until it exists"
)
COMPARATOR_TEXT = {
    "stack_c4_v2": "v2's out-of-fold export stack_c4_v2-t<k> at the same rule, on the runners the "
    "stack scores (does v3 add to v2?)",
    "jrdb_v2": "jrdb_v2's out-of-fold export alone at the same rule, on the runners the stack "
    "scores (does the stack add to JRDB?)",
}
OBJECTIVE = (
    "none: the rule has no selection step (its margins are fixed), so each seed reruns the rule "
    "as is on that seed's permuted p"
)
DESCRIPTIVE = (
    "the leave-one-out deltas, the per-fold returns and the returns without the top 1 and top 5 "
    "payouts carry no null"
)
LOO = (
    "at the decision checkpoint, the stack's log-loss gain minus that of the same stack without "
    "the member, the JRDB members first"
)


@dataclass(frozen=True, kw_only=True)
class V3Spec:
    """The run's pre-registered spec: the stack, the rule's margins and flat stake, the nulls'
    seeds and Win odds bands, the comparators and the decision board."""

    stack: ensemble.EnsembleSpec = dataclasses.field(
        default_factory=lambda: ensemble.ensemble_spec(**V3)
    )
    margins: tuple[float, ...] = (0.05, 0.0)  # the owner's +5% target and break-even
    stake_yen: int = 1000
    null_seeds: tuple[int, ...] = tuple(range(TICKET, TICKET + nulls.MIN_SEEDS))
    odds_edges: tuple[float, ...] = nulls.ODDS_EDGES
    comparators: tuple[str, ...] = COMPARATORS
    decision: int = DECISION
    flat_only: bool = True  # the owner, 2026-12-01: jumps out of the ensemble (#1051)

    def __post_init__(self) -> None:
        margins = tuple(float(m) for m in self.margins)
        if not margins or len(set(margins)) != len(margins) or not all(map(math.isfinite, margins)):
            raise ValueError(f"margins must be distinct finite numbers, got {self.margins}")
        object.__setattr__(self, "margins", margins)
        object.__setattr__(self, "null_seeds", nulls.check_seeds(self.null_seeds))
        object.__setattr__(self, "odds_edges", nulls.check_edges(self.odds_edges))
        if type(self.stake_yen) is not int or self.stake_yen <= 0:
            raise ValueError(f"stake_yen must be a whole number of yen above 0: {self.stake_yen}")
        policies = (self.stack.stack, *self.comparators)
        if len(set(policies)) != len(policies):
            raise ValueError(f"the stack and its comparators must be distinct: {policies}")
        if not {*wc.CHECKPOINTS, self.decision} <= set(self.stack.checkpoints):
            raise ValueError(
                f"the stack needs T-11 and T-6 (placebo_full permutes both) and the decision "
                f"board T-{self.decision}: {self.stack.checkpoints}"
            )
        if len(self.variants()) > MAX_VARIANTS:
            raise ValueError(f"at most {MAX_VARIANTS} variants, got {len(self.variants())}")

    def variants(self) -> list[tuple[str, float]]:
        """Each policy x margin, the stack's own first."""
        return [(s, m) for s in (self.stack.stack, *self.comparators) for m in self.margins]


def v3_spec(**overrides) -> V3Spec:
    """The run's default spec; `overrides` replace its fields."""
    return V3Spec(**overrides)


def spec_body(spec: V3Spec) -> dict:
    """What `run` freezes: `ensemble.spec_body` of the declared stack (its k grid unused), the
    nulls' part (`nulls.spec_body`), the rule, its margins, stake and boards, the variants and
    comparators, and no race-day cap."""
    body = ensemble.spec_body(spec.stack, flat_only=spec.flat_only)
    body.pop("k_grid", None)
    body |= nulls.spec_body(spec, objective=OBJECTIVE, descriptive=DESCRIPTIVE, ledger=False)
    scoring = {k: v for k, v in body["scoring"].items() if k != "day_cap"}
    scoring["capped"] = "none: no race-day cap (D19 as amended 2026-12-05)"
    return body | {
        "stage": "stack_v3",
        "bets": RULE,
        "payout_rate": RATE_TEXT,
        "margins": list(spec.margins),
        "stake_yen": spec.stake_yen,
        day_cap.KEY: None,
        "scoring": scoring,
        "boards": {
            f"T-{spec.decision}": "the JRA-VAN board, ln_q_proj the fold nowcast's",
            f"late@T-{LATE}": LATE_REASON,
        },
        "variants": [[stem, m] for stem, m in spec.variants()],
        "comparators": body["comparators"]
        | {s: COMPARATOR_TEXT.get(s, "its export at the rule") for s in spec.comparators}
        | {"cash": "no bet returns 100 per 100 yen (p_against_cash)"},
        "diagnostic": LOO,
        "report": "return per 100 yen with its one-sided meeting-bootstrap CI and whether its "
        "lower bound clears 100, p against cash, the returns without the top 1 and top 5 "
        "payouts, per stack fold, the bets +5% needs at the per-bet SD, both nulls",
    }


# --------------------------------------------------------------------------- the rule


def projected_dividend(ln_q_proj, payout_rate) -> np.ndarray:
    """Ô_final in yen per 100, elementwise: 100 x payout_rate / exp(ln_q_proj) floored to
    jra.yaml WIN's dividend_step and never under its min_dividend (NaN in, NaN out)."""
    pool = config.load_source(COUNTRY, "jra").pools[POOL]
    raw = 100.0 * np.asarray(payout_rate, dtype=float) / np.exp(np.asarray(ln_q_proj, dtype=float))
    step = float(pool.dividend_step)
    paid = np.floor(raw / step + formations._EPS) * step
    return paid if pool.min_dividend is None else np.maximum(float(pool.min_dividend), paid)


def rule_bets(rows: pd.DataFrame, *, margin: float, stake_yen: float) -> pd.DataFrame:
    """The rows with p x Ô_final / 100 >= 1 + margin, every column kept, plus
    projected_dividend, stake, payout (yen) and refund."""
    dividend = projected_dividend(rows["ln_q_proj"], rows[RATE])
    bet = rows["p"].to_numpy(dtype=float) * dividend / 100.0 >= 1.0 + float(margin)
    bets = rows.loc[bet].reset_index(drop=True)
    paid, refund = mining.win_payout(bets)
    stake = float(stake_yen)
    return bets.assign(
        projected_dividend=dividend[bet], stake=stake, payout=paid * stake / 100.0, refund=refund
    )


# --------------------------------------------------------------------------- the stack


def _refuse(frame: pd.DataFrame, spec: V3Spec, out_dir: Path | None) -> None:
    for column in (RATE, wc.WIN_ODDS):
        if column not in frame.columns:
            raise ValueError(f"the frame has no {column} column; the rule needs it")
    if (frame[RATE].to_numpy(dtype=float) <= 0).any():  # a measured rate may pass 1 (Plus 10)
        raise ValueError(f"a {RATE} of 0 or below")
    ensemble._refuse(frame, spec.stack, out_dir, spec.flat_only)


def joined(member_files, *, frame: pd.DataFrame, spec: V3Spec) -> dict[int, pd.DataFrame]:
    """Per checkpoint the level-2 rows the stack fits on, one column per present member stem."""
    _refuse(frame, spec, None)
    frame, _ = ensemble._flat(frame, spec.flat_only)
    present, _ = ensemble.present_members(member_files, spec.stack)
    return {
        lv.checkpoint: ensemble._stems(lv.level2, present, lv.checkpoint)
        for lv in ensemble._levels(member_files, frame, present)
    }


@dataclass(frozen=True)
class V3Result:
    """One table row per recorded policy x margin x board, the LOO table, the exports, the
    report and the missing members (stem -> reason)."""

    table: pd.DataFrame
    loo: pd.DataFrame
    members: dict[str, Path]
    report: Path
    missing: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclass
class _Variant:
    stem: str
    margin: float
    checkpoint: int
    summary: dict
    params: dict
    error: str = ""

    @property
    def name(self) -> str:
        if self.checkpoint == LATE:
            return f"{self.stem}@late|margin{float(self.margin)!r}"
        return _name(self.stem, self.checkpoint, self.margin)


ROW = ("race_id", "horse_id", "meeting_id", "race_date", "checkpoint", "won", "win_dividend")
ROW += (mining.STARTER, "ln_q_proj", RATE, wc.WIN_ODDS)


def _name(stem: str, checkpoint: int, margin: float) -> str:
    return f"{stem}@T-{checkpoint}|margin{float(margin)!r}"


def _col(stem: str) -> str:
    return f"p:{stem}"


def run(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: V3Spec,
    registry: Registry,
    out_dir: Path | str,
) -> V3Result:
    """The study (module docstring)."""
    out_dir = Path(out_dir)
    _refuse(frame, spec, out_dir)
    frame, n_jumps = ensemble._flat(frame, spec.flat_only)
    present, missing = ensemble.present_members(member_files, spec.stack)
    levels = ensemble._levels(member_files, frame, present)
    spec_hash = registry.freeze_family(spec.stack.family_id, spec_body(spec))
    try:
        return _run(
            member_files, spec, present, missing, levels, n_jumps, registry, out_dir, spec_hash
        )
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _stack(data: pd.DataFrame, level, present: ensemble.EnsembleSpec, loo: list | None):
    """The out-of-fold p of the stack's one grid point, its log-loss gain, the failed folds, and
    (when `loo` is a list) D16's leave-one-out rows appended, the JRDB members first."""
    ridge, quadratic = present.grid()[0]
    folds, cp = level.level2.folds, level.checkpoint
    p, failed = ensemble._oof(data, folds, present.members, ridge, quadratic)
    gain = ensemble._gain(ensemble._scored_rows(data, p))
    groups = dict(present.groups)
    order = sorted(present.members, key=lambda m: groups[m] != "jrdb") if loo is not None else []
    for left_out in order:
        rest = [m for m in present.members if m != left_out]
        scored = ensemble._scored_rows(data, ensemble._oof(data, folds, rest, ridge, quadratic)[0])
        without = ensemble._gain(scored)
        loo.append(
            {
                "checkpoint": cp,
                "left_out": left_out,
                "gain": gain,
                "gain_without": without,
                "gain_delta": gain - without,
                "n_races": int(scored["race_id"].nunique()),
            }
        )
    return p, gain, failed


def _attach(member_files, spec: V3Spec, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """The decision rows with each comparator's p (`p:<stem>`, NaN on a runner its export lacks)
    and the comparators that could not be read (stem -> why)."""
    keys, errors = ["race_id", "horse_id"], {}
    for stem in spec.comparators:
        name = f"{stem}-t{spec.decision}"
        try:
            preds = ensemble.read_members(member_files, [name])
            if preds.empty:
                raise ValueError(f"the {len(member_files)} member files hold no rows of {name}")
            got = rows[keys].merge(preds[[*keys, "p"]], on=keys, how="left", validate="one_to_one")
            rows = rows.assign(**{_col(stem): got["p"].to_numpy(dtype=float)})
        except Exception as exc:  # the comparator's records fail with it; the run goes on
            errors[stem] = f"no out-of-fold export {name}: {type(exc).__name__}: {exc}"
    return rows, errors


def _policy(rows: pd.DataFrame, stem: str, margin: float, stake_yen: int) -> pd.DataFrame:
    return rule_bets(rows.assign(p=rows[_col(stem)]), margin=margin, stake_yen=stake_yen)


def _placebo(rows: pd.DataFrame, spec: V3Spec, stems: list[str]) -> dict | str:
    """placebo_full over T-11 and T-6, each policy x margin rerun on the decision board."""

    def policies(fake: pd.DataFrame):
        at = fake.loc[fake["checkpoint"].to_numpy() == spec.decision]
        for stem in stems:
            for margin in spec.margins:
                make = partial(_policy, at, stem, margin, spec.stake_yen)
                yield _name(stem, spec.decision, margin), nulls.attempt(make)

    columns = [_col(s) for s in stems]
    try:
        return nulls.placebo_full_runs(rows, policies, seeds=spec.null_seeds, columns=columns)
    except Exception as exc:  # every policy's record carries it
        return f"{type(exc).__name__}: {exc}"


def _opt(value) -> float | None:
    return nulls._opt(value)


def _without_top(bets: pd.DataFrame, k: int) -> float | None:
    """The return per 100 yen without the `k` largest payouts (None with k bets or fewer)."""
    if len(bets) <= k:
        return None
    order = np.argsort(-bets["payout"].to_numpy(dtype=float), kind="stable")
    return _opt(mining.per_100(bets.iloc[order[k:]]))


def _by_fold(bets: pd.DataFrame) -> dict[str, dict]:
    return {
        str(fold): {"n_bets": len(part), "return_per_100": _opt(mining.per_100(part))}
        for fold, part in bets.groupby(bets["member_fold"].astype(str), sort=True)
    }


def _score(rows, stem, margin, spec, level, pool, runs) -> _Variant:
    """One policy x margin on the decision board, every bet uncapped, with both nulls."""
    cp, boot = spec.decision, {"n_boot": spec.stack.n_boot, "seed": spec.stack.seed}
    bets = _policy(rows, stem, margin, spec.stake_yen)
    summary = wc._settle(bets, level=level, **boot) | nulls.cash_and_power(bets, **boot)
    own = float(summary["return_per_100"])
    name = _name(stem, cp, margin)
    placebo = nulls.placebo_entries(runs, {name: (len(bets), own)}, spec.null_seeds)[name]
    lo = summary["ci_lo"]
    params = {
        "races": int(rows["race_id"].nunique()),
        "races_covered": int(rows.loc[np.isfinite(rows[_col(stem)]), "race_id"].nunique()),
        "lower_bound_clears_100": bool(len(bets) and math.isfinite(lo) and lo > nulls.CASH),
        "p_against_cash": _opt(summary["p_against_cash"]),
        "sd_per_100": _opt(summary["sd_per_100"]),
        "bets_needed": summary["bets_needed"],
        "return_without_top1": _without_top(bets, 1),
        "return_without_top5": _without_top(bets, 5),
        "by_fold": _by_fold(bets),
        "nulls": {
            "placebo_full": placebo,
            "odds_matched": pool.entry(bets.reset_index(drop=True), seeds=spec.null_seeds, own=own),
        },
    }
    return _Variant(stem, margin, cp, summary, params)


def _run(member_files, spec, present, missing, levels, n_jumps, registry, out_dir, spec_hash):
    declared, level, cp = spec.stack, mining._ci_level(), spec.decision
    written, loo_out, rows, gains, failed = {}, [], {}, {}, {}
    for lv in levels:
        k = lv.checkpoint
        data = ensemble._stems(lv.level2, present, k)
        p, gains[k], failed[k] = _stack(data, lv, present, loo_out if k == cp else None)
        export = ensemble._export(data, p, lv, declared.stack)
        name = f"{declared.stack}-t{k}"
        written[name] = ensemble.write_export(
            export,
            ensemble._members_dir() / f"{name}.parquet",
            family_id=declared.family_id,
            flat_only=spec.flat_only,
        )
        keep = np.isfinite(p)
        rows[k] = data.loc[keep, [c for c in ROW if c in data.columns]].assign(
            member_fold=export["member_fold"].to_numpy(), **{_col(declared.stack): p[keep]}
        )
        rows[k] = rows[k].reset_index(drop=True)
        del data
    rows[cp], errors = _attach(member_files, spec, rows[cp])
    stems = [s for s in (declared.stack, *spec.comparators) if s not in errors]
    both = pd.concat([rows[k] for k in wc.CHECKPOINTS], ignore_index=True)
    runs = _placebo(both, spec, stems)
    del both
    pool = nulls.OddsPool(rows[cp], spec.odds_edges)
    variants = []
    for stem, margin in spec.variants():
        try:
            if stem in errors:
                raise ValueError(errors[stem])
            variants.append(_score(rows[cp], stem, margin, spec, level, pool, runs))
        except Exception as exc:  # a variant that cannot be scored is a failed record
            error = f"{type(exc).__name__}: {exc}" if stem not in errors else errors[stem]
            variants.append(_Variant(stem, margin, cp, dict(mining._NO_BET), {}, error))
    variants += [  # the late board, declared: failed until a late-board projection exists
        _Variant(declared.stack, m, LATE, dict(mining._NO_BET), {}, LATE_REASON)
        for m in spec.margins
    ]
    loo = pd.DataFrame(
        loo_out, columns=["checkpoint", "left_out", "gain", "gain_without", "gain_delta", "n_races"]
    )
    sha = mining._commit()
    extra = {"gain": gains.get(cp, math.nan), "folds": failed.get(cp, [])}
    records = [_rule_record(v, spec, spec_hash, sha, level, extra) for v in variants]
    records += [_ours(r) for r in ensemble._missing_records(declared, missing, spec_hash, sha)]
    ids = mining._append_all(registry, ensemble.noting_jumps(records, n_jumps))
    loo_records = [_ours(r) for r in ensemble._loo_records(loo, present, spec_hash, sha)]
    ids += mining._append_all(registry, ensemble.noting_jumps(loo_records, n_jumps))
    table = pd.DataFrame([_table_row(v) for v in variants])
    counts = {
        "jump races left out": n_jumps,
        f"decision rows at T-{cp}": len(rows[cp]),
        f"races at T-{cp}": int(rows[cp]["race_id"].nunique()),
        "decision rows without a payout rate (never bet)": int(rows[cp][RATE].isna().sum()),
        "failed stack folds": len(extra["folds"]),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{declared.family_id}-{stamp}.md",
        _report(spec, spec_hash, present, missing, levels, variants, loo, counts),
        sources=SOURCES,
    )
    return V3Result(table=table, loo=loo, members=written, report=report, missing=missing)


# --------------------------------------------------------------------------- the records


def _ours(record: RunRecord) -> RunRecord:
    """An `ensemble` record as this family's: JRA-VAN and JRDB its sources (D21)."""
    return dataclasses.replace(record, sources=SOURCES, components=COMPONENTS)


def _record(spec, variant, params, metrics, status, notes, sha) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{spec.stack.ticket}",
        family_id=spec.stack.family_id,
        variant=variant,
        ticket=spec.stack.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=SOURCES,
        fold_scheme=FOLD_SCHEME,
        components=COMPONENTS,
        params=params,
        metrics=tuple(metrics),
        status=status,
        notes=notes or None,
    )


def _rule_record(v: _Variant, spec, spec_hash, sha, level, extra) -> RunRecord:
    s, n = v.summary, int(v.summary["n_bets"])
    metrics = []
    if not v.error:
        metrics.append(FoldMetric(FOLD, "n_bets", float(n), None, None, n))
    if not v.error and n > 0:
        ret = float(s["return_per_100"])
        metrics += [
            FoldMetric(FOLD, "return_per_100", ret, float(s["ci_lo"]), float(s["ci_hi"]), n),
            FoldMetric(FOLD, "n_meetings", float(s["n_meetings"]), None, None, n),
            FoldMetric(FOLD, "n_refunds", float(s["n_refunds"]), None, None, n),
        ]
    if not v.error and v.stem == spec.stack.stack and math.isfinite(extra["gain"]):
        races = int(v.params["races"])
        metrics.append(FoldMetric(FOLD, "log_loss_gain", float(extra["gain"]), None, None, races))
    board = "late" if v.checkpoint == LATE else f"T-{v.checkpoint}"
    params = {
        "rule": "p x O_final >= 1 + margin",
        "policy": v.stem,
        "member": f"{v.stem}-t{spec.decision}",
        "checkpoint": int(v.checkpoint),
        "board": board,
        "margin": float(v.margin),
        "kind": "stack" if v.stem == spec.stack.stack else "comparator",
        "selection": f"predicted_final@T-{spec.decision}",
        "pool": POOL,
        "stake_yen": int(spec.stake_yen),
        "day_cap": None,
        "ci_level": level,
        "variants_searched": len(spec.variants()),
        "spec_hash": spec_hash,
        "protocol": 2,
    } | v.params
    notes = {"error": v.error} if v.error else None
    if not v.error and extra["folds"] and v.stem == spec.stack.stack:
        notes = {"failed_folds": "; ".join(extra["folds"])}
    status = "failed" if v.error else "scored"
    return _record(spec, v.name, params, metrics, status, notes, sha)


def _failed(registry: Registry, spec: V3Spec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    params = {"rule": "run", "spec_hash": spec_hash}
    notes = {"error": error, "run_utc": stamp}
    registry.append(_record(spec, "run", params, (), "failed", notes, mining._commit()))


def _table_row(v: _Variant) -> dict:
    s = v.summary
    return {
        "variant": v.name,
        "policy": v.stem,
        "margin": v.margin,
        "checkpoint": v.checkpoint,
        "status": "failed" if v.error else "scored",
        **{k: s.get(k) for k in ("n_bets", "n_meetings", "return_per_100", "ci_lo", "ci_hi")},
        **{k: s.get(k) for k in ("p_against_cash", "sd_per_100", "bets_needed")},
        **{k: v.params.get(k) for k in ("return_without_top1", "return_without_top5")},
        "error": v.error,
    }


def _label(v: _Variant) -> str:
    board = "late" if v.checkpoint == LATE else f"T-{v.checkpoint}"
    return f"{v.stem}@{board}/margin {v.margin:g}"


def _report(spec, spec_hash, present, missing, levels, variants, loo, counts) -> str:
    fmt, count = mining._fmt, nulls.count_text
    lines = [
        f"# Stack v3: {spec.stack.family_id} (#{TICKET})",
        "",
        f"- spec {spec_hash[:16]}; rule: {RULE}",
        f"- margins {', '.join(f'{m:g}' for m in spec.margins)}; stake {spec.stake_yen} yen flat",
        f"- members stacked: {', '.join(present.members)}; provisional: {present.provisional()}",
        *(f"- missing member {stem}: {reason}" for stem, reason in missing.items()),
        *(f"- {name}: {value}" for name, value in counts.items()),
        f"- late board: {LATE_REASON}",
    ]
    for lv in levels:
        folds = ", ".join(f"{w.test_start} ({w.years:.2f} seasons)" for w in lv.windows)
        lines.append(f"- T-{lv.checkpoint} scored folds: {folds}")
    lines += [
        "",
        f"## The rule on the T-{spec.decision} board (every bet, no race-day cap)",
        "",
        "| variant | status | bets | meetings | return per ¥100 | lo | hi | lo > 100 | "
        "without top 1 | without top 5 | bets for +5% |",
        "|" + "---|" * 11,
    ]
    for v in variants:
        r, s = _table_row(v), v.summary
        clears = "-" if v.error else ("yes" if v.params["lower_bound_clears_100"] else "no")
        lines.append(
            f"| {_label(v)} | {r['status']} | {count(r['n_bets'])} | {count(r['n_meetings'])} | "
            f"{fmt(s['return_per_100'])} | {fmt(s['ci_lo'])} | {fmt(s['ci_hi'])} | {clears} | "
            f"{fmt(r['return_without_top1'])} | {fmt(r['return_without_top5'])} | "
            f"{count(r['bets_needed'])} |"
        )
    scored = [v for v in variants if not v.error]
    lines += nulls.report_lines((_label(v), v.summary, v.params["nulls"]) for v in scored)
    lines += ["", "## Fold stability (return per ¥100 by stack fold)", ""]
    lines += ["| variant | folds with a bet | folds above 100 | min | median | max |"]
    lines += ["|---|---|---|---|---|---|"]
    for v in scored:
        held = [f["return_per_100"] for f in v.params["by_fold"].values() if f["n_bets"]]
        stats = [fmt(float(x)) for x in np.percentile(held, [0, 50, 100])] if held else ["-"] * 3
        above = sum(x > nulls.CASH for x in held)
        lines.append(f"| {_label(v)} | {len(held)} | {above} | {' | '.join(stats)} |")
    lines += [f"- {_label(v)}: {v.error}" for v in variants if v.error]
    lines += ["", f"## Leave one member out at T-{spec.decision} (D16, JRDB first)", ""]
    lines += ["| left out | gain | without | delta | races |", "|---|---|---|---|---|"]
    for r in loo.itertuples(index=False):
        lines.append(
            f"| {r.left_out} | {fmt(r.gain)} | {fmt(r.gain_without)} | {fmt(r.gain_delta)} | "
            f"{int(r.n_races)} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the real inputs


def _measured_rates() -> dict[str, float]:
    """Each pre-reform race's measured Win payout rate (#805's files; none until built)."""
    folder = paths.data_dir() / "features" / COUNTRY / "payout_rates"
    parts = [
        pd.read_parquet(p, columns=["race_id", "pool", RATE]) for p in folder.glob("*.parquet")
    ]
    if not parts:
        return {}
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.loc[(rows["pool"] == POOL).to_numpy() & np.isfinite(rows[RATE].to_numpy(float))]
    return dict(zip(rows["race_id"].astype(str), rows[RATE].astype(float), strict=True))


def with_payout_rate(frame: pd.DataFrame, checkpoints: Sequence[int]) -> pd.DataFrame:
    """`frame` given `payout_rate` in place: on each row at one of `checkpoints` with a finite
    ln_q_proj its race's Win payout rate (`RATE_TEXT`), NaN on every other row (the form
    history's rows without a projected price, never asked of takeout) and for a race without a
    rate."""
    from horsetrack.countries.japan import takeout
    from horsetrack.countries.japan.models.v0.store import read_store_table

    at = np.isin(frame["checkpoint"].to_numpy(), list(checkpoints))
    at &= np.isfinite(frame["ln_q_proj"].to_numpy(dtype=float))
    out = np.full(len(frame), np.nan)
    if at.any():
        races = frame["race_id"].astype(str).to_numpy(dtype=object)
        days = [mining._as_day(v) for v in pd.unique(frame.loc[at, "race_date"])]
        card = read_store_table(
            "races",
            columns=["race_id", "race_class_raw"],
            start=min(days),
            end=max(days),
            touches_price=False,
            source=ensemble.CARD_SOURCE,
        ).to_pandas()
        labels = {
            str(r): v
            for r, v in zip(card["race_id"], card["race_class_raw"], strict=True)
            if isinstance(v, str)
        }
        measured, rates = _measured_rates(), {}
        for race in pd.unique(races[at]):
            try:
                rates[race] = takeout.payout_rate(
                    race, POOL, measured=measured.get(race), race_class_raw=labels.get(race)
                )
            except (takeout.TakeoutUnknown, takeout.RaceConditionsNeeded):
                rates[race] = math.nan
        out[at] = pd.Series(races[at]).map(rates).to_numpy(dtype=float)
    frame[RATE] = out
    return frame


def real_inputs(end: date | None = None) -> tuple[pd.DataFrame, list[Path], V3Spec]:
    """#811's cached mining frame with the card surface, every row kept, the board Win price and
    the payout rate (both NaN on a row without a finite ln_q_proj), the member files of the
    stack's members and comparators, and the default spec."""
    spec = v3_spec()
    frame, _, _ = ensemble._real_inputs(end, v2=True)
    # every row kept, the form history's rows from 1987 without a projected price among them, as
    # v2's stack keeps them: walk_forward builds the fold calendar from the frame's earliest day,
    # so D9's five seasons of member predictions, not the first projected price, set the first
    # scored fold. Under absent "zero" such a row adds nothing to a fit and is never scored.
    frame = with_payout_rate(wc.with_board_odds(frame), spec.stack.checkpoints)
    folder = ensemble._members_dir()
    stems = (*spec.stack.members, *spec.comparators)
    globs = [g for m in stems for g in (f"{m}.parquet", f"{m}-t*.parquet")]
    return frame, sorted({p for g in globs for p in folder.glob(g)}), spec


stack_v3_app = typer.Typer(
    no_args_is_help=True, help="#1160: stack v3 (JRDB and debut members) and its Win rule."
)


@stack_v3_app.command("run")
def run_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
) -> None:
    """Freeze the family, stack v3 walk-forward, export stack_c4_v3, record the rule per policy
    x margin on the T-6 board against both nulls and cash, the missing members, the late board
    and the leave-one-out deltas (private report)."""
    from horsetrack.core.eval.registry import default_registry

    frame, files, spec = real_inputs(date.fromisoformat(end) if end else None)
    result = run(
        files,
        frame=frame,
        spec=spec,
        registry=default_registry(COUNTRY),
        out_dir=paths.reports_dir() / "ensemble",
    )
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    for stem, reason in result.missing.items():
        typer.echo(f"missing {stem}: {reason}")
    typer.echo(f"{len(result.table)} rule records; report {result.report}")
