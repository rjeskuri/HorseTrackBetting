"""The leaderboard backfilled from the Japan registry's legacy families (ticket #451).

The leaderboard is a view: nothing here re-runs a study or appends a record (the owner's answer
7 on #447). These legacy families carry returns in shapes of their own, read by adapters for
``core.eval.leaderboard.rows_from_registry``:

- ``japan-family-l-exotic-pool-choice`` (#81): per variant a rule row (100 x
  ``rule_mean_return``, no CI: the bounds belong to the paired difference) and a comparator row
  '<family>/<variant>/comparator' (100 x ``comparator_mean_return``) with its own pool and
  selection (``_l_comparator_side``), n in races; a failed
  variant is its own unmeasured row; 'L5:calendar_report' is unmeasured, kind 'other'. Pools mix
  within the family, so no payout rate.
- ``japan-coplacer-place-e15`` (#83): one Place row per 'raw[<label>]' metric of a
  'step1:<fields>:raw' variant, with its meeting-clustered one-sided 95% bounds, n in bets; the
  odds-matched variants (a difference from an expectation, not a return) and the failed step2
  and step3 variants are left to the core's unmeasured row.
- ``win5-carryover-v1`` (#135): one WIN5 cell per ``mean_day_value`` carryover bin, a lower
  bound only, n in days; a bin of params['ratio_edges'] with no days is an unmeasured cell.
  Every bin is descriptive (``LeaderboardRow.descriptive``): a share of the pool paid back to
  all bettors, not a return per ¥100 on a ticket, so shown and never ranked
  (``docs/experiments/win5-carryover-japan.md``, "On the leaderboard").
- every #131 exacta family ('japan-131-exacta-*' and the legacy slash 'japan/131-exacta-*'):
  per variant one FORECAST cell from its development ``return_per_100`` (already per ¥100, its
  one-sided 95% bounds as recorded, n in races, segment the variant's last '|' part,
  look-ahead); a variant without one (rho only, an empty cell's markers, B3's mean_return, the
  breakage and log-score runs) is the core's unmeasured row, kind 'cell'.
- ``japan-family-p-selection-v1`` (#88's machinery, run by #462): per rule one Win rule row
  selected at t, 100 x (1 + the walk-forward ``roi_win_dividend``), n in bets, no CI; a stage-1
  record, a failed rule and a dropped variant are its unmeasured rule row.
- every #82 floor, tail and favourite family ('japan-family-l-floor-tail-favourite' and -v2 to
  -v5; #466): per scored L2, L3 or L7 variant (a '<variant>:walk_forward' twin from its pooled
  fold) the paired rule row (stake back for a skipped race), its comparator row
  '<family>/<variant>/comparator' and, for L7 only, the comparator's favourite ticket split by
  the rule's skip, per yen staked: '/skipped' (comparator, segment 'l7_skipped') and '/kept'
  (rule, segment 'l7_kept'), each 100 x its mean with the meeting-clustered one-sided 95% bounds,
  n in races and its meetings. A record without the segment metrics (one written before #466), or
  a segment with no race, is an unmeasured row; the Plus-10 check and a failed variant are the
  core's one unmeasured row.
- every #713 predicted-final family ('japan-713-predicted-final-*', one run per checkpoint): one
  rule row per rule of the run's params['rules'], '<family>/<rule>@T-k', rule the rule id,
  segment 'all', selection the run's ``predicted_final@T-k``; measured from its development
  'return_per_100[<rule>]' (already per ¥100, its one-sided bounds, n in races) and
  'n_meetings[<rule>]', unmeasured (its reason in ``note``) without one.
- every #716 member-filter family ('japan-716-member-filter-*', one run per checkpoint): read as
  #713's, one row per combination of params['rules'] (rule the combination id
  '<rule>|<member>|k<k>', pool the #713 rule's), unmeasured without a qualifying ticket.
- every #808 mining confirmation family ('japan-mining-*-confirmation', one run per run x
  checkpoint x k): one Win row, kind 'member' (the real run) or 'comparator' (its placebo),
  selection ``predicted_final@T-k``, variants_searched the discovery family's count; measured
  from its walk-forward 'return_per_100', unmeasured when failed or without a bet. The discovery
  families are the core's unmeasured rows.
- every #813 gradient-boosting family ('japan-ensemble-gbm-*', one run per variant x run x
  checkpoint x k, with the confirmation records' params): read as a mining confirmation record.
- every #816 plan family ('japan-plans-*', one run per plan variant x checkpoint, placebo twins
  included): one row '<family>/<variant>', kind, rule and note from its params, selection
  ``predicted_final@T-k``, measured from its development 'return_per_100' (n in races) and
  'n_meetings'; a cover + upside variant also gives its gain over upside only as one descriptive
  row '<family>/<variant>/vs-upside-only' (a difference, shown and never ranked). Segment
  'all', or for a #1033 segment family's record its params['segment'] {column: value} as
  'column:value' joined by '&' (as Family P's), on every row of the record.
- every #1045 watch-list family ('japan-watch-confirm-*', one run per variant): one Win row
  '<family>/<variant>', kind, rule text and selection (``predicted_final@T-k``, the decision
  checkpoint) from its params, measured from its walk-forward 'return_per_100' (n in bets) and
  'n_meetings', variants_searched the family's size plus the exploratory reads its spec counts;
  a watch-and-confirm or placebo variant also gives its gain over watch-only as one descriptive
  row '<family>/<variant>/vs-watch-only'. A v1 `placebo` record with still_flagged (T-11 p
  shuffled, the real T-6 ratio read) has its rule texts relabelled with that estimand (#1064).
- every #1068 move-interaction family ('japan-move-interaction-*', one run per variant): its Win
  row as a watch-list record's, and one descriptive row '<family>/<variant>/vs:<against>' per
  entry of params['pairings'] from 'gain_per_100:<against>' (n in races).
- every #1069 absorption-interactions family ('japan-absorption-interactions-*', one run per
  variant): read as a #1045 watch-list record, its pairing row '<family>/<variant>/vs-incumbent'.
- every #1072 board-shape family ('japan-board-shape-*', one run per variant): read as a
  watch-list record (no pairing row).
- every #1073 late-confirm family ('japan-late-confirm-*', one run per variant): read as a #1068
  move-interaction record (its Win row and a '/vs:<against>' row per pairing), the update
  variants' selection ``decision_time`` accepted beside ``predicted_final@T-k``.
- every #1070 late-innovation family ('japan-late-innovation-*', one run per variant): read as a
  #1068 move-interaction record (its Win row and a '/vs:<against>' row per return pairing).
- every #1134 flag-timing family ('japan-flag-timing-*', one run per variant x k): read as a #1068
  move-interaction record at ``decision_time`` (``look_ahead`` at k = 15); a non-playable record's
  Win row (k = 1 too late to place, k = 15 look-ahead; in v2 every flag off T-6, T-3 and T-2) is
  descriptive, its reason in ``note``.
- every #1028 co-placer refinement family ('japan-coplacer-refine-*', one run per variant x
  checkpoint and placebo twin): read as a #816 plan record, selection ``predicted_final@T-k`` or
  the 10am family's ``decision_time``; a variant paired with plain E15 also gives one descriptive
  row '<family>/<variant>/vs-plain-e15'.
- every #1029 same-race hedge family ('japan-hedge-same-race-*', one run per variant x
  checkpoint: hedge, cover, upside and placebo): read as a #816 plan record (n in races, a
  Forecast hedge unmeasured with its note); a record with day metrics also gives one descriptive
  row '<family>/<variant>/<metric>' per day metric (the daily P&L's SD, the max drawdown, the
  worst day, the median and worst intra-day drawdown), its value in yen, never ranked.

Every other legacy family is unmeasured and takes its kind from ``LEGACY_KINDS``; #438's debut and
maiden 'combined:' variants are models, their 'member:' variants members. Withheld rows
(JRDB, JRA-VAN) are marked by the core through ``is_licensed_record``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from datetime import date
from functools import cache, partial

from horsetrack.core import config
from horsetrack.core.eval.leaderboard import (
    KINDS,
    PREDICTED_FINAL_SELECTIONS,
    Adapter,
    LeaderboardRow,
    rows_from_registry,
)
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord

FAMILY_L = "japan-family-l-exotic-pool-choice"
COPLACER = "japan-coplacer-place-e15"
WIN5 = "win5-carryover-v1"
FAMILY_P = "japan-family-p-selection-v1"

# The day the payout rates are read on: the rates in force when the backfill was specified.
RATE_DAY = date(2026, 11, 23)

_DEVELOPMENT = "development"

LEGACY_KINDS: dict[str, str] = {
    **dict.fromkeys(
        (
            "japan-calibrated-market-final-win",
            "japan-crowd-calibration-final-win",
            "japan-tail-beta-final-win",
            "japan-tail-hinge-final-win",
            "japan-beta-clustered-final-win",
            "japan-entropy-gradient-tail-conditioned",
            "japan-c4-meta-final-win",
            "japan-c1-nowcast-final-shares",
            "japan-c1-nowcast-final-shares-trial",
            "japan-c1-nowcast-final-shares-v2",
            "japan-v0-win-residual",
            "japan-board-quality-by-horizon",
            "japan-cross-pool-t2-v1",
            "japan-cross-pool-t2-trial",
        ),
        "model",
    ),
    **dict.fromkeys(
        (
            "japan-c2-rating-final-win",
            "japan-speed-top3-c3",
            "japan-same-day-bias-final-win",
            "japan-track-bias-day-sd",
            "japan-track-bias-null-diagnostic",
            "japan-late-path-jravan-trial",
            "japan-c2-ability-final-win",
            "japan-c2-ability-final-win-v2",
            "japan-speed-top3-c3-timing",
            "japan-debut-maiden-members-v1",
            "japan-debut-maiden-members-v2",
            "japan-c2-lineage-e37-netkeiba",  # #538, E37's lineage members (netkeiba pedigree)
            "japan-c2-lineage-e37-netkeiba-trial",
            "japan-c2-lineage-e37-netkeiba-v2",
            "japan-c2-lineage-e37-netkeiba-v2-trial",
            "japan-c2-lineage-e37-netkeiba-v3",
            "japan-c2-lineage-e37-netkeiba-v3-trial",
        ),
        "member",
    ),
    "exacta-own-impact": "other",
}

# #438's families: a 'combined:<class>' variant fits the six members together, so is a model.
_COMBINED_FAMILIES = ("japan-debut-maiden-members-v1", "japan-debut-maiden-members-v2")

# #131's exacta families, the slash ids of the legacy log and the hyphen ids of PR #280: cells.
_CELL_PREFIXES = ("japan/131-exacta-", "japan-131-exacta-")


def legacy_kind(family_id: str) -> str | None:
    """The kind of an unmeasured row of ``family_id``, or None when no legacy kind is set."""
    if family_id in LEGACY_KINDS:
        return LEGACY_KINDS[family_id]
    if family_id.startswith(_CELL_PREFIXES):
        return "cell"
    return None


@cache
def payout_rate(pool: str) -> float | None:
    """1 - the pool's takeout on ``RATE_DAY``, from the jra source config."""
    takeout = config.load_source("japan", "jra").pools[pool].takeout_on(RATE_DAY)
    return None if takeout is None else 1.0 - takeout


def _scale(value: float | None) -> float | None:
    return None if value is None else 100.0 * value


def _whole(metric: FoldMetric | None) -> int | None:
    """A count metric's value as an int; None when absent or not a whole number."""
    if metric is None or not math.isfinite(metric.value) or not float(metric.value).is_integer():
        return None
    return int(metric.value)


def _development(record: RunRecord) -> dict[str, FoldMetric]:
    return {m.metric: m for m in record.metrics if m.fold == _DEVELOPMENT}


# --------------------------------------------------------------------------- Family L (#81)

_L4_POOLS = {
    "same_bracket_vs_quinellas": "BRACKET_QUINELLA",
    "market_order_trifecta_vs_trio": "TIERCE",
    "market_order_trifecta_vs_box": "TIERCE",
}
# The comparator's own pool, and whether it keeps the rule's selection (#81's avoidance study):
# L1's comparator is the direct pool on every combination of the card's starters and the
# same-bracket comparator the QUINELLAs within the bracket, neither reading a price (card_only);
# the market-order comparators bet the same market order as the rule, so take its selection.
_L4_COMPARATORS = {
    "same_bracket_vs_quinellas": ("QUINELLA", False),
    "market_order_trifecta_vs_trio": ("TRIO", True),
    "market_order_trifecta_vs_box": ("TIERCE", True),
}
_L_SELECTIONS = {
    "final_look_ahead": "look_ahead",
    "board_at_t": "decision_time",
    "card_only": "card_only",
}


def _l_pool(record: RunRecord) -> str | None:
    parts = record.variant.split(":")
    if parts[0] == "L1":
        pool = record.params.get("pool")
        return pool if isinstance(pool, str) and pool.strip() else None
    if parts[0] == "L4" and len(parts) > 1:
        return _L4_POOLS.get(parts[1])
    return None


def _l_comparator_side(record: RunRecord, selection: str) -> tuple[str | None, str]:
    """The comparator's (pool, selection): L1's the rule's pool, card_only; L4's per comparator."""
    parts = record.variant.split(":")
    if parts[0] == "L1":
        return _l_pool(record), "card_only"
    pool, same_selection = _L4_COMPARATORS.get(parts[1] if len(parts) > 1 else "", (None, False))
    return pool, selection if same_selection else "card_only"


def _family_l_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    hypothesis = record.variant.split(":")[0]
    if hypothesis not in ("L1", "L4"):  # L5:calendar_report: no return, the core's 'other' row
        return []
    pool = _l_pool(record)
    selection = _L_SELECTIONS.get(record.variant.rsplit(":", 1)[-1], "unknown")
    base = dict(
        family_id=record.family_id,
        ticket=record.ticket,
        pool=pool,
        segment="all",
        selection=selection,
        sources=tuple(record.sources),
        variants_searched=size,
        status=record.status,
        payout_rate=None,
    )
    option = f"{record.family_id}/{record.variant}"
    found = _development(record)
    rule = found.get("rule_mean_return")
    if rule is None:  # failed (board_at_t) or no return: one unmeasured rule row
        return [LeaderboardRow(option_id=option, kind="rule", rule=record.variant, **base)]
    meetings = found.get("meetings")
    rows = [
        LeaderboardRow(
            option_id=option,
            kind="rule",
            rule=record.variant,
            return_per_100=_scale(rule.value),
            n=rule.n,
            n_unit="races",
            n_meetings=_whole(meetings),
            **base,
        )
    ]
    comparator = found.get("comparator_mean_return")
    if comparator is not None:
        named = record.params.get("comparator")
        comp_pool, comp_selection = _l_comparator_side(record, selection)
        rows.append(
            LeaderboardRow(
                option_id=f"{option}/comparator",
                kind="comparator",
                rule=named if isinstance(named, str) and named else f"always the {comp_pool}",
                return_per_100=_scale(comparator.value),
                n=comparator.n,
                n_unit="races",
                **(base | {"pool": comp_pool, "selection": comp_selection}),
            )
        )
    return rows


# --------------------------------------------------------------------------- co-placer (#83)

_COPLACER_LEVEL = 0.95


def _coplacer_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    parts = record.variant.split(":")
    if len(parts) != 3 or parts[0] != "step1" or parts[2] != "raw":
        return []  # odds-matched, step2, step3: the core's unmeasured row
    fields = parts[1]
    rows = []
    for metric in record.metrics:
        if not (metric.metric.startswith("raw[") and metric.metric.endswith("]")):
            continue
        label = metric.metric[len("raw[") : -1]
        rows.append(
            LeaderboardRow(
                option_id=f"{record.family_id}/{record.variant}[{label}]",
                family_id=record.family_id,
                ticket=record.ticket,
                kind="rule",
                pool="PLACE",
                segment=f"{fields}|{label}",
                rule=f"{record.variant}[{label}]",
                selection="look_ahead",
                sources=tuple(record.sources),
                variants_searched=size,
                status=record.status,
                return_per_100=_scale(metric.value),
                ci_lo=_scale(metric.lo),
                ci_hi=_scale(metric.hi),
                ci_level=_COPLACER_LEVEL,
                n=metric.n,
                n_unit="bets",
                payout_rate=payout_rate("PLACE"),
            )
        )
    return rows


# --------------------------------------------------------------------------- WIN5 (#135)


_WIN5_METRIC = "mean_day_value"


def _win5_folds(record: RunRecord) -> list[str]:
    """The fold of every bin of params['ratio_edges'], named as ``win5_study._metrics`` names
    it ('ratio <lo>..<hi>', the last 'ratio <lo>..inf'); none without a list of edges."""
    edges = record.params.get("ratio_edges")
    if not isinstance(edges, list):
        return []
    his = [f"{hi}" for hi in edges[1:]] + ["inf"]
    return [f"ratio {lo}..{hi}" for lo, hi in zip(edges, his, strict=True)]


def _win5_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """A row per measured bin; a scored run's bins without days are unmeasured cells."""
    measured = {m.fold: m for m in record.metrics if m.metric == _WIN5_METRIC}
    folds = list(measured)
    if record.status != "failed":
        folds += [fold for fold in _win5_folds(record) if fold not in measured]
    level = record.params.get("one_sided_level")
    rows = []
    for fold in folds:
        segment = f"carryover {fold}"
        metric = measured.get(fold)
        figures = {}
        if metric is not None:
            figures = dict(
                return_per_100=_scale(metric.value),
                ci_lo=_scale(metric.lo),
                ci_hi=_scale(metric.hi),
                ci_level=level,
                n=metric.n,
                n_unit="days",
            )
        rows.append(
            LeaderboardRow(
                option_id=f"{record.family_id}/{record.variant}[{segment}]",
                family_id=record.family_id,
                ticket=record.ticket,
                kind="cell",
                pool="WIN5",
                segment=segment,
                rule="every WIN5 combination, pool-level value",
                selection="look_ahead",
                sources=tuple(record.sources),
                variants_searched=size,
                status=record.status,
                payout_rate=payout_rate("WIN5"),
                descriptive=True,
                **figures,
            )
        )
    return rows


# --------------------------------------------------------------------------- exacta (#131)

_EXACTA_POOL = "FORECAST"  # the jra config's key for 馬単 (EXACTA)
_EXACTA_METRIC = "return_per_100"
_EXACTA_LEVEL = 0.95


def _exacta_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """The run's development 'return_per_100' as one FORECAST cell, already per ¥100; none (the
    core's unmeasured row) without one: rho, bootstrap_se, rho_eb, mean_return and markers."""
    metric = _development(record).get(_EXACTA_METRIC)
    if metric is None:
        return []
    return [
        LeaderboardRow(
            option_id=f"{record.family_id}/{record.variant}",
            family_id=record.family_id,
            ticket=record.ticket,
            kind="cell",
            pool=_EXACTA_POOL,
            segment=record.variant.rsplit("|", 1)[-1],
            rule=record.variant,
            selection="look_ahead",  # E1's favourite is the lowest final Win odds
            sources=tuple(record.sources),
            variants_searched=size,
            status=record.status,
            return_per_100=metric.value,
            ci_lo=metric.lo,
            ci_hi=metric.hi,
            ci_level=_EXACTA_LEVEL,
            n=metric.n,
            n_unit="races",
            payout_rate=payout_rate(_EXACTA_POOL),
        )
    ]


# --------------------------------------------------------------------------- Family P (#88, #462)

_P_FOLD = "all_folds"  # studies.selection's fold label of a walk-forward measurement
_P_ROI = "roi_win_dividend"


def _family_p_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """A Family P rule as one Win rule row selected at t: 100 x (1 + its walk-forward
    ``roi_win_dividend``, one unit on each selected bet at the final dividend), n in bets, no CI
    (the omega model's interval is a posterior of the expected return, not of this mean). A
    stage-1 record, a failed rule and a dropped variant are its unmeasured rule row."""
    segment = record.params.get("segment")
    named = isinstance(segment, dict) and segment
    base = dict(
        option_id=f"{record.family_id}/{record.variant}",
        family_id=record.family_id,
        ticket=record.ticket,
        kind="rule",
        pool="WIN",
        segment="&".join(f"{k}:{v}" for k, v in segment.items()) if named else "all",
        rule=record.variant,
        selection="decision_time",
        sources=tuple(record.sources),
        variants_searched=size,
        status=record.status,
        payout_rate=payout_rate("WIN"),
    )
    roi = next((m for m in record.metrics if (m.fold, m.metric) == (_P_FOLD, _P_ROI)), None)
    if roi is None:
        return [LeaderboardRow(**base)]
    return [LeaderboardRow(**base, return_per_100=_scale(1.0 + roi.value), n=roi.n, n_unit="bets")]


# --------------------------------------------------------------------------- predicted final (#713)

_PREDICTED_FINAL_PREFIX = "japan-713-predicted-final-"


def _pool_rate(pool: object) -> float | None:
    try:
        return payout_rate(pool) if isinstance(pool, str) else None
    except KeyError:
        return None


def _predicted_final_rows(
    record: RunRecord, size: int, *, no_bet: str = "no bet on the projected boards"
) -> list[LeaderboardRow]:
    """One rule row per rule the run names (module docstring); none for a malformed run."""
    selection, rules = record.params.get("selection"), record.params.get("rules")
    level = record.params.get("ci_level")
    if selection not in PREDICTED_FINAL_SELECTIONS or not isinstance(rules, Mapping):
        return []
    found = _development(record)
    rows = []
    for rule_id, info in rules.items():
        info = info if isinstance(info, Mapping) else {}
        pool = info.get("pool") if isinstance(info.get("pool"), str) else None
        metric = found.get(f"return_per_100[{rule_id}]")
        ci = metric is not None and metric.lo is not None and metric.hi is not None
        unmeasured = info.get("unmeasured")
        note = None
        if metric is None:
            note = unmeasured if isinstance(unmeasured, str) else no_bet
        rows.append(
            LeaderboardRow(
                option_id=f"{record.family_id}/{rule_id}@{selection.split('@', 1)[1]}",
                family_id=record.family_id,
                ticket=record.ticket,
                kind="rule",
                pool=pool,
                segment="all",
                rule=rule_id,
                selection=selection,
                sources=tuple(record.sources),
                variants_searched=size,
                status=record.status,
                return_per_100=None if metric is None else metric.value,
                ci_lo=metric.lo if ci else None,
                ci_hi=metric.hi if ci else None,
                ci_level=level if ci else None,
                n=None if metric is None else metric.n,
                n_unit=None if metric is None else "races",
                n_meetings=_whole(found.get(f"n_meetings[{rule_id}]")),
                payout_rate=_pool_rate(pool),
                note=note,
            )
        )
    return rows


# #716's member-filter families: one combination of a #713 rule, a member and k per params rule.
_MEMBER_FILTER_PREFIX = "japan-716-member-filter-"
_member_filter_rows = partial(
    _predicted_final_rows, no_bet="no qualifying ticket on the projected boards"
)


# --------------------------------------------------------------------------- mining (#808)

# research/mining.py's confirmation families, one record per (run, checkpoint, k); the discovery
# families ('<family>-discovery', '<family>-placebo-discovery') are left to the core.
_MINING_PREFIX = "japan-mining-"
_MINING_SUFFIX = "-confirmation"
_MINING_FOLD = "walk_forward"
_MINING_KINDS = {"real": "member", "placebo": "comparator"}


def _mining_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """A confirmation record as one Win row: kind 'member' for the real run, 'comparator' for its
    placebo, selection its ``predicted_final@T-k``, variants_searched the discovery family's count
    (params['variants_searched']), measured from its walk-forward 'return_per_100' (per ¥100, the
    meeting bootstrap's one-sided bounds at params['ci_level'], n in bets) and 'n_meetings';
    unmeasured, with the reason in ``note``, for a failed record or a k with no bet. None for a
    malformed record: the core's unmeasured row."""
    params = record.params
    run = params.get("run")
    kind = _MINING_KINDS.get(run) if isinstance(run, str) else None
    selection = params.get("selection")
    if kind is None or selection not in PREDICTED_FINAL_SELECTIONS:
        return []
    searched = params.get("variants_searched")
    if isinstance(searched, bool) or not isinstance(searched, int) or searched < 1:
        searched = size
    found = {m.metric: m for m in record.metrics if m.fold == _MINING_FOLD}
    metric = found.get("return_per_100")
    note = None
    if metric is None:
        error = (record.notes or {}).get("error")
        note = error if record.status == "failed" and error else "no horse at p / q_proj >= k"
    level = params.get("ci_level")
    member, k = params.get("member"), params.get("k")
    rule = f"{member}: Win ¥100 on every horse with p / exp(ln_q_proj) >= {k}"
    return [
        LeaderboardRow(
            option_id=f"{record.family_id}/{record.variant}",
            family_id=record.family_id,
            ticket=record.ticket,
            kind=kind,
            pool="WIN",
            segment="all",
            rule=rule,
            selection=selection,
            sources=tuple(record.sources),
            variants_searched=searched,
            status=record.status,
            return_per_100=None if metric is None else metric.value,
            ci_lo=None if metric is None else metric.lo,
            ci_hi=None if metric is None else metric.hi,
            ci_level=None if metric is None else level,
            n=None if metric is None else metric.n,
            n_unit=None if metric is None else "bets",
            n_meetings=_whole(found.get("n_meetings")),
            payout_rate=payout_rate("WIN"),
            note=note,
        )
    ]


_ENSEMBLE_GBM_PREFIX = "japan-ensemble-gbm-"  # research/ensemble_gbm.py's families (#813)


def _is_mining(family_id: object) -> bool:
    return isinstance(family_id, str) and (
        (family_id.startswith(_MINING_PREFIX) and family_id.endswith(_MINING_SUFFIX))
        or family_id.startswith(_ENSEMBLE_GBM_PREFIX)
    )


# --------------------------------------------------------------------------- plans (#816)

# research/plans_run.py's families, one record per plan variant x checkpoint.
_PLANS_PREFIX = "japan-plans-"
_PAIRING_OPTION = "vs-upside-only"


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _measured(metric: FoldMetric | None, level: object, unit: str = "races") -> dict:
    """A metric's value, bounds (both or none) and n in `unit`, for a row's fields."""
    if metric is None:
        return {}
    ci = metric.lo is not None and metric.hi is not None
    return dict(
        return_per_100=metric.value,
        ci_lo=metric.lo if ci else None,
        ci_hi=metric.hi if ci else None,
        ci_level=level if ci else None,
        n=metric.n,
        n_unit=unit,
    )


def _plans_rows(
    record: RunRecord,
    size: int,
    *,
    selections: tuple[str, ...] = PREDICTED_FINAL_SELECTIONS,
    pairing_option: str = _PAIRING_OPTION,
) -> list[LeaderboardRow]:
    """A plan record as its row, '<family>/<variant>', kind, rule and note from its params,
    measured from its development 'return_per_100' and 'n_meetings', unmeasured (no bet) without
    one; with params['pairing'], the cover + upside gain over upside only as one descriptive row,
    '<family>/<variant>/vs-upside-only' (`pairing_option`), from 'gain_per_100'. None for a
    malformed record or a selection not in `selections`."""
    params = record.params
    selection, kind, rule = params.get("selection"), params.get("kind"), params.get("rule")
    if selection not in selections or kind not in KINDS or not _text(rule):
        return []
    pool = params.get("pool") if _text(params.get("pool")) else None
    note = params.get("note") if _text(params.get("note")) else None

    def unmeasured(why: str) -> str:
        return why if note is None else f"{note}; {why}"

    level = params.get("ci_level")
    found = _development(record)
    option = f"{record.family_id}/{record.variant}"
    segment = params.get("segment")  # #1033: a segment family's race type, {column: value}
    named = isinstance(segment, Mapping) and segment
    common = dict(
        family_id=record.family_id,
        ticket=record.ticket,
        pool=pool,
        segment="&".join(f"{k}:{v}" for k, v in segment.items()) if named else "all",
        selection=selection,
        sources=tuple(record.sources),
        variants_searched=size,
        status=record.status,
    )
    metric = found.get("return_per_100")
    rows = [
        LeaderboardRow(
            option_id=option,
            kind=kind,
            rule=rule,
            n_meetings=_whole(found.get("n_meetings")),
            payout_rate=_pool_rate(pool),
            note=note if metric is not None else unmeasured("no bet"),
            **_measured(metric, level),
            **common,
        )
    ]
    pairing = params.get("pairing")
    if isinstance(pairing, Mapping) and isinstance(pairing.get("rule"), str):
        gain = found.get("gain_per_100")
        rows.append(
            LeaderboardRow(
                option_id=f"{option}/{pairing_option}",
                kind="other",
                rule=pairing["rule"],
                descriptive=True,  # a difference of two returns, not a return: never ranked
                note=note if gain is not None else unmeasured("no paired race"),
                **_measured(gain, level),
                **common,
            )
        )
    return rows


# #1028's co-placer refinement families, one record per variant (x checkpoint) and placebo twin,
# read as plan records: the 10am family's selection is decision_time, a pairing is vs plain E15.
_COPLACER_REFINE_PREFIX = "japan-coplacer-refine-"
_coplacer_refine_rows = partial(
    _plans_rows,
    selections=(*PREDICTED_FINAL_SELECTIONS, "decision_time"),
    pairing_option="vs-plain-e15",
)


# #1029's same-race hedge families, one record per variant x checkpoint, read as plan records;
# a record's day metrics (research/hedge_run.py's day_metrics, yen) as descriptive rows.
_HEDGE_PREFIX = "japan-hedge-same-race-"
_HEDGE_DAY_ROWS = {
    "pnl_sd_yen": "the sample SD of the daily P&L, yen",
    "max_drawdown_yen": "the largest fall of the cumulative daily P&L from its peak, yen",
    "worst_day_yen": "the lowest daily P&L, yen",
    "median_intraday_drawdown_yen": "the median of the days' intra-day drawdowns, yen",
    "worst_intraday_drawdown_yen": "the largest intra-day drawdown, yen",
}


def _hedge_rows(
    record: RunRecord, size: int, *, day_rows: Mapping[str, str] = _HEDGE_DAY_ROWS
) -> list[LeaderboardRow]:
    """A hedge record as its plan row; with an 'n_days' metric, also one descriptive row
    '<family>/<variant>/<metric>' per day metric of `day_rows`, unmeasured where the record has
    none (under two days for the SD, no day for the rest)."""
    rows = _plans_rows(record, size)
    found = _development(record)
    if not rows or "n_days" not in found:
        return rows
    main = rows[0]
    for name, text in day_rows.items():
        metric = found.get(name)
        rows.append(
            LeaderboardRow(
                option_id=f"{main.option_id}/{name}",
                family_id=main.family_id,
                ticket=main.ticket,
                kind="other",
                pool=main.pool,
                segment=main.segment,
                rule=f"{main.rule}: {text}",
                selection=main.selection,
                sources=main.sources,
                variants_searched=main.variants_searched,
                status=main.status,
                return_per_100=None if metric is None else metric.value,
                n=None if metric is None else metric.n,
                n_unit=None if metric is None else "days",
                descriptive=True,  # yen, not a return per ¥100: shown, never ranked
                note="yen at the flat stake" if metric is not None else "no value",
            )
        )
    return rows


# #1030's day-level hedge families (research/hedge_day.py), one record per variant x role (the
# portfolio a rule, the upside alone and E15 alone comparators), read as hedge records with the
# daily P&L SD and the max drawdown over the portfolio's days as descriptive rows.
_HEDGE_DAY_PREFIX = "japan-hedge-day-"
_hedge_day_rows = partial(
    _hedge_rows,
    day_rows={name: _HEDGE_DAY_ROWS[name] for name in ("pnl_sd_yen", "max_drawdown_yen")},
)


# --------------------------------------------------------------------------- watch list (#1045)

# research/watch_confirm.py's families, one record per variant.
_WATCH_CONFIRM_PREFIX = "japan-watch-confirm-"
_BOARD_SHAPE_PREFIX = "japan-board-shape-"  # research/board_shape.py (#1072), the same records
_WATCH_CONFIRM_FOLD = "walk_forward"
_WATCH_PAIRING_OPTION = "vs-watch-only"
# #1069: research/absorption_interactions.py's families, in #1045's record format, each candidate
# paired with the incumbent (#1045's frozen watch-confirm) rather than with watch-only.
_ABSORPTION_INTERACTIONS_PREFIX = "japan-absorption-interactions-"
_INCUMBENT_PAIRING_OPTION = "vs-incumbent"
# #1064: v1's `placebo` shuffled only the T-11 p, so its still-flagged variants select on the real
# model's T-6 ratio. Their rows keep their figures and are relabelled at read time (the registry is
# append-only); the m > c-only placebo rows read only the crowd's move at T-6 and stay nulls.
_V1_STILL_ESTIMAND = (
    "estimand: randomised T-11 watch, then the real T-6 selection (#1064; not a null): "
)


def _watch_relabel(record: RunRecord, text: str) -> str:
    """`text` (a row's rule) with the v1 still-flagged placebo's estimand named first."""
    params = record.params
    if params.get("rule") == "placebo" and params.get("still_flagged") is True:
        return _V1_STILL_ESTIMAND + text
    return text


def _watch_confirm_rows(
    record: RunRecord, size: int, *, selections: tuple[str, ...] = PREDICTED_FINAL_SELECTIONS
) -> list[LeaderboardRow]:
    """A watch-and-confirm record as its Win row '<family>/<variant>': kind, rule text
    (params['description']), pool and selection from its params, measured from its walk-forward
    'return_per_100' (n in bets) and 'n_meetings', unmeasured (no bet, or the error) without one;
    variants_searched the family's size plus params['exploratory_variants'], the reads before the
    freeze. With params['pairing'], the gain over watch-only on the races the watch bet as one
    descriptive row '<family>/<variant>/vs-watch-only' from 'gain_per_100' (n in races). None
    for a malformed record: the core's unmeasured row."""
    params = record.params
    selection, kind, rule = params.get("selection"), params.get("kind"), params.get("description")
    explored = params.get("exploratory_variants")
    if selection not in selections or kind not in KINDS or not _text(rule):
        return []
    if isinstance(explored, bool) or not isinstance(explored, int) or explored < 0:
        return []
    pool = params.get("pool") if _text(params.get("pool")) else None
    found = {m.metric: m for m in record.metrics if m.fold == _WATCH_CONFIRM_FOLD}
    metric, level = found.get("return_per_100"), params.get("ci_level")
    error = (record.notes or {}).get("error")
    option = f"{record.family_id}/{record.variant}"
    common = dict(
        family_id=record.family_id,
        ticket=record.ticket,
        pool=pool,
        segment="all",
        selection=selection,
        sources=tuple(record.sources),
        variants_searched=size + explored,
        status=record.status,
    )
    rows = [
        LeaderboardRow(
            option_id=option,
            kind=kind,
            rule=_watch_relabel(record, rule),
            n_meetings=_whole(found.get("n_meetings")),
            payout_rate=_pool_rate(pool),
            note=None if metric is not None else (error if _text(error) else "no bet"),
            **_measured(metric, level, unit="bets"),
            **common,
        )
    ]
    pairing = params.get("pairing")
    if isinstance(pairing, Mapping) and _text(pairing.get("rule")):
        gain = found.get("gain_per_100")
        incumbent = record.family_id.startswith(_ABSORPTION_INTERACTIONS_PREFIX)
        suffix = _INCUMBENT_PAIRING_OPTION if incumbent else _WATCH_PAIRING_OPTION
        rows.append(
            LeaderboardRow(
                option_id=f"{option}/{suffix}",
                kind="other",
                rule=_watch_relabel(record, pairing["rule"]),
                descriptive=True,  # a difference of two returns, not a return: never ranked
                note=None if gain is not None else "no paired race",
                **_measured(gain, level),
                **common,
            )
        )
    return rows


# research/move_interaction.py's families (#1068), one record per variant.
_MOVE_INTERACTION_PREFIX = "japan-move-interaction-"
# the main row's measured fields, cleared on a pairing row before its own are set
_MEASURED_FIELDS = ("return_per_100", "ci_lo", "ci_hi", "ci_level", "se_per_100", "n", "n_unit")


def _move_interaction_rows(
    record: RunRecord, size: int, *, selections: tuple[str, ...] = PREDICTED_FINAL_SELECTIONS
) -> list[LeaderboardRow]:
    """A move-interaction record's Win row (``_watch_confirm_rows``) and one descriptive row
    '<family>/<variant>/vs:<against>' per params['pairings'] entry, its gain over that record on
    the races both are scored on ('gain_per_100:<against>', n in races); none without the Win
    row: the core's unmeasured row."""
    rows = _watch_confirm_rows(record, size, selections=selections)
    if not rows:
        return []
    main, level = rows[0], record.params.get("ci_level")
    found = {m.metric: m for m in record.metrics if m.fold == _WATCH_CONFIRM_FOLD}
    for pairing in record.params.get("pairings") or ():
        if not isinstance(pairing, Mapping) or not _text(pairing.get("against")):
            continue
        against, rule = pairing["against"], pairing.get("rule")
        gain = found.get(f"gain_per_100:{against}")
        rows.append(
            dataclasses.replace(
                main,
                option_id=f"{main.option_id}/vs:{against}",
                kind="other",
                rule=rule if _text(rule) else f"{record.variant} less {against}",
                descriptive=True,  # a difference of two returns, not a return: never ranked
                n_meetings=None,
                payout_rate=None,
                note=None if gain is not None else "no paired race",
                **(dict.fromkeys(_MEASURED_FIELDS) | _measured(gain, level)),
            )
        )
    return rows


# research/late_confirm.py's families (#1073), one record per variant in the move-interaction
# format: the incumbent at predicted_final@T-6, every update variant at decision_time (the board at
# post - k beside the T-6 projection).
_LATE_CONFIRM_PREFIX = "japan-late-confirm-"
_late_confirm_rows = partial(
    _move_interaction_rows, selections=(*PREDICTED_FINAL_SELECTIONS, "decision_time")
)
# research/late_innovation.py's families (#1070), one record per variant in the move-interaction
# format at predicted_final@T-6 (#1050's projection the offset).
_LATE_INNOVATION_PREFIX = "japan-late-innovation-"
# research/flag_timing.py's and flag_timing_v2.py's families (#1134), one record per variant in
# the move-interaction format at decision_time (look_ahead at k = 15); a record with
# params['playable'] False (v1: k = 1, k = 15; v2: every flag off the playable T-6, T-3 and T-2) is
# shown and never ranked, its params['not_playable'] the row's note.
_FLAG_TIMING_PREFIX = "japan-flag-timing-"


def _flag_timing_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """A flag-timing record's Win row and its '/vs:<against>' rows (``_move_interaction_rows``);
    a non-playable record's Win row descriptive, saying why in its note."""
    rows = _move_interaction_rows(
        record, size, selections=(*PREDICTED_FINAL_SELECTIONS, "decision_time", "look_ahead")
    )
    if not rows or record.params.get("playable") is not False:
        return rows
    why = record.params.get("not_playable")
    why = why if _text(why) else "not playable"
    main = rows[0]
    note = why if main.note is None else f"{why}; {main.note}"
    return [dataclasses.replace(main, descriptive=True, note=note), *rows[1:]]


# --------------------------------------------------------------------------- Family L, #82 (#466)

_FLOOR_TAIL_FAVOURITE_PREFIX = "japan-family-l-floor-tail-favourite"  # #82's v1..v5
_FORWARD_SUFFIX = ":walk_forward"
_FORWARD_FOLD = "walk_forward:test_windows"  # a twin's pooled metrics (studies.avoidance_price)
_FLOOR_LEVEL = 0.95  # D7's one-sided level
_FLOOR_SELECTIONS = {"final_look_ahead": "look_ahead", "board_at_t": "decision_time"}
_PREDATES = (
    "the record predates the skipped and kept metrics (#466); a re-run of the study measures it"
)


def _floor_row(record: RunRecord, size: int, *, segment: str = "all", **fields) -> LeaderboardRow:
    """A row of one L2, L3 or L7 variant: `mean` (a mean return per yen, x100 with its bounds and
    n) and `meetings` (a count metric), unmeasured without a mean."""
    mean = fields.pop("mean", None)
    meetings = fields.pop("meetings", None)
    pool = record.params.get("pool")
    pool = pool if isinstance(pool, str) and pool.strip() else None
    figures = {}
    if mean is not None:
        figures = dict(
            return_per_100=_scale(mean.value),
            ci_lo=_scale(mean.lo),
            ci_hi=_scale(mean.hi),
            ci_level=_FLOOR_LEVEL if mean.lo is not None or mean.hi is not None else None,
            n=mean.n,
            n_unit="races",
        )
    variant = record.variant.removesuffix(_FORWARD_SUFFIX)
    selection = next((v for k, v in _FLOOR_SELECTIONS.items() if k in variant), "unknown")
    return LeaderboardRow(
        family_id=record.family_id,
        ticket=record.ticket,
        pool=pool,
        segment=segment,
        selection=selection,
        sources=tuple(record.sources),
        variants_searched=size,
        status=record.status,
        n_meetings=_whole(meetings),
        payout_rate=_pool_rate(pool),
        **figures,
        **fields,
    )


def _floor_tail_favourite_rows(record: RunRecord, size: int) -> list[LeaderboardRow]:
    """#82's L2, L3 and L7 variants (module docstring): the paired rule row (stake back for a
    race the rule skips or bets nothing in) and its comparator row, and for an L7 variant the
    comparator's favourite ticket(s) split by the rule's skip, per yen staked: the skipped
    segment (a comparator row, 'l7_skipped') and the kept one (a rule row, 'l7_kept'), so the
    ranking compares bets and not abstention. A twin ('<variant>:walk_forward') is read from its
    pooled fold. None for a failed variant, the Plus-10 check or a variant of no known rule: the
    core's unmeasured row."""
    fold = _FORWARD_FOLD if record.variant.endswith(_FORWARD_SUFFIX) else _DEVELOPMENT
    found = {m.metric: m for m in record.metrics if m.fold == fold}
    rule, comparator = found.get("rule_mean_return"), found.get("comparator_mean_return")
    hypothesis = record.variant.split(":")[0]
    if hypothesis not in ("L2", "L3", "L7") or rule is None or comparator is None:
        return []
    option = f"{record.family_id}/{record.variant}"
    named = record.params.get("comparator")
    rows = [
        _floor_row(
            record,
            size,
            option_id=option,
            kind="rule",
            rule=record.variant,
            mean=rule,
            meetings=found.get("meetings"),
        ),
        _floor_row(
            record,
            size,
            option_id=f"{option}/comparator",
            kind="comparator",
            rule=named
            if isinstance(named, str) and named
            else "the comparator's tickets in every race",
            mean=comparator,
            meetings=found.get("meetings"),
        ),
    ]
    if hypothesis != "L7":
        return rows
    for side, kind, what in (
        ("skipped", "comparator", "skips"),
        ("kept", "rule", "keeps"),
    ):
        mean, meetings = found.get(f"{side}_mean_return"), found.get(f"{side}_meetings")
        note = None
        if mean is None:
            note = _PREDATES if meetings is None else f"no race the rule {what}"
        rows.append(
            _floor_row(
                record,
                size,
                option_id=f"{option}/{side}",
                kind=kind,
                rule=f"{record.variant}, the favourite ticket(s) in the races the rule {what}, "
                "per yen staked",
                segment=f"l7_{side}",
                mean=mean,
                meetings=meetings,
                note=note,
            )
        )
    return rows


LEGACY_ADAPTERS: Mapping[str, Adapter] = {
    FAMILY_L: _family_l_rows,
    COPLACER: _coplacer_rows,
    WIN5: _win5_rows,
    FAMILY_P: _family_p_rows,
}


class _Adapters(Mapping):
    """``LEGACY_ADAPTERS``, ``_exacta_rows`` for every #131 exacta family,
    ``_floor_tail_favourite_rows`` for every #82 family, ``_predicted_final_rows`` for every
    #713 family, ``_mining_rows`` for every #808 confirmation family and #813
    gradient-boosting family, ``_plans_rows`` for every #816 plan family,
    ``_watch_confirm_rows`` for every #1045 watch-list and #1069 absorption-interactions
    family, ``_coplacer_refine_rows`` for every #1028 co-placer refinement family,
    ``_hedge_rows`` for every #1029 same-race hedge family and ``_hedge_day_rows`` for every
    #1030 day-level hedge family, each by its prefix."""

    def __getitem__(self, family_id: str) -> Adapter:
        if family_id in LEGACY_ADAPTERS:
            return LEGACY_ADAPTERS[family_id]
        if isinstance(family_id, str) and family_id.startswith(_CELL_PREFIXES):
            return _exacta_rows
        if isinstance(family_id, str) and family_id.startswith(_FLOOR_TAIL_FAVOURITE_PREFIX):
            return _floor_tail_favourite_rows
        if isinstance(family_id, str) and family_id.startswith(_PREDICTED_FINAL_PREFIX):
            return _predicted_final_rows
        if isinstance(family_id, str) and family_id.startswith(_MEMBER_FILTER_PREFIX):
            return _member_filter_rows
        if _is_mining(family_id):
            return _mining_rows
        if isinstance(family_id, str) and family_id.startswith(_PLANS_PREFIX):
            return _plans_rows
        if isinstance(family_id, str) and family_id.startswith(
            (_WATCH_CONFIRM_PREFIX, _ABSORPTION_INTERACTIONS_PREFIX, _BOARD_SHAPE_PREFIX)
        ):
            return _watch_confirm_rows
        if isinstance(family_id, str) and family_id.startswith(
            (_MOVE_INTERACTION_PREFIX, _LATE_INNOVATION_PREFIX)
        ):
            return _move_interaction_rows
        if isinstance(family_id, str) and family_id.startswith(_LATE_CONFIRM_PREFIX):
            return _late_confirm_rows
        if isinstance(family_id, str) and family_id.startswith(_FLAG_TIMING_PREFIX):
            return _flag_timing_rows
        if isinstance(family_id, str) and family_id.startswith(_COPLACER_REFINE_PREFIX):
            return _coplacer_refine_rows
        if isinstance(family_id, str) and family_id.startswith(_HEDGE_PREFIX):
            return _hedge_rows
        if isinstance(family_id, str) and family_id.startswith(_HEDGE_DAY_PREFIX):
            return _hedge_day_rows
        raise KeyError(family_id)

    def __iter__(self):
        return iter(LEGACY_ADAPTERS)

    def __len__(self) -> int:
        return len(LEGACY_ADAPTERS)


# --------------------------------------------------------------------------- the rows


def _dedupe_comparators(rows: list[LeaderboardRow]) -> list[LeaderboardRow]:
    """Family L's comparators once per (rule, pool, selection, value, n), the first in append
    order kept: the L1 thresholds of one pool share one comparator."""
    seen: set[tuple] = set()
    kept = []
    for row in rows:
        if row.family_id == FAMILY_L and row.kind == "comparator":
            key = (row.rule, row.pool, row.selection, row.return_per_100, row.n)
            if key in seen:
                continue
            seen.add(key)
        kept.append(row)
    return kept


def _with_kind(row: LeaderboardRow) -> LeaderboardRow:
    kind = None if row.measured else legacy_kind(row.family_id)
    if kind == "member" and row.family_id in _COMBINED_FAMILIES:
        if row.option_id.startswith(f"{row.family_id}/combined:"):
            kind = "model"  # the six members fitted together
    return row if kind is None or kind == row.kind else dataclasses.replace(row, kind=kind)


def legacy_rows(registry: Registry) -> list[LeaderboardRow]:
    """``rows_from_registry`` with ``LEGACY_ADAPTERS`` and the exacta adapter for every #131
    family, Family L's comparators deduplicated and each unmeasured row of a legacy family given
    its ``LEGACY_KINDS`` kind ('model' for a debut and maiden 'combined:' variant); a measured
    row keeps its kind. Reads the registry, never writes it."""
    rows = rows_from_registry(registry, adapters=_Adapters())
    return [_with_kind(row) for row in _dedupe_comparators(rows)]
