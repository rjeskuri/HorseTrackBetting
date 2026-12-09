"""One leaderboard of every option, shrunk within its pool, ranked, written twice (#449).

A row is one option the project has measured or will measure (a rule, a comparator, a cell, a
model, a member) in a pool and a segment: its expected return per ¥100 staked at the final price,
the CI beside it (each bound one-sided at ``ci_level``, D7 style) and the number of variants its
family searched. Nothing is dropped: an option with no measured return (a failed or pending run)
is a row too, and ranks after every measured row, unranked. A descriptive row (``descriptive``,
#451) is a measurement that is not a return per ¥100 staked on a ticket, such as WIN5's pool-level
day value: it takes no part in its pool's shrinkage and gets no rank, and the Markdown texts show
it with its value and bounds in its own section, "Descriptive, not ranked", after the ranked
table and never in it.

Shrinkage (``shrink``). Within each pool, over the k rows with a return ``x_i`` and a standard
error ``se_i`` (given, or recovered from the one-sided bounds by ``LeaderboardRow.se``),
DerSimonian-Laird:

    w_i = 1 / se_i^2,  x_bar = sum(w_i x_i) / sum(w_i),  Q = sum(w_i (x_i - x_bar)^2),
    C = sum(w_i) - sum(w_i^2) / sum(w_i),  tau^2 = max(0, (Q - (k - 1)) / C),
    mu = sum(x_i / (se_i^2 + tau^2)) / sum(1 / (se_i^2 + tau^2)),
    shrunk_i = mu + tau^2 / (tau^2 + se_i^2) * (x_i - mu).

C is evaluated as 2 sum_{i<j} w_i w_j / sum(w) and Q around the pool's most precise row: the same
quantities, free of the cancellation that zeroes C as written when one se is far below the rest.

When tau^2 is 0 (Q <= k - 1) every row of the pool shrinks to mu exactly, so the shrunk value
cannot order them: ``rank`` breaks that tie by the one-sided lower bound, and both texts report
each pool's k, Q and tau^2 on a line of their own (``pool_heterogeneity``), saying "complete
pooling" where tau^2 is 0. The public line is computed from the public rows alone.

A pool of one keeps its raw return. A row without a pool or a positive se gets no shrunk value. A
descriptive row gets no shrunk value and is left out of its pool. ``shrink`` also sets each
shrunk value's one-sided lower bound, ``shrunk_lo_per_100``, from Morris's variance of it.

The ranking gate (#1161). ``rank`` ranks a measured, non-descriptive row only with a positive se
and at least ``MIN_BETS`` bets or ``MIN_MEETINGS`` meetings (a row without a pool ranks on its
raw return); every other row is listed, unranked, with its reason (``unranked_reason``). Each
family carries ``family_spa_p``, its selection-adjusted SPA p against break-even
(``snooping.spa_vs_break_even``), read from the registry and shown per family in both texts.

Rows of one pool overlap: a segment's bets are also bets of the pool's 'all' row, and the variants
of a family share races. DerSimonian-Laird assumes independent estimates, so here tau^2 is a
ranking device that pulls noisy rows toward their pool, not inference: no CI, test or claim is
built on it.

The target is the pool's own mean, not its payout rate. Flat boxes of exotic pools return far
below the payout rate because longshots are overbet (the ledger's #81 rows), so shrinking toward
the payout rate would lift exactly the rows the market prices worst.

Withholding (D21). A row is withheld when it is marked licensed or its sources name JRDB or
JRA-VAN in any spelling (``core.eval.reports.is_withheld``). ``public_view`` drops withheld rows
and reshrinks the rest over themselves alone, so no public shrunk value or rank depends on a
licensed row; the public text lists withheld rows by option id and family only. Its variants
total still counts withheld families, by the ticket's decision (#449, Context): it adds each
family's variants searched over every family, so a public-only total would understate the search
the multiple-testing count exists to disclose. The private
writer passes every row's sources to ``write_report`` and itself refuses a path inside the
repository when any row is withheld, so a row marked licensed under a public source name is
refused too.

Outcome-conditional rows (#1336). A row of a run whose existence depends on a licensed outcome
(``registry.is_outcome_conditional``) is marked ``outcome_conditional``. The public text and
``public_view`` are built as if those runs had never been appended (``without_conditional``): no
such row appears, not even in the withheld list, and every count (each row's variants searched,
carried as ``public_variants_searched`` where it differs, the family lines, the variants total,
the pools' k) and every shrunk value and SPA p is computed without them. The private text lists
and counts them like any other row.

Capacity (#491). A row may name its stake-capacity cell beside its pool (``class_group``,
``odds_band``) and carry that cell's capacity, ``capacity``: (edge, quantile, stake in yen)
triples, the stake at which our own money eats the study's share of that edge (+inf where it
never does), or a ``capacity_note`` saying why it carries none. A country's builder fills them
(Japan: ``leaderboard_build.with_capacity``, from #432's depth table). The private text shows the
median stake at each edge in the Capacity column; the public text shows ``withheld (D21)`` there
for every row that carries one, since the figures come from a licensed source, and the row's
note otherwise. The capacity withholds no row. In the JSON an infinite stake is the string
"inf" (``allow_nan=False``).

From the registry (``rows_from_registry``, #450). The run registry is the leaderboard's source:
every non-holdout run gives measured rows from the convention of ``docs/specs/leaderboard.md``,
an adapter's rows, or one unmeasured row, failures included; each option's latest row in append
order is its row.

Generic, with no country input, like ``segment_roi`` and ``snooping``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import norm

from horsetrack.core import env
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    is_licensed_record,
    is_outcome_conditional,
    variant_count,
)
from horsetrack.core.eval.reports import (
    LicensedOutputInRepo,
    is_inside,
    is_withheld,
    write_report,
)

KINDS = ("rule", "comparator", "cell", "model", "member", "other")
SELECTIONS = ("decision_time", "card_only", "look_ahead", "unknown")
# #713: the rule read on the nowcast's projection of the final board from the board at post - k,
# placeable at T-k (not look-ahead) and not the plain board at T-k either; exactly these labels.
# #792: T-11 and T-6, the history boards' checkpoints (owner decision 3a, 2026-11-29); #713's
# T-10, T-5 and T-2 stay accepted because their rows are on the record.
PREDICTED_FINAL_SELECTIONS = (
    "predicted_final@T-11",
    "predicted_final@T-10",
    "predicted_final@T-6",
    "predicted_final@T-5",
    "predicted_final@T-2",
)
ACCEPTED_SELECTIONS = (*SELECTIONS, *PREDICTED_FINAL_SELECTIONS)
N_UNITS = ("bets", "races", "days")

# #1161 (owner, 2026-12-05: "get rid of 1 bets on the leaderboard"): a measured row ranks only
# with a positive se and at least ``MIN_BETS`` bets (n in bets or races) or ``MIN_MEETINGS``
# meetings; every other row is listed unranked with one of these reasons.
MIN_BETS = 1000
MIN_MEETINGS = 100
UNRANKED_UNMEASURED = "no measured return"
UNRANKED_NO_SE = "no standard error"
UNRANKED_UNDER_MINIMUM = "under the minimum size"
UNRANKED_DESCRIPTIVE = "descriptive: not a return per ¥100 staked"
_BET_UNITS = ("bets", "races")  # every race measured holds a bet

_WRITER = "horsetrack.core.eval.leaderboard"
_NONE = "—"
_WITHHELD = "withheld (D21)"  # a capacity figure in the public text (D21)
_INF = "inf"  # an infinite capacity stake in the JSON
_FLOATS = (
    "return_per_100",
    "ci_lo",
    "ci_hi",
    "ci_level",
    "se_per_100",
    "payout_rate",
    "shrunk_per_100",
    "shrunk_lo_per_100",
)


class RowRefused(ValueError):
    """A leaderboard row (or a set of rows) is malformed."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class LeaderboardRow:
    option_id: str
    family_id: str
    ticket: int | None
    kind: str
    pool: str | None
    segment: str
    rule: str
    selection: str
    sources: tuple[str, ...]
    variants_searched: int
    status: str
    return_per_100: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    ci_level: float | None = None
    se_per_100: float | None = None
    n: int | None = None
    n_unit: str | None = None
    n_meetings: int | None = None
    payout_rate: float | None = None
    shrunk_per_100: float | None = None
    licensed: bool = False
    note: str | None = None
    descriptive: bool = False
    class_group: str | None = None
    odds_band: str | None = None
    capacity: tuple[tuple[float, float, float], ...] = ()
    capacity_note: str | None = None
    shrunk_lo_per_100: float | None = None
    family_spa_p: float | None = None
    protocol: int | None = None
    outcome_conditional: bool = False
    public_variants_searched: int | None = None

    def __post_init__(self) -> None:
        problem = self._problem()
        if problem is not None:
            raise RowRefused(f"leaderboard row {self.option_id!r}: {problem}")

    def _problem(self) -> str | None:
        if not _is_text(self.option_id):
            return "option_id must be a non-blank string"
        if not _is_text(self.family_id):
            return "family_id must be a non-blank string"
        if self.ticket is not None and not _is_int(self.ticket):
            return f"ticket must be an int or None, got {self.ticket!r}"
        if self.kind not in KINDS:
            return f"kind {self.kind!r} is not one of {KINDS}"
        if self.pool is not None and not _is_text(self.pool):
            return "pool must be a non-blank string or None"
        for name in ("segment", "rule", "status"):
            if not isinstance(getattr(self, name), str):
                return f"{name} must be a string"
        if self.selection not in ACCEPTED_SELECTIONS:
            return f"selection {self.selection!r} is not one of {ACCEPTED_SELECTIONS}"
        if not isinstance(self.sources, tuple) or not all(isinstance(s, str) for s in self.sources):
            return f"sources must be a tuple of source names, got {self.sources!r}"
        if not _is_int(self.variants_searched) or self.variants_searched < 1:
            return f"variants_searched must be an int of at least 1, got {self.variants_searched!r}"
        for name in _FLOATS:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"{name} must be a number or None, got {value!r}"
            if not math.isfinite(value):
                return f"{name} must be finite, got {value!r}"
        if self.ci_lo is not None and self.ci_hi is not None and self.ci_lo > self.ci_hi:
            return f"ci_lo {self.ci_lo} is above ci_hi {self.ci_hi}"
        if self.ci_level is not None and not 0.5 < self.ci_level < 1:
            return f"ci_level must lie strictly between 0.5 and 1, got {self.ci_level}"
        if self.se_per_100 is not None and self.se_per_100 < 0:
            return f"se_per_100 must not be negative, got {self.se_per_100}"
        for name in ("n", "n_meetings"):
            value = getattr(self, name)
            if value is not None and (not _is_int(value) or value < 0):
                return f"{name} must be a non-negative int or None, got {value!r}"
        if self.n_unit is not None and self.n_unit not in N_UNITS:
            return f"n_unit {self.n_unit!r} is not one of {N_UNITS}"
        if not isinstance(self.licensed, bool):
            return f"licensed must be a bool, got {self.licensed!r}"
        if self.note is not None and not isinstance(self.note, str):
            return "note must be a string or None"
        if not isinstance(self.descriptive, bool):
            return f"descriptive must be a bool, got {self.descriptive!r}"
        for name in ("class_group", "odds_band"):
            value = getattr(self, name)
            if value is not None and not _is_text(value):
                return f"{name} must be a non-blank string or None, got {value!r}"
        if self.capacity_note is not None and not isinstance(self.capacity_note, str):
            return "capacity_note must be a string or None"
        p = self.family_spa_p
        if p is not None and not (_finite_number(p) and 0 <= p <= 1):
            return f"family_spa_p must be a number in [0, 1] or None, got {p!r}"
        if self.protocol is not None and not (_is_int(self.protocol) and self.protocol >= 1):
            return f"protocol must be an int of at least 1 or None, got {self.protocol!r}"
        if not isinstance(self.outcome_conditional, bool):
            return f"outcome_conditional must be a bool, got {self.outcome_conditional!r}"
        shown = self.public_variants_searched
        if shown is not None and not (_is_int(shown) and shown >= 1):
            return f"public_variants_searched must be an int of at least 1 or None, got {shown!r}"
        return _capacity_problem(self.capacity)

    @property
    def withheld(self) -> bool:
        """Marked licensed, or built on a withheld source in any spelling (D21)."""
        return self.licensed or is_withheld(self.sources)

    @property
    def measured(self) -> bool:
        return self.return_per_100 is not None

    def capacity_at(self, edge: float, quantile: float = 0.5) -> float | None:
        """The capacity stake in yen at ``edge`` and ``quantile`` (matched as floats), or None
        when the row carries none there."""
        for e, q, stake in self.capacity:
            if math.isclose(e, edge, abs_tol=1e-12) and math.isclose(q, quantile, abs_tol=1e-12):
                return stake
        return None

    def se(self) -> float | None:
        """se_per_100; else from both one-sided bounds; else from one bound and the return."""
        if self.se_per_100 is not None:
            return self.se_per_100
        if self.ci_level is None:
            return None
        z = float(norm.ppf(self.ci_level))
        if self.ci_lo is not None and self.ci_hi is not None:
            return (self.ci_hi - self.ci_lo) / (2 * z)
        bound = self.ci_lo if self.ci_lo is not None else self.ci_hi
        if bound is None or self.return_per_100 is None:
            return None
        return abs(self.return_per_100 - bound) / z


def _capacity_problem(capacity: object) -> str | None:
    if not isinstance(capacity, tuple):
        return f"capacity must be a tuple of (edge, quantile, stake), got {capacity!r}"
    for entry in capacity:
        if not (isinstance(entry, tuple) and len(entry) == 3):
            return f"a capacity entry must be (edge, quantile, stake), got {entry!r}"
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in entry):
            return f"a capacity entry must hold numbers, got {entry!r}"
        edge, quantile, stake = entry
        if not (math.isfinite(edge) and edge > 0):
            return f"a capacity edge must be a positive finite number, got {edge!r}"
        if not (math.isfinite(quantile) and 0 <= quantile <= 1):
            return f"a capacity quantile must lie in [0, 1], got {quantile!r}"
        if math.isnan(stake) or stake < 0:
            return f"a capacity stake must be a non-negative number or inf, got {stake!r}"
    return None


@dataclass(frozen=True)
class RankedRow:
    rank: int | None
    row: LeaderboardRow
    unranked_reason: str | None = None


@dataclass(frozen=True)
class PoolFit:
    """One pool's DerSimonian-Laird fit: its k rows, Cochran's Q, tau^2 and the pooled mean mu at
    that tau^2. A pool of one has Q 0, tau^2 0 and mu its own return."""

    k: int
    q: float
    tau2: float
    mu: float


def _dersimonian_laird(
    xs: list[float], variances: list[float]
) -> tuple[PoolFit, list[float], list[float]]:
    """The pool's fit, each row's shrunk value and that value's variance (Morris):
    se^2 (1 - B) + B^2 var(mu), B = se^2 / (se^2 + tau^2), var(mu) = 1 / sum(1 / (se^2 + tau^2)).
    A pool of one keeps its own return and se^2."""
    k = len(xs)
    if k == 1:
        return PoolFit(1, 0.0, 0.0, xs[0]), list(xs), list(variances)
    w = [1.0 / v for v in variances]
    sw = sum(w)
    # The Context's formulas, arranged so that a pool mixing a near-exact row with ordinary ones
    # (se 1e-8 beside se 5: weights 1e16 beside 0.04) loses nothing to cancellation.
    # x_bar is taken relative to the most precise row p: x_bar - x_p = sum(w_i (x_i - x_p)) / sum(w)
    # holds no huge term, so Q's term for p, w_p (x_p - x_bar)^2, is not an ulp of x_bar squared
    # and multiplied by 1e16.
    p = max(range(k), key=w.__getitem__)
    d = [xi - xs[p] for xi in xs]
    shift = sum(wi * di for wi, di in zip(w, d, strict=True)) / sw
    q = sum(wi * (di - shift) ** 2 for wi, di in zip(w, d, strict=True))
    # C = sum(w) - sum(w^2) / sum(w) = 2 * sum_{i<j} w_i w_j / sum(w). As written, the subtraction
    # rounds to 0 there and tau^2 divides by it; here every term is positive, so nothing cancels.
    c = 0.0
    before = 0.0
    for wi in w:
        c += wi / sw * before
        before += wi
    c *= 2.0
    tau2 = max(0.0, (q - (k - 1)) / c)
    mu = sum(x / (v + tau2) for x, v in zip(xs, variances, strict=True)) / sum(
        1.0 / (v + tau2) for v in variances
    )
    shrunk = [mu + tau2 / (tau2 + v) * (x - mu) for x, v in zip(xs, variances, strict=True)]
    var_mu = 1.0 / sum(1.0 / (v + tau2) for v in variances)
    posterior = [v * tau2 / (v + tau2) + (v / (v + tau2)) ** 2 * var_mu for v in variances]
    return PoolFit(k, q, tau2, mu), shrunk, posterior


def _pools(rows: list[LeaderboardRow]) -> tuple[dict[str, list[int]], dict[int, float]]:
    """Each pool's member indices and each member's variance: the rows ``shrink`` fits (measured,
    not descriptive, with a pool and a positive se)."""
    pools: dict[str, list[int]] = {}
    variances: dict[int, float] = {}
    for i, row in enumerate(rows):
        se = row.se()
        rankable = row.measured and not row.descriptive and row.pool is not None
        if rankable and se is not None and se > 0:
            pools.setdefault(row.pool, []).append(i)
            variances[i] = se * se
    return pools, variances


def pool_heterogeneity(rows: Iterable[LeaderboardRow]) -> dict[str, PoolFit]:
    """Each pool's DerSimonian-Laird fit (k, Q, tau^2, mu) over exactly the rows ``shrink`` uses.
    tau^2 0 means complete pooling: every shrunk value in the pool is mu."""
    rows = list(rows)
    pools, variances = _pools(rows)
    return {
        pool: _dersimonian_laird(
            [rows[i].return_per_100 for i in members], [variances[i] for i in members]
        )[0]
        for pool, members in pools.items()
    }


def shrink(rows: Iterable[LeaderboardRow]) -> list[LeaderboardRow]:
    """Copies of ``rows``, in order, with ``shrunk_per_100`` and its one-sided lower bound
    ``shrunk_lo_per_100`` set per pool (any incoming values are ignored); descriptive rows, and
    rows without a return, a pool or a positive se, get None and are left out of their pool's
    estimate. The bound is shrunk - z * sqrt(the shrunk value's variance, ``_dersimonian_laird``)
    at the row's own ``ci_level`` (None without one); a pool of one gives return - z * se."""
    rows = list(rows)
    pools, variances = _pools(rows)
    shrunk: list[float | None] = [None] * len(rows)
    lower: list[float | None] = [None] * len(rows)
    for members in pools.values():
        _, values, posterior = _dersimonian_laird(
            [rows[i].return_per_100 for i in members], [variances[i] for i in members]
        )
        for i, value, var in zip(members, values, posterior, strict=True):
            shrunk[i] = value
            level = rows[i].ci_level
            if level is not None:
                lower[i] = value - float(norm.ppf(level)) * math.sqrt(var)
    return [
        dataclasses.replace(row, shrunk_per_100=value, shrunk_lo_per_100=lo)
        for row, value, lo in zip(rows, shrunk, lower, strict=True)
    ]


def _refuse_duplicates(rows: list[LeaderboardRow]) -> None:
    seen: set[str] = set()
    for row in rows:
        if row.option_id in seen:
            raise RowRefused(f"option id {row.option_id!r} appears twice")
        seen.add(row.option_id)


def _lower_bound(row: LeaderboardRow) -> float | None:
    """The row's one-sided lower bound: ``ci_lo``, else return - z * se at its ``ci_level``; None
    when it has neither (an se without a level gives no bound: no default z is invented)."""
    if row.ci_lo is not None:
        return row.ci_lo
    se = row.se()
    if row.return_per_100 is None or row.ci_level is None or se is None:
        return None
    return row.return_per_100 - float(norm.ppf(row.ci_level)) * se


def unranked_reason(
    row: LeaderboardRow, *, min_bets: int = MIN_BETS, min_meetings: int = MIN_MEETINGS
) -> str | None:
    """Why ``rank`` gives ``row`` no rank, or None when it ranks: no measured return, a
    descriptive row, no positive se, or fewer than ``min_bets`` bets (``n`` in bets or races) and
    fewer than ``min_meetings`` meetings (a size the row does not give counts as 0)."""
    if not row.measured:
        return UNRANKED_UNMEASURED
    if row.descriptive:
        return UNRANKED_DESCRIPTIVE
    se = row.se()
    if se is None or not se > 0:
        return UNRANKED_NO_SE
    bets = row.n if row.n is not None and row.n_unit in _BET_UNITS else 0
    if bets >= min_bets or (row.n_meetings or 0) >= min_meetings:
        return None
    return UNRANKED_UNDER_MINIMUM


def rank(
    rows: Iterable[LeaderboardRow], *, min_bets: int = MIN_BETS, min_meetings: int = MIN_MEETINGS
) -> list[RankedRow]:
    """The rows ``unranked_reason`` lets rank (measured, not descriptive, a positive se, at least
    ``min_bets`` bets or ``min_meetings`` meetings) by their shrunk value (else raw) descending;
    rows with an equal value (exact float equality: under complete pooling every shrunk value is
    the same mu) by their one-sided lower bound descending (``ci_lo``, else return - z * se at the
    row's own ``ci_level``, z = norm.ppf(ci_level); a row with no bound after one that has it),
    then by raw return descending then option id, ranked 1..k. Then, unranked, each with its
    reason: the other measured rows that are not descriptive in the same order, the measured
    descriptive rows by family id then option id, and the unmeasured rows (descriptive or not) by
    family id then option id. No row is dropped. The shrunk value on each row is used as it is:
    ``rank`` does not shrink."""
    rows = list(rows)
    _refuse_duplicates(rows)

    def key(row: LeaderboardRow) -> tuple[float, int, float, float, str]:
        value = row.shrunk_per_100 if row.shrunk_per_100 is not None else row.return_per_100
        bound = _lower_bound(row)
        return (
            -value,
            0 if bound is not None else 1,
            0.0 if bound is None else -bound,
            -row.return_per_100,
            row.option_id,
        )

    def by_family(row: LeaderboardRow) -> tuple[str, str]:
        return (row.family_id, row.option_id)

    reasons = {
        r.option_id: unranked_reason(r, min_bets=min_bets, min_meetings=min_meetings) for r in rows
    }
    plain = sorted((r for r in rows if r.measured and not r.descriptive), key=key)
    ranked = [r for r in plain if reasons[r.option_id] is None]
    listed = [r for r in plain if reasons[r.option_id] is not None]
    descriptive = sorted((r for r in rows if r.measured and r.descriptive), key=by_family)
    unmeasured = sorted((r for r in rows if not r.measured), key=by_family)
    return [RankedRow(i, r) for i, r in enumerate(ranked, start=1)] + [
        RankedRow(None, r, reasons[r.option_id]) for r in (*listed, *descriptive, *unmeasured)
    ]


def without_conditional(rows: Iterable[LeaderboardRow]) -> list[LeaderboardRow]:
    """The rows as if no outcome-conditional run had been appended (#1336): the conditional rows
    dropped and every other row's variants searched its public count
    (``public_variants_searched`` when set)."""
    return [
        r
        if r.public_variants_searched is None
        else dataclasses.replace(
            r, variants_searched=r.public_variants_searched, public_variants_searched=None
        )
        for r in rows
        if not r.outcome_conditional
    ]


def public_view(rows: Iterable[LeaderboardRow]) -> list[LeaderboardRow]:
    """The rows that are neither withheld nor outcome-conditional, each with its public variants
    searched (``without_conditional``), reshrunk over themselves alone."""
    return shrink([r for r in without_conditional(rows) if not r.withheld])


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|") or _NONE


def _figure(value: float | None) -> str:
    return _NONE if value is None else f"{value:.2f}"


def _ci(row: LeaderboardRow) -> str:
    if row.ci_lo is not None and row.ci_hi is not None:
        span = f"{row.ci_lo:.2f} to {row.ci_hi:.2f}"
    elif row.ci_lo is not None:
        span = f"≥ {row.ci_lo:.2f}"
    elif row.ci_hi is not None:
        span = f"≤ {row.ci_hi:.2f}"
    else:
        return _NONE
    return span if row.ci_level is None else f"{span} ({row.ci_level * 100:g}%)"


def _n(row: LeaderboardRow) -> str:
    if row.n is None:
        return _NONE
    return f"{row.n} {row.n_unit}" if row.n_unit is not None else str(row.n)


def _variants_total(rows: list[LeaderboardRow]) -> int:
    """The sum over distinct families of each family's variants searched (its largest count).

    Withheld families count too, in the public text as in the private one: the ticket's Context
    (#449) sets the total as "the sum over distinct families, withheld ones included". The total
    exists for multiple-testing honesty, and a public-only total would understate how many
    variants were searched in all. Every figure of a withheld row (return,
    bounds, se, n, n_meetings, payout_rate, shrunk value, rule, note, sources) stays out of the
    public text, which names withheld rows by option id and family only. The public text passes
    ``without_conditional``'s rows, so an outcome-conditional run (#1336) counts in the private
    total only.
    """
    families: dict[str, int] = {}
    for row in rows:
        families[row.family_id] = max(families.get(row.family_id, 0), row.variants_searched)
    return sum(families.values())


_COLUMNS = (
    "Rank",
    "Option",
    "Kind",
    "Pool",
    "Segment",
    "Selection",
    "Return per ¥100 staked",
    "CI",
    "Shrunk",
    "Shrunk lower bound",
    "n",
    "Variants searched",
    "Sources",
    "Capacity (median ¥ per edge)",
)
_ALIGN = (
    "---:", "---", "---", "---", "---", "---", "---:", "---", "---:", "---:", "---:", "---:", "---",
    "---",
)  # fmt: skip
# #1161: every non-descriptive row the ranked table does not hold, with its reason and no rank.
_UNRANKED_HEADING = "## Listed, not ranked"
_UNRANKED_COLUMNS = (
    "Option",
    "Reason",
    "Kind",
    "Pool",
    "Segment",
    "Selection",
    "Return per ¥100 staked",
    "CI",
    "n",
    "Meetings",
    "Variants searched",
    "Sources",
    "Capacity (median ¥ per edge)",
)
_UNRANKED_ALIGN = (
    "---", "---", "---", "---", "---", "---", "---:", "---", "---:", "---:", "---:", "---", "---",
)  # fmt: skip
_FAMILIES_HEADING = "## Families"
_FAMILIES_COLUMNS = (
    "Family",
    "Variants searched",
    "Rows",
    "Ranked",
    "Protocol",
    "SPA p vs break-even (selection-adjusted)",
)
_FAMILIES_ALIGN = ("---", "---:", "---:", "---:", "---", "---:")
_WITHHELD_P = "withheld"  # a mixed family's p in the public text: no digit of a licensed figure
# The descriptive section's table: no Shrunk column (a descriptive row is never shrunk), and a
# Rank column that always shows ``_NONE``, so each row reads as unranked.
_DESCRIPTIVE_HEADING = "## Descriptive, not ranked"
_DESCRIPTIVE_COLUMNS = (
    "Rank",
    "Option",
    "Kind",
    "Pool",
    "Segment",
    "Selection",
    "Pool value per ¥100 (descriptive)",
    "CI",
    "n",
    "Variants searched",
    "Sources",
    "Capacity (median ¥ per edge)",
)
_DESCRIPTIVE_ALIGN = _ALIGN[:8] + _ALIGN[10:]  # _ALIGN without the two Shrunk columns'


def _yen(stake: float) -> str:
    return "unbounded" if math.isinf(stake) else f"¥{stake:,.0f}"


def _capacity(row: LeaderboardRow, *, public: bool) -> str:
    """The median capacity stake at each edge the row carries, ``withheld (D21)`` in public; the
    row's capacity note when it carries none."""
    if row.capacity:
        if public:
            return _WITHHELD
        medians = [(e, row.capacity_at(e)) for e in sorted({e for e, _, _ in row.capacity})]
        return "; ".join(
            f"{e * 100:g}%: {_NONE if stake is None else _yen(stake)}" for e, stake in medians
        )
    return _cell(row.capacity_note or "")


def _table_line(cells: Iterable[str]) -> str:
    return "| " + " | ".join(cells) + " |"


_COMPLETE_POOLING = "complete pooling: every shrunk value is the pool mean"


def _number(value: float) -> str:
    """Q and tau^2 for the pooling line: 0 only when exactly 0, so a tiny tau^2 never reads as
    complete pooling."""
    if value == 0:
        return "0"
    return f"{value:.2f}" if value >= 0.01 else f"{value:.2e}"


def _pool_lines(shown: list[LeaderboardRow]) -> list[str]:
    """One line per pool of ``shown`` (k, Q, tau^2), outside the table, with the complete-pooling
    sentence where tau^2 is 0 and the pool has more than one row."""
    lines = []
    for pool, fit in sorted(pool_heterogeneity(shown).items()):
        line = f"- {pool}: k {fit.k}, Q {_number(fit.q)}, tau² {_number(fit.tau2)}"
        if fit.k == 1:
            line += "; one row, kept at its raw return"
        elif fit.tau2 == 0:
            line += f"; {_COMPLETE_POOLING}"
        lines.append(line)
    return lines


def _meetings_cell(row: LeaderboardRow) -> str:
    return _NONE if row.n_meetings is None else str(row.n_meetings)


def _family_lines(
    rows: list[LeaderboardRow], shown: list[LeaderboardRow], ordered: list[RankedRow], public: bool
) -> list[str]:
    """One line per family of ``shown``: its variants searched, rows shown, rows ranked, the
    protocols of its rows (none recorded reads 1) and its SPA p against break-even (the largest
    its rows carry, "—" without one; in public, "withheld" for a family with any withheld row)."""
    mixed = {r.family_id for r in rows if r.withheld}
    ranked = {ranked.row.option_id for ranked in ordered if ranked.rank is not None}
    families: dict[str, list[LeaderboardRow]] = {}
    for row in shown:
        families.setdefault(row.family_id, []).append(row)
    lines = []
    for family, members in sorted(families.items()):
        ps = [r.family_spa_p for r in members if r.family_spa_p is not None]
        if public and family in mixed:
            p = _WITHHELD_P
        else:
            p = f"{max(ps):.4f}" if ps else _NONE
        protocols = ", ".join(str(v) for v in sorted({r.protocol or 1 for r in members}))
        lines.append(
            _table_line(
                (
                    f"`{_cell(family)}`",
                    str(max(r.variants_searched for r in members)),
                    str(len(members)),
                    str(sum(r.option_id in ranked for r in members)),
                    protocols,
                    p,
                )
            )
        )
    return lines


def render_markdown(
    rows: Iterable[LeaderboardRow],
    *,
    title: str,
    public: bool,
    min_bets: int = MIN_BETS,
    min_meetings: int = MIN_MEETINGS,
) -> str:
    """The leaderboard as Markdown: shrunk and ranked over every row, or, when ``public``, over
    the public view alone, with the withheld rows listed by option id and family only; the
    Capacity column is ``_capacity``'s. The public text is built from ``without_conditional``'s
    rows, so no outcome-conditional row appears in it, the withheld list included, and every
    count is the one it would show had those runs never been appended (#1336).

    The ranked table holds the rows ``rank`` ranks under ``min_bets`` and ``min_meetings``, each
    with its shrunk value and the shrunk value's lower bound; every other row that is not
    descriptive follows in `## Listed, not ranked` with its reason and its return; the
    descriptive rows follow in their own section, unranked, in ``rank``'s order (measured by
    family id then option id, then unmeasured); then one line per family with its SPA p against
    break-even; the public withheld list comes last."""
    rows = list(rows)
    _refuse_duplicates(rows)
    if public:
        rows = without_conditional(rows)
    shown = public_view(rows) if public else shrink(rows)
    lines = [
        f"# {title}",
        "",
        f"Written by `{_WRITER}`; do not edit by hand.",
        "",
        "Rows rank by expected return per ¥100 actually staked at the final price, shrunk toward "
        "their pool's own mean (DerSimonian-Laird), highest first, with the shrunk value's "
        "one-sided lower bound beside it. A row ranks only with a positive standard error and "
        f"at least {min_bets:,} bets (or races) or {min_meetings:,} meetings; every other row "
        "stays on the record, listed after the ranked table with its reason (no measured return, "
        "no standard error, or under the minimum size). Descriptive rows (a measurement that is "
        "not a return per ¥100 staked on a ticket, such as a pool-level value or a statistic "
        "that counts stake back on a skipped race) are not ranked: they are left out of the "
        "shrinkage and shown with their value and bounds in their own section. Each CI bound is "
        "one-sided at the level shown.",
        "",
        # Over every row, withheld ones included, public or not, by the ticket's decision (#449,
        # Context): a public-only total would understate the search. No other figure of a
        # withheld row reaches the public text (see ``_variants_total``). The public ``rows``
        # hold no outcome-conditional row and carry the counts without them (#1336).
        f"Variants searched in total: {_variants_total(rows)} (each family's variants searched, "
        "its largest count across its rows, added over every family, withheld families "
        "included).",
        "",
        "Capacity: in the row's pool, class group and odds band, the median stake at which our "
        "own money would eat the pool-depth study's share of each edge, from the final votes "
        "(a licensed source, so withheld (D21) in the public version); a row without one says "
        "why.",
        "",
    ]
    if public:
        lines += [
            "Public version: rows built on JRDB or JRA-VAN, or marked licensed, are withheld "
            "(D21) and listed by option id below; every shrunk value and rank here is computed "
            "over the public rows alone.",
            "",
        ]
    pool_lines = _pool_lines(shown)
    if pool_lines:
        lines += [
            "Pooling per pool, over the rows shrunk here (k rows, Cochran's Q, DerSimonian-Laird "
            "tau²):",
            "",
            *pool_lines,
            "",
        ]
    ordered = rank(shown, min_bets=min_bets, min_meetings=min_meetings)
    lines += [_table_line(_COLUMNS), _table_line(_ALIGN)]
    for ranked in ordered:
        row = ranked.row
        if ranked.rank is None:
            continue
        lines.append(
            _table_line(
                (
                    str(ranked.rank),
                    _cell(row.option_id),
                    row.kind,
                    _cell(row.pool or ""),
                    _cell(row.segment),
                    row.selection,
                    _figure(row.return_per_100),
                    _ci(row),
                    _figure(row.shrunk_per_100),
                    _figure(row.shrunk_lo_per_100),
                    _n(row),
                    str(row.variants_searched),
                    _cell(", ".join(row.sources)),
                    _capacity(row, public=public),
                )
            )
        )
    listed = [r for r in ordered if r.rank is None and not r.row.descriptive]
    if listed:
        lines += ["", _UNRANKED_HEADING, ""]
        lines += [_table_line(_UNRANKED_COLUMNS), _table_line(_UNRANKED_ALIGN)]
        for ranked in listed:
            row = ranked.row
            lines.append(
                _table_line(
                    (
                        _cell(row.option_id),
                        _cell(ranked.unranked_reason or ""),
                        row.kind,
                        _cell(row.pool or ""),
                        _cell(row.segment),
                        row.selection,
                        _figure(row.return_per_100),
                        _ci(row),
                        _n(row),
                        _meetings_cell(row),
                        str(row.variants_searched),
                        _cell(", ".join(row.sources)),
                        _capacity(row, public=public),
                    )
                )
            )
    descriptive = [ranked.row for ranked in ordered if ranked.row.descriptive]
    if descriptive:
        lines += ["", _DESCRIPTIVE_HEADING, ""]
        lines += [_table_line(_DESCRIPTIVE_COLUMNS), _table_line(_DESCRIPTIVE_ALIGN)]
        for row in descriptive:
            lines.append(
                _table_line(
                    (
                        _NONE,
                        _cell(row.option_id),
                        row.kind,
                        _cell(row.pool or ""),
                        _cell(row.segment),
                        row.selection,
                        _figure(row.return_per_100),
                        _ci(row),
                        _n(row),
                        str(row.variants_searched),
                        _cell(", ".join(row.sources)),
                        _capacity(row, public=public),
                    )
                )
            )
    family_lines = _family_lines(rows, shown, ordered, public)
    if family_lines:
        lines += [
            "",
            _FAMILIES_HEADING,
            "",
            "Per family: its variants searched, its rows shown and ranked, the evaluation protocol "
            "of its runs (a run that records none is protocol 1) and its selection-adjusted SPA "
            "p-value against break-even (Hansen's SPA on per-meeting sums, raised for variants "
            "the family searched beyond those measured; `docs/specs/leaderboard.md`), or — where "
            "the family recorded none.",
            "",
            _table_line(_FAMILIES_COLUMNS),
            _table_line(_FAMILIES_ALIGN),
            *family_lines,
        ]
    if public:
        withheld = sorted((r for r in rows if r.withheld), key=lambda r: (r.family_id, r.option_id))
        lines += ["", "## Withheld (D21)", ""]
        lines += [f"- `{r.option_id}` (family `{r.family_id}`)" for r in withheld] or ["None."]
    return "\n".join(lines) + "\n"


def _json_row(row: LeaderboardRow) -> dict:
    data = dataclasses.asdict(row)
    data["capacity"] = [[e, q, _INF if math.isinf(s) else s] for e, q, s in row.capacity]
    return data


def to_json(rows: Iterable[LeaderboardRow]) -> str:
    return json.dumps([_json_row(r) for r in rows], ensure_ascii=False, allow_nan=False, indent=2)


def _read_capacity(value: object) -> object:
    """``capacity`` as ``to_json`` writes it, back to triples; anything else is left for the row's
    own check to refuse."""
    if not isinstance(value, list):
        return value
    return tuple(
        tuple(math.inf if v == _INF else v for v in entry) if isinstance(entry, list) else entry
        for entry in value
    )


def from_json(text: str) -> list[LeaderboardRow]:
    """Rows from ``to_json``'s text; anything that is not a list of valid rows is refused."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RowRefused(f"leaderboard JSON does not parse: {exc}") from exc
    if not isinstance(data, list):
        raise RowRefused("leaderboard JSON must be a list of rows")
    rows = []
    for item in data:
        if not isinstance(item, dict):
            raise RowRefused(f"a leaderboard row must be an object, got {item!r}")
        fields = dict(item)
        if isinstance(fields.get("sources"), list):
            fields["sources"] = tuple(fields["sources"])
        if "capacity" in fields:
            fields["capacity"] = _read_capacity(fields["capacity"])
        try:
            rows.append(LeaderboardRow(**fields))
        except TypeError as exc:  # a missing or unknown field
            raise RowRefused(f"leaderboard row {item.get('option_id')!r}: {exc}") from exc
    return rows


def write_leaderboard(
    path: Path,
    rows: Iterable[LeaderboardRow],
    *,
    title: str,
    public: bool,
    min_bets: int = MIN_BETS,
    min_meetings: int = MIN_MEETINGS,
) -> Path:
    """Render (``render_markdown`` with the minima) and write through ``write_report`` with the
    union of the rendered rows' sources: every row when private, the public rows (neither
    withheld nor outcome-conditional) when public. A path inside the repository is refused when
    any rendered row is withheld, by its sources or by its licensed mark."""
    rows = list(rows)
    text = render_markdown(
        rows, title=title, public=public, min_bets=min_bets, min_meetings=min_meetings
    )
    rendered = [r for r in without_conditional(rows) if not r.withheld] if public else rows
    sources = tuple(sorted({s for r in rendered for s in r.sources}))
    if any(r.withheld for r in rendered):
        root = env.repo_root()
        if is_inside(path, root):
            raise LicensedOutputInRepo(
                f"{path} is inside the repository at {root} and the leaderboard holds a withheld "
                "row (D21); write it under $HORSETRACK_DATA_DIR"
            )
    return write_report(path, text, sources=sources)


# --------------------------------------------------------------------------- from the registry

Adapter = Callable[[RunRecord, int], list[LeaderboardRow]]

BLOCK_FIELDS = ("kind", "pool", "rule", "selection", "payout_rate", "ci_level", "n_unit")
_DEVELOPMENT = "development"
_ALL = "all"
FAMILY_SPA_METRIC = "family_spa_p"  # #1161: a family's selection-adjusted SPA p; gives no row
_CONVENTION_METRIC = re.compile(r"(return_per_100|se_per_100|n_meetings)(?:\[(.+)\])?")


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _block_problem(block: object) -> str | None:
    """Why ``params['leaderboard']`` does not follow the convention, or None."""
    if not isinstance(block, Mapping):
        return (
            f"params['leaderboard'] must be a mapping of {BLOCK_FIELDS}, got {type(block).__name__}"
        )
    missing = [name for name in BLOCK_FIELDS if name not in block]
    if missing:
        return f"params['leaderboard'] lacks {missing}"
    unknown = sorted(str(name) for name in block if name not in BLOCK_FIELDS)
    if unknown:
        return f"params['leaderboard'] has unknown fields {unknown}"
    if block["kind"] not in KINDS:
        return f"kind {block['kind']!r} is not one of {KINDS}"
    if block["pool"] is not None and not _is_text(block["pool"]):
        return f"pool must be a non-blank string or None, got {block['pool']!r}"
    if not _is_text(block["rule"]):
        return f"rule must be a non-blank string, got {block['rule']!r}"
    if block["selection"] not in ACCEPTED_SELECTIONS:
        return f"selection {block['selection']!r} is not one of {ACCEPTED_SELECTIONS}"
    if block["payout_rate"] is not None and not _finite_number(block["payout_rate"]):
        return f"payout_rate must be a finite number or None, got {block['payout_rate']!r}"
    level = block["ci_level"]
    if not (_finite_number(level) and 0.5 < level < 1):
        return f"ci_level must be a number strictly between 0.5 and 1, got {level!r}"
    if block["n_unit"] not in N_UNITS:
        return f"n_unit {block['n_unit']!r} is not one of {N_UNITS}"
    return None


def _development_metrics(record: RunRecord) -> dict[str, dict[str, FoldMetric]]:
    """The record's development-fold convention metrics, by name then segment."""
    found: dict[str, dict[str, FoldMetric]] = {}
    for metric in record.metrics:
        match = _CONVENTION_METRIC.fullmatch(metric.metric)
        if metric.fold == _DEVELOPMENT and match is not None:
            found.setdefault(match[1], {})[match[2] or _ALL] = metric
    return found


def _option_id(record: RunRecord, segment: str) -> str:
    base = f"{record.family_id}/{record.variant}"
    return base if segment == _ALL else f"{base}[{segment}]"


def _meetings(metric: FoldMetric | None, segment: str) -> int | None:
    if metric is None:
        return None
    if not (_finite_number(metric.value) and float(metric.value).is_integer()):
        raise RowRefused(f"n_meetings[{segment}] is not a whole number: {metric.value}")
    return int(metric.value)


def _convention_rows(record: RunRecord, block: Mapping, size: int) -> list[LeaderboardRow]:
    found = _development_metrics(record)
    se = found.get("se_per_100", {})
    meetings = found.get("n_meetings", {})
    licensed = is_licensed_record(record)
    return [
        LeaderboardRow(
            option_id=_option_id(record, segment),
            family_id=record.family_id,
            ticket=record.ticket,
            kind=block["kind"],
            pool=block["pool"],
            segment=segment,
            rule=block["rule"],
            selection=block["selection"],
            sources=tuple(record.sources),
            variants_searched=size,
            status=record.status,
            return_per_100=metric.value,
            ci_lo=metric.lo,
            ci_hi=metric.hi,
            ci_level=block["ci_level"],
            se_per_100=se[segment].value if segment in se else None,
            n=metric.n,
            n_unit=block["n_unit"],
            n_meetings=_meetings(meetings.get(segment), segment),
            payout_rate=block["payout_rate"],
            licensed=licensed,
        )
        for segment, metric in found.get("return_per_100", {}).items()
    ]


def _record_rows(
    record: RunRecord, size: int, adapter: Adapter | None
) -> tuple[list[LeaderboardRow], str | None]:
    """The record's rows (the adapter's, else the convention's) and why it has none, if known.
    An adapter's rows are marked licensed when the record is, keeping an adapter's own mark."""
    try:
        has_block = "leaderboard" in record.params
        block = record.params.get("leaderboard")
        problem = _block_problem(block) if has_block else None
        if adapter is not None:
            licensed = is_licensed_record(record)
            made = [
                dataclasses.replace(row, licensed=row.licensed or licensed)
                for row in adapter(record, size)
            ]
            return made, None if made else problem
        if not has_block or problem is not None:
            return [], problem
        return _convention_rows(record, block, size), None
    except RowRefused as exc:
        return [], str(exc)


def _unmeasured_row(record: RunRecord, size: int, note: str | None) -> LeaderboardRow:
    block = record.params.get("leaderboard")
    block = block if isinstance(block, Mapping) else {}
    kind = block.get("kind")
    pool = block.get("pool")
    return LeaderboardRow(
        option_id=_option_id(record, _ALL),
        family_id=record.family_id,
        ticket=record.ticket,
        kind=kind if kind in KINDS else "other",
        pool=pool if _is_text(pool) else None,
        segment=_ALL,
        rule=record.variant,
        selection="unknown",
        sources=tuple(record.sources),
        variants_searched=size,
        status=record.status,
        licensed=is_licensed_record(record),
        note=note,
    )


def rows_from_registry(
    registry: Registry, *, adapters: Mapping[str, Adapter] | None = None
) -> list[LeaderboardRow]:
    """Every (family, variant) of ``registry`` as leaderboard rows, unshrunk; read through
    ``Registry.records()``, never written.

    A run with ``holdout_open`` set gives no row, so a variant run only on the holdout has none.
    Each other run gives its rows: an adapter's when ``adapters`` holds its family (called with
    the run and the family size), else one measured row per development-fold ``return_per_100``
    metric under a well-formed ``params['leaderboard']`` block (``docs/specs/leaderboard.md``).
    A run that gives no row (failed, no development return, a malformed block, an adapter that
    returns none) gives one unmeasured row, the '<family>/<variant>' option, with the reason in
    ``note`` when its block is malformed. Rows resolve per option id: each option's latest row in
    append order is its row, adapter or not, so a rerun replaces only the options it gives (its
    unmeasured row replaces '<family>/<variant>' alone) and an option a later run does not give
    keeps its earlier row. Every
    row carries the family size as its variants searched, the run's ticket, sources and status
    (old 'rejected' and 'adopted' runs read like 'scored'), and ``licensed`` as
    ``is_licensed_record`` (an adapter's row also keeps its own True), the run's
    ``params['protocol']`` as ``protocol`` when it is an int (#1141), and, on every row of a
    family, ``family_spa_p`` from the latest development ``family_spa_p`` metric any of its
    non-holdout runs recorded (#1161; the metric gives no row).

    #1336: every row of an outcome-conditional run (``is_outcome_conditional``; an adapter's
    rows too, which also keep their own mark) carries ``outcome_conditional``. A family's other
    rows carry what the public text shows had those runs never been appended: as
    ``public_variants_searched`` their variants searched at the family size without them (only
    where that differs), and a ``family_spa_p`` read from the family's other runs alone; a
    conditional row's p is read from every run.
    """
    adapters = adapters or {}
    # one read of the registry; a family's size counts every run of it, holdout runs included
    all_runs: dict[str, list[RunRecord]] = {}
    families: dict[str, list[RunRecord]] = {}
    for record in registry.records():
        all_runs.setdefault(record.family_id, []).append(record)
        if record.holdout_open is None:
            families.setdefault(record.family_id, []).append(record)
    latest: dict[str, LeaderboardRow] = {}
    spa_p: dict[str, float] = {}
    public_p: dict[str, float] = {}  # from the runs that are not outcome-conditional (#1336)
    for family_id, runs in families.items():
        size = variant_count(all_runs[family_id])
        public_size = variant_count(r for r in all_runs[family_id] if not is_outcome_conditional(r))
        adapter = adapters.get(family_id)
        for record in runs:
            conditional = is_outcome_conditional(record)
            made = _run_rows(record, size, adapter)
            if not conditional and public_size != size:
                made = _with_public_count(made, _run_rows(record, public_size, adapter))
            protocol = _protocol(record)
            for row in made:
                latest[row.option_id] = dataclasses.replace(
                    row,
                    protocol=row.protocol or protocol,
                    outcome_conditional=row.outcome_conditional or conditional,
                )
            p = _family_spa_p(record)
            if p is not None:
                spa_p[family_id] = p
                if not conditional:
                    public_p[family_id] = p
    return [
        dataclasses.replace(
            r, family_spa_p=(spa_p if r.outcome_conditional else public_p).get(r.family_id)
        )
        for r in latest.values()
    ]


def _run_rows(record: RunRecord, size: int, adapter: Adapter | None) -> list[LeaderboardRow]:
    """The run's rows at family size ``size``: ``_record_rows``'s, else its unmeasured row."""
    made, problem = _record_rows(record, size, adapter)
    return made or [_unmeasured_row(record, size, problem)]


def _with_public_count(
    rows: list[LeaderboardRow], public: list[LeaderboardRow]
) -> list[LeaderboardRow]:
    """``rows`` each carrying, as ``public_variants_searched``, the variants searched of its
    option in ``public`` (the same run's rows at the family's size without its
    outcome-conditional runs) where that differs."""
    counts = {row.option_id: row.variants_searched for row in public}
    return [
        row
        if counts.get(row.option_id, row.variants_searched) == row.variants_searched
        else dataclasses.replace(row, public_variants_searched=counts[row.option_id])
        for row in rows
    ]


def _protocol(record: RunRecord) -> int | None:
    """The evaluation protocol the run records in ``params['protocol']`` (#1141), or None."""
    value = record.params.get("protocol")
    return value if _is_int(value) and value >= 1 else None


def _family_spa_p(record: RunRecord) -> float | None:
    """The run's last development ``family_spa_p`` metric in [0, 1], or None."""
    found = None
    for metric in record.metrics:
        value = metric.value
        if metric.fold == _DEVELOPMENT and metric.metric == FAMILY_SPA_METRIC:
            if _finite_number(value) and 0 <= value <= 1:
                found = float(value)
    return found
