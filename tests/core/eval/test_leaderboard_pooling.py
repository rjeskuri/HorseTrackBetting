"""Ticket #1035: the leaderboard reports each pool's heterogeneity and breaks shrunk ties by the
lower bound.

Contract pinned here (the coder implements what these tests call):

- ``pool_heterogeneity(rows) -> dict[str, PoolFit]``: per pool, over the rows ``shrink`` uses
  (measured, not descriptive, pool not None, se() > 0), ``PoolFit.k`` (rows), ``.q`` (Cochran's Q),
  ``.tau2`` (DerSimonian-Laird) and ``.mu`` (the pooled mean at that tau2).
- ``rank``: rows with an equal shrunk value order by the one-sided lower bound, highest first
  (``ci_lo``, else ``return - z * se`` with ``z = norm.ppf(ci_level)`` at the row's own level);
  a row with no bound after one that has it; then raw return, then option id. Rows with distinct
  shrunk values rank as before.
- ``render_markdown`` (private and public) has one line per pool with its k and tau^2, and the
  sentence "complete pooling: every shrunk value is the pool mean" where tau^2 is 0; the public
  line is computed from the public rows only (D21).

Every expected value is derived here from the DerSimonian-Laird formulas and the standard library's
``NormalDist``; nothing is taken from the module under test.
"""

from __future__ import annotations

import re
from statistics import NormalDist

import pytest

from horsetrack.core.eval.leaderboard import (
    LeaderboardRow,
    pool_heterogeneity,
    public_view,
    rank,
    render_markdown,
    shrink,
)

TITLE = "Synthetic leaderboard"
SENTENCE = "complete pooling: every shrunk value is the pool mean"


def make_row(
    option_id: str,
    ret: float | None,
    se: float | None = None,
    *,
    pool: str | None = "TRIO",
    family: str = "fam-a",
    sources: tuple[str, ...] = ("jra",),
    **extra,
) -> LeaderboardRow:
    # #1161: a row ranks only with at least 1,000 bets or 100 meetings; these pooling rows stand
    # for full-size options, so a measured row that names no size gets 240 meetings
    if ret is not None and "n" not in extra and "n_meetings" not in extra:
        extra["n_meetings"] = 240
    return LeaderboardRow(
        option_id=option_id,
        family_id=family,
        ticket=1035,
        kind="rule",
        pool=pool,
        segment="all",
        rule=f"flat bet on {option_id}",
        selection="decision_time",
        sources=sources,
        variants_searched=1,
        status="scored" if ret is not None else "failed",
        return_per_100=ret,
        se_per_100=se,
        **extra,
    )


def dl(xs: list[float], ses: list[float]) -> tuple[float, float, float, list[float]]:
    """(Q, tau2, mu, shrunk) from the DerSimonian-Laird formulas, k >= 2."""
    k = len(xs)
    v = [s * s for s in ses]
    w = [1 / a for a in v]
    sw = sum(w)
    xbar = sum(a * x for a, x in zip(w, xs, strict=True)) / sw
    q = sum(a * (x - xbar) ** 2 for a, x in zip(w, xs, strict=True))
    c = sw - sum(a * a for a in w) / sw
    tau2 = max(0.0, (q - (k - 1)) / c)
    mu = sum(x / (a + tau2) for x, a in zip(xs, v, strict=True)) / sum(1 / (a + tau2) for a in v)
    shrunk = [mu + tau2 / (tau2 + a) * (x - mu) for x, a in zip(xs, v, strict=True)]
    return q, tau2, mu, shrunk


def order(rows: list[LeaderboardRow]) -> list[str]:
    return [r.row.option_id for r in rank(shrink(rows))]


def near_duplicates(pool: str = "TRIO", prefix: str = "t") -> list[LeaderboardRow]:
    return [
        make_row(f"{prefix}-a", 100.0, 5.0, pool=pool),
        make_row(f"{prefix}-b", 101.0, 5.0, pool=pool),
        make_row(f"{prefix}-c", 99.0, 5.0, pool=pool),
    ]


# 4 rows with a wide spread: tau2 about 1033, every shrunk value distinct (see ``dl``).
HETERO = [("w-a", 130.0, 20.0), ("w-b", 120.0, 1.0), ("w-c", 60.0, 1.0), ("w-d", 70.0, 1.0)]


def hetero_rows(pool: str = "WIN", **extra) -> list[LeaderboardRow]:
    return [make_row(oid, ret, se, pool=pool, **extra) for oid, ret, se in HETERO]


# --------------------------------------------------------------------------- the fit


def test_near_duplicate_rows_pool_completely():
    rows = near_duplicates()
    fit = pool_heterogeneity(rows)["TRIO"]
    assert fit.k == 3
    assert fit.q == pytest.approx(0.08, abs=1e-9)  # (0 + 1 + 1) / 25, below k - 1 = 2
    assert fit.tau2 == 0.0
    assert fit.mu == pytest.approx(100.0, abs=1e-9)
    shrunk = [r.shrunk_per_100 for r in shrink(rows)]
    assert shrunk == [pytest.approx(100.0, abs=1e-9)] * 3
    assert len(set(shrunk)) == 1  # exactly equal, which is what makes rank tie


def test_a_heterogeneous_pool_reports_its_own_figures():
    fit = pool_heterogeneity(hetero_rows())["WIN"]
    q, tau2, mu, _ = dl([r for _, r, _ in HETERO], [s for _, _, s in HETERO])
    assert fit.k == 4
    assert fit.q == pytest.approx(q, rel=1e-9)
    assert fit.tau2 == pytest.approx(tau2, rel=1e-9)
    assert fit.mu == pytest.approx(mu, rel=1e-9)
    assert fit.tau2 > 0


def test_each_pool_has_its_own_fit_and_only_the_rows_shrink_uses_count():
    rows = [
        *near_duplicates("TRIO", "t"),
        *hetero_rows("WIN"),
        make_row("desc", 50.0, 2.0, pool="TRIO", descriptive=True),
        make_row("no-se", 10.0, None, pool="TRIO"),
        make_row("zero-se", 10.0, 0.0, pool="TRIO"),
        make_row("unmeasured", None, 3.0, pool="TRIO"),
        make_row("no-pool", 200.0, 1.0, pool=None),
    ]
    fits = pool_heterogeneity(rows)
    assert set(fits) == {"TRIO", "WIN"}
    assert fits["TRIO"].k == 3
    assert fits["TRIO"].tau2 == 0.0
    assert fits["TRIO"].mu == pytest.approx(100.0, abs=1e-9)
    assert fits["WIN"].k == 4
    assert fits["WIN"].tau2 > 0


# --------------------------------------------------------------------------- the tie rule


def test_ties_rank_by_the_lower_bound_not_the_raw_return():
    # Two rows: Q = 15^2 / (30^2 + 3^2) = 0.25 < 1, so tau2 = 0 and both shrink to the pool mean.
    a = ("a-noisy", 110.0, 30.0)
    b = ("b-precise", 95.0, 3.0)
    q, tau2, mu, _ = dl([a[1], b[1]], [a[2], b[2]])
    assert q < 1 and tau2 == 0.0
    z = NormalDist().inv_cdf(0.95)
    assert a[1] - z * a[2] < b[1] - z * b[2]  # the bounds order B first, the raw returns A

    # A stated lower bound.
    rows = [
        make_row(a[0], a[1], a[2], ci_level=0.95, ci_lo=a[1] - z * a[2]),
        make_row(b[0], b[1], b[2], ci_level=0.95, ci_lo=b[1] - z * b[2]),
    ]
    shrunk = [r.shrunk_per_100 for r in shrink(rows)]
    assert shrunk[0] == shrunk[1] == pytest.approx(mu, abs=1e-9)
    assert order(rows) == ["b-precise", "a-noisy"]
    assert order(list(reversed(rows))) == ["b-precise", "a-noisy"]

    # No stated bound: return - z * se at the row's level.
    derived = [make_row(a[0], a[1], a[2], ci_level=0.95), make_row(b[0], b[1], b[2], ci_level=0.95)]
    assert order(derived) == ["b-precise", "a-noisy"]
    assert order(list(reversed(derived))) == ["b-precise", "a-noisy"]


def test_a_tie_between_equal_bounds_falls_to_raw_return_then_option_id():
    # Same se and same return: shrunk, bound and raw all tie, so the option id decides.
    same = [
        make_row("z-last", 100.0, 10.0, ci_level=0.95),
        make_row("a-first", 100.0, 10.0, ci_level=0.95),
    ]
    assert order(same) == ["a-first", "z-last"]
    # Equal explicit bounds, different raw returns (se 5 each, pooled completely): raw decides.
    rows = [
        make_row("lo-raw", 99.0, 5.0, ci_level=0.95, ci_lo=90.0),
        make_row("hi-raw", 101.0, 5.0, ci_level=0.95, ci_lo=90.0),
        make_row("mid-raw", 100.0, 5.0, ci_level=0.95, ci_lo=90.0),
    ]
    assert order(rows) == ["hi-raw", "mid-raw", "lo-raw"]


def test_the_bound_is_taken_at_each_rows_own_level():
    # Same return and se, so the same shrunk value; only the level differs: 0.99 bounds lower.
    rows = [
        make_row("aaa-99", 100.0, 10.0, ci_level=0.99),
        make_row("zzz-90", 100.0, 10.0, ci_level=0.90),
    ]
    assert order(rows) == ["zzz-90", "aaa-99"]


def test_a_row_without_a_bound_sorts_after_one_with_a_bound_on_a_tie():
    # All four pool completely (Q tiny). Bounds: Q 101 - 1.645 * 5 = 92.8 (derived), P 90 (stated);
    # R and S have neither (se only, no level). Raw order would be Q, R, S, P.
    rows = [
        make_row("p-stated", 99.0, 5.0, ci_lo=90.0),
        make_row("q-derived", 101.0, 5.0, ci_level=0.95),
        make_row("r-none", 100.4, 5.0),
        make_row("s-none", 99.6, 5.0),
    ]
    _, tau2, _, _ = dl([99.0, 101.0, 100.4, 99.6], [5.0] * 4)
    assert tau2 == 0.0
    expected = ["q-derived", "p-stated", "r-none", "s-none"]
    assert order(rows) == expected
    assert order(list(reversed(rows))) == expected


# --------------------------------------------------------------------------- no regression


def test_a_heterogeneous_pool_ranks_as_before():
    # Shrunk values are distinct, so the bound is not consulted. The stated bounds are set so that
    # a bound-first order would put w-a ahead of w-b, against the shrunk order.
    _, _, _, shrunk = dl([r for _, r, _ in HETERO], [s for _, _, s in HETERO])
    assert len(set(shrunk)) == 4
    bounds = {"w-a": 119.0, "w-b": 118.4, "w-c": 58.0, "w-d": 68.0}
    rows = [
        make_row(oid, ret, se, pool="WIN", ci_level=0.95, ci_lo=bounds[oid])
        for oid, ret, se in HETERO
    ]
    by_shrunk = [
        oid for _, oid in sorted(zip(shrunk, [h[0] for h in HETERO], strict=True), reverse=True)
    ]
    assert by_shrunk == ["w-b", "w-a", "w-d", "w-c"]
    assert order(rows) == by_shrunk
    assert order(list(reversed(rows))) == by_shrunk
    ranked = rank(shrink(rows))
    assert [r.rank for r in ranked] == [1, 2, 3, 4]


def test_pools_with_distinct_shrunk_values_keep_their_order_across_pools():
    rows = [*near_duplicates("TRIO", "t"), *hetero_rows("WIN")]
    # Complete pooling puts every TRIO row at 100; WIN shrinks to 119.97, 119.50, 70.02, 60.03.
    assert order(rows) == ["w-b", "w-a", "t-b", "t-a", "t-c", "w-d", "w-c"]


# --------------------------------------------------------------------------- the texts


def pool_line(text: str, pool: str) -> str:
    """The one non-table line that names ``pool`` and tau."""
    found = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith("|")
        and re.search(rf"\b{pool}\b", line)
        and re.search(r"tau|τ", line, re.IGNORECASE)
    ]
    assert len(found) == 1, f"expected one {pool} pooling line, got {found!r}"
    return found[0]


def numbers(line: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", line)]


def tau2_is_zero(line: str) -> bool:
    return (
        re.search(r"(tau|τ)\S{0,3}\s*(=|:|is)?\s*0(?:\.0+)?(?![\d.])", line, re.IGNORECASE)
        is not None
    )


@pytest.mark.parametrize("public", [False, True])
def test_each_pools_tau2_line_is_in_both_texts(public):
    rows = [*near_duplicates("TRIO", "trio"), *hetero_rows("WIN")]
    text = render_markdown(rows, title=TITLE, public=public)

    trio = pool_line(text, "TRIO")
    assert 3 in numbers(trio)
    assert tau2_is_zero(trio)
    assert SENTENCE in trio

    win = pool_line(text, "WIN")
    _, tau2, _, _ = dl([r for _, r, _ in HETERO], [s for _, _, s in HETERO])
    assert 4 in numbers(win)
    assert any(abs(x - tau2) <= max(0.01, 0.01 * tau2) for x in numbers(win))
    assert not tau2_is_zero(win)
    assert SENTENCE not in win
    assert text.count(SENTENCE) == 1  # only the pool whose tau2 is 0 says it


def test_the_public_line_uses_public_rows_only():
    public_rows = near_duplicates("TRIO", "trio")
    for withheld in (
        make_row("trio-jrdb", 200.0, 5.0, sources=("jrdb",)),
        make_row("trio-jravan", 200.0, 5.0, sources=("JRA-VAN",)),
        make_row("trio-licensed", 200.0, 5.0, licensed=True),
    ):
        rows = [*public_rows, withheld]
        # With the withheld row, the pool is heterogeneous (k 4, tau2 > 0).
        assert pool_heterogeneity(rows)["TRIO"].k == 4
        assert pool_heterogeneity(rows)["TRIO"].tau2 > 0
        # The public view's fit is the public rows' alone.
        assert pool_heterogeneity(public_view(rows))["TRIO"].k == 3
        assert pool_heterogeneity(public_view(rows))["TRIO"].tau2 == 0.0

        private = pool_line(render_markdown(rows, title=TITLE, public=False), "TRIO")
        assert 4 in numbers(private)
        assert not tau2_is_zero(private)
        assert SENTENCE not in private

        public = pool_line(render_markdown(rows, title=TITLE, public=True), "TRIO")
        assert 3 in numbers(public)
        assert 4 not in numbers(public)
        assert tau2_is_zero(public)
        assert SENTENCE in public

        # The public text is the same whether or not the withheld row exists, line for line.
        alone = render_markdown(public_rows, title=TITLE, public=True)
        assert pool_line(alone, "TRIO") == public
