"""Ticket #449: one leaderboard of every option, shrunk within its pool, ranked, written twice.

Contract pinned here (the coder implements what these tests call):

- ``LeaderboardRow`` (frozen dataclass) with the fields of the ticket's Context; ``__post_init__``
  raises ``RowRefused`` (a ValueError) on a bad field: an unknown kind, selection or n unit,
  ``ci_lo > ci_hi``, a negative n, a blank option id, ``variants_searched < 1``.
- ``row.withheld``: licensed, or ``core.eval.reports.is_withheld(sources)``; ``row.measured``:
  ``return_per_100 is not None``; ``row.se()``: se_per_100, else ``(ci_hi - ci_lo) / (2z)``, else
  ``|return - bound| / z`` with one bound, ``z = norm.ppf(ci_level)``, else None.
- ``shrink(rows)``: copies with ``shrunk_per_100`` set by DerSimonian-Laird per pool over the rows
  with a return, a se and a pool; a pool of one keeps its raw return; a row without a se or a pool
  gets None; an incoming ``shrunk_per_100`` is ignored.
- ``rank(rows)``: measured rows by (shrunk, else raw) descending, ties by raw descending then
  option id ascending, ranks 1..k; then unmeasured rows, rank None, by family id then option id.
  Duplicate option ids raise ``RowRefused``.
- ``public_view(rows)``: the rows that are not withheld, reshrunk over themselves alone.
- ``render_markdown(rows, *, title, public)``: a table with each row's CI, shrunk value and
  variants searched (figures to 2 decimals); the total variants searched is the sum over distinct
  families, withheld ones included; public text holds no figure of a withheld row and lists the
  withheld option ids and families under ``## Withheld (D21)``.
- ``write_leaderboard(path, rows, *, title, public)`` writes through ``write_report`` with the union
  of the rendered rows' sources; ``to_json`` / ``from_json`` round-trip rows exactly.

#1161 (owner, 2026-12-05: "get rid of 1 bets on the leaderboard") amends ``rank`` and the texts:
a measured, non-descriptive row ranks only with a positive se and at least ``min_bets`` bets or
``min_meetings`` meetings; every other row is listed unranked with its reason. Its contract is
pinned in the section "rank only rows with a se and enough bets or meetings" at the end.

Every row is synthetic and built here. Expected shrunk values come from ``dersimonian_laird``
below, written from the ticket's formulas (C in its cancellation-free form, shown equal to the
written one on ordinary pools), and expected standard errors from the standard
library's ``NormalDist``; nothing expected is computed by the module under test. Every write goes
under ``tmp_path``, except one refused write aimed at the real repository, which is cleaned up.
"""

from __future__ import annotations  # noqa: I001 (leaderboard sorts as third-party until it exists)

import dataclasses
import json
import math
import random
import re
import uuid
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from arch.bootstrap import SPA

import horsetrack.core.eval.leaderboard as leaderboard
from horsetrack.core import env
from horsetrack.core.eval import reports, snooping
from horsetrack.core.eval.leaderboard import (
    KINDS,
    N_UNITS,
    SELECTIONS,
    LeaderboardRow,
    RankedRow,
    RowRefused,
    from_json,
    public_view,
    rank,
    render_markdown,
    rows_from_registry,
    shrink,
    to_json,
    write_leaderboard,
)
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import LicensedOutputInRepo

TOL = 1e-9
TITLE = "Synthetic leaderboard"
# #1161: a measured row ranks only with a positive se and at least ``MIN_BETS`` bets or
# ``MIN_MEETINGS`` meetings. ``make_row`` gives a measured row that names no size of its own this
# many meetings, so the #449 ranking tests keep exercising what they were written for; a test of
# the minimum names its sizes (or ``n_meetings=None``) itself.
ENOUGH_MEETINGS = 240


# --------------------------------------------------------------------------- helpers


def make_row(
    option_id: str,
    ret: float | None = None,
    se: float | None = None,
    *,
    pool: str | None = "WIN",
    family: str = "fam-a",
    sources: tuple[str, ...] = ("jra",),
    variants: int = 1,
    status: str | None = None,
    **extra,
) -> LeaderboardRow:
    if ret is not None and "n" not in extra and "n_meetings" not in extra:
        extra["n_meetings"] = ENOUGH_MEETINGS
    return LeaderboardRow(
        option_id=option_id,
        family_id=family,
        ticket=449,
        kind=extra.pop("kind", "rule"),
        pool=pool,
        segment=extra.pop("segment", "all"),
        rule=extra.pop("rule", f"flat bet on {option_id}"),
        selection=extra.pop("selection", "decision_time"),
        sources=sources,
        variants_searched=variants,
        status=status if status is not None else ("scored" if ret is not None else "failed"),
        return_per_100=ret,
        se_per_100=se,
        **extra,
    )


def z_of(level: float) -> float:
    return NormalDist().inv_cdf(level)


def expected_se(row: LeaderboardRow) -> float | None:
    """The ticket's se rule, written independently of the module."""
    if row.se_per_100 is not None:
        return row.se_per_100
    if row.ci_level is None:
        return None
    z = z_of(row.ci_level)
    if row.ci_lo is not None and row.ci_hi is not None:
        return (row.ci_hi - row.ci_lo) / (2 * z)
    if row.return_per_100 is None:
        return None
    if row.ci_lo is not None:
        return abs(row.return_per_100 - row.ci_lo) / z
    if row.ci_hi is not None:
        return abs(row.ci_hi - row.return_per_100) / z
    return None


def c_as_written(w: list[float]) -> float:
    """The Context's C as written, sum(w) - sum(w^2) / sum(w): it cancels to 0 when one weight
    dwarfs the rest by more than double precision holds (se 1e-8 beside se 5)."""
    sw = sum(w)
    return sw - sum(wi**2 for wi in w) / sw


def c_cross(w: list[float]) -> float:
    """The same C, free of cancellation: sum_i w_i * (sum_{j != i} w_j) / sum(w), equal to
    2 * sum_{i<j} w_i w_j / sum(w); every term is positive, so nothing cancels."""
    sw = sum(w)
    return sum(wi * sum(wj for j, wj in enumerate(w) if j != i) for i, wi in enumerate(w)) / sw


def dersimonian_laird(
    xs: list[float], ses: list[float], *, c_of=c_cross
) -> tuple[float, float, list[float]]:
    """(tau^2, mu, shrunk values) from the ticket's formulas, for k >= 2 rows. C comes from
    ``c_cross`` by default, which equals the Context's C on every ordinary pool (see
    ``test_a_near_degenerate_pair_matches_the_two_row_closed_form``) and stays exact on a pool
    whose standard errors differ widely."""
    k = len(xs)
    w = [1.0 / s**2 for s in ses]
    sw = sum(w)
    xbar = sum(wi * xi for wi, xi in zip(w, xs, strict=True)) / sw
    q = sum(wi * (xi - xbar) ** 2 for wi, xi in zip(w, xs, strict=True))
    c = c_of(w)
    tau2 = max(0.0, (q - (k - 1)) / c)
    mu = sum(x / (s**2 + tau2) for x, s in zip(xs, ses, strict=True)) / sum(
        1.0 / (s**2 + tau2) for s in ses
    )
    shrunk = [mu + tau2 / (tau2 + s**2) * (x - mu) for x, s in zip(xs, ses, strict=True)]
    return tau2, mu, shrunk


def pools_of(rows: list[LeaderboardRow]) -> dict[str, list[LeaderboardRow]]:
    """pool -> its rows with a return, a pool and a se, in order."""
    pools: dict[str, list[LeaderboardRow]] = {}
    for r in rows:
        if r.return_per_100 is not None and r.pool is not None and expected_se(r) is not None:
            pools.setdefault(r.pool, []).append(r)
    return pools


def expected_shrunk(rows: list[LeaderboardRow]) -> dict[str, float | None]:
    """option id -> the shrunk value the ticket's formulas give, per pool."""
    out: dict[str, float | None] = {r.option_id: None for r in rows}
    for members in pools_of(rows).values():
        if len(members) == 1:
            out[members[0].option_id] = members[0].return_per_100
            continue
        _, _, values = dersimonian_laird(
            [m.return_per_100 for m in members], [expected_se(m) for m in members]
        )
        for m, v in zip(members, values, strict=True):
            out[m.option_id] = v
    return out


def by_id(rows: list[LeaderboardRow]) -> dict[str, LeaderboardRow]:
    return {r.option_id: r for r in rows}


def assert_shrunk(actual: list[LeaderboardRow], expected: dict[str, float | None]) -> None:
    got = by_id(actual)
    assert set(got) == set(expected)
    for option_id, value in expected.items():
        if value is None:
            assert got[option_id].shrunk_per_100 is None, option_id
        else:
            assert got[option_id].shrunk_per_100 == pytest.approx(value, abs=TOL), option_id


def ranked_ids(ranked: list[RankedRow]) -> list[tuple[int | None, str]]:
    return [(r.rank, r.row.option_id) for r in ranked]


def table_line(text: str, option_id: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.lstrip().startswith("|") and option_id in ln]
    assert len(lines) == 1, f"{option_id}: expected one table line, got {lines}"
    return lines[0]


def cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def has_number(text: str, number: int) -> bool:
    return re.search(rf"(?<![\d.,]){number}(?![\d.,]*\d)", text) is not None


def has_n(text: str, n: int) -> bool:
    """Whether a count appears, with or without thousands separators."""
    return str(n) in text or f"{n:,}" in text


def withheld_section(text: str) -> tuple[str, str]:
    """(text before the withheld heading, the section's own text up to the next heading)."""
    lines = text.splitlines()
    heads = [
        i for i, ln in enumerate(lines) if re.fullmatch(r"#+\s*withheld \(d21\)\s*", ln.lower())
    ]
    assert len(heads) == 1, "expected one `## Withheld (D21)` heading"
    start = heads[0]
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("#")), len(lines))
    return "\n".join(lines[:start]), "\n".join(lines[start + 1 : end])


def tree(root: Path) -> dict[str, bytes | None]:
    return {
        str(p.relative_to(root)): (None if p.is_dir() else p.read_bytes())
        for p in sorted(root.rglob("*"))
    }


def three_win_rows(**extra) -> list[LeaderboardRow]:
    return [
        make_row("win-70", 70.0, 5.0, **extra),
        make_row("win-80", 80.0, 5.0, **extra),
        make_row("win-90", 90.0, 5.0, **extra),
    ]


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    """A synthetic repository that ``write_report``'s default root resolves to."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "synthetic"\n', encoding="utf-8")
    monkeypatch.setattr("horsetrack.core.env.repo_root", lambda: root)
    return root


@pytest.fixture
def sources_seen(monkeypatch) -> list[tuple[str, ...]]:
    """The ``sources`` of every ``write_report`` call, which still writes (or refuses)."""
    seen: list[tuple[str, ...]] = []
    real = reports.write_report

    def spy(path, text, *, sources, repo_root=None):
        seen.append(tuple(sources))
        return real(path, text, sources=sources, repo_root=repo_root)

    monkeypatch.setattr(reports, "write_report", spy)
    monkeypatch.setattr(leaderboard, "write_report", spy, raising=False)
    return seen


# --------------------------------------------------------------------------- ranking (broad)


def test_rows_rank_by_shrunk_return_with_ci_and_variants_beside_it():
    # Four measured WIN rows, se from 95% one-sided bounds; the noisy 97 shrinks below 88.
    spec = {  # option id: (return, ci_lo, ci_hi, variants searched, n)
        "opt-alpha": (97.0, 40.0, 150.0, 13, 410),  # under 1,000 bets, ranked by its meetings
        "opt-bravo": (88.0, 84.71, 91.29, 17, 5230),
        "opt-charlie": (81.5, 76.12, 86.88, 29, 2140),
        "opt-delta": (69.0, 65.83, 72.17, 41, 6020),
    }
    measured = [
        make_row(
            oid, ret, ci_lo=lo, ci_hi=hi, ci_level=0.95, variants=v, n=n, n_unit="bets",
            n_meetings=ENOUGH_MEETINGS,
        )
        for oid, (ret, lo, hi, v, n) in spec.items()
    ]  # fmt: skip
    unmeasured = [
        make_row("opt-zulu", family="fam-a", variants=53),
        make_row("opt-echo", family="fam-b", variants=67),
    ]
    rows = [unmeasured[1], measured[2], measured[0], unmeasured[0], measured[3], measured[1]]

    want = expected_shrunk(rows)
    order = sorted(spec, key=lambda oid: -want[oid])
    assert order == ["opt-bravo", "opt-alpha", "opt-charlie", "opt-delta"]  # premise: not raw

    ranked = rank(shrink(rows))
    assert ranked_ids(ranked) == [(i + 1, oid) for i, oid in enumerate(order)] + [
        (None, "opt-zulu"),
        (None, "opt-echo"),
    ]
    for r in ranked:
        assert isinstance(r, RankedRow)
        if r.rank is not None:
            assert r.row.shrunk_per_100 == pytest.approx(want[r.row.option_id], abs=TOL)

    text = render_markdown(rows, title=TITLE, public=False)
    positions = [text.index(table_line(text, oid)) for oid in [*order, "opt-zulu", "opt-echo"]]
    assert positions == sorted(positions)
    for position, oid in enumerate(order, start=1):
        line = table_line(text, oid)
        ret, lo, hi, variants, n = spec[oid]
        assert cells(line)[0] == str(position)
        assert f"{lo:.2f}" in line and f"{hi:.2f}" in line
        assert f"{ret:.2f}" in line and f"{want[oid]:.2f}" in line
        assert str(variants) in cells(line)
    for oid, variants in (("opt-zulu", 53), ("opt-echo", 67)):
        line = table_line(text, oid)
        assert not cells(line)[0].isdigit()
        assert str(variants) in cells(line)


def test_ranking_orders_measured_rows_by_shrunk_else_raw_and_never_drops_a_row():
    # #1161: every row here has a se (and the default meetings), so all measured rows rank; a row
    # without a pool has no shrunk value and ranks on its raw return.
    rows = [
        make_row("tie-b", 85.0, 2.0, pool="WIN", shrunk_per_100=80.0),
        make_row("u-z", family="fam-a"),
        make_row("zero", 0.0, 2.0, pool="PLACE"),
        make_row("m-raw", 90.0, 2.0, pool=None),
        make_row("u-a", family="fam-b"),
        make_row("tie-a", 85.0, 2.0, pool="PLACE", shrunk_per_100=80.0),
        make_row("mid", 60.0, 2.0, pool="QUINELLA", shrunk_per_100=82.0),
        make_row("u-m", family="fam-a"),
        make_row("tie-raw-hi", 88.0, 2.0, pool="WIN", shrunk_per_100=80.0),
        make_row("m-hi", 70.0, 2.0, pool="WIN5", shrunk_per_100=95.0),
    ]
    assert [r.measured for r in rows] == [r.return_per_100 is not None for r in rows]
    assert by_id(rows)["zero"].measured  # a return of 0.0 is measured

    expected = [
        (1, "m-hi"),
        (2, "m-raw"),
        (3, "mid"),
        (4, "tie-raw-hi"),
        (5, "tie-a"),
        (6, "tie-b"),
        (7, "zero"),
        (None, "u-m"),
        (None, "u-z"),
        (None, "u-a"),
    ]
    assert ranked_ids(rank(rows)) == expected
    assert ranked_ids(rank(list(reversed(rows)))) == expected
    assert [r.row for r in rank(rows)] == [by_id(rows)[oid] for _, oid in expected]


# --------------------------------------------------------------------------- shrinkage


def _fixed_pools() -> list[LeaderboardRow]:
    junk = {"shrunk_per_100": 999.0}  # an incoming value is ignored
    return [
        make_row("w1", 62.3, 3.1, **junk),
        make_row("w2", 71.8, 7.4, **junk),
        make_row("w3", 80.4, 2.2, **junk),
        make_row("w4", 95.1, 12.5, **junk),
        make_row("w5", 77.0, ci_lo=70.0, ci_hi=84.0, ci_level=0.95, **junk),
        make_row("w-no-se", 99.0, **junk),
        make_row("w-unmeasured", **junk),
        make_row("p1", 88.2, 1.5, pool="PLACE", **junk),
        make_row("p2", 64.0, ci_lo=62.0, ci_level=0.9, pool="PLACE", **junk),
        make_row("p3", 79.9, 6.0, pool="PLACE", **junk),
        make_row("n1", 50.0, 4.0, pool="WIN5", **junk),
        make_row("n2", 51.0, ci_hi=65.0, ci_level=0.975, pool="WIN5", **junk),
        make_row("n3", 49.5, 6.0, pool="WIN5", **junk),
        make_row("f1", 41.0, 9.0, pool="FORECAST", **junk),
        make_row("no-pool", 77.7, 3.0, pool=None, **junk),
    ]


def _random_pools(seed: int) -> list[LeaderboardRow]:
    rng = random.Random(seed)
    rows = []
    for p in range(6):
        for i in range(rng.randint(2, 7)):
            x = round(rng.uniform(40.0, 140.0), 3)
            how = rng.choice(["se", "two-sided", "lower", "upper"])
            level = rng.choice([0.9, 0.95, 0.975])
            a, b = rng.uniform(0.5, 30.0), rng.uniform(0.5, 30.0)
            extra = {
                "se": {"se": rng.uniform(0.5, 25.0)},
                "two-sided": {"ci_lo": x - a, "ci_hi": x + b, "ci_level": level},
                "lower": {"ci_lo": x - a, "ci_level": level},
                "upper": {"ci_hi": x + b, "ci_level": level},
            }[how]
            rows.append(make_row(f"r{p}-{i}", x, pool=f"POOL{p}", **extra))
    return rows


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(_fixed_pools(), id="fixed"),
        pytest.param(_random_pools(449), id="random-449"),
        pytest.param(_random_pools(2026), id="random-2026"),
    ],
)
def test_shrinkage_matches_dersimonian_laird_per_pool(rows):
    out = shrink(rows)
    assert len(out) == len(rows)
    assert_shrunk(out, expected_shrunk(rows))
    for before in rows:  # copies: only the shrunk value and its lower bound (#1161) change
        after = by_id(out)[before.option_id]
        assert after == dataclasses.replace(
            before,
            shrunk_per_100=after.shrunk_per_100,
            shrunk_lo_per_100=after.shrunk_lo_per_100,
        )
    assert_shrunk(shrink(list(reversed(rows))), expected_shrunk(rows))


def test_the_fixed_pools_cover_both_branches_of_tau2():
    rows = by_id(_fixed_pools())

    def tau2(ids):
        return dersimonian_laird(
            [rows[i].return_per_100 for i in ids], [expected_se(rows[i]) for i in ids]
        )

    assert tau2(["w1", "w2", "w3", "w4", "w5"])[0] > 0
    assert tau2(["p1", "p2", "p3"])[0] > 0
    t2, mu, _ = tau2(["n1", "n2", "n3"])
    assert t2 == 0 and abs(mu - (50.0 + 51.0 + 49.5) / 3) > 0.01  # weighted, not simple mean
    for oid in ("n1", "n2", "n3"):
        assert by_id(shrink(list(rows.values())))[oid].shrunk_per_100 == pytest.approx(mu, abs=TOL)


def test_shrinkage_pulls_rows_toward_the_pool_mean():
    rows = three_win_rows()
    tau2, mu, _ = dersimonian_laird([70.0, 80.0, 90.0], [5.0, 5.0, 5.0])
    assert tau2 == pytest.approx(75.0, abs=TOL) and mu == pytest.approx(80.0, abs=TOL)

    got = by_id(shrink(rows))
    assert [got[o].shrunk_per_100 for o in ("win-70", "win-80", "win-90")] == pytest.approx(
        [72.5, 80.0, 87.5], abs=TOL
    )
    for oid, x in (("win-70", 70.0), ("win-90", 90.0)):  # tau^2 implied by the shrinkage factor
        factor = (got[oid].shrunk_per_100 - 80.0) / (x - 80.0)
        assert factor * 25.0 / (1.0 - factor) == pytest.approx(75.0, abs=1e-6)


def test_pure_noise_shrinks_every_row_to_the_pool_mean():
    rows = [
        make_row("noise-a", 78.0, 5.0),
        make_row("noise-b", 80.0, 5.0),
        make_row("noise-c", 82.0, 5.0),
    ]
    assert dersimonian_laird([78.0, 80.0, 82.0], [5.0] * 3)[0] == 0.0
    out = shrink(rows)
    for r in out:
        assert r.shrunk_per_100 == pytest.approx(80.0, abs=TOL)
    assert ranked_ids(rank(out)) == [(1, "noise-c"), (2, "noise-b"), (3, "noise-a")]


def test_a_noisier_row_shrinks_more():
    ses = [2.0, 5.0, 10.0, 20.0]
    rows = [make_row(f"hi-se{int(s)}", 90.0, s) for s in ses]
    rows += [make_row(f"lo-se{int(s)}", 70.0, s) for s in ses]  # mirrors pin the pool mean at 80
    tau2, mu, _ = dersimonian_laird([r.return_per_100 for r in rows], [r.se_per_100 for r in rows])
    assert tau2 > 0 and mu == pytest.approx(80.0, abs=TOL)

    out = shrink(rows)
    assert_shrunk(out, expected_shrunk(rows))
    got = by_id(out)
    distance = [got[f"hi-se{int(s)}"].shrunk_per_100 - 80.0 for s in ses]
    assert all(0 < d < 10.0 for d in distance)
    assert distance == sorted(distance, reverse=True)  # larger se, nearer the mean
    assert distance[-1] < distance[0] - 1.0  # se 20 ends well nearer the mean than se 2


def test_pools_shrink_separately():
    win = three_win_rows()
    place = [
        make_row("place-a", 55.0, 3.0, pool="PLACE"),
        make_row("place-b", 75.0, 6.0, pool="PLACE"),
        make_row("place-c", 61.0, 2.5, pool="PLACE"),
        make_row("place-d", 300.0, 1.0, pool="PLACE"),
    ]
    together = dersimonian_laird(
        [r.return_per_100 for r in win + place], [r.se_per_100 for r in win + place]
    )[2]
    assert abs(together[0] - 72.5) > 1.0  # premise: one pooled fit would move the WIN rows

    alone = by_id(shrink(win))
    mixed = shrink(place[:2] + win + place[2:])
    for oid, value in zip(("win-70", "win-80", "win-90"), (72.5, 80.0, 87.5), strict=True):
        assert by_id(mixed)[oid].shrunk_per_100 == pytest.approx(value, abs=TOL)
        assert by_id(mixed)[oid].shrunk_per_100 == pytest.approx(alone[oid].shrunk_per_100, abs=TOL)
    assert_shrunk(mixed, expected_shrunk(win) | expected_shrunk(place))


def test_a_lone_row_and_a_row_without_se_keep_their_raw_return():
    rows = [
        make_row("lone-forecast", 55.0, 4.0, pool="FORECAST"),
        make_row("win-no-se", 85.0),
        *three_win_rows(),
        make_row("place-se", 60.0, 4.0, pool="PLACE"),
        make_row("place-no-se", 90.0, pool="PLACE"),
        make_row("no-pool", 77.0, 3.0, pool=None),
    ]
    got = by_id(shrink(rows))
    assert got["lone-forecast"].shrunk_per_100 == pytest.approx(55.0, abs=TOL)
    assert got["place-se"].shrunk_per_100 == pytest.approx(60.0, abs=TOL)  # its pool has k = 1
    for oid in ("win-no-se", "place-no-se", "no-pool"):
        assert got[oid].shrunk_per_100 is None
        assert got[oid].return_per_100 == by_id(rows)[oid].return_per_100
    assert [got[o].shrunk_per_100 for o in ("win-70", "win-80", "win-90")] == pytest.approx(
        [72.5, 80.0, 87.5], abs=TOL
    )
    # #1161: a row without a se no longer ranks on its raw return; it is listed, unranked
    ranked = rank(list(got.values()))
    assert [(r.rank, r.row.option_id) for r in ranked if r.rank is not None] == [
        (1, "win-90"),  # shrunk 87.5
        (2, "win-80"),  # shrunk 80
        (3, "no-pool"),  # raw 77: a se but no pool
        (4, "win-70"),  # shrunk 72.5
        (5, "place-se"),  # 60
        (6, "lone-forecast"),  # 55
    ]
    assert ranked_ids(ranked)[:6] == [(r.rank, r.row.option_id) for r in ranked if r.rank]
    unranked = {r.row.option_id: r.unranked_reason for r in ranked if r.rank is None}
    no_se = leaderboard.UNRANKED_NO_SE
    assert unranked == {"place-no-se": no_se, "win-no-se": no_se}


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"ret": 100.0, "ci_lo": 90.0, "ci_hi": 110.0, "ci_level": 0.95},
                     20 / (2 * z_of(0.95)), id="both-bounds"),
        pytest.param({"ret": 100.0, "ci_lo": 90.0, "ci_level": 0.95}, 10 / z_of(0.95), id="lower"),
        pytest.param({"ret": 100.0, "ci_hi": 110.0, "ci_level": 0.95}, 10 / z_of(0.95), id="upper"),
        pytest.param({"ret": 50.0, "ci_lo": 41.0, "ci_hi": 63.0, "ci_level": 0.975},
                     22 / (2 * z_of(0.975)), id="asymmetric-both"),
        pytest.param({"ret": 50.0, "ci_lo": 41.0, "ci_level": 0.975},
                     9 / z_of(0.975), id="asym-lower"),
        pytest.param({"ret": 50.0, "ci_hi": 63.0, "ci_level": 0.975},
                     13 / z_of(0.975), id="asym-upper"),
        pytest.param({"ret": 12.0, "ci_lo": 0.0, "ci_level": 0.9}, 12 / z_of(0.9), id="zero-bound"),
        pytest.param({"ret": 100.0, "se": 3.3, "ci_lo": 90.0, "ci_hi": 110.0, "ci_level": 0.95},
                     3.3, id="se-given-wins"),
        pytest.param({"ret": 100.0}, None, id="nothing"),
    ],
)  # fmt: skip
def test_se_comes_from_one_sided_bounds_when_not_given(fields, expected):
    fields = dict(fields)
    row = make_row("se-row", fields.pop("ret"), fields.pop("se", None), **fields)
    if expected is None:
        assert row.se() is None
    else:
        assert row.se() == pytest.approx(expected, abs=TOL)


def test_the_ticket_se_example_is_6_0796():
    both = make_row("both", 100.0, ci_lo=90.0, ci_hi=110.0, ci_level=0.95)
    lower = make_row("lower", 100.0, ci_lo=90.0, ci_level=0.95)
    assert both.se() == pytest.approx(20 / (2 * 1.6448536), abs=1e-6)
    assert both.se() == pytest.approx(6.0796, abs=1e-4)
    assert lower.se() == pytest.approx(both.se(), abs=TOL)


# --------------------------------------------------------------------------- widely different se

# WIN pools whose standard errors differ so widely (se 1e-8 beside se 5: weights 1e16 beside
# 0.04) that the Context's C, computed as written, cancels to exactly 0 (PR #521 review).
# Comparisons here are relative: the weights span more orders of magnitude than a double holds,
# so two cancellation-free arrangements of the formulas agree only to a few ulps of each value's
# own size (~1e2 here, so ~1e-14 absolute). REL_WIDE = 1e-9 is the ticket's tolerance read
# relative to that size: far above that rounding, far below what a cancelled or half-fixed C
# gives (tau^2 off by a factor of 2 or more, so shrunk values off by whole units).
REL_WIDE = 1e-9

WIDE_WIN_POOLS = [
    pytest.param([70.0, 90.0], [1e-8, 5.0], id="pair-se-1e-8-5"),
    pytest.param([70.0, 90.0, 60.0], [1e-8, 5.0, 7.0], id="triple-se-1e-8-5-7"),
    pytest.param([62.0, 81.0, 95.0], [4.0, 1e-8, 9.0], id="triple-tiny-se-in-middle"),
]


def wide_rows(xs: list[float], ses: list[float]) -> list[LeaderboardRow]:
    """The WIN rows ``wide-<i>`` and an ordinary PLACE pool beside them."""
    rows = [make_row(f"wide-{i}", x, s) for i, (x, s) in enumerate(zip(xs, ses, strict=True))]
    rows += [
        make_row("place-a", 55.0, 3.0, pool="PLACE"),
        make_row("place-b", 75.0, 6.0, pool="PLACE"),
        make_row("place-c", 61.0, 2.5, pool="PLACE"),
    ]
    return rows


@pytest.mark.parametrize(("xs", "ses"), WIDE_WIN_POOLS)
def test_shrinkage_survives_widely_different_standard_errors(xs, ses):
    w = [1.0 / s**2 for s in ses]
    assert c_cross(w) > 0 and c_as_written(w) <= 1e-6 * c_cross(w)  # premise: it cancels here

    rows = wide_rows(xs, ses)
    want = expected_shrunk(rows)
    assert all(v is not None for v in want.values())
    for order in (rows, list(reversed(rows))):
        got = by_id(shrink(order))  # must not raise
        for oid, value in want.items():
            shrunk = got[oid].shrunk_per_100
            assert shrunk is not None and math.isfinite(shrunk), oid
            assert shrunk == pytest.approx(value, rel=REL_WIDE), oid


def test_a_near_degenerate_pair_matches_the_two_row_closed_form():
    # The helper's cancellation-free C is the Context's C: on every ordinary pool the two agree.
    for rows in (_fixed_pools(), _random_pools(449), _random_pools(2026), three_win_rows()):
        for members in (m for m in pools_of(rows).values() if len(m) > 1):
            xs = [m.return_per_100 for m in members]
            ses = [expected_se(m) for m in members]
            assert c_cross([1 / s**2 for s in ses]) == pytest.approx(
                c_as_written([1 / s**2 for s in ses]), rel=1e-12
            )
            t_a, mu_a, s_a = dersimonian_laird(xs, ses, c_of=c_as_written)
            t_b, mu_b, s_b = dersimonian_laird(xs, ses)
            assert t_b == pytest.approx(t_a, rel=1e-12, abs=1e-12)
            assert mu_b == pytest.approx(mu_a, rel=1e-12)
            assert s_b == pytest.approx(s_a, rel=1e-12)

    # k = 2 by hand: Q = d^2 / (v1 + v2) and C = 2 / (v1 + v2), so tau^2 = (d^2 - v1 - v2) / 2.
    x1, x2, se1, se2 = 70.0, 90.0, 1e-8, 5.0
    v1, v2 = se1**2, se2**2
    tau2 = ((x2 - x1) ** 2 - v1 - v2) / 2
    mu = (x1 * (v2 + tau2) + x2 * (v1 + tau2)) / (v1 + v2 + 2 * tau2)
    by_hand = [mu + tau2 / (tau2 + v) * (x - mu) for x, v in ((x1, v1), (x2, v2))]
    assert (tau2, mu) == pytest.approx((187.5, 79.375), rel=REL_WIDE)
    assert by_hand == pytest.approx([70.0, 88.75], rel=REL_WIDE)
    t, m, s = dersimonian_laird([x1, x2], [se1, se2])
    assert (t, m) == pytest.approx((tau2, mu), rel=REL_WIDE)
    assert s == pytest.approx(by_hand, rel=REL_WIDE)

    got = by_id(shrink([make_row("near-exact", x1, se1), make_row("noisy", x2, se2)]))
    assert got["near-exact"].shrunk_per_100 == pytest.approx(70.0, rel=REL_WIDE)
    assert got["noisy"].shrunk_per_100 == pytest.approx(88.75, rel=REL_WIDE)


def test_a_pool_with_widely_different_standard_errors_renders_and_writes(tmp_path):
    rows = [*wide_rows([70.0, 90.0, 60.0], [1e-8, 5.0, 7.0]), make_row("wide-none", family="fb")]
    want = expected_shrunk(rows)
    order = sorted((o for o, v in want.items() if v is not None), key=lambda o: -want[o])
    assert order[:2] == ["wide-1", "wide-0"]  # premise: 87.42 then 70.00

    for public in (False, True):
        text = render_markdown(rows, title=TITLE, public=public)
        target = tmp_path / ("public" if public else "private") / "leaderboard.md"
        assert write_leaderboard(target, rows, title=TITLE, public=public) == target
        assert target.read_text(encoding="utf-8") == text
        positions = [text.index(table_line(text, oid)) for oid in [*order, "wide-none"]]
        assert positions == sorted(positions), public
        for position, oid in enumerate(order, start=1):
            line = cells(table_line(text, oid))
            assert line[0] == str(position), (public, oid)
            assert f"{want[oid]:.2f}" in line, (public, oid)


# --------------------------------------------------------------------------- withholding


@pytest.mark.parametrize(
    ("sources", "licensed", "withheld"),
    [
        pytest.param(("JRA-VAN",), False, True, id="JRA-VAN"),
        pytest.param(("jrdb-kyi",), False, True, id="jrdb-kyi"),
        pytest.param(("netkeiba", "JRDB"), False, True, id="second-source"),
        pytest.param(("ＪＲＡ－ＶＡＮ",), False, True, id="fullwidth"),
        pytest.param(("Jra Van",), False, True, id="spaced"),
        pytest.param(("jra",), True, True, id="licensed-flag"),
        pytest.param(("jra",), False, False, id="jra"),
        pytest.param(("netkeiba", "jra"), False, False, id="netkeiba-jra"),
        pytest.param(("nar",), False, False, id="nar"),
    ],
)
def test_a_withheld_source_in_any_spelling_withholds_the_row(sources, licensed, withheld):
    row = make_row("candidate", 75.0, 5.0, sources=sources, licensed=licensed)
    assert row.withheld == withheld
    anchor = make_row("anchor", 80.0, 5.0)
    kept = {r.option_id for r in public_view([anchor, row])}
    assert kept == ({"anchor"} if withheld else {"anchor", "candidate"})


def test_the_public_view_reshrinks_without_withheld_rows():
    public = three_win_rows()
    secret = make_row("win-secret", 200.0, 5.0, sources=("jrdb",))
    rows = [*public, secret]

    view = public_view(rows)
    assert {r.option_id for r in view} == {"win-70", "win-80", "win-90"}
    assert [by_id(view)[o].shrunk_per_100 for o in ("win-70", "win-80", "win-90")] == pytest.approx(
        [72.5, 80.0, 87.5], abs=TOL
    )
    private = shrink(rows)
    assert_shrunk(private, expected_shrunk(rows))
    for oid, public_value in (("win-70", 72.5), ("win-90", 87.5)):
        assert abs(by_id(private)[oid].shrunk_per_100 - public_value) > 1.0
    # A view of already-shrunk rows reshrinks: the private values do not leak through.
    assert_shrunk(public_view(private), {"win-70": 72.5, "win-80": 80.0, "win-90": 87.5})


WITHHELD_SETS = [
    pytest.param([make_row("x-win", 200.0, 5.0, sources=("jrdb",))], id="same-pool"),
    pytest.param(
        [make_row("x-lic", 10.0, 1.0, pool="PLACE", sources=("jra",), licensed=True)],
        id="licensed-place",
    ),
    pytest.param(
        [
            make_row("x-trio", 33.0, 2.0, pool="TRIO", sources=("JRA-VAN",)),
            make_row("x-nopool", 150.0, 2.0, pool=None, sources=("jrdb-kyi",)),
            make_row("x-failed", sources=("jrdb",), family="fam-x"),
        ],
        id="new-pool-no-pool-unmeasured",
    ),
]


@pytest.mark.parametrize("secret", WITHHELD_SETS)
def test_adding_withheld_rows_changes_no_public_shrunk_value_or_rank(secret):
    base = [*_fixed_pools(), make_row("u-1", family="fam-z")]
    rows = base[:4] + secret + base[4:]

    def summary(ranked):
        return [(r.rank, r.row.option_id, r.row.shrunk_per_100) for r in ranked]

    alone, mixed = summary(rank(public_view(base))), summary(rank(public_view(rows)))
    assert [(a, b) for a, b, _ in mixed] == [(a, b) for a, b, _ in alone]
    for (_, _, x), (_, _, y) in zip(mixed, alone, strict=True):
        assert x == y or x == pytest.approx(y, abs=1e-12)

    text_alone = render_markdown(base, title=TITLE, public=True)
    text_mixed = render_markdown(rows, title=TITLE, public=True)
    for r in base:
        assert table_line(text_mixed, r.option_id) == table_line(text_alone, r.option_id)


def test_the_public_text_carries_no_withheld_figure():
    public = [
        make_row("win-70", 70.0, 5.0, ci_lo=61.78, ci_hi=78.22, ci_level=0.95, n=1200,
                 n_unit="bets", variants=3),
        make_row("win-80", 80.0, 5.0, ci_lo=71.78, ci_hi=88.22, ci_level=0.95, n=1350,
                 n_unit="bets", variants=3),
        make_row("win-90", 90.0, 5.0, ci_lo=81.78, ci_hi=98.22, ci_level=0.95, n=1500,
                 n_unit="bets", variants=3),
    ]  # fmt: skip
    secret = make_row(
        "opt-secret", 123.456, family="fam-secret", sources=("jrdb-zq7feed",), ci_lo=110.111,
        ci_hi=135.789, ci_level=0.95, n=98765, n_unit="bets", n_meetings=77, payout_rate=0.8,
        rule="zq7 rule in words", note="zq7 note", variants=5,
    )  # fmt: skip
    licensed = make_row(
        "opt-licensed", 64.321, 2.0, pool="PLACE", family="fam-licensed", sources=("jra",),
        licensed=True, n=54321, n_unit="races", variants=5,
    )  # fmt: skip
    rows = [public[0], secret, public[1], licensed, public[2]]

    private_values = expected_shrunk(rows)
    forbidden = {"123.456", "123.46", "110.11", "135.79", "98765", "64.32", "54321", "zq7"}
    forbidden |= {"98,765", "54,321"}
    forbidden |= {f"{private_values[o]:.2f}" for o in ("win-70", "win-80", "win-90", "opt-secret")}
    assert not forbidden & {"72.50", "80.00", "87.50"}  # premise: private values differ

    text = render_markdown(rows, title=TITLE, public=True)
    for figure in sorted(forbidden):
        assert figure not in text, figure
    for figure in ("72.50", "80.00", "87.50", "61.78", "98.22"):
        assert figure in text, figure

    before, section = withheld_section(text)
    for oid, family in (("opt-secret", "fam-secret"), ("opt-licensed", "fam-licensed")):
        assert oid in section and family in section
        assert oid not in before
    for r in public:
        assert r.option_id in before and r.option_id not in section

    private = render_markdown(rows, title=TITLE, public=False)
    assert "123.46" in private and has_n(private, 98765)  # the private text holds every row


def test_variants_searched_total_sums_distinct_families_including_withheld():
    rows = [
        make_row("a-1", 70.0, 5.0, family="fam-a", variants=113),
        make_row("a-2", 80.0, 5.0, family="fam-a", variants=113),
        make_row("b-1", 90.0, 5.0, family="fam-b", variants=227),
        make_row("w-1", 65.0, 5.0, family="fam-w", variants=451, sources=("jrdb",)),
    ]
    for public in (True, False):
        text = render_markdown(rows, title=TITLE, public=public)
        assert has_number(text, 113 + 227 + 451), public
        assert not has_number(text, 113 + 113 + 227 + 451), public  # not summed over rows
    assert not has_number(render_markdown(rows, title=TITLE, public=True), 451)


# --------------------------------------------------------------------------- writers


def _rows_with(secret: LeaderboardRow) -> list[LeaderboardRow]:
    return [*three_win_rows(n=1200, n_unit="bets"), secret]


SECRETS = [
    make_row("opt-secret", 123.456, 4.0, sources=("jrdb",), n=98765, n_unit="bets"),
    make_row("opt-secret", 123.456, 4.0, sources=("netkeiba", "JRA-VAN"), n=98765, n_unit="bets"),
    make_row("opt-secret", 123.456, 4.0, sources=("jra",), licensed=True, n=98765, n_unit="bets"),
]


def test_the_private_leaderboard_refuses_the_repository(repo, tmp_path):
    for secret in SECRETS:
        rows = _rows_with(secret)
        before = tree(repo)
        with pytest.raises(LicensedOutputInRepo):
            write_leaderboard(repo / "docs" / "x.md", rows, title=TITLE, public=False)
        assert tree(repo) == before

        target = tmp_path / "data" / "reports" / f"{secret.sources[-1]}-{secret.licensed}.md"
        assert write_leaderboard(target, rows, title=TITLE, public=False) == target
        text = target.read_text(encoding="utf-8")
        assert "123.46" in text and has_n(text, 98765)
        assert tree(repo) == before


def test_the_private_leaderboard_refuses_the_real_repository(tmp_path):
    root = env.repo_root()
    docs = root / "docs"
    assert docs.is_dir()
    name = f"_t449_probe_{uuid.uuid4().hex}.md"
    target = docs / name
    assert not target.exists()
    try:
        with pytest.raises(LicensedOutputInRepo):
            write_leaderboard(target, _rows_with(SECRETS[0]), title=TITLE, public=False)
        assert [p.name for p in docs.iterdir() if name in p.name] == []
    finally:
        for p in docs.iterdir():
            if name in p.name:
                p.unlink()


def test_the_private_writer_passes_every_rows_sources_to_write_report(tmp_path, sources_seen):
    rows = [
        make_row("s-1", 70.0, 5.0, sources=("jra",)),
        make_row("s-2", 80.0, 5.0, sources=("netkeiba", "jra")),
        make_row("s-3", 90.0, 5.0, pool="PLACE", sources=("nar",)),
        make_row("s-4", 60.0, 5.0, sources=("jrdb",)),
        make_row("s-5", sources=("JRA-VAN", "jra")),
    ]
    target = tmp_path / "private" / "leaderboard.md"
    assert write_leaderboard(target, rows, title=TITLE, public=False) == target
    assert target.is_file()
    assert len(sources_seen) == 1
    assert set(sources_seen[0]) >= {"jra", "netkeiba", "nar", "jrdb", "JRA-VAN"}


def test_the_public_writer_writes_only_public_rows_into_the_repository(repo, sources_seen):
    public = [
        make_row("s-1", 70.0, 5.0, sources=("jra",), n=1200, n_unit="bets"),
        make_row("s-2", 80.0, 5.0, sources=("netkeiba", "jra"), n=1350, n_unit="bets"),
        make_row("s-3", 90.0, 5.0, sources=("nar",), n=1500, n_unit="bets"),
    ]
    secrets = [
        make_row("opt-secret", 123.456, 5.0, sources=("jrdb-kyi",), n=98765, n_unit="bets",
                 ci_lo=110.111, ci_hi=135.789, ci_level=0.95),
        make_row("opt-licensed", 64.321, 2.0, pool="PLACE", sources=("keibalab",), licensed=True,
                 n=54321, n_unit="races"),
    ]  # fmt: skip
    cases = [
        ("mixed.md", [public[0], secrets[0], public[1], secrets[1], public[2]], public),
        ("public-only.md", public, public),
        ("withheld-only.md", secrets, []),
    ]
    for name, rows, kept in cases:
        sources_seen.clear()
        target = repo / "docs" / "leaderboards" / name
        assert write_leaderboard(target, rows, title=TITLE, public=True) == target
        assert len(sources_seen) == 1
        assert set(sources_seen[0]) == {s for r in kept for s in r.sources}, name

        text = target.read_text(encoding="utf-8")
        assert text == render_markdown(rows, title=TITLE, public=True)
        for figure in (*("123.456", "123.46", "110.11", "135.79", "98765", "98,765"),
                       *("64.32", "54321", "54,321")):  # fmt: skip
            assert figure not in text, (name, figure)
        if kept:
            for figure in ("72.50", "80.00", "87.50"):
                assert figure in text, (name, figure)
    assert sorted(p.name for p in (repo / "docs" / "leaderboards").iterdir()) == sorted(
        name for name, _, _ in cases
    )


# --------------------------------------------------------------------------- refusals


GOOD = {
    "option_id": "opt-good",
    "family_id": "fam-good",
    "ticket": 449,
    "kind": "rule",
    "pool": "WIN",
    "segment": "class:maiden",
    "rule": "flat ¥100 on the favourite",
    "selection": "decision_time",
    "sources": ("jra",),
    "variants_searched": 3,
    "status": "scored",
    "return_per_100": 90.0,
    "ci_lo": 80.0,
    "ci_hi": 100.0,
    "ci_level": 0.95,
    "n": 400,
    "n_unit": "bets",
}


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"kind": "bogus"}, id="kind"),
        pytest.param({"selection": "hindsight"}, id="selection"),
        pytest.param({"ci_lo": 101.0, "ci_hi": 99.0}, id="ci-lo-above-ci-hi"),
        pytest.param({"n": -1}, id="negative-n"),
        pytest.param({"option_id": ""}, id="empty-option-id"),
        pytest.param({"option_id": "   "}, id="blank-option-id"),
        pytest.param({"variants_searched": 0}, id="variants-0"),
        pytest.param({"variants_searched": -2}, id="variants-negative"),
        pytest.param({"n_unit": "horses"}, id="n-unit"),
    ],
)
def test_bad_rows_are_refused(bad):
    LeaderboardRow(**GOOD)  # premise: the base row is valid
    with pytest.raises(RowRefused):
        LeaderboardRow(**(GOOD | bad))
    assert issubclass(RowRefused, ValueError)
    with pytest.raises(RowRefused):
        rank([LeaderboardRow(**GOOD), LeaderboardRow(**(GOOD | {"return_per_100": 50.0}))])


def test_every_listed_kind_selection_and_unit_is_accepted():
    assert set(KINDS) == {"rule", "comparator", "cell", "model", "member", "other"}
    assert set(SELECTIONS) == {"decision_time", "card_only", "look_ahead", "unknown"}
    assert set(N_UNITS) == {"bets", "races", "days"}
    for kind in KINDS:
        assert LeaderboardRow(**(GOOD | {"kind": kind})).kind == kind
    for selection in SELECTIONS:
        assert LeaderboardRow(**(GOOD | {"selection": selection})).selection == selection
    for unit in (*N_UNITS, None):
        assert LeaderboardRow(**(GOOD | {"n_unit": unit})).n_unit == unit


def test_t11_and_t6_predicted_final_selections_are_accepted(tmp_path, monkeypatch):
    """#792: the checkpoints T-11 and T-6 (the owner's decision 3a, 2026-11-29) are selections
    beside #713's T-10, T-5 and T-2, which stay accepted because their rows are on the record;
    still exactly these labels, not a pattern."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "data"))
    new = ("predicted_final@T-11", "predicted_final@T-6")
    old = ("predicted_final@T-10", "predicted_final@T-5", "predicted_final@T-2")
    assert set(leaderboard.PREDICTED_FINAL_SELECTIONS) == {*new, *old}
    for selection in (*new, *old):
        made = LeaderboardRow(**(GOOD | {"selection": selection}))
        assert made.selection == selection
        assert from_json(to_json([made])) == [made]
    for near_miss in (
        "predicted_final@T-7",
        "predicted_final@T-1",
        "predicted_final@T-12",
        "predicted_final@T-06",
        "predicted_final@T-6 ",
        "predicted_final@T-11.0",
    ):
        with pytest.raises(RowRefused):
            LeaderboardRow(**(GOOD | {"selection": near_miss}))

    # a registry run whose leaderboard block names a new label gives a measured row with it
    path = tmp_path / "reg" / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True)
    reg = Registry(path, holdout_log=tmp_path / "reg" / "holdout_log.jsonl")
    values = {"predicted_final@T-11": 93.5, "predicted_final@T-6": 101.25}
    for selection, value in values.items():
        block = {
            "kind": "rule",
            "pool": "WIN",
            "rule": "synthetic rule",
            "selection": selection,
            "payout_rate": 0.8,
            "ci_level": 0.95,
            "n_unit": "races",
        }
        reg.append(
            RunRecord(
                hypothesis_id="P792",
                family_id="japan-792-synthetic",
                variant=f"r1@{selection.split('@')[1]}",
                ticket=792,
                git_sha="0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c",
                data_builds={"odds": "f" * 64},
                sources=("netkeiba",),
                fold_scheme="in-sample:development-days",
                components={},
                params={"leaderboard": block},
                metrics=(
                    FoldMetric("development", "return_per_100", value, value - 8, value + 8, 30),
                ),
                status="scored",
            )
        )
    got = {r.selection: r for r in rows_from_registry(reg)}
    assert set(got) == set(new)
    for selection, value in values.items():
        assert got[selection].measured and got[selection].return_per_100 == value


# --------------------------------------------------------------------------- JSON


def test_rows_round_trip_through_json():
    rows = [
        LeaderboardRow(
            option_id="opt-full",
            family_id="fam-full",
            ticket=449,
            kind="comparator",
            pool="WIN5",
            segment="class:maiden",
            rule="box of 4 around the favourite, ¥100 flat",
            selection="card_only",
            sources=("jrdb-kyi", "jra"),
            variants_searched=12,
            status="scored",
            return_per_100=0.0,
            ci_lo=0.0,
            ci_hi=3.25,
            ci_level=0.975,
            se_per_100=1e-3,
            n=31,
            n_unit="days",
            n_meetings=12,
            payout_rate=0.7,
            shrunk_per_100=0.1 + 0.2,
            licensed=True,
            note="勝率 note ¥",
        ),
        LeaderboardRow(
            option_id="opt-minimal",
            family_id="fam-min",
            ticket=None,
            kind="other",
            pool=None,
            segment="all",
            rule="nothing yet",
            selection="unknown",
            sources=(),
            variants_searched=1,
            status="failed",
        ),
        make_row("opt-mid", 87.654321, ci_lo=80.0, ci_level=0.9, n=1200, n_unit="bets"),
    ]
    text = to_json(rows)
    assert isinstance(text, str)
    json.loads(text)  # valid JSON
    back = from_json(text)
    assert back == rows
    assert [type(r) for r in back] == [LeaderboardRow] * 3
    assert isinstance(back[0].sources, tuple) and back[0].sources == ("jrdb-kyi", "jra")
    assert type(back[0].n) is int and type(back[0].ticket) is int
    assert back[0].return_per_100 == 0.0 and back[0].ci_lo == 0.0
    assert back[0].shrunk_per_100 == 0.1 + 0.2
    assert back[1].ticket is None and back[1].pool is None and back[1].return_per_100 is None
    assert back[0].withheld and not back[2].withheld
    assert from_json(to_json([])) == []
    assert from_json(to_json(shrink(rows))) == shrink(rows)

    with pytest.raises(RowRefused):  # a tampered file is refused like a bad row
        from_json(text.replace('"comparator"', '"bogus"'))


# ------------------------------------------------------------------------- descriptive rows (#451)
# A descriptive row (``descriptive=True``, default False) is a measurement shown on the board but
# given no D16 rank: WIN5's pool-level day value is a share of the pool paid back to all bettors,
# not a return per ¥100 on a ticket (docs/experiments/win5-carryover-japan.md, "On the
# leaderboard"). ``shrink`` gives it no shrunk value and leaves it out of its pool's estimate;
# ``rank`` gives it rank None, after the ranked rows and before the unmeasured ones, by family id
# then option id. An unmeasured descriptive row has no value to show and sorts with the unmeasured
# rows.


def desc(option_id: str, ret: float | None = None, se: float | None = None, **extra):
    return make_row(option_id, ret, se, descriptive=True, **extra)


def test_a_row_is_not_descriptive_unless_marked():
    assert LeaderboardRow(**GOOD).descriptive is False
    assert LeaderboardRow(**(GOOD | {"descriptive": True})).descriptive is True
    assert make_row("plain", 80.0, 5.0).descriptive is False


DESCRIPTIVE_POOLS = [
    # (ranked rows [(id, return, se)], descriptive rows [(id, return, se)]) in pool WIN5; a
    # descriptive row far from the rest and precise would drag the pool estimate if it counted.
    pytest.param(
        [("w-a", 72.0, 4.0), ("w-b", 81.0, 6.0), ("w-c", 90.0, 3.0)],
        [("d-hi", 300.0, 1.0)],
        id="three-ranked-one-descriptive",
    ),
    pytest.param(
        [("w-a", 60.0, 2.5), ("w-b", 95.0, 9.0)],
        [("d-lo", 5.0, 0.5), ("d-mid", 88.0, 4.0)],
        id="two-ranked-two-descriptive",
    ),
    pytest.param(
        [("w-only", 77.0, 5.0)],
        [("d-a", 140.0, 2.0), ("d-b", 20.0, 3.0)],
        id="a-pool-of-one-once-descriptive-rows-are-out",
    ),
    pytest.param([], [("d-a", 105.0, 1.5), ("d-b", 93.0, 2.0)], id="descriptive-only"),
]


@pytest.mark.parametrize(("ranked", "descriptive"), DESCRIPTIVE_POOLS)
def test_shrink_leaves_descriptive_rows_out_of_the_pool(ranked, descriptive):
    plain = [make_row(oid, x, se, pool="WIN5") for oid, x, se in ranked]
    marked = [desc(oid, x, se, pool="WIN5", shrunk_per_100=999.0) for oid, x, se in descriptive]
    other = [make_row("p-1", 70.0, 3.0, pool="PLACE"), make_row("p-2", 84.0, 2.0, pool="PLACE")]
    rows = [*marked[:1], *plain, *other, *marked[1:]]

    out = shrink(rows)

    assert [r.option_id for r in out] == [r.option_id for r in rows]
    # expected over the non-descriptive rows alone, from the ticket's formulas
    want = expected_shrunk([*plain, *other]) | {r.option_id: None for r in marked}
    assert_shrunk(out, want)
    got = by_id(out)
    for oid, x, _ in descriptive:
        assert got[oid].descriptive is True
        assert got[oid].return_per_100 == pytest.approx(x), "the value itself is kept"
    if len(ranked) == 1:
        assert got[ranked[0][0]].shrunk_per_100 == pytest.approx(ranked[0][1]), "a pool of one"


def test_descriptive_rows_follow_the_ranked_rows_unranked_before_the_unmeasured():
    rows = [
        make_row("u-b", family="fam-b"),
        desc("d-z", 140.0, 2.0, family="fam-a", pool="WIN5"),
        make_row("m-low", 55.0, 3.0, pool=None),
        desc("d-a", 101.0, pool=None, family="fam-b"),
        make_row("m-high", 92.0, 3.0, pool=None),
        desc("d-m", 30.0, 1.0, family="fam-a", pool="WIN5", shrunk_per_100=500.0),
        make_row("u-a", family="fam-a"),
        desc("d-unmeasured", family="fam-a"),
        make_row("m-mid", 70.0, 3.0, pool=None),
    ]
    expected = [
        (1, "m-high"),
        (2, "m-mid"),
        (3, "m-low"),
        (None, "d-m"),
        (None, "d-z"),
        (None, "d-a"),
        (None, "d-unmeasured"),
        (None, "u-a"),
        (None, "u-b"),
    ]

    assert ranked_ids(rank(rows)) == expected
    assert ranked_ids(rank(list(reversed(rows)))) == expected
    assert ranked_ids(rank(shrink(rows))) == expected


@pytest.mark.parametrize("public", [False, True])
def test_descriptive_rows_render_with_their_value_and_no_rank(public):
    ranked = three_win_rows()
    marked = desc(
        "d-win5", 105.0, pool="WIN", ci_lo=102.0, ci_level=0.95, n=4, n_unit="days", variants=7
    )
    rows = [marked, *ranked, make_row("u-none", family="fam-z")]
    if public:
        rows.append(desc("d-secret", 131.79, 2.0, pool="WIN", sources=("jrdb",)))

    text = render_markdown(rows, title=TITLE, public=public)

    want = expected_shrunk(ranked)
    order = sorted((r.option_id for r in ranked), key=lambda oid: -want[oid])
    for position, oid in enumerate(order, start=1):
        line = table_line(text, oid)
        assert cells(line)[0] == str(position)
        assert f"{want[oid]:.2f}" in line, "shrunk over the non-descriptive rows alone"
    line = table_line(text, "d-win5")
    assert not any(ch.isdigit() for ch in cells(line)[0]), "a descriptive row has no rank"
    assert "105.00" in line and "102.00" in line
    assert "4" in cells(line) or "4 days" in cells(line)
    # owner, 2026-11-28: the descriptive row sits in its own section after the ranked table;
    # #1161: the ranked table keeps the ranked rows only, the unmeasured one is in the unranked
    # section with its reason
    ranked_table, desc_table = split_tables(text)
    assert set(body_by_option(ranked_table)) == set(order)
    assert desc_table is not None and set(body_by_option(desc_table)) == {"d-win5"}
    unranked_table = unranked_table_of(text)
    assert unranked_table is not None and set(body_by_option(unranked_table)) == {"u-none"}
    positions = [text.index(table_line(text, oid)) for oid in order]
    assert positions == sorted(positions)
    for oid in ("u-none", "d-win5"):
        assert text.index(table_line(text, oid)) > positions[-1], "after the ranked table"
    assert text.splitlines().index(table_line(text, "d-win5")) > heading_index(
        text, DESCRIPTIVE_HEADING
    )
    head = text[: text.index("| ")]
    assert "descriptive" in head.lower(), "the header says descriptive rows are not ranked"
    if public:
        before, section = withheld_section(text)
        assert "d-secret" not in before and "d-secret" in section
        assert "131.79" not in text


def test_public_view_keeps_public_descriptive_rows_unshrunk():
    ranked = three_win_rows()
    rows = [
        *ranked,
        desc("d-pub", 150.0, 2.0, pool="WIN"),
        desc("d-secret", 160.0, 2.0, pool="WIN", sources=("jrdb",)),
        make_row("w-secret", 99.0, 3.0, sources=("jra-van",)),
    ]

    out = by_id(public_view(rows))

    assert set(out) == {*(r.option_id for r in ranked), "d-pub"}
    assert out["d-pub"].descriptive is True
    assert out["d-pub"].shrunk_per_100 is None
    assert out["d-pub"].return_per_100 == pytest.approx(150.0)
    assert_shrunk([out[r.option_id] for r in ranked], expected_shrunk(ranked))


def test_the_descriptive_flag_round_trips_through_json():
    rows = [
        desc("d-1", 105.0, pool="WIN5", ci_lo=102.0, ci_level=0.95, n=4, n_unit="days"),
        make_row("r-1", 80.0, 5.0),
    ]

    text = to_json(rows)
    back = from_json(text)

    assert back == rows
    assert [r.descriptive for r in back] == [True, False]
    assert [item["descriptive"] for item in json.loads(text)] == [True, False]
    assert from_json(to_json(shrink(rows))) == shrink(rows)
    older = json.loads(to_json([rows[1]]))
    del older[0]["descriptive"]  # a file written before the flag existed
    assert from_json(json.dumps(older))[0].descriptive is False


# ------------------------------------------------------- descriptive section (#451, owner 11-28)
# The owner's instruction (ticket comment, 2026-11-28): ``render_markdown`` and the private
# writer put descriptive rows in their own section, ``## Descriptive, not ranked``, whose value
# column header is "Pool value per ¥100 (descriptive)", never in the ranked table, whose value
# column header is "Return per ¥100 staked". The ranked table keeps the ranked rows and the
# unmeasured non-descriptive rows; the descriptive table lists every descriptive row shown, with
# its value, CI and n and no rank. Public: a withheld descriptive row is in neither table, only in
# ``## Withheld (D21)``, which stays last.

RANKED_HEADER = "Return per ¥100 staked"
DESCRIPTIVE_HEADER = "Pool value per ¥100 (descriptive)"
DESCRIPTIVE_HEADING = "## Descriptive, not ranked"


def md_tables(text: str) -> list[dict]:
    """Each Markdown table in order: its line index, the heading above it (or None), its header
    cells and its body rows as cell lists (the alignment line dropped)."""
    lines = text.splitlines()
    tables: list[dict] = []
    heading = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.strip()
        if line.lstrip().startswith("|"):
            start = i
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(cells(lines[i]))
                i += 1
            body = [b for b in block[1:] if not all(re.fullmatch(r":?-+:?", c) for c in b)]
            tables.append({"at": start, "heading": heading, "header": block[0], "body": body})
            continue
        i += 1
    return tables


def heading_index(text: str, heading: str) -> int:
    found = [i for i, ln in enumerate(text.splitlines()) if ln.strip() == heading]
    assert len(found) == 1, f"expected one {heading!r} heading, got {len(found)}"
    return found[0]


def is_unranked_table(table: dict) -> bool:
    """#1161: the unranked section's table names each row's reason in a column headed "Reason"."""
    return any(c.strip().lower() == "reason" for c in table["header"])


def unranked_table_of(text: str) -> dict | None:
    found = [t for t in md_tables(text) if is_unranked_table(t)]
    assert len(found) <= 1, f"expected at most one table with a Reason column, got {len(found)}"
    return found[0] if found else None


def split_tables(text: str) -> tuple[dict, dict | None]:
    """(the ranked table, the descriptive section's table or None)."""
    tables = md_tables(text)
    ranked = [t for t in tables if RANKED_HEADER in t["header"] and not is_unranked_table(t)]
    assert len(ranked) == 1, f"expected one table headed {RANKED_HEADER!r}, got {len(ranked)}"
    descriptive = [t for t in tables if DESCRIPTIVE_HEADER in t["header"]]
    assert len(descriptive) <= 1
    for t in tables:
        assert DESCRIPTIVE_HEADER not in t["header"] or RANKED_HEADER not in t["header"]
    return ranked[0], (descriptive[0] if descriptive else None)


def body_by_option(table: dict) -> dict[str, list[str]]:
    """option id -> the row's cells, the option id read from the Option column."""
    col = table["header"].index("Option")
    return {row[col]: row for row in table["body"]}


def rankable(r: LeaderboardRow, *, min_bets: int = 1000, min_meetings: int = 100) -> bool:
    """#1161's rule, written here: measured, not descriptive, a positive se, and at least
    ``min_bets`` bets (``n`` in bets or races: a race measured holds a bet) or ``min_meetings``
    meetings; an unknown size counts 0."""
    se = expected_se(r)
    if not r.measured or r.descriptive or se is None or se <= 0:
        return False
    bets = r.n if (r.n is not None and r.n_unit in ("bets", "races")) else 0
    return bets >= min_bets or (r.n_meetings or 0) >= min_meetings


def assert_sections(text: str, rows: list[LeaderboardRow], *, public: bool) -> None:
    """The layout over ``rows`` as given (before shrinkage), with expectations derived here."""
    shown = [r for r in rows if not (public and r.withheld)]
    withheld = [r for r in rows if public and r.withheld]
    plain = [r for r in shown if not r.descriptive]
    marked = [r for r in shown if r.descriptive]
    want = expected_shrunk(plain)

    ranked, desc_table = split_tables(text)
    assert ranked["header"].count(RANKED_HEADER) == 1
    assert DESCRIPTIVE_HEADER not in ranked["header"]

    # the ranked table: the rankable rows only (#1161), numbered by shrunk value; every other
    # non-descriptive row is in the unranked table with a reason
    got = body_by_option(ranked)
    measured = [r for r in plain if rankable(r)]
    assert set(got) == {r.option_id for r in measured}, "the ranked table holds ranked rows only"
    assert len(ranked["body"]) == len(measured)
    rest = [r for r in plain if not rankable(r)]
    unranked_table = unranked_table_of(text)
    if rest:
        assert unranked_table is not None, "no unranked section for the rows not ranked"
        ugot = body_by_option(unranked_table)
        assert set(ugot) == {r.option_id for r in rest}
        reason_col = next(
            i for i, c in enumerate(unranked_table["header"]) if c.strip().lower() == "reason"
        )
        for r in rest:
            assert ugot[r.option_id][reason_col] not in ("", "—"), r.option_id
            if "Rank" in unranked_table["header"]:
                rank_cell = ugot[r.option_id][unranked_table["header"].index("Rank")]
                assert not any(ch.isdigit() for ch in rank_cell), r.option_id
            if r.measured:
                assert f"{r.return_per_100:.2f}" in ugot[r.option_id], "its return is shown"
    elif unranked_table is not None:
        assert unranked_table["body"] == []
    order = sorted(
        measured,
        key=lambda r: (
            -(want[r.option_id] if want[r.option_id] is not None else r.return_per_100),
            -r.return_per_100,
            r.option_id,
        ),
    )
    rank_col = ranked["header"].index("Rank")
    value_col = ranked["header"].index(RANKED_HEADER)
    for position, r in enumerate(order, start=1):
        assert got[r.option_id][rank_col] == str(position), r.option_id
        assert got[r.option_id][value_col] == f"{r.return_per_100:.2f}", r.option_id
    ranked_order = [row[ranked["header"].index("Option")] for row in ranked["body"]]
    assert ranked_order[: len(order)] == [r.option_id for r in order]

    # the descriptive section: every descriptive row shown, unranked, with value, CI and n
    if marked:
        at = heading_index(text, DESCRIPTIVE_HEADING)
        assert at > ranked["at"], "the descriptive section follows the ranked table"
        assert desc_table is not None, f"no table headed {DESCRIPTIVE_HEADER!r}"
        assert desc_table["heading"] == DESCRIPTIVE_HEADING
        assert desc_table["at"] > at
        assert RANKED_HEADER not in desc_table["header"]
        dgot = body_by_option(desc_table)
        assert set(dgot) == {r.option_id for r in marked}
        assert len(desc_table["body"]) == len(marked)
        dvalue = desc_table["header"].index(DESCRIPTIVE_HEADER)
        dorder = [row[desc_table["header"].index("Option")] for row in desc_table["body"]]
        measured_marked = sorted(
            (r for r in marked if r.measured), key=lambda r: (r.family_id, r.option_id)
        )
        assert [o for o in dorder if by_id(marked)[o].measured] == [
            r.option_id for r in measured_marked
        ], "descriptive rows by family id then option id"
        for r in marked:
            line = dgot[r.option_id]
            if "Rank" in desc_table["header"]:
                rank_cell = line[desc_table["header"].index("Rank")]
                assert not any(ch.isdigit() for ch in rank_cell), "a descriptive row has no rank"
            if r.measured:
                assert line[dvalue] == f"{r.return_per_100:.2f}", r.option_id
            joined = " | ".join(line)
            for bound in (r.ci_lo, r.ci_hi):
                if bound is not None:
                    assert f"{bound:.2f}" in joined, (r.option_id, bound)
            if r.n is not None:
                assert any(c in (str(r.n), f"{r.n} {r.n_unit}") for c in line), r.option_id
    elif desc_table is not None:
        assert desc_table["body"] == [] or all(
            not any(r.option_id in " ".join(b) for r in rows) for b in desc_table["body"]
        )

    if public:
        before, section = withheld_section(text)
        lines = text.splitlines()
        w_at = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "## withheld (d21)")
        assert all(t["at"] < w_at for t in md_tables(text)), "the withheld section stays last"
        if marked:
            assert heading_index(text, DESCRIPTIVE_HEADING) < w_at
        for r in withheld:
            assert r.option_id not in before and r.option_id in section


SECTION_CASES = [
    pytest.param(
        [
            *three_win_rows(),
            desc("d-win5", 105.0, pool="WIN", ci_lo=102.0, ci_level=0.95, n=4, n_unit="days"),
            make_row("u-none", family="fam-z"),
        ],
        id="one-descriptive-beside-three-ranked",
    ),
    pytest.param(
        [
            make_row("p-1", 64.5, 3.0, pool="PLACE", family="fam-p", n=310, n_unit="bets"),
            make_row("p-2", 88.25, 2.0, pool="PLACE", family="fam-p"),
            make_row("e-1", 71.0, pool="EXACTA", family="fam-e"),
            desc(
                "d-carry-1",
                212.4,
                pool="WIN5",
                family="fam-w",
                ci_lo=180.6,
                ci_hi=240.1,
                ci_level=0.9,
                n=17,
                n_unit="days",
            ),
            desc("d-base", 63.3, 1.5, pool="WIN5", family="fam-c", ci_lo=60.9, ci_level=0.95),
            desc("d-carry-0", 41.8, pool="WIN5", family="fam-w", n=233, n_unit="days"),
            desc("d-empty", family="fam-w"),
            make_row("u-a", family="fam-a"),
            make_row("u-b", family="fam-b", pool=None),
        ],
        id="three-families-of-descriptive-with-an-unmeasured-one",
    ),
    pytest.param(
        [
            make_row("solo", 93.0, 4.0, pool="WIDE"),
            desc("d-only", 333.33, pool="WIN5", family="fam-d", ci_hi=350.0, ci_level=0.95),
        ],
        id="a-descriptive-row-above-every-ranked-value",
    ),
    pytest.param(
        [
            make_row("k-1", 55.0, 6.0, pool="TRIO"),
            make_row("k-2", 120.5, 9.0, pool="TRIO"),
            make_row("k-3", 82.0, 2.0, pool="TRIO"),
            make_row("u-x", family="fam-x"),
        ],
        id="no-descriptive-row",
    ),
]


@pytest.mark.parametrize("public", [False, True])
@pytest.mark.parametrize("rows", SECTION_CASES)
def test_descriptive_rows_render_in_their_own_section_never_in_the_ranked_table(rows, public):
    extra = [
        desc("d-secret", 131.79, 2.0, pool="WIN5", family="fam-s", sources=("jrdb",), n=5432),
        make_row("r-secret", 97.31, 3.0, pool="WIN", sources=("JRA-VAN",)),
    ]
    rows = [*rows, *extra] if public else rows

    text = render_markdown(rows, title=TITLE, public=public)

    assert_sections(text, rows, public=public)
    if public:
        for figure in ("131.79", "97.31", "5432", "5,432"):
            assert figure not in text, "a withheld figure reached the public text"


def test_the_private_writer_puts_descriptive_rows_in_their_own_section(repo, tmp_path):
    rows = [
        make_row("w-1", 76.0, 4.0, family="fam-a"),
        make_row("w-2", 91.5, 3.0, family="fam-a"),
        make_row("w-licensed", 84.0, 5.0, family="fam-l", sources=("jrdb",)),
        desc("d-day", 118.6, pool="WIN5", family="fam-w", ci_lo=99.4, ci_level=0.95, n=9),
        desc("d-licensed", 47.7, pool="WIN5", family="fam-k", sources=("jrdb",), n=61),
        make_row("u-1", family="fam-u"),
    ]
    before = tree(repo)
    target = tmp_path / "data" / "reports" / "leaderboard-japan.md"

    assert write_leaderboard(target, rows, title=TITLE, public=False) == target

    text = target.read_text(encoding="utf-8")
    assert_sections(text, rows, public=False)
    _, desc_table = split_tables(text)
    assert set(body_by_option(desc_table)) == {"d-day", "d-licensed"}, "private shows them all"
    assert "47.70" in text and "84.00" in text
    assert tree(repo) == before


# ------------------------------------------ rank only rows with a se and enough bets or meetings
# #1161 (owner, 2026-12-05: "get rid of 1 bets on the leaderboard"). Contract pinned here:
#
# - ``leaderboard.MIN_BETS == 1000``, ``leaderboard.MIN_MEETINGS == 100``.
# - ``rank(rows, *, min_bets=MIN_BETS, min_meetings=MIN_MEETINGS)``: a measured, non-descriptive
#   row is ranked only when ``row.se()`` is positive and it has at least ``min_bets`` bets (``n``
#   with ``n_unit`` "bets" or "races": every race measured holds a bet; ``n`` in days is left
#   open, untested) or at least ``min_meetings`` meetings (``n_meetings``); a size the row does
#   not give counts as 0. The ranked rows come first, numbered 1..k in #449's order (the
#   shrunk value, else raw, then the ties); every other row follows with rank None; none is dropped.
# - ``RankedRow.unranked_reason``: None on a ranked row; on an unranked non-descriptive row
#   ``leaderboard.UNRANKED_UNMEASURED`` (no return), else ``UNRANKED_NO_SE`` (no positive se),
#   else ``UNRANKED_UNDER_MINIMUM``; three distinct non-blank strings.
# - ``shrink`` also sets ``shrunk_lo_per_100``, the shrunk value's one-sided lower bound at the
#   row's ``ci_level``: below the shrunk value, further below it the larger the row's se within a
#   pool, ``return - z * se`` for a pool of one, None without a shrunk value or a level; an
#   incoming value is ignored. It is a ``LeaderboardRow`` field, so the JSON carries it.
# - ``render_markdown(rows, *, title, public, min_bets=MIN_BETS, min_meetings=MIN_MEETINGS)``:
#   the ranked table (headed "Return per ¥100 staked") holds the ranked rows only, each line with
#   its shrunk lower bound; every other non-descriptive row shown is in one table with a "Reason"
#   column (a measured row with its return); descriptive rows keep their own section.
# - ``snooping.spa_vs_break_even(returns, *, clusters, order, block_size, n_boot, seed,
#   variants_searched) -> SPAResult``: ``returns`` a race x variant frame of returns per ¥100
#   staked; Hansen's SPA (the consistent p) on the per-meeting sums, in date order, of the losses
#   100 - return against a benchmark of 0 (break-even), with ``snooping.spa``'s bootstrap.
#   ``family_size`` is ``variants_searched``, which must be at least the number of columns
#   (``ValueError``); above it (inherited variants) the p-value rises, never falls, within [0, 1].
# - ``LeaderboardRow.family_spa_p``: a float in [0, 1] or None (``RowRefused`` otherwise), carried
#   by the JSON (a file without it reads None). ``rows_from_registry`` sets it on every row of a
#   family from the latest development ``family_spa_p`` metric any run of the family recorded;
#   that metric gives no row of its own.
# - Both texts carry a table with a "Family" column and a column whose header names "SPA": one
#   line per family shown, its p-value or "—"; the public text shows no withheld family's p-value.

GATE_CASES = [
    # option, return, se, n bets, n_meetings, pool, reason under the default minima (None: ranked)
    ("one-bet", 4200.0, None, 1, 1, "WIN", "no_se"),
    ("one-race-se", 900.0, 300.0, 1, 1, "TRIO", "under"),
    ("se-zero", 150.0, 0.0, 5000, 300, "QUINELLA", "no_se"),
    ("bets-999", 130.0, 9.0, 999, 99, "WIDE", "under"),
    ("no-size", 110.0, 5.0, None, None, "EXACTA", "under"),
    ("bets-1000", 95.0, 3.0, 1000, 20, "WIN", None),
    ("races-1200", 93.0, 3.5, 1200, 30, "WIN", None),
    ("meetings-100", 97.0, 4.0, 300, 100, "WIN", None),
    ("meetings-only", 91.0, 2.5, None, 180, "WIN", None),
    ("both", 90.0, 2.0, 8000, 400, "WIN", None),
    ("unmeasured", None, None, None, None, "WIN", "unmeasured"),
]


def gate_rows() -> list[LeaderboardRow]:
    rows = []
    for oid, ret, se, n, meetings, pool, _ in GATE_CASES:
        unit = None if n is None else ("races" if oid.startswith("races-") else "bets")
        size = {"n": n, "n_unit": unit, "n_meetings": meetings}
        rows.append(make_row(oid, ret, se, pool=pool, family=f"fam-{oid}", **size))
    return rows


def reason_constants() -> dict[str, str]:
    return {
        "unmeasured": leaderboard.UNRANKED_UNMEASURED,
        "no_se": leaderboard.UNRANKED_NO_SE,
        "under": leaderboard.UNRANKED_UNDER_MINIMUM,
    }


def test_the_minimum_defaults_are_the_tickets():
    assert leaderboard.MIN_BETS == 1000
    assert leaderboard.MIN_MEETINGS == 100
    reasons = reason_constants()
    assert len(set(reasons.values())) == 3
    assert all(isinstance(v, str) and v.strip() for v in reasons.values())


def test_a_one_bet_row_is_unranked_and_listed():
    one_bet = make_row("one-bet", 4200.0, n=1, n_unit="bets", n_meetings=1, family="fam-1")
    board = [*three_win_rows(), one_bet, make_row("u-none", family="fam-z")]
    for rows in (board, list(reversed(board)), shrink(board)):
        ranked = rank(rows)
        assert sorted(r.row.option_id for r in ranked) == sorted(r.option_id for r in board)
        got = {r.row.option_id: r for r in ranked}
        assert got["one-bet"].rank is None
        assert got["one-bet"].unranked_reason == leaderboard.UNRANKED_NO_SE
        assert [r.row.option_id for r in ranked if r.rank is not None] == [
            "win-90",
            "win-80",
            "win-70",
        ]
        assert [r.rank for r in ranked[:3]] == [1, 2, 3]
        assert all(r.unranked_reason is None for r in ranked[:3])

    for public in (False, True):
        text = render_markdown(board, title=TITLE, public=public)
        ranked_table, _ = split_tables(text)
        assert "one-bet" not in body_by_option(ranked_table), public
        unranked = unranked_table_of(text)
        assert unranked is not None and "one-bet" in body_by_option(unranked), public
        assert "4200.00" in body_by_option(unranked)["one-bet"], "listed with its return"


# minima -> the options ranked
DEFAULT_RANKED = {"bets-1000", "races-1200", "meetings-100", "meetings-only", "both"}
GATE_MINIMA = [
    pytest.param({}, DEFAULT_RANKED, id="defaults"),
    pytest.param({"min_bets": 1000, "min_meetings": 100}, DEFAULT_RANKED, id="defaults-named"),
    pytest.param(
        {"min_bets": 50, "min_meetings": 10},
        {"bets-999", "bets-1000", "races-1200", "meetings-100", "meetings-only", "both"},
        id="loose",
    ),
    pytest.param({"min_bets": 5000, "min_meetings": 200}, {"both"}, id="strict"),
    pytest.param({"min_bets": 1, "min_meetings": 10_000}, {"one-race-se", "bets-999",
                 "bets-1000", "races-1200", "meetings-100", "both"}, id="bets-only"),
    pytest.param({"min_bets": 10**9, "min_meetings": 100},
                 {"meetings-100", "meetings-only", "both"}, id="meetings-only"),
]  # fmt: skip


@pytest.mark.parametrize(("minima", "ranked_ids_want"), GATE_MINIMA)
def test_only_rows_with_a_se_and_enough_bets_or_meetings_rank(minima, ranked_ids_want):
    rows = gate_rows()
    by_option = by_id(rows)
    want_ranked = {
        r.option_id
        for r in rows
        if rankable(
            r, min_bets=minima.get("min_bets", 1000), min_meetings=minima.get("min_meetings", 100)
        )
    }
    assert want_ranked == ranked_ids_want  # premise: the rule as written here

    for given in (rows, list(reversed(rows)), shrink(rows)):
        ranked = rank(given, **minima)
        assert len(ranked) == len(rows), "no row is dropped"
        assert sorted(r.row.option_id for r in ranked) == sorted(by_option)
        top = ranked[: len(ranked_ids_want)]
        assert {r.row.option_id for r in top} == ranked_ids_want, "ranked rows come first"
        assert [r.rank for r in top] == list(range(1, len(ranked_ids_want) + 1))
        reasons = reason_constants()
        for r in ranked:
            oid = r.row.option_id
            if oid in ranked_ids_want:
                assert r.unranked_reason is None, oid
                continue
            assert r.rank is None, oid
            se = expected_se(by_option[oid])
            if by_option[oid].return_per_100 is None:
                want = "unmeasured"
            elif se is None or se <= 0:
                want = "no_se"
            else:
                want = "under"
            assert r.unranked_reason == reasons[want], oid
    if not minima:
        defaults = {oid: reason for oid, *_, reason in GATE_CASES}
        got = {r.row.option_id: r.unranked_reason for r in rank(rows)}
        assert got == {
            oid: (None if reason is None else reason_constants()[reason])
            for oid, reason in defaults.items()
        }


def shrunk_order_rows() -> list[LeaderboardRow]:
    win = [
        ("s-noisy-high", 135.0, 30.0),
        ("s-precise", 112.0, 2.0),
        ("s-mid", 104.0, 3.0),
        ("s-low", 86.0, 2.5),
        ("s-noisy-low", 60.0, 25.0),
    ]
    place = [("p-a", 95.0, 1.5), ("p-b", 128.0, 22.0), ("p-c", 80.0, 2.0)]
    rows = [make_row(oid, x, se, pool="WIN", n=4000, n_unit="bets") for oid, x, se in win]
    rows += [make_row(oid, x, se, pool="PLACE", n_meetings=150) for oid, x, se in place]
    return rows


def test_ranking_is_by_the_shrunk_estimate_not_the_raw_return():
    # a row with no se has no shrunk estimate: it no longer ranks on its raw return (#449 put
    # this 150 first), it is listed unranked
    raw_only = make_row("s-raw-only", 150.0, pool="WIN", n=6000, n_unit="bets")
    rows = shrunk_order_rows()
    want = expected_shrunk(rows)
    by_shrunk = sorted(want, key=lambda oid: -want[oid])
    by_raw = sorted(want, key=lambda oid: -by_id(rows)[oid].return_per_100)
    assert by_shrunk != by_raw  # premise: the two orders disagree
    assert by_raw[0] == "s-noisy-high" and by_shrunk[0] != "s-noisy-high"

    rows = [*rows[:2], raw_only, *rows[2:]]
    for given in (rows, list(reversed(rows))):
        ranked = rank(shrink(given))
        assert ranked_ids(ranked) == [(i, oid) for i, oid in enumerate(by_shrunk, start=1)] + [
            (None, "s-raw-only")
        ]

    text = render_markdown(rows, title=TITLE, public=False)
    table, _ = split_tables(text)
    got = body_by_option(table)
    col = table["header"].index("Rank")
    assert {oid: got[oid][col] for oid in want} == {
        oid: str(i) for i, oid in enumerate(by_shrunk, start=1)
    }


def test_ranked_rows_carry_the_shrunk_lower_bound():
    level = 0.95
    z = z_of(level)
    win = [("lo-a", 70.0, 2.0), ("lo-b", 95.0, 6.0), ("lo-c", 130.0, 15.0), ("lo-d", 88.0, 4.0)]
    rows = [make_row(oid, x, se, ci_level=level) for oid, x, se in win]
    rows += [make_row(f"pool-{oid}", x, se, pool="TRIO", ci_level=level)
             for oid, x, se in (("a", 78.0, 5.0), ("b", 80.0, 5.0), ("c", 82.0, 5.0))]  # fmt: skip
    rows += [
        make_row("lone", 88.0, 4.0, pool="FORECAST", ci_level=0.9),
        make_row("no-level", 99.0, 3.0, pool="WIDE"),
        make_row("no-se", 140.0, pool="WIN"),
        make_row("u-none", family="fam-z"),
        make_row("junk", 66.0, 3.0, pool="QUINELLA", ci_level=level, shrunk_lo_per_100=999.0),
    ]
    tau2, _, _ = dersimonian_laird([x for _, x, _ in win], [s for _, _, s in win])
    assert tau2 > 0  # premise: the WIN pool is heterogeneous

    out = by_id(shrink(rows))
    for oid in ("lo-a", "lo-b", "lo-c", "lo-d", "pool-a", "pool-b", "pool-c", "lone", "junk"):
        row = out[oid]
        assert row.shrunk_lo_per_100 is not None, oid
        assert row.shrunk_lo_per_100 < row.shrunk_per_100, oid
    gaps = sorted((s, out[oid].shrunk_per_100 - out[oid].shrunk_lo_per_100) for oid, _, s in win)
    assert [g for _, g in gaps] == sorted(g for _, g in gaps), "a noisier row's bound sits lower"
    assert gaps[0][1] < gaps[-1][1]
    assert out["lone"].shrunk_lo_per_100 == pytest.approx(88.0 - z_of(0.9) * 4.0, abs=1e-9)
    assert out["junk"].shrunk_lo_per_100 == pytest.approx(66.0 - z * 3.0, abs=1e-9)
    for oid in ("no-level", "no-se", "u-none"):
        assert out[oid].shrunk_lo_per_100 is None, oid

    text = render_markdown(rows, title=TITLE, public=False)
    for r in rank(shrink(rows)):
        if r.rank is not None and r.row.shrunk_lo_per_100 is not None:
            assert f"{r.row.shrunk_lo_per_100:.2f}" in cells(table_line(text, r.row.option_id))
    assert from_json(to_json(shrink(rows))) == shrink(rows)


@pytest.mark.parametrize("public", [False, True])
def test_the_texts_list_every_unranked_row_in_its_own_section_with_its_reason(public):
    rows = [
        *gate_rows(),
        desc("d-carry", 212.4, pool="WIN5", family="fam-w", ci_lo=180.6, ci_level=0.9),
    ]
    if public:
        rows.append(make_row("secret-small", 777.77, n=2, n_unit="bets", sources=("jrdb",)))

    text = render_markdown(rows, title=TITLE, public=public)

    assert_sections(text, rows, public=public)
    unranked = unranked_table_of(text)
    reason_col = next(i for i, c in enumerate(unranked["header"]) if c.strip().lower() == "reason")
    got = body_by_option(unranked)
    # the 1-bet row (no se) and the under-minimum row say different reasons
    assert got["one-bet"][reason_col] != got["bets-999"][reason_col]
    assert got["one-bet"][reason_col] == got["se-zero"][reason_col]
    assert got["bets-999"][reason_col] == got["no-size"][reason_col]
    others = (got["one-bet"][reason_col], got["bets-999"][reason_col])
    assert got["unmeasured"][reason_col] not in others
    if public:
        assert "777.77" not in text and "secret-small" not in body_by_option(unranked)

    loose = render_markdown(rows, title=TITLE, public=public, min_bets=50, min_meetings=10)
    ranked_table, _ = split_tables(loose)
    assert "bets-999" in body_by_option(ranked_table), "the minima reach the text"
    assert "bets-999" not in body_by_option(unranked_table_of(loose))


# --------------------------------------------------------------- family SPA against break-even

SPA_VARIANTS = ["v-a", "v-b", "v-c", "v-d"]
SPA_MEETINGS, SPA_RACES = 80, 6
SPA_BLOCK, SPA_BOOT, SPA_SEED = 4, 499, 7


def spa_world(edge: float, *, seed: int = 1161):
    """Per-race returns per ¥100 for four variants (one returning about ``edge``, three below
    break-even), win chance 1/8 paying 8x the mean; meeting dates out of label order and the rows
    shuffled, so only a by-date cluster order matches."""
    rng = np.random.default_rng(seed)
    means = np.array([edge, 92.0, 85.0, 78.0])
    wins = rng.random((SPA_MEETINGS * SPA_RACES, len(means))) < 0.125
    values = np.where(wins, means * 8.0, 0.0)
    index = pd.Index([f"M{m:03d}-R{r}" for m in range(SPA_MEETINGS) for r in range(SPA_RACES)])
    labels = np.repeat([f"M{m:03d}" for m in range(SPA_MEETINGS)], SPA_RACES)
    slot = np.repeat([(m * 37) % SPA_MEETINGS for m in range(SPA_MEETINGS)], SPA_RACES)
    dates = pd.Timestamp("2024-01-06") + pd.to_timedelta(slot * 3, unit="D")
    returns = pd.DataFrame(values, index=index, columns=SPA_VARIANTS)
    clusters = pd.Series(labels, index=index)
    order = pd.Series(dates, index=index)
    shuffled = rng.permutation(len(index))
    return returns.iloc[shuffled], clusters.iloc[shuffled[::-1]], order


def arch_spa_p(returns: pd.DataFrame, clusters: pd.Series, order: pd.Series) -> float:
    """The expected p, straight from arch: losses 100 - return summed per meeting, meetings by
    date, benchmark 0, the consistent p."""
    loss = (100.0 - returns).groupby(clusters.reindex(returns.index)).sum()
    first = order.reindex(returns.index).groupby(clusters.reindex(returns.index)).min()
    loss = loss.loc[first.sort_values(kind="stable").index]
    test = SPA(
        np.zeros(len(loss)),
        loss.to_numpy(),
        block_size=SPA_BLOCK,
        reps=SPA_BOOT,
        bootstrap="stationary",
        seed=SPA_SEED,
    )
    test.compute()
    return float(test.pvalues["consistent"])


def family_spa(returns, clusters, order, variants_searched):
    return snooping.spa_vs_break_even(
        returns,
        clusters=clusters,
        order=order,
        block_size=SPA_BLOCK,
        n_boot=SPA_BOOT,
        seed=SPA_SEED,
        variants_searched=variants_searched,
    )


@pytest.mark.parametrize("edge", [140.0, 70.0, 112.0])
def test_family_spa_vs_break_even_is_the_meeting_clustered_spa(edge):
    returns, clusters, order = spa_world(edge)
    want = arch_spa_p(returns, clusters, order)

    got = family_spa(returns, clusters, order, len(SPA_VARIANTS))

    assert got.pvalue == pytest.approx(want, abs=2.0 / SPA_BOOT)
    assert 0.0 <= got.pvalue <= 1.0
    assert got.n_rules == len(SPA_VARIANTS)
    assert got.family_size == len(SPA_VARIANTS)
    assert got.n_clusters == SPA_MEETINGS


def test_the_family_spa_p_separates_an_edge_from_a_null_family():
    p = {edge: arch_spa_p(*spa_world(edge)) for edge in (140.0, 70.0)}
    assert p[140.0] < 0.1 < 0.3 < p[70.0]  # premise, from arch directly
    got = {edge: family_spa(*spa_world(edge), len(SPA_VARIANTS)).pvalue for edge in p}
    assert got[140.0] < got[70.0]
    assert got[140.0] == pytest.approx(p[140.0], abs=2.0 / SPA_BOOT)


def test_inherited_variants_raise_the_family_spa_p_value():
    for edge in (140.0, 112.0):
        returns, clusters, order = spa_world(edge)
        raw = family_spa(returns, clusters, order, len(SPA_VARIANTS))
        assert 0.0 < raw.pvalue < 0.5  # premise: room to rise
        ps = []
        for searched in (4, 5, 8, 40, 400):
            got = family_spa(returns, clusters, order, searched)
            assert got.family_size == searched
            assert got.n_rules == len(SPA_VARIANTS)
            assert 0.0 <= got.pvalue <= 1.0
            ps.append(got.pvalue)
        assert ps == sorted(ps), "more variants searched never lowers the p-value"
        assert ps[0] == pytest.approx(raw.pvalue, abs=1e-12)
        assert ps[3] > ps[0], "forty variants searched, four measured: the p-value rises"
    with pytest.raises(ValueError):
        family_spa(*spa_world(140.0), 3)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), "0.5", True])
def test_family_spa_p_is_checked_and_round_trips_through_json(bad):
    with pytest.raises(RowRefused):
        LeaderboardRow(**(GOOD | {"family_spa_p": bad}))
    assert LeaderboardRow(**GOOD).family_spa_p is None
    rows = [LeaderboardRow(**(GOOD | {"option_id": f"o-{p}", "family_spa_p": p}))
            for p in (0.0, 0.0437, 1.0)]  # fmt: skip
    assert from_json(to_json(rows)) == rows
    assert [r.family_spa_p for r in from_json(to_json(rows))] == [0.0, 0.0437, 1.0]
    older = json.loads(to_json(rows[:1]))
    del older[0]["family_spa_p"]  # a file written before the field existed
    assert from_json(json.dumps(older))[0].family_spa_p is None


def spa_record(family: str, variant: str, metrics: tuple, *, status: str = "scored") -> RunRecord:
    block = {
        "kind": "rule",
        "pool": "WIN",
        "rule": f"synthetic {variant}",
        "selection": "decision_time",
        "payout_rate": 0.8,
        "ci_level": 0.95,
        "n_unit": "bets",
    }
    return RunRecord(
        hypothesis_id="P1161",
        family_id=family,
        variant=variant,
        ticket=1161,
        git_sha="0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c",
        data_builds={"odds": "f" * 64},
        sources=("netkeiba",),
        fold_scheme="in-sample:development-days",
        components={},
        params={"leaderboard": block},
        metrics=metrics,
        status=status,
    )


def test_every_family_carries_its_spa_p_value_from_the_registry(tmp_path):
    path = tmp_path / "reg" / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True)
    reg = Registry(path, holdout_log=tmp_path / "reg" / "holdout_log.jsonl")

    def ret(value, segment=None):
        name = "return_per_100" if segment is None else f"return_per_100[{segment}]"
        return FoldMetric("development", name, value, value - 6.0, value + 6.0, 2400)

    def spa_p(value):
        return FoldMetric("development", "family_spa_p", value, None, None, 120)

    reg.append(spa_record("fam-spa", "v1", (ret(91.0), ret(97.0, "class:maiden"))))
    reg.append(spa_record("fam-spa", "v2", (ret(88.0), spa_p(0.0437))))
    reg.append(spa_record("fam-spa", "v3", (), status="failed"))
    reg.append(spa_record("fam-none", "w1", (ret(84.0),)))
    reg.append(spa_record("fam-other", "x1", (ret(99.0), spa_p(0.6180))))

    rows = rows_from_registry(reg)
    got = {r.option_id: r.family_spa_p for r in rows}
    assert set(got) == {
        "fam-spa/v1",
        "fam-spa/v1[class:maiden]",
        "fam-spa/v2",
        "fam-spa/v3",
        "fam-none/w1",
        "fam-other/x1",
    }, "the SPA metric gives no row of its own"
    assert got == {
        "fam-spa/v1": 0.0437,
        "fam-spa/v1[class:maiden]": 0.0437,
        "fam-spa/v2": 0.0437,
        "fam-spa/v3": 0.0437,
        "fam-none/w1": None,
        "fam-other/x1": 0.6180,
    }

    reg.append(spa_record("fam-spa", "v4", (ret(90.0), spa_p(0.2125))))  # a later family test
    later = {r.option_id: r.family_spa_p for r in rows_from_registry(reg)}
    assert {oid: p for oid, p in later.items() if oid.startswith("fam-spa/")} == {
        oid: 0.2125 for oid in (*(o for o in got if o.startswith("fam-spa/")), "fam-spa/v4")
    }
    assert later["fam-other/x1"] == 0.6180 and later["fam-none/w1"] is None


def families_table(text: str) -> dict[str, str]:
    """family id -> its SPA cell, from the one table with a Family column and an SPA column."""
    found = [
        t
        for t in md_tables(text)
        if "Family" in t["header"] and any("SPA" in c for c in t["header"])
    ]
    assert len(found) == 1, f"expected one families table with an SPA column, got {len(found)}"
    table = found[0]
    fam = table["header"].index("Family")
    spa = next(i for i, c in enumerate(table["header"]) if "SPA" in c)
    out: dict[str, str] = {}
    for row in table["body"]:
        family = row[fam].strip("`")
        assert family not in out, f"{family} listed twice"
        out[family] = row[spa].strip("`")
    return out


@pytest.mark.parametrize("public", [False, True])
def test_the_texts_show_each_familys_spa_p_value(public):
    rows = [
        make_row("a-1", 92.0, 3.0, family="fam-a", family_spa_p=0.0437),
        make_row("a-2", 86.0, 3.0, family="fam-a", family_spa_p=0.0437),
        make_row("b-1", 79.0, 4.0, pool="PLACE", family="fam-b", family_spa_p=0.6180),
        make_row("c-1", family="fam-c"),
        make_row("w-1", 97.0, 3.0, family="fam-w", sources=("jrdb",), family_spa_p=0.0371),
    ]

    text = render_markdown(rows, title=TITLE, public=public)

    got = families_table(text)
    want = {"fam-a": 0.0437, "fam-b": 0.6180, "fam-c": None}
    if not public:
        want["fam-w"] = 0.0371
    for family, p in want.items():
        assert family in got, family
        if p is None:
            assert got[family] in ("—", "-", ""), family
        else:
            assert float(got[family]) == pytest.approx(p, abs=5e-4), family
    if public:
        assert "fam-w" not in got or not re.search(r"\d", got["fam-w"])
        assert "0.0371" not in text and "0.037" not in text
