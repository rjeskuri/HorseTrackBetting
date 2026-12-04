"""Ticket #451: the leaderboard backfilled from the Japan registry's legacy families.

Contract pinned here, module ``horsetrack.countries.japan.research.leaderboard_backfill``:

- ``LEGACY_ADAPTERS``: a mapping family id -> adapter (``core.eval.leaderboard.Adapter``) with
  one entry for each of ``japan-family-l-exotic-pool-choice`` (#81), ``japan-coplacer-place-e15``
  (#83) and ``win5-carryover-v1`` (#135), for ``rows_from_registry(registry, adapters=...)``.
- ``LEGACY_KINDS``: the kind of an unmeasured legacy row, by family.
- ``legacy_rows(registry) -> list[LeaderboardRow]``: ``rows_from_registry(registry,
  adapters=LEGACY_ADAPTERS)`` with the kinds applied and Family L's comparators deduplicated on
  (rule, value, n), keeping the first in append order. It reads the registry and never writes it.

Family L: the rule row is ``'<family>/<variant>'`` (kind 'rule', return 100 x rule_mean_return,
no CI, n races from rule_mean_return, n_meetings from ``meetings``, rule the variant text,
payout_rate None); the comparator row is ``'<family>/<variant>/comparator'`` (kind 'comparator',
rule params['comparator'] or 'always the <pool>'). Pool: params['pool'] for L1, 'BRACKET_QUINELLA'
for L4:same_bracket_vs_quinellas, 'TIERCE' for L4:market_order_trifecta_vs_{trio,box}. Selection
from the variant suffix. A failed variant is its own ``'<family>/<variant>'`` row, unmeasured.
The comparator row has its own pool and selection (fix round 1, from #81's avoidance study): the
L1 comparator is always the direct pool on every combination of the card's starters (pool the
rule's, selection 'card_only'); L4:same_bracket_vs_quinellas compares the QUINELLAs within the
bracket (pool QUINELLA, card_only); L4:market_order_trifecta_vs_trio the TRIO on the same three
horses (pool TRIO), _vs_box the six TIERCE orders (pool TIERCE), both on the rule's selection.

#83: one row per 'raw[<label>]' metric of a 'step1:<fields>:raw' variant, option
``'<family>/<variant>[<label>]'``, segment ``'<fields>|<label>'``; other variants unmeasured.
#135: one row per 'mean_day_value' fold, segment ``'carryover <fold>'``; with params['ratio_edges']
every bin of the edges is a row, a bin with no metric an unmeasured cell named as
``win5_study._metrics`` names its fold ('ratio <lo>..<hi>', the last 'ratio <lo>..inf').

Fix round 2: #135's WIN5 bins are descriptive rows (``LeaderboardRow.descriptive``): shown with
their value, never ranked. #131's exacta families ('japan-131-exacta-*' and the legacy slash
'japan/131-exacta-*' ids) give one measured row per development 'return_per_100' metric, option
``'<family>/<variant>'``, kind 'cell', pool 'FORECAST' (the jra config's EXACTA pool), payout rate
1 - its takeout on 2026-11-23, the recorded value and one-sided 95% bounds, n in races, segment the
variant's cell (its last '|' part), selection 'look_ahead' (E1's favourite is the lowest final Win
odds); rho, bootstrap_se, rho_eb, mean_return, markers and other folds give none. The debut and
maiden families: 'combined:<class>' variants are 'model', 'member:<m>:<class>' variants 'member'.

Every registry is a temp file under ``tmp_path``; every figure is made up. The real registry is
read only by the ``local`` test, which prints no figure.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import pytest

from horsetrack.core import paths
from horsetrack.core.eval.leaderboard import (
    LeaderboardRow,
    rank,
    render_markdown,
    rows_from_registry,
)
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord

REPO_ROOT = Path(__file__).resolve().parents[4]
REAL_COUNTRIES = REPO_ROOT / "src" / "horsetrack" / "countries"
GIT_SHA = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c"
BUILD_HASH = hashlib.sha256(b"synthetic build").hexdigest()

FAMILY_L = "japan-family-l-exotic-pool-choice"
COPLACER = "japan-coplacer-place-e15"
WIN5 = "win5-carryover-v1"


# --------------------------------------------------------------------------- helpers


@pytest.fixture
def reg(tmp_path, monkeypatch) -> Registry:
    """An empty temp registry; the real data directory and holdout logs stay untouched."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "guard-data"))
    logs = {p: p.read_bytes() for p in REAL_COUNTRIES.glob("*/holdout_log.jsonl")}
    path = tmp_path / "data" / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = tmp_path / "countries" / "japan" / "holdout_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    yield Registry(path, holdout_log=log)
    assert {p: p.read_bytes() for p in REAL_COUNTRIES.glob("*/holdout_log.jsonl")} == logs


def backfill():
    from horsetrack.countries.japan.research import leaderboard_backfill

    return leaderboard_backfill


def dev(metric: str, value: float, lo=None, hi=None, n: int = 0) -> FoldMetric:
    return FoldMetric(fold="development", metric=metric, value=value, lo=lo, hi=hi, n=n)


def record(**overrides) -> RunRecord:
    fields = {
        "hypothesis_id": "E1",
        "family_id": "F1",
        "variant": "v1",
        "ticket": 451,
        "git_sha": GIT_SHA,
        "data_builds": {"results": BUILD_HASH},
        "sources": ("netkeiba",),
        "fold_scheme": "development-only",
        "components": {"rule": "synthetic"},
        "params": {},
        "metrics": (),
        "status": "scored",
    }
    fields.update(overrides)
    return RunRecord(**fields)


def l_metrics(rule: float, comparator: float, *, n: int, meetings: int, comp_n=None):
    """Family L's development metrics, shaped like the real ones (made-up values)."""
    comp_n = n if comp_n is None else comp_n
    diff = rule - comparator
    return (
        dev("paired_return_difference", diff, diff - 0.01, diff + 0.01, n),
        dev("rule_mean_return", rule, None, None, n),
        dev("comparator_mean_return", comparator, None, None, comp_n),
        dev("dropped_races", 3.0, None, None, n + 3),
        dev("meetings", float(meetings), None, None, n),
    )


def l_record(variant: str, *, params=None, status="scored", metrics=None, **kw) -> RunRecord:
    if params is None:
        params = {"stake_yen": 100}
        if variant.startswith("L1:"):
            _, pool, threshold, _ = variant.split(":")
            params = {"pool": pool, "stake_yen": 100, "threshold": int(threshold.split("_")[1])}
    if metrics is None:
        metrics = l_metrics(0.6, 0.55, n=1000, meetings=80) if status == "scored" else ()
    return record(
        hypothesis_id=variant.split(":")[0],
        family_id=FAMILY_L,
        variant=variant,
        ticket=81,
        params=params,
        metrics=metrics,
        status=status,
        **kw,
    )


def coplacer_record(variant: str, metrics=(), status="scored", **kw) -> RunRecord:
    return record(
        hypothesis_id="E15",
        family_id=COPLACER,
        variant=variant,
        ticket=83,
        params={"variant": variant},
        metrics=tuple(metrics),
        status=status,
        **kw,
    )


def win5_record(metrics, *, level: float = 0.95, edges=None) -> RunRecord:
    params = {"one_sided_level": level, "takeout": 0.3}
    if edges is not None:  # the frozen spec's bins, as config/win5_study.yaml stores them
        params |= {"coverage": "pool-level", "ratio_edges": list(edges)}
    return record(
        hypothesis_id="P1",
        family_id=WIN5,
        variant="pool-level",
        ticket=135,
        sources=("jra", "netkeiba"),
        params=params,
        metrics=tuple(metrics),
    )


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def seal_legacy(registry: Registry, run: RunRecord) -> None:
    """Append ``run`` as one sealed chain line, bypassing ``append``'s checks: how runs of the
    legacy 'japan/131-exacta-*' families (slash ids, refused by ``append`` since #525) sit in the
    real log (``tests/core/eval/test_registry.py::seal_lines``)."""
    data = asdict(run)
    path = registry.path
    raw = path.read_bytes() if path.exists() else b""
    head = hashlib.sha256(raw[:-1].split(b"\n")[-1]).hexdigest() if raw else "0" * 64
    body = {
        "kind": "run",
        "run_id": hashlib.sha256(_canonical(data).encode("ascii")).hexdigest(),
        "record": data,
        "prev": head,
        "utc": "2026-11-20T08:00:00+00:00",
    }
    body["seal"] = hashlib.sha256(_canonical(body).encode("ascii")).hexdigest()
    with open(path, "ab") as handle:
        handle.write(_canonical(body).encode("ascii") + b"\n")


def read(registry: Registry) -> dict[str, LeaderboardRow]:
    """``legacy_rows`` by option id; ids are unique and the set ranks."""
    rows = backfill().legacy_rows(registry)
    assert isinstance(rows, list)
    assert all(isinstance(r, LeaderboardRow) for r in rows)
    ids = [r.option_id for r in rows]
    assert len(ids) == len(set(ids)), f"duplicate option ids: {sorted(ids)}"
    rank(rows)
    return {r.option_id: r for r in rows}


def family_rows(rows: dict[str, LeaderboardRow], family: str) -> list[LeaderboardRow]:
    return [r for r in rows.values() if r.family_id == family]


def under(rows: dict[str, LeaderboardRow], family: str, variant: str) -> list[str]:
    """The option ids of one variant: '<family>/<variant>' and anything after it."""
    base = f"{family}/{variant}"
    return sorted(
        i for i in rows if i == base or i.startswith(base + "[") or i == base + "/comparator"
    )


def assert_unmeasured(row: LeaderboardRow) -> None:
    assert row.return_per_100 is None and not row.measured
    assert (row.ci_lo, row.ci_hi, row.se_per_100) == (None, None, None)


# --------------------------------------------------------------------------- Family L (#81)


def test_family_l_rules_and_comparators_become_rows(reg):
    variant = "L1:TRIO:threshold_20:final_look_ahead"
    reg.append(l_record(variant, metrics=l_metrics(0.6, 0.55, n=1000, meetings=80)))

    rows = read(reg)

    rule = rows[f"{FAMILY_L}/{variant}"]
    assert rule.kind == "rule"
    assert rule.return_per_100 == pytest.approx(60.0)
    assert (rule.ci_lo, rule.ci_hi, rule.se_per_100) == (None, None, None)
    assert (rule.n, rule.n_unit, rule.n_meetings) == (1000, "races", 80)
    assert rule.pool == "TRIO"
    assert rule.selection == "look_ahead"
    assert rule.rule == variant
    assert rule.payout_rate is None
    assert rule.status == "scored"
    assert rule.ticket == 81
    assert rule.licensed is False

    comp = rows[f"{FAMILY_L}/{variant}/comparator"]
    assert comp.kind == "comparator"
    assert comp.return_per_100 == pytest.approx(55.0)
    assert (comp.ci_lo, comp.ci_hi) == (None, None)
    assert (comp.n, comp.n_unit) == (1000, "races")
    assert comp.rule == "always the TRIO"
    assert comp.payout_rate is None
    assert comp.family_id == FAMILY_L

    assert sorted(r.option_id for r in family_rows(rows, FAMILY_L)) == [
        f"{FAMILY_L}/{variant}",
        f"{FAMILY_L}/{variant}/comparator",
    ]


L_VALUES = [
    # (variant, rule_mean_return, comparator_mean_return, races, comparator races, meetings)
    ("L1:QUINELLA:threshold_5:final_look_ahead", 0.62, 0.64, 2500, 2500, 210),
    ("L1:TRIO:threshold_100:final_look_ahead", 0.41, 0.37, 1800, 1800, 150),
    ("L4:same_bracket_vs_quinellas:card_only", 0.48, 0.53, 1700, 1700, 140),
    ("L4:market_order_trifecta_vs_trio:final_look_ahead", 0.66, 0.79, 900, 900, 75),
    ("L4:market_order_trifecta_vs_box:final_look_ahead", 0.71, 0.69, 640, 610, 52),
]


@pytest.mark.parametrize(("variant", "rule", "comp", "n", "comp_n", "meetings"), L_VALUES)
def test_family_l_rows_carry_each_variants_own_figures(
    reg, variant, rule, comp, n, comp_n, meetings
):
    reg.append(
        l_record(variant, metrics=l_metrics(rule, comp, n=n, meetings=meetings, comp_n=comp_n))
    )

    rows = read(reg)

    rule_row = rows[f"{FAMILY_L}/{variant}"]
    assert rule_row.return_per_100 == pytest.approx(100 * rule)
    assert (rule_row.n, rule_row.n_meetings) == (n, meetings)
    assert rule_row.rule == variant
    comp_row = rows[f"{FAMILY_L}/{variant}/comparator"]
    assert comp_row.return_per_100 == pytest.approx(100 * comp)
    assert comp_row.n == comp_n


L_POOLS = [
    ("L1:TRIO:threshold_20:final_look_ahead", "TRIO"),
    ("L1:QUINELLA:threshold_10:final_look_ahead", "QUINELLA"),
    ("L1:FORECAST:threshold_5:card_only", "FORECAST"),
    ("L4:same_bracket_vs_quinellas:card_only", "BRACKET_QUINELLA"),
    ("L4:market_order_trifecta_vs_trio:final_look_ahead", "TIERCE"),
    ("L4:market_order_trifecta_vs_box:final_look_ahead", "TIERCE"),
]


@pytest.mark.parametrize(("variant", "pool"), L_POOLS)
def test_family_l_pool_comes_from_params_or_the_l4_name(reg, variant, pool):
    reg.append(l_record(variant))

    rule = read(reg)[f"{FAMILY_L}/{variant}"]

    assert rule.pool == pool


def test_family_l_comparator_rule_is_named_by_params_or_its_pool(reg):
    named = "L4:market_order_trifecta_vs_box:final_look_ahead"
    reg.append(l_record(named, params={"stake_yen": 100, "comparator": "the synthetic box"}))
    reg.append(l_record("L1:QUINELLA:threshold_5:final_look_ahead"))

    rows = read(reg)

    assert rows[f"{FAMILY_L}/{named}/comparator"].rule == "the synthetic box"
    q = f"{FAMILY_L}/L1:QUINELLA:threshold_5:final_look_ahead/comparator"
    assert rows[q].rule == "always the QUINELLA"


# The study's own records (avoidance.compute_study): L4 market-order params carry the comparator's
# definition (TRIFECTA_COMPARATORS); the same-bracket params carry none.
_TRIO_DEF = "the TRIO on the same three horses, the same stake"
_BOX_DEF = "the six TIERCE orders of the same three horses, the stake split evenly"
_SAME_BRACKET_PARAMS = {"stake": "the same per same-bracket pair; split evenly"}

L_COMPARATOR_SIDES = [
    # (variant, params, (rule pool, rule selection), (comparator pool, comparator selection))
    (
        "L1:TRIO:threshold_20:final_look_ahead",
        None,
        ("TRIO", "look_ahead"),
        ("TRIO", "card_only"),
    ),
    (
        "L1:QUINELLA:threshold_10:final_look_ahead",
        None,
        ("QUINELLA", "look_ahead"),
        ("QUINELLA", "card_only"),
    ),
    (
        "L4:same_bracket_vs_quinellas:card_only",
        _SAME_BRACKET_PARAMS,
        ("BRACKET_QUINELLA", "card_only"),
        ("QUINELLA", "card_only"),
    ),
    (
        "L4:market_order_trifecta_vs_trio:final_look_ahead",
        {"stake_yen": 600, "comparator": _TRIO_DEF},
        ("TIERCE", "look_ahead"),
        ("TRIO", "look_ahead"),
    ),
    (
        "L4:market_order_trifecta_vs_box:final_look_ahead",
        {"stake_yen": 600, "comparator": _BOX_DEF},
        ("TIERCE", "look_ahead"),
        ("TIERCE", "look_ahead"),
    ),
]


def test_family_l_comparator_has_its_own_pool_and_selection(reg):
    # each variant its own comparator value, so deduplication keeps every comparator row
    for i, (variant, params, _, _) in enumerate(L_COMPARATOR_SIDES):
        metrics = l_metrics(0.52, 0.41 + 0.02 * i, n=800 + i, meetings=64)
        reg.append(l_record(variant, params=params, metrics=metrics))

    rows = read(reg)

    got = {
        variant: (
            (rows[f"{FAMILY_L}/{variant}"].pool, rows[f"{FAMILY_L}/{variant}"].selection),
            (
                rows[f"{FAMILY_L}/{variant}/comparator"].pool,
                rows[f"{FAMILY_L}/{variant}/comparator"].selection,
            ),
        )
        for variant, *_ in L_COMPARATOR_SIDES
    }
    want = {
        variant: (rule_side, comp_side) for variant, _, rule_side, comp_side in L_COMPARATOR_SIDES
    }
    assert got == want, "((rule pool, selection), (comparator pool, selection)) by variant"
    for i, (variant, params, _, _) in enumerate(L_COMPARATOR_SIDES):
        comp = rows[f"{FAMILY_L}/{variant}/comparator"]
        assert comp.return_per_100 == pytest.approx(41.0 + 2.0 * i)
        assert comp.n == 800 + i
        if params and "comparator" in params:
            assert comp.rule == params["comparator"], "params['comparator'] stays the label"


@pytest.mark.parametrize(
    ("variant", "params", "comp_pool", "rule_pool"),
    [
        ("L4:same_bracket_vs_quinellas:card_only", _SAME_BRACKET_PARAMS, "QUINELLA", "BRACKET"),
        ("L4:market_order_trifecta_vs_trio:final_look_ahead", {"stake_yen": 600}, "TRIO", "TIERCE"),
    ],
)
def test_family_l4_comparator_label_names_the_comparators_pool(
    reg, variant, params, comp_pool, rule_pool
):
    """Without params['comparator'], the label follows the comparator's pool, not the rule's."""
    reg.append(l_record(variant, params=params, metrics=l_metrics(0.5, 0.56, n=900, meetings=70)))

    comp = read(reg)[f"{FAMILY_L}/{variant}/comparator"]

    assert comp_pool in comp.rule
    assert rule_pool not in comp.rule, f"{comp.rule!r} names the rule's pool"


@pytest.mark.parametrize("first", [20, 50])
def test_family_l_comparators_are_deduplicated(reg, first):
    second = 50 if first == 20 else 20
    shared = {"n": 1000, "meetings": 80}
    reg.append(
        l_record(
            f"L1:TRIO:threshold_{first}:final_look_ahead", metrics=l_metrics(0.6, 0.55, **shared)
        )
    )
    reg.append(
        l_record(
            f"L1:TRIO:threshold_{second}:final_look_ahead", metrics=l_metrics(0.62, 0.55, **shared)
        )
    )
    # the same comparator value on other races, another value, another pool: rows of their own
    reg.append(
        l_record(
            "L1:TRIO:threshold_100:final_look_ahead",
            metrics=l_metrics(0.63, 0.55, n=999, meetings=80),
        )
    )
    reg.append(
        l_record("L1:TRIO:threshold_200:final_look_ahead", metrics=l_metrics(0.64, 0.56, **shared))
    )
    reg.append(
        l_record(
            "L1:QUINELLA:threshold_5:final_look_ahead", metrics=l_metrics(0.61, 0.55, **shared)
        )
    )

    rows = read(reg)

    comparators = sorted(r.option_id for r in family_rows(rows, FAMILY_L) if r.kind == "comparator")
    assert comparators == sorted(
        [
            f"{FAMILY_L}/L1:TRIO:threshold_{first}:final_look_ahead/comparator",
            f"{FAMILY_L}/L1:TRIO:threshold_100:final_look_ahead/comparator",
            f"{FAMILY_L}/L1:TRIO:threshold_200:final_look_ahead/comparator",
            f"{FAMILY_L}/L1:QUINELLA:threshold_5:final_look_ahead/comparator",
        ]
    )
    kept = rows[f"{FAMILY_L}/L1:TRIO:threshold_{first}:final_look_ahead/comparator"]
    assert kept.return_per_100 == pytest.approx(55.0)
    assert kept.n == 1000
    rules = [r for r in family_rows(rows, FAMILY_L) if r.kind == "rule"]
    assert len(rules) == 5, "deduplication drops comparators only, never a rule row"
    assert rows[f"{FAMILY_L}/L1:TRIO:threshold_{second}:final_look_ahead"].return_per_100 == (
        pytest.approx(62.0)
    )


def test_family_l_failed_variants_are_listed_as_failed(reg):
    reg.append(l_record("L1:TRIO:threshold_20:final_look_ahead"))
    reg.append(l_record("L1:TRIO:threshold_20:board_at_t", status="failed"))
    reg.append(l_record("L4:market_order_trifecta_vs_trio:board_at_t", status="failed"))

    rows = read(reg)

    for variant, pool in (
        ("L1:TRIO:threshold_20:board_at_t", "TRIO"),
        ("L4:market_order_trifecta_vs_trio:board_at_t", "TIERCE"),
    ):
        option = f"{FAMILY_L}/{variant}"
        assert under(rows, FAMILY_L, variant) == [option], (
            "a failed variant is one row, no comparator"
        )
        row = rows[option]
        assert row.status == "failed"
        assert row.selection == "decision_time"
        assert row.pool == pool
        assert_unmeasured(row)
    assert rows[f"{FAMILY_L}/L1:TRIO:threshold_20:final_look_ahead"].measured


SUFFIXES = [
    ("L1:TRIO:threshold_20:final_look_ahead", "look_ahead"),
    ("L1:TRIO:threshold_20:board_at_t", "decision_time"),
    ("L4:same_bracket_vs_quinellas:card_only", "card_only"),
    ("L4:market_order_trifecta_vs_box:board_at_t", "decision_time"),
    ("L1:QUINELLA:threshold_5:card_only", "card_only"),
]


@pytest.mark.parametrize(("variant", "selection"), SUFFIXES)
def test_family_l_selection_follows_the_variant_suffix(reg, variant, selection):
    reg.append(l_record(variant, metrics=l_metrics(0.5, 0.45, n=700, meetings=60)))

    rows = read(reg)

    rule = rows[f"{FAMILY_L}/{variant}"]
    assert rule.selection == selection
    assert rule.return_per_100 == pytest.approx(50.0)


def test_family_l_calendar_report_is_listed_unmeasured_as_other(reg):
    reg.append(
        l_record(
            "L5:calendar_report",
            params={"report": "calendar"},
            metrics=(
                dev("boosted_races[TRIO]", 120.0, None, None, 120),
                dev("mean_rate_gain_boosted[TRIO]", 0.05, None, None, 120),
            ),
        )
    )

    rows = read(reg)

    option = f"{FAMILY_L}/L5:calendar_report"
    assert under(rows, FAMILY_L, "L5:calendar_report") == [option]
    assert rows[option].kind == "other"
    assert_unmeasured(rows[option])


# --------------------------------------------------------------------------- co-placer (#83)


COPLACER_RAW = [
    # (variant, label, value, lo, hi, n)
    ("step1:8_plus:raw", "fav ≤ 1.3|rank 2", 0.9, 0.85, 0.95, 500),
    ("step1:8_plus:raw", "fav 1.6–2.0|rank 3", 0.7, 0.66, 0.74, 1200),
    ("step1:all_fields:raw", "fav ≤ 1.3|rank 2", 1.1, 1.0, 1.2, 800),
]


def test_coplacer_raw_returns_become_place_rows(reg):
    by_variant: dict[str, list[FoldMetric]] = {}
    for variant, label, value, lo, hi, n in COPLACER_RAW:
        by_variant.setdefault(variant, []).append(dev(f"raw[{label}]", value, lo, hi, n))
    for variant, metrics in by_variant.items():
        reg.append(coplacer_record(variant, metrics))

    rows = read(reg)

    measured = sorted(r.option_id for r in family_rows(rows, COPLACER) if r.measured)
    assert measured == sorted(f"{COPLACER}/{v}[{label}]" for v, label, *_ in COPLACER_RAW)
    for variant, label, value, lo, hi, n in COPLACER_RAW:
        row = rows[f"{COPLACER}/{variant}[{label}]"]
        fields = variant.split(":")[1]
        assert row.kind == "rule"
        assert row.segment == f"{fields}|{label}"
        assert row.return_per_100 == pytest.approx(100 * value)
        assert row.ci_lo == pytest.approx(100 * lo)
        assert row.ci_hi == pytest.approx(100 * hi)
        assert row.ci_level == pytest.approx(0.95)
        assert row.pool == "PLACE"
        assert row.payout_rate == pytest.approx(0.80)
        assert row.selection == "look_ahead"
        assert (row.n, row.n_unit) == (n, "bets")
        assert row.ticket == 83
        assert row.status == "scored"


def test_coplacer_odds_matched_and_failed_variants_are_unmeasured(reg):
    reg.append(
        coplacer_record("step1:8_plus:raw", [dev("raw[fav ≤ 1.3|rank 2]", 0.9, 0.85, 0.95, 500)])
    )
    unmeasured = {
        "step1:8_plus:odds_matched": (
            "scored",
            [dev("odds_matched[fav ≤ 1.3|rank 2]", 0.05, 0.01, 0.09, 500)],
        ),
        "step1:all_fields:odds_matched": (
            "scored",
            [dev("odds_matched[fav > 2.0|rank 2]", -0.02, -0.04, 0.0, 900)],
        ),
        "step2:decision_time:T-2:ranks_2_3": (
            "failed",
            [
                FoldMetric(
                    fold="logged_days", metric="selections", value=12.0, lo=None, hi=None, n=12
                )
            ],
        ),
        "step3:mechanism:stake_back_share": (
            "failed",
            [
                FoldMetric(
                    fold="logged_days",
                    metric="races_with_place_total",
                    value=30.0,
                    lo=None,
                    hi=None,
                    n=30,
                )
            ],
        ),
    }
    for variant, (status, metrics) in unmeasured.items():
        reg.append(coplacer_record(variant, metrics, status=status))

    rows = read(reg)

    for variant, (status, _) in unmeasured.items():
        option = f"{COPLACER}/{variant}"
        assert under(rows, COPLACER, variant) == [option], f"{variant} is one unmeasured row"
        assert_unmeasured(rows[option])
        assert rows[option].status == status
    assert rows[f"{COPLACER}/step1:8_plus:raw[fav ≤ 1.3|rank 2]"].measured


def test_legacy_adapters_plug_into_rows_from_registry(reg):
    adapters = backfill().LEGACY_ADAPTERS
    assert isinstance(adapters, Mapping)
    assert {FAMILY_L, COPLACER, WIN5} <= set(adapters)
    reg.append(
        coplacer_record(
            "step1:all_fields:raw", [dev("raw[fav ≤ 1.5|rank 2]", 0.88, 0.8, 0.96, 300)]
        )
    )

    rows = {r.option_id: r for r in rows_from_registry(reg, adapters=adapters)}

    row = rows[f"{COPLACER}/step1:all_fields:raw[fav ≤ 1.5|rank 2]"]
    assert row.return_per_100 == pytest.approx(88.0)
    assert row.pool == "PLACE"


# --------------------------------------------------------------------------- WIN5 (#135)


WIN5_BINS = [
    # (fold, value, lo, n)
    ("ratio 1..2", 1.05, 1.02, 4),
    ("ratio 0..0.5", 0.8, 0.77, 7),
    ("ratio 0.5..1", 0.93, 0.9, 6),
]


@pytest.mark.parametrize("level", [0.95, 0.9])
def test_win5_bins_become_rows_with_a_lower_bound(reg, level):
    metrics = [
        FoldMetric(fold=fold, metric="mean_day_value", value=v, lo=lo, hi=None, n=n)
        for fold, v, lo, n in WIN5_BINS
    ]
    metrics.append(
        FoldMetric(
            fold="carryover days before 2014-06-07",
            metric="gross_pool_carryover_days",
            value=8.0,
            lo=None,
            hi=None,
            n=8,
        )
    )
    reg.append(win5_record(metrics, level=level))

    rows = read(reg)

    win5 = {r.segment: r for r in family_rows(rows, WIN5)}
    assert set(win5) == {f"carryover {fold}" for fold, *_ in WIN5_BINS}, (
        "one row per mean_day_value bin; gross_pool_carryover_days gives none"
    )
    for fold, value, lo, n in WIN5_BINS:
        row = win5[f"carryover {fold}"]
        assert row.return_per_100 == pytest.approx(100 * value)
        assert row.ci_lo == pytest.approx(100 * lo)
        assert row.ci_hi is None
        assert row.ci_level == pytest.approx(level)
        assert row.pool == "WIN5"
        assert row.payout_rate == pytest.approx(0.70)
        assert (row.n, row.n_unit) == (n, "days")
        assert row.kind == "cell"
        assert row.descriptive is True, "a pool-level day value is shown, not ranked"
        assert row.rule == "every WIN5 combination, pool-level value"
        assert row.selection == "look_ahead"
        assert row.ticket == 135


WIN5_EDGE_CASES = [
    # (ratio_edges, the folds with days: {fold: (value, lo, n)}, the folds without a metric)
    # win5_study._metrics names a bin 'ratio <lo>..<hi>' from the edges as stored, the last
    # 'ratio <lo>..inf', and writes no metric for a bin with no days.
    (
        [0, 0.5, 1, 2],
        {
            "ratio 0..0.5": (0.8, 0.77, 7),
            "ratio 0.5..1": (0.93, 0.9, 6),
            "ratio 1..2": (1.05, 1.02, 4),
        },
        ["ratio 2..inf"],
    ),
    (
        [0, 0.25, 1.5, 3],
        {"ratio 0.25..1.5": (0.88, 0.85, 9)},
        ["ratio 0..0.25", "ratio 1.5..3", "ratio 3..inf"],
    ),
]


@pytest.mark.parametrize(("edges", "measured", "empty"), WIN5_EDGE_CASES)
def test_win5_every_bin_of_the_edges_is_a_row(reg, edges, measured, empty):
    metrics = [
        FoldMetric(fold=fold, metric="mean_day_value", value=v, lo=lo, hi=None, n=n)
        for fold, (v, lo, n) in measured.items()
    ]
    metrics.append(
        FoldMetric(
            fold="carryover days before 2014-06-07",
            metric="gross_pool_carryover_days",
            value=5.0,
            lo=None,
            hi=None,
            n=5,
        )
    )
    reg.append(win5_record(metrics, edges=edges))

    rows = read(reg)

    win5 = {r.segment: r for r in family_rows(rows, WIN5)}
    assert set(win5) == {f"carryover {fold}" for fold in [*measured, *empty]}, (
        "one row per bin of params['ratio_edges']; gross_pool_carryover_days gives none"
    )
    for fold, (value, lo, n) in measured.items():
        row = win5[f"carryover {fold}"]
        assert row.return_per_100 == pytest.approx(100 * value)
        assert row.ci_lo == pytest.approx(100 * lo)
        assert (row.n, row.n_unit) == (n, "days")
    for fold in empty:
        row = win5[f"carryover {fold}"]
        assert row.option_id == f"{WIN5}/pool-level[carryover {fold}]"
        assert row.kind == "cell"
        assert row.descriptive is True
        assert row.pool == "WIN5"
        assert row.family_id == WIN5
        assert row.status == "scored"
        assert_unmeasured(row)


def test_win5_bins_are_shown_but_not_ranked(reg):
    """A WIN5 cell above 1 does not outrank a ticket rule (win5-carryover-japan.md:125)."""
    reg.append(
        win5_record(
            [
                FoldMetric(fold=f, metric="mean_day_value", value=v, lo=lo, hi=None, n=n)
                for f, v, lo, n in WIN5_BINS
            ]
        )
    )
    rule = "L1:TRIO:threshold_20:final_look_ahead"
    reg.append(l_record(rule, metrics=l_metrics(0.6, 0.55, n=1000, meetings=80)))
    rows = backfill().legacy_rows(reg)

    ranked = {r.row.option_id: r.rank for r in rank(rows)}
    text = render_markdown(rows, title="Japan leaderboard", public=True)

    # #1161: the ticket rule carries no se (no CI on its rule return), so it is listed unranked;
    # no WIN5 bin is ranked either, so none outranks it
    assert f"{FAMILY_L}/{rule}" in ranked and ranked[f"{FAMILY_L}/{rule}"] is None
    assert all(r is None for r in ranked.values()), ranked
    for fold, value, lo, _ in WIN5_BINS:
        option = f"{WIN5}/pool-level[carryover {fold}]"
        assert ranked[option] is None
        row = next(r for r in rows if r.option_id == option)
        assert row.descriptive is True
        assert row.return_per_100 == pytest.approx(100 * value)
        line = next(ln for ln in text.splitlines() if ln.startswith("|") and option in ln)
        assert f"{100 * value:.2f}" in line and f"{100 * lo:.2f}" in line
        assert not any(ch.isdigit() for ch in line.strip("| ").split("|")[0])
    for row in rows:
        if row.family_id != WIN5:
            assert row.descriptive is False, row.option_id


# --------------------------------------------------------------------------- exacta (#131)

E1 = "japan-131-exacta-category-v2"
E1_B1 = "japan-131-exacta-category-b1-v2"
E1_B3 = "japan-131-exacta-category-b3-v2"
_DIRECTIONS = {"fav_first": "less", "fav_second": "greater", "no_fav": "greater"}
_EMPTY = "no scored race in the cell"
EXACTA_PAYOUT = 0.75  # 1 - the jra FORECAST (馬単, EXACTA) takeout of 0.25 since 2014-06-07


def exacta_record(family: str, variant: str, metrics, **kw) -> RunRecord:
    """A #131 E1 record as ``exacta_run.score`` writes it (made-up values)."""
    estimator, lam, category, cell = variant.split("|")
    params = {
        "estimator": estimator.upper(),
        "lambda2": lam.split("=", 1)[1],
        "category": category,
        "cell": cell,
        "direction": _DIRECTIONS[category],
    }
    return record(
        hypothesis_id="E43",
        family_id=family,
        variant=variant,
        ticket=131,
        sources=("jra",),
        fold_scheme="oof:#114 walk-forward test quarters (folds.yaml)",
        components={"win": "synthetic-win-fit", "ordering": "synthetic-ordering-fit"},
        params=params,
        metrics=tuple(metrics),
        **kw,
    )


def e1_metrics(ret: float, lo, hi, n: int, *, b2: bool = True) -> list[FoldMetric]:
    """rho with its bounds, bootstrap_se, rho_eb (B2 only) and return_per_100, as recorded."""
    rho = ret / 75.0
    metrics = [
        dev("rho", rho, rho - 0.02, rho + 0.02, n),
        dev("bootstrap_se", 0.0123, None, None, n),
    ]
    if b2:
        metrics.append(dev("rho_eb", 1.0111, None, None, n))
    metrics.append(dev("return_per_100", ret, lo, hi, n))
    return metrics


EXACTA_ROWS = [
    # (family, variant, return_per_100, lo, hi, n races)
    (E1, "b2|lambda2=full_development|fav_first|all", 74.25, 72.5, 76.0, 20000),
    (E1, "b2|lambda2=full_development|fav_first|fav_odds:le1.9", 79.5, 76.25, 82.75, 4800),
    (E1, "b2|lambda2=1.0|no_fav|class:maiden", 68.0, 64.5, 71.5, 9100),
    (E1_B1, "b1|lambda2=full_development|fav_second|headline", 83.75, 61.0, 108.5, 310),
    (E1_B1, "b1|lambda2=full_development|no_fav|popularity:less", 70.125, 66.0, 74.25, 7400),
    # any 'japan-131-exacta-*' family, not only the three named today
    (
        "japan-131-exacta-category-v3",
        "b2|lambda2=full_development|fav_first|field:11-14",
        77.0,
        74.0,
        80.0,
        6000,
    ),
]


def test_exacta_returns_become_measured_forecast_cells(reg):
    for family, variant, ret, lo, hi, n in EXACTA_ROWS:
        reg.append(exacta_record(family, variant, e1_metrics(ret, lo, hi, n, b2=family != E1_B1)))

    rows = read(reg)

    ranks = {r.row.option_id: r.rank for r in rank(list(rows.values()))}
    for family, variant, ret, lo, hi, n in EXACTA_ROWS:
        option = f"{family}/{variant}"
        assert under(rows, family, variant) == [option], "rho, bootstrap_se, rho_eb give no row"
        row = rows[option]
        assert row.measured, option
        assert row.kind == "cell"
        assert row.pool == "FORECAST"
        assert row.payout_rate == pytest.approx(EXACTA_PAYOUT)
        assert row.return_per_100 == pytest.approx(ret), "already per ¥100: not rescaled"
        assert (row.ci_lo, row.ci_hi) == (pytest.approx(lo), pytest.approx(hi))
        assert row.ci_level == pytest.approx(0.95)
        assert (row.n, row.n_unit) == (n, "races")
        assert row.segment == variant.rsplit("|", 1)[1]
        assert row.selection == "look_ahead"
        assert row.ticket == 131
        assert row.status == "scored"
        assert row.variants_searched == reg.family_size(family)
        assert row.descriptive is False, "a box return per ¥100 is a ticket return: ranked"
        assert row.licensed is False and not row.withheld
        # #1161: ranked from 1,000 races (no meetings given here); the 310-race cell is listed
        assert isinstance(ranks[option], int) == (n >= 1000), option
        assert option in ranks


def test_an_exacta_cell_of_one_meeting_keeps_its_return_without_bounds(reg):
    variant = "b2|lambda2=full_development|fav_second|fav_odds:ge5.0"
    few = "unavailable:fewer than two meetings: no bootstrap interval"
    reg.append(
        exacta_record(
            E1,
            variant,
            [
                dev("rho", 0.8125, None, None, 9),
                dev(f"rho_bounds:{few}", 0.0, None, None, 9),
                dev("bootstrap_se", 0.0, None, None, 9),
                dev("return_per_100", 61.25, None, None, 9),
                dev(f"return_per_100_bounds:{few}", 0.0, None, None, 9),
            ],
        )
    )

    rows = read(reg)

    option = f"{E1}/{variant}"
    assert under(rows, E1, variant) == [option]
    row = rows[option]
    assert row.return_per_100 == pytest.approx(61.25)
    assert (row.ci_lo, row.ci_hi) == (None, None)
    assert (row.n, row.n_unit) == (9, "races")
    assert row.kind == "cell" and row.pool == "FORECAST"


EXACTA_UNMEASURED = [
    # (family, variant, metrics): no development return_per_100, so one unmeasured 'cell' row
    (
        E1,
        "b2|lambda2=1.0|fav_second|fav_odds:ge5.0",
        [  # an empty cell: every statistic is its marker (value 0.0, a placeholder)
            dev(f"rho:unavailable:{_EMPTY}", 0.0, None, None, 0),
            dev(f"bootstrap_se:unavailable:{_EMPTY}", 0.0, None, None, 0),
            dev(f"rho_eb:unavailable:{_EMPTY}", 0.0, None, None, 0),
            dev(f"return_per_100:unavailable:{_EMPTY}", 0.0, None, None, 0),
        ],
    ),
    (
        E1_B3,
        "b3|lambda2=full_development|fav_first|all",
        [  # B3 is paid at Harville odds: mean_return, never return_per_100
            dev("mean_return", 0.97, 0.95, 0.99, 20000),
            dev("bootstrap_se", 0.0101, None, None, 20000),
        ],
    ),
    (
        "japan-131-exacta-breakage",
        "breakage|lambda2=full_development",
        [
            FoldMetric("development:fav_first:all", "breakage_share", 0.0042, None, None, 20000),
            FoldMetric("development:fav_first:all", "rho_unrounded", 1.031, 1.01, 1.05, 20000),
        ],
    ),
    (
        "japan-131-exacta-logscore-v2",
        "c|lambda2=1.0",
        [dev("log_score_gain", 0.0211, 0.018, 0.024, 20000)],
    ),
    (
        E1,
        "b2|lambda2=full_development|no_fav|headline",
        [FoldMetric("logged_days", "return_per_100", 88.5, 80.0, 97.0, 40)],  # not development
    ),
]


def test_exacta_runs_without_a_development_return_are_unmeasured_cells(reg):
    reg.append(exacta_record(E1, EXACTA_ROWS[0][1], e1_metrics(74.25, 72.5, 76.0, 20000)))
    for family, variant, metrics in EXACTA_UNMEASURED:
        run = record(
            hypothesis_id="E43",
            family_id=family,
            variant=variant,
            ticket=131,
            sources=("jra",),
            params={"variant": variant},
            metrics=tuple(metrics),
        )
        reg.append(run)

    rows = read(reg)

    for family, variant, _ in EXACTA_UNMEASURED:
        option = f"{family}/{variant}"
        assert under(rows, family, variant) == [option], f"{variant} is one unmeasured row"
        row = rows[option]
        assert row.kind == "cell", option
        assert row.status == "scored"
        assert_unmeasured(row)
    assert rows[f"{E1}/{EXACTA_ROWS[0][1]}"].measured


def test_legacy_slash_exacta_ids_read_like_the_hyphen_ids(reg):
    family = "japan/131-exacta-category-v1"
    measured = "b2|lambda2=in_fold|fav_first|fav_odds:2.0-2.9"
    seal_legacy(reg, exacta_record(family, measured, e1_metrics(81.5, 78.0, 85.0, 9900)))
    rho_only = "b2|lambda2=in_fold|no_fav|all"
    seal_legacy(
        reg,
        exacta_record(
            family,
            rho_only,
            [dev("rho", 0.99, 0.97, 1.01, 20000), dev("bootstrap_se", 0.011, None, None, 20000)],
        ),
    )

    rows = read(reg)

    row = rows[f"{family}/{measured}"]
    assert row.return_per_100 == pytest.approx(81.5)
    assert (row.ci_lo, row.ci_hi, row.ci_level) == (
        pytest.approx(78.0),
        pytest.approx(85.0),
        pytest.approx(0.95),
    )
    assert (row.kind, row.pool, row.segment, row.selection) == (
        "cell",
        "FORECAST",
        "fav_odds:2.0-2.9",
        "look_ahead",
    )
    assert (row.n, row.n_unit) == (9900, "races")
    assert row.payout_rate == pytest.approx(EXACTA_PAYOUT)
    unmeasured = rows[f"{family}/{rho_only}"]
    assert unmeasured.kind == "cell"
    assert_unmeasured(unmeasured)


# ------------------------------------------------------------------------- debut and maiden (#438)

DEBUT_MAIDEN_VARIANTS = [
    # (variant, hypothesis, kind): 'combined' fits the six members together, a model
    ("combined:DEBUT", "E34", "model"),
    ("combined:MAIDEN", "E34", "model"),
    ("member:ability:DEBUT", "E34", "member"),
    ("member:late_win:MAIDEN", "E34", "member"),
    ("member:workouts_jrdb:DEBUT", "E34", "member"),
    ("member:pedigree_prior:MAIDEN", "E37", "member"),
]


@pytest.mark.parametrize("status", ["scored", "failed"])
@pytest.mark.parametrize(
    "family", ["japan-debut-maiden-members-v1", "japan-debut-maiden-members-v2"]
)
def test_debut_maiden_combined_variants_are_models_and_members_members(reg, family, status):
    for variant, hypothesis, _ in DEBUT_MAIDEN_VARIANTS:
        sources = ("jra", "jrdb") if "jrdb" in variant else ("jra", "netkeiba")
        metrics = () if status == "failed" else (dev("log_loss_gain", 0.0017, 0.0004, 0.003, 900),)
        reg.append(
            record(
                hypothesis_id=hypothesis,
                family_id=family,
                variant=variant,
                ticket=438,
                sources=sources,
                metrics=metrics,
                status=status,
            )
        )

    rows = read(reg)

    got = {v: rows[f"{family}/{v}"].kind for v, _, _ in DEBUT_MAIDEN_VARIANTS}
    assert got == {v: kind for v, _, kind in DEBUT_MAIDEN_VARIANTS}
    for variant, _, _ in DEBUT_MAIDEN_VARIANTS:
        assert_unmeasured(rows[f"{family}/{variant}"])
        assert rows[f"{family}/{variant}"].status == status


# --------------------------------------------------------------------------- the other families


KINDS = [
    ("japan-calibrated-market-final-win", "model"),
    ("japan-crowd-calibration-final-win", "model"),
    ("japan-tail-beta-final-win", "model"),
    ("japan-tail-hinge-final-win", "model"),
    ("japan-beta-clustered-final-win", "model"),
    ("japan-entropy-gradient-tail-conditioned", "model"),
    ("japan-c4-meta-final-win", "model"),
    ("japan-c1-nowcast-final-shares", "model"),
    ("japan-c1-nowcast-final-shares-trial", "model"),
    ("japan-c1-nowcast-final-shares-v2", "model"),
    ("japan-v0-win-residual", "model"),
    ("japan-board-quality-by-horizon", "model"),
    ("japan-c2-rating-final-win", "member"),
    ("japan-speed-top3-c3", "member"),
    ("japan-same-day-bias-final-win", "member"),
    ("japan-track-bias-day-sd", "member"),
    ("japan-track-bias-null-diagnostic", "member"),
    ("japan-late-path-jravan-trial", "member"),
    # fix round 1: member families on the committed registry summaries
    ("japan-c2-ability-final-win", "member"),  # #92's C2 ability member
    ("japan-c2-ability-final-win-v2", "member"),
    ("japan-speed-top3-c3-timing", "member"),  # #416, the C3 speed member on complete timing
    ("japan-debut-maiden-members-v1", "member"),  # #438, member by member in debuts and maidens
    ("japan-debut-maiden-members-v2", "member"),
    # #538, E37's lineage member families (netkeiba pedigree): v1, v2, v3 and their trials
    ("japan-c2-lineage-e37-netkeiba", "member"),
    ("japan-c2-lineage-e37-netkeiba-trial", "member"),
    ("japan-c2-lineage-e37-netkeiba-v2", "member"),
    ("japan-c2-lineage-e37-netkeiba-v2-trial", "member"),
    ("japan-c2-lineage-e37-netkeiba-v3", "member"),
    ("japan-c2-lineage-e37-netkeiba-v3-trial", "member"),
    # E25 (#435): the T-2 cross-pool signal in a conditional logit over the final Win price
    ("japan-cross-pool-t2-v1", "model"),
    ("japan-cross-pool-t2-trial", "model"),
    ("japan/131-exacta-category-v1", "cell"),
    ("japan/131-exacta-logscore-v1", "cell"),
    ("japan/131-exacta-breakage", "cell"),
    ("japan-131-exacta-category-v2", "cell"),  # the hyphen ids of PR #280
    ("exacta-own-impact", "other"),
    ("japan-some-family-nobody-named", "other"),
]


@pytest.mark.parametrize("status", ["scored", "failed"])
def test_legacy_families_without_a_return_get_their_kind(reg, status):
    for family, _ in KINDS:
        sources = ("jra", "jrdb") if family == "japan-c4-meta-final-win" else ("netkeiba",)
        metrics = () if status == "failed" else (dev("log_loss_gain", 0.0042, 0.001, 0.007, 3000),)
        run = record(
            family_id=family, variant="v-a", sources=sources, metrics=metrics, status=status
        )
        if "/" in family:  # a legacy slash id: in the real log from before #525, refused today
            seal_legacy(reg, run)
        else:
            reg.append(run)

    rows = read(reg)

    for family, kind in KINDS:
        option = f"{family}/v-a"
        assert [r.option_id for r in family_rows(rows, family)] == [option]
        row = rows[option]
        assert row.kind == kind, family
        assert row.status == status
        assert_unmeasured(row)
    assert rows["japan-c4-meta-final-win/v-a"].withheld
    assert rows["japan-c4-meta-final-win/v-a"].licensed
    assert not rows["japan-c2-rating-final-win/v-a"].withheld
    assert not rows["japan-some-family-nobody-named/v-a"].withheld


def test_legacy_kinds_name_every_listed_family():
    kinds = backfill().LEGACY_KINDS
    assert isinstance(kinds, Mapping)
    for family, kind in KINDS:
        if kind != "cell" and family not in (
            "exacta-own-impact",
            "japan-some-family-nobody-named",
        ):
            assert kinds.get(family) == kind, family


SUMMARY_DIR = REPO_ROOT / "docs" / "experiments" / "registry" / "japan"
# Summary families whose kind is an open question, not pinned: N8's spread scan (#503) holds
# returns by segment with no leaderboard block (their rows are a follow-up, like #131's).
UNPINNED_SUMMARY_FAMILIES = {f"japan-n8-spread-scan-{p}" for p in ("bracket", "exacta", "quinella")}
UNPINNED_SUMMARY_FAMILIES |= {f"japan-n8-spread-scan-{p}" for p in ("trifecta", "trio", "wide")}


def summary_families() -> list[str]:
    """The family id of every committed Japan registry summary file (its '## <family>' line)."""
    families = []
    for path in sorted(SUMMARY_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        heads = [
            line[3:].strip() for line in path.read_text().splitlines() if line.startswith("## ")
        ]
        assert len(heads) == 1, f"{path.name}: one family heading"
        families.append(heads[0])
    return families


def test_every_committed_summary_family_gets_a_justified_kind(reg):
    """A committed family with no adapter gets the kind KINDS justifies, else 'other'."""
    families = summary_families()

    def expected(family: str) -> str:
        if family.startswith(("japan/131-exacta-", "japan-131-exacta-")):
            return "cell"  # #131's exacta cells, slash and hyphen ids
        return dict(KINDS).get(family, "other")

    for family in (
        "japan-c2-ability-final-win",
        "japan-c2-ability-final-win-v2",
        "japan-speed-top3-c3-timing",
        "japan-debut-maiden-members-v1",
        "japan-debut-maiden-members-v2",
        "japan-c2-lineage-e37-netkeiba",  # #538's E37 runs
        "japan-c2-lineage-e37-netkeiba-trial",
        "japan-c2-lineage-e37-netkeiba-v2",
        "japan-c2-lineage-e37-netkeiba-v3",
    ):
        assert family in families, f"{family} has no committed summary"
    checked = [
        f
        for f in families
        if f not in backfill().LEGACY_ADAPTERS and f not in UNPINNED_SUMMARY_FAMILIES
    ]
    assert len(checked) >= 30, "the summary directory was read"
    for family in checked:
        run = record(
            family_id=family,
            variant="v-a",
            metrics=(dev("log_loss_gain", 0.0031, 0.0012, 0.0051, 2000),),
        )
        if "/" in family:
            seal_legacy(reg, run)
        else:
            reg.append(run)

    rows = read(reg)

    wrong = {
        family: (rows[f"{family}/v-a"].kind, expected(family))
        for family in checked
        if rows[f"{family}/v-a"].kind != expected(family)
    }
    assert not wrong, f"(got, expected) kind by family: {wrong}"


def test_withheld_legacy_rows_never_reach_the_public_text(reg):
    reg.append(
        record(
            family_id="japan-c1-nowcast-final-shares-v2",
            variant="nowcast-a",
            sources=("jravan",),
            metrics=(dev("log_loss_gain", 0.004321, 0.001234, 0.007654, 3000),),
        )
    )
    reg.append(
        record(
            family_id="japan-c4-meta-final-win",
            variant="meta-a",
            sources=("jra", "jrdb"),
            metrics=(dev("log_loss_gain", 0.006789, 0.002468, 0.009753, 3000),),
        )
    )
    # a return-bearing legacy variant built on a licensed source is withheld as well
    reg.append(
        coplacer_record(
            "step1:all_fields:raw",
            [dev("raw[fav ≤ 1.3|rank 2]", 0.9371, 0.8813, 0.9929, 777)],
            sources=("jrdb", "netkeiba"),
        )
    )
    reg.append(
        l_record(
            "L1:TRIO:threshold_20:final_look_ahead",
            metrics=l_metrics(0.6125, 0.55, n=1000, meetings=80),
        )
    )
    rows = backfill().legacy_rows(reg)
    withheld_ids = {
        "japan-c1-nowcast-final-shares-v2/nowcast-a",
        "japan-c4-meta-final-win/meta-a",
        f"{COPLACER}/step1:all_fields:raw[fav ≤ 1.3|rank 2]",
    }
    by_id = {r.option_id: r for r in rows}
    assert withheld_ids <= set(by_id)
    assert all(by_id[i].withheld for i in withheld_ids)

    private = render_markdown(rows, title="Japan leaderboard", public=False)
    public = render_markdown(rows, title="Japan leaderboard", public=True)

    assert "93.71" in private, "the licensed row is measured, so the public check means something"
    head, sep, tail = public.lower().partition("withheld (d21)\n")
    assert sep, "the public text has a withheld (D21) section"
    for option in withheld_ids:
        assert option not in head, f"{option} is in the public table"
        assert option.lower() in tail, f"{option} is not listed as withheld"
    for figure in ("93.71", "88.13", "99.29", "777", "0.0043", "0.0068"):
        assert figure not in public, "a withheld figure reached the public text"
    assert "61.25" in public, "the public Family L row is still shown"


# --------------------------------------------------------------------------- read only


def test_backfill_writes_nothing_to_the_registry(reg, tmp_path):
    reg.append(l_record("L1:TRIO:threshold_20:final_look_ahead"))
    reg.append(l_record("L1:TRIO:threshold_50:final_look_ahead"))
    reg.append(l_record("L1:TRIO:threshold_20:board_at_t", status="failed"))
    reg.append(
        coplacer_record("step1:8_plus:raw", [dev("raw[fav ≤ 1.3|rank 2]", 0.9, 0.85, 0.95, 500)])
    )
    reg.append(win5_record([FoldMetric("ratio 1..2", "mean_day_value", 1.05, 1.02, None, 4)]))
    reg.append(record(family_id="japan-c4-meta-final-win", sources=("jra", "jrdb")))
    before_bytes = reg.path.read_bytes()
    before_records = reg.records()
    before_files = sorted(p for p in tmp_path.rglob("*") if p.is_file())

    first = backfill().legacy_rows(reg)
    second = backfill().legacy_rows(reg)

    assert reg.path.read_bytes() == before_bytes, "the backfill changed the registry file"
    assert reg.records() == before_records
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before_files
    assert first == second
    assert len(first) >= 6


# --------------------------------------------------------------------------- Family L, #82 (#466)
#
# Contract (ticket #466): every 'japan-family-l-floor-tail-favourite*' family (#82's v1..v5) is
# read by one adapter. Per scored L2, L3 or L7 variant with a 'rule_mean_return' (fold
# 'development', or 'walk_forward:test_windows' for a '<variant>:walk_forward' twin, whose own
# per-window folds are ignored):
#   '<family>/<variant>'              kind 'rule', rule = the variant, segment 'all': 100 x
#                                     rule_mean_return, its bounds x 100 (ci_level 0.95, D7), n
#                                     races, n_meetings from 'meetings'; the stake-back paired row
#   '<family>/<variant>/comparator'   kind 'comparator', segment 'all': 100 x comparator_mean_return
# and, for an L7 variant only, the per-yen rows of its comparator's favourite ticket(s) split by the
# rule's skip, from the metrics 'skipped_mean_return' / 'kept_mean_return' (value per yen staked,
# one-sided bounds, n races) and 'skipped_meetings' / 'kept_meetings' (the value is the count):
#   '<family>/<variant>/skipped'      kind 'comparator' (the bets the rule does not place), segment
#                                     'l7_skipped'
#   '<family>/<variant>/kept'         kind 'rule' (the bets the rule places), segment 'l7_kept'
# each 100 x per yen, bounds x 100, ci_level 0.95, n races, n_meetings, the variant's pool and
# selection ('look_ahead' for ':final_look_ahead', 'decision_time' for ':board_at_t').
# A segment with no mean (no race, or a record that predates the metrics) is an unmeasured row;
# a record without the '*_meetings' metrics says in its note that it 'predates' them.

FAMILY_82 = "japan-family-l-floor-tail-favourite-v5"
WALK_FORWARD_FOLD = "walk_forward:test_windows"


def fold_metric(fold, metric, value, lo=None, hi=None, n=0) -> FoldMetric:
    return FoldMetric(fold=fold, metric=metric, value=value, lo=lo, hi=hi, n=n)


@dataclasses.dataclass(frozen=True)
class L7Figures:
    """One L7 variant's made-up figures: (value, lo, hi) per side, the segments' n and meetings."""

    rule: tuple[float, float, float]
    comparator: tuple[float, float, float]
    skipped: tuple[float, float, float]
    kept: tuple[float, float, float]
    n: int
    n_skipped: int
    meetings: int
    meetings_skipped: int
    meetings_kept: int

    @property
    def n_kept(self) -> int:
        return self.n - self.n_skipped


def l7_metrics(f: L7Figures, fold: str = "development", *, segments: bool = True):
    def mk(name, triple, n):
        return fold_metric(fold, name, triple[0], triple[1], triple[2], n)

    out = [
        fold_metric(fold, "paired_return_difference", 0.01, 0.0, 0.02, f.n),
        mk("rule_mean_return", f.rule, f.n),
        mk("comparator_mean_return", f.comparator, f.n),
        fold_metric(fold, "dropped_races", 2.0, None, None, f.n + 2),
        fold_metric(fold, "meetings", float(f.meetings), None, None, f.n),
        fold_metric(fold, "races_changed", float(f.n_skipped), None, None, f.n),
    ]
    if segments:
        out += [
            mk("skipped_mean_return", f.skipped, f.n_skipped),
            mk("kept_mean_return", f.kept, f.n_kept),
            fold_metric(
                fold, "skipped_meetings", float(f.meetings_skipped), None, None, f.n_skipped
            ),
            fold_metric(fold, "kept_meetings", float(f.meetings_kept), None, None, f.n_kept),
        ]
    return tuple(out)


def l82_record(variant, metrics, *, pool, status="scored", family=FAMILY_82, **params) -> RunRecord:
    return record(
        hypothesis_id=variant.split(":")[0],
        family_id=family,
        variant=variant,
        ticket=82,
        sources=("jra",),
        params={"pool": pool, "stake_yen": 100, **params},
        metrics=metrics,
        status=status,
    )


# (variant, pool, selection, figures): different pools, selections and every figure distinct, so no
# constant, no copied field and no swapped side can pass
L7_VARIANTS = [
    (
        "L7:handicap:WIN:final_look_ahead",
        "WIN",
        "look_ahead",
        L7Figures(
            (0.93, 0.90, 0.96),
            (0.78, 0.74, 0.82),
            (0.64, 0.52, 0.76),
            (0.81, 0.77, 0.85),
            n=1200,
            n_skipped=150,
            meetings=210,
            meetings_skipped=88,
            meetings_kept=205,
        ),
    ),
    (
        "L7:handicap:PLACE:board_at_t",
        "PLACE",
        "decision_time",
        L7Figures(
            (0.88, 0.85, 0.91),
            (0.84, 0.80, 0.88),
            (0.72, 0.60, 0.83),
            (0.85, 0.81, 0.89),
            n=410,
            n_skipped=61,
            meetings=95,
            meetings_skipped=40,
            meetings_kept=93,
        ),
    ),
    (
        "L7:flattest_quintile:PLACE:final_look_ahead",
        "PLACE",
        "look_ahead",
        L7Figures(
            (0.91, 0.89, 0.93),
            (0.80, 0.77, 0.83),
            (0.69, 0.62, 0.76),
            (0.83, 0.79, 0.87),
            n=2300,
            n_skipped=460,
            meetings=250,
            meetings_skipped=190,
            meetings_kept=248,
        ),
    ),
    (
        "L7:handicap:TIERCE_top3_box:board_at_t",
        "TIERCE",
        "decision_time",
        L7Figures(
            (0.66, 0.60, 0.72),
            (0.52, 0.45, 0.59),
            (0.35, 0.22, 0.48),
            (0.55, 0.47, 0.63),
            n=380,
            n_skipped=57,
            meetings=90,
            meetings_skipped=33,
            meetings_kept=89,
        ),
    ),
]


def l7_record(variant, pool, figures, **kw) -> RunRecord:
    return l82_record(variant, l7_metrics(figures), pool=pool, **kw)


def assert_ci(row: LeaderboardRow, triple: tuple[float, float, float]) -> None:
    value, lo, hi = triple
    assert row.return_per_100 == pytest.approx(100 * value)
    assert (row.ci_lo, row.ci_hi) == (pytest.approx(100 * lo), pytest.approx(100 * hi))
    assert row.ci_level == pytest.approx(0.95)


def test_l7_variant_gives_paired_rows_and_skipped_and_kept_favourite_rows(reg):
    """The ticket's named test: a synthetic L7 record yields the skipped and kept rows, per yen
    staked, with n and the CI, beside the paired rule and comparator rows."""
    variant, pool, selection, f = L7_VARIANTS[0]
    reg.append(l7_record(variant, pool, f))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert sorted(r.option_id for r in family_rows(rows, FAMILY_82)) == [
        base,
        f"{base}/comparator",
        f"{base}/kept",
        f"{base}/skipped",
    ]
    paired = rows[base]
    assert (paired.kind, paired.rule, paired.segment) == ("rule", variant, "all")
    assert_ci(paired, f.rule)
    assert (paired.n, paired.n_unit, paired.n_meetings) == (1200, "races", 210)
    comparator = rows[f"{base}/comparator"]
    assert (comparator.kind, comparator.segment) == ("comparator", "all")
    assert_ci(comparator, f.comparator)
    assert (comparator.n, comparator.n_unit, comparator.n_meetings) == (1200, "races", 210)

    skipped, kept = rows[f"{base}/skipped"], rows[f"{base}/kept"]
    assert (skipped.kind, skipped.segment) == ("comparator", "l7_skipped")
    assert (kept.kind, kept.segment) == ("rule", "l7_kept")
    assert_ci(skipped, f.skipped)
    assert_ci(kept, f.kept)
    assert (skipped.n, skipped.n_unit, skipped.n_meetings) == (150, "races", 88)
    assert (kept.n, kept.n_unit, kept.n_meetings) == (1050, "races", 205)
    for row in rows.values():
        assert (row.family_id, row.ticket, row.status) == (FAMILY_82, 82, "scored")
        assert (row.pool, row.selection) == (pool, selection)
        assert row.sources == ("jra",) and row.licensed is False
        assert row.measured and row.rule.strip()
    assert skipped.rule != kept.rule  # each row names its own segment


@pytest.mark.parametrize(("variant", "pool", "selection", "f"), L7_VARIANTS)
def test_each_l7_variant_carries_its_own_figures_pool_and_selection(
    reg, variant, pool, selection, f
):
    for other, other_pool, _, other_f in L7_VARIANTS:  # the whole family in one registry
        reg.append(l7_record(other, other_pool, other_f))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    for suffix, triple, n, meetings in (
        ("", f.rule, f.n, f.meetings),
        ("/comparator", f.comparator, f.n, f.meetings),
        ("/skipped", f.skipped, f.n_skipped, f.meetings_skipped),
        ("/kept", f.kept, f.n_kept, f.meetings_kept),
    ):
        row = rows[base + suffix]
        assert_ci(row, triple)
        assert (row.n, row.n_meetings) == (n, meetings), suffix
        assert (row.pool, row.selection) == (pool, selection), suffix
    assert len(family_rows(rows, FAMILY_82)) == 4 * len(L7_VARIANTS)


def test_the_skipped_and_kept_rows_are_per_yen_not_stake_back(reg):
    """The paired row counts a skipped race as stake back (1.0); the segment rows do not: a skipped
    favourite that returns 0.64 per yen shows 64, whatever the paired row says."""
    variant, pool, _, f = L7_VARIANTS[0]
    reg.append(l7_record(variant, pool, f))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert rows[f"{base}/skipped"].return_per_100 == pytest.approx(64.0)
    assert rows[f"{base}/kept"].return_per_100 == pytest.approx(81.0)
    assert rows[base].return_per_100 == pytest.approx(93.0)
    assert rows[f"{base}/comparator"].return_per_100 == pytest.approx(78.0)


def test_the_walk_forward_twin_gives_its_own_rows_from_its_pooled_fold(reg):
    """A '<variant>:walk_forward' record scores the test windows alone, its metrics under the
    pooled fold; its rows are named by its variant, so they sit beside the descriptive ones, and
    its per-window folds give no row."""
    variant, pool, selection, f = L7_VARIANTS[1]
    twin = dataclasses.replace(
        f,
        rule=(0.71, 0.66, 0.76),
        comparator=(0.69, 0.63, 0.75),
        skipped=(0.40, 0.25, 0.55),
        kept=(0.73, 0.68, 0.78),
        n=170,
        n_skipped=24,
        meetings=31,
        meetings_skipped=14,
        meetings_kept=30,
    )
    window = fold_metric("walk_forward:2026-06-07", "paired_return_difference", 0.5, None, None, 60)
    reg.append(l7_record(variant, pool, f))
    reg.append(
        l82_record(
            f"{variant}:walk_forward", (*l7_metrics(twin, WALK_FORWARD_FOLD), window), pool=pool
        )
    )

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert rows[f"{base}/skipped"].return_per_100 == pytest.approx(100 * f.skipped[0])
    wf = f"{base}:walk_forward"
    assert sorted(i for i in rows if i.startswith(wf)) == [
        wf,
        f"{wf}/comparator",
        f"{wf}/kept",
        f"{wf}/skipped",
    ]
    for suffix, triple, n, meetings in (
        ("", twin.rule, 170, 31),
        ("/comparator", twin.comparator, 170, 31),
        ("/skipped", twin.skipped, 24, 14),
        ("/kept", twin.kept, 146, 30),
    ):
        row = rows[wf + suffix]
        assert_ci(row, triple)
        assert (row.n, row.n_meetings, row.n_unit) == (n, meetings, "races"), suffix
        assert (row.pool, row.selection) == (pool, selection), suffix
        assert row.measured


def test_an_l7_record_that_predates_the_per_yen_metrics_gives_unmeasured_segment_rows(reg):
    """The v5 records already in the registry carry no skipped or kept metrics: their paired rows
    stay measured, the segment rows are there but unmeasured and say why."""
    variant, pool, _, f = L7_VARIANTS[2]
    reg.append(l82_record(variant, l7_metrics(f, segments=False), pool=pool))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert sorted(rows) == [base, f"{base}/comparator", f"{base}/kept", f"{base}/skipped"]
    assert rows[base].measured and rows[f"{base}/comparator"].measured
    assert_ci(rows[base], f.rule)
    for suffix in ("/skipped", "/kept"):
        row = rows[base + suffix]
        assert_unmeasured(row)
        assert (row.n, row.n_meetings) == (None, None)
        assert (row.pool, row.status, row.family_id) == (pool, "scored", FAMILY_82)
        assert row.note and re.search(r"predate", row.note, re.IGNORECASE)
    assert (rows[f"{base}/skipped"].kind, rows[f"{base}/kept"].kind) == ("comparator", "rule")


def test_a_segment_with_no_race_is_an_unmeasured_row_not_a_zero(reg):
    """No race in a segment: its mean is not recorded (its meetings are 0), so its row is
    unmeasured rather than a return of 0; the other segment keeps its figures."""
    variant, pool, _, f = L7_VARIANTS[2]
    empty = dataclasses.replace(f, n_skipped=0, meetings_skipped=0, meetings_kept=f.meetings)
    metrics = tuple(m for m in l7_metrics(empty) if m.metric != "skipped_mean_return")
    reg.append(l82_record(variant, metrics, pool=pool))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert_unmeasured(rows[f"{base}/skipped"])
    assert_ci(rows[f"{base}/kept"], f.kept)
    assert rows[f"{base}/kept"].n == f.n


def test_a_failed_l7_variant_is_one_unmeasured_row(reg):
    variant, pool, _, _ = L7_VARIANTS[1]
    reg.append(l82_record(variant, (), pool=pool, status="failed"))

    rows = read(reg)

    assert sorted(rows) == [f"{FAMILY_82}/{variant}"]
    assert_unmeasured(rows[f"{FAMILY_82}/{variant}"])
    assert rows[f"{FAMILY_82}/{variant}"].status == "failed"


@pytest.mark.parametrize(
    ("variant", "pool"),
    [
        ("L2:WIN:final_look_ahead", "WIN"),
        ("L2:QUINELLA_PLACE:board_at_t", "QUINELLA_PLACE"),
        ("L3:WIN:above_101:final_look_ahead", "WIN"),
        ("L3:TRIO:rank_6_or_worse:board_at_t", "TRIO"),
    ],
)
def test_l2_and_l3_variants_give_paired_rows_and_no_segment_rows(reg, variant, pool):
    f = L7_VARIANTS[0][3]
    reg.append(l82_record(variant, l7_metrics(f, segments=False), pool=pool))

    rows = read(reg)

    base = f"{FAMILY_82}/{variant}"
    assert sorted(rows) == [base, f"{base}/comparator"]
    assert rows[base].kind == "rule" and rows[f"{base}/comparator"].kind == "comparator"
    assert_ci(rows[base], f.rule)
    assert_ci(rows[f"{base}/comparator"], f.comparator)
    assert rows[base].pool == pool
    assert rows[base].selection == ("look_ahead" if "final" in variant else "decision_time")


def test_the_100_vs_110_check_and_unrecognised_variants_are_one_row_each(reg):
    """A record with no paired return (the Plus-10 check, or a variant the adapter does not know)
    is the core's one unmeasured row, never a crash or a pair of rows."""
    reg.append(
        l82_record(
            "L2:plus10_100_vs_110:final_look_ahead",
            (fold_metric("development", "realised_100", 3.0, None, None, 9),),
            pool="PLACE",
        )
    )
    reg.append(
        record(
            family_id=FAMILY_82,
            variant="v-a",
            metrics=(dev("log_loss_gain", 0.0031, 0.0012, 0.0051, 2000),),
        )
    )

    rows = read(reg)

    assert sorted(rows) == [
        f"{FAMILY_82}/L2:plus10_100_vs_110:final_look_ahead",
        f"{FAMILY_82}/v-a",
    ]
    assert all(not r.measured for r in rows.values())
    assert rows[f"{FAMILY_82}/v-a"].kind == "other"


@pytest.mark.parametrize(
    "family",
    [
        "japan-family-l-floor-tail-favourite",
        "japan-family-l-floor-tail-favourite-v2",
        "japan-family-l-floor-tail-favourite-v3",
        "japan-family-l-floor-tail-favourite-v4",
        "japan-family-l-floor-tail-favourite-v5",
    ],
)
def test_every_version_of_the_82_family_is_read_by_the_adapter(reg, family):
    variant, pool, _, f = L7_VARIANTS[3]
    reg.append(l7_record(variant, pool, f, family=family))

    rows = read(reg)

    assert sorted(rows) == [
        f"{family}/{variant}{suffix}" for suffix in ("", "/comparator", "/kept", "/skipped")
    ]
    assert_ci(rows[f"{family}/{variant}/skipped"], f.skipped)
    assert_ci(rows[f"{family}/{variant}/kept"], f.kept)


def test_the_skipped_and_kept_rows_rank_in_their_pool_beside_the_paired_rows(reg):
    """The segment rows are ranked rows of their pool: an avoided favourite that returns less
    ranks below the kept one, and the paired rows stay as they are."""
    variant, pool, _, f = L7_VARIANTS[0]
    reg.append(l7_record(variant, pool, f))
    rows = backfill().legacy_rows(reg)

    order = [ranked.row.option_id for ranked in rank(rows)]

    base = f"{FAMILY_82}/{variant}"
    assert order.index(f"{base}/kept") < order.index(f"{base}/skipped")
    assert order.index(base) < order.index(f"{base}/comparator")
    assert "l7_skipped" in render_markdown(rows, title="Japan leaderboard", public=True)


# --------------------------------------------------------------------------- the real registry


@pytest.mark.local
def test_the_real_registry_backfills(tmp_path):
    try:
        real = paths.data_dir() / "registry" / "japan.jsonl"
    except paths.DataDirNotSet:
        pytest.skip(f"{paths.DATA_DIR_VAR} is not set: the real registry is unavailable")
    if not real.is_file():
        pytest.skip(f"no real Japan registry at {real}")
    # Other sessions append to the real registry concurrently, so run against a snapshot of it,
    # cut at the last complete line. The read-only guarantee on the registry file itself is
    # pinned by test_backfill_writes_nothing_to_the_registry.
    data = real.read_bytes()
    path = tmp_path / "japan.jsonl"
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    registry = Registry(path, holdout_log=REAL_COUNTRIES / "japan" / "holdout_log.jsonl")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    rows = backfill().legacy_rows(registry)

    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, (
        "the backfill wrote the registry"
    )
    ids = [r.option_id for r in rows]
    assert len(ids) == len(set(ids)), "an option id appears twice"
    rank(rows)
    on_board = {r.family_id for r in rows}
    families = {r.family_id for r in registry.records() if r.holdout_open is None}
    missing = sorted(families - on_board)
    assert not missing, f"families missing from the board: {missing}"
    render_markdown(rows, title="Japan leaderboard", public=True)


# ---------------------------------------------------------------------- #798: v2 predicted final


def test_v2_predicted_final_rows_carry_t11_and_t6_selections(reg, tmp_path):
    """#798: #713's v1 run (T-10, T-5, T-2, fold scheme in-sample:development-days) and its v2
    re-run (`run_study` with the v2 keywords: T-11, T-6 on per-fold nowcasts, fold scheme
    walk_forward:quarter:expanding:embargo7, ticket 798) in one registry. Every v2 rule x
    checkpoint is a row '<v2 family>/<rule>@T-k' with selection predicted_final@T-11 or @T-6, the
    v2 run's own figures and ticket; every v1 row stays as it was before the v2 run, beside them.
    The races and fits are synthetic (predicted_final_v2_support.py)."""
    import predicted_final_v2_support as S

    from horsetrack.countries.japan.research import predicted_final as pf

    lb = backfill()
    out_dir = tmp_path / "guard-data" / "reports"
    for family_id in pf.FAMILIES:
        reg.freeze_family(family_id, pf.family_spec(family_id))
    pf.run_study(
        races=[S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED],
        nowcast=S.v1_nowcast(),
        registry=reg,
        out_dir=out_dir,
        seed=S.SEED,
        n_boot=S.N_BOOT,
    )
    before = {r.option_id: r for r in lb.legacy_rows(reg) if r.family_id in pf.FAMILIES}

    for family_id, spec in pf.family_specs(**S.V2).items():
        reg.freeze_family(family_id, spec)
    pf.run_study(
        races=S.study_races(),
        nowcast_for=S.fold_nowcasts().nowcast_for,
        registry=reg,
        out_dir=out_dir,
        seed=S.SEED,
        n_boot=S.N_BOOT,
        **S.V2,
    )
    after = {r.option_id: r for r in lb.legacy_rows(reg)}

    v1_ids = {
        f"{family}/{rule}@T-{k}": (family, rule, k)
        for family, rules in pf.FAMILIES.items()
        for rule in rules
        for k in S.V1_CHECKPOINTS
    }
    v2_ids = {
        f"{S.v2_family_of(family)}/{rule}@T-{k}": (S.v2_family_of(family), rule, k)
        for family, rules in pf.FAMILIES.items()
        for rule in rules
        for k in S.V2_CHECKPOINTS
    }
    assert set(before) == set(v1_ids)
    v1_after = {o: r for o, r in after.items() if r.family_id in pf.FAMILIES}
    assert v1_after == before, "a v1 row changed when the v2 run was added"
    v2_after = {o: r for o, r in after.items() if r.family_id.startswith(S.V2_PREFIX + "-")}
    assert set(v2_after) == set(v2_ids)

    for option, (family, rule, k) in v2_ids.items():
        row = v2_after[option]
        assert row.family_id == family and row.rule == rule, option
        assert row.selection == f"predicted_final@T-{k}", option
        assert row.ticket == S.V2_TICKET and row.segment == "all" and row.kind == "rule", option
        assert row.withheld, "built on JRA-VAN: withheld from the public leaderboard (D21)"
    for option, (_, _, k) in v1_ids.items():
        assert v1_after[option].selection == f"predicted_final@T-{k}"
        assert v1_after[option].ticket == S.V1_TICKET

    # the v2 rows carry the v2 run's figures: the favourite rule bet every scored race
    right = S.ref_totals(S.FOLD_ASSIGN)
    fav_family = S.v2_family_of(next(f for f, rules in pf.FAMILIES.items() if S.FAV in rules))
    for k in S.V2_CHECKPOINTS:
        row = v2_after[f"{fav_family}/{S.FAV}@T-{k}"]
        n_bets, _, n_meetings, staked, returned = right[(S.FAV, k)]
        assert row.return_per_100 == pytest.approx(100.0 * returned / staked, rel=1e-9), k
        assert row.n == n_bets and row.n_meetings == n_meetings, k

    schemes = {(r.family_id, r.fold_scheme, r.ticket) for r in reg.records()}
    assert schemes == {
        *((f, S.V1_FOLD_SCHEME, S.V1_TICKET) for f in pf.FAMILIES),
        *((S.v2_family_of(f), S.V2_FOLD_SCHEME, S.V2_TICKET) for f in pf.FAMILIES),
    }


# ---------------------------------------------------------------------- #799: v2 member filter


def test_v2_member_filter_rows_carry_t11_and_t6_selections(reg, tmp_path):
    """#799: #716's v1 run (T-10, T-5, T-2, fold scheme in-sample:development-days, ticket 716)
    and its v2 re-run (`run_study` with the v2 keywords: T-11, T-6 on per-fold nowcasts, fold
    scheme walk_forward:quarter:expanding:embargo7, ticket 799) in one registry. Every v2
    combination x checkpoint is a row '<v2 family>/<rule|member|k>@T-k' with selection
    predicted_final@T-11 or @T-6, the v2 run's own figures and ticket, unmeasured ones included;
    every v1 row stays as it was before the v2 run, beside them. The races, fits and predictions
    are synthetic (predicted_final_v2_support.py, member_filter_v2_support.py)."""
    import member_filter_v2_support as M
    import predicted_final_v2_support as S

    from horsetrack.countries.japan.research import member_filter as mf

    lb = backfill()
    out_dir = tmp_path / "guard-data" / "reports"
    for family_id in mf.FAMILIES:
        reg.freeze_family(family_id, mf.family_spec(family_id))
    mf.run_study(
        races=[S.make_race(n, boards_at=S.V1_BOARDS_AT) for n in S.SCORED],
        predictions=M.predictions(),
        provenance=M.provenances(),
        nowcast=S.v1_nowcast(),
        registry=reg,
        out_dir=out_dir,
        seed=M.SEED,
        n_boot=M.N_BOOT,
    )
    before = {r.option_id: r for r in lb.legacy_rows(reg) if r.family_id in mf.FAMILIES}

    for family_id, spec in mf.family_specs(**M.V2).items():
        reg.freeze_family(family_id, spec)
    mf.run_study(
        races=S.study_races(),
        predictions=M.predictions(),
        provenance=M.provenances(),
        nowcast_for=S.fold_nowcasts().nowcast_for,
        registry=reg,
        out_dir=out_dir,
        seed=M.SEED,
        n_boot=M.N_BOOT,
        **M.V2,
    )
    after = {r.option_id: r for r in lb.legacy_rows(reg)}

    v1_ids = {
        f"{c.family_id}/{cid}@T-{k}": (c.family_id, cid, k)
        for cid, c in mf.COMBINATIONS.items()
        for k in M.V1_CHECKPOINTS
    }
    v2_ids = {
        f"{M.v2_family_of(c.family_id)}/{cid}@T-{k}": (M.v2_family_of(c.family_id), cid, k)
        for cid, c in mf.COMBINATIONS.items()
        for k in M.V2_CHECKPOINTS
    }
    assert set(before) == set(v1_ids)
    v1_after = {o: r for o, r in after.items() if r.family_id in mf.FAMILIES}
    assert v1_after == before, "a v1 row changed when the v2 run was added"
    v2_after = {o: r for o, r in after.items() if r.family_id.startswith(M.V2_PREFIX + "-")}
    assert set(v2_after) == set(v2_ids)

    for option, (family, cid, k) in v2_ids.items():
        row = v2_after[option]
        assert row.family_id == family and row.rule == cid, option
        assert row.selection == f"predicted_final@T-{k}", option
        assert row.ticket == M.V2_TICKET and row.segment == "all" and row.kind == "rule", option
        assert row.pool == pf_pool(cid), option
        assert row.withheld, "built on JRA-VAN: withheld from the public leaderboard (D21)"
    for option, (_, _, k) in v1_ids.items():
        assert v1_after[option].selection == f"predicted_final@T-{k}"
        assert v1_after[option].ticket == M.V1_TICKET

    # the v2 rows carry the v2 run's figures, measured and unmeasured
    for (rule, lab, x, k), (n_bets, _, n_meetings, staked, returned, _) in M.RIGHT.items():
        cid = mf.combination_id(rule, M.member(lab), x)
        row = v2_after[f"{M.v2_family_of(mf.COMBINATIONS[cid].family_id)}/{cid}@T-{k}"]
        if n_bets:
            assert row.return_per_100 == pytest.approx(100.0 * returned / staked, rel=1e-9)
            assert row.n == n_bets and row.n_meetings == n_meetings, (cid, k)
        else:
            assert row.return_per_100 is None, (cid, k)
    for x in M.K_GRID:
        cid = mf.combination_id(S.FAV, M.member("J"), x)
        for k in M.V2_CHECKPOINTS:
            row = v2_after[f"{M.v2_family_of(mf.COMBINATIONS[cid].family_id)}/{cid}@T-{k}"]
            assert row.return_per_100 is None and row.note, (cid, k)

    schemes = {(r.family_id, r.fold_scheme, r.ticket) for r in reg.records()}
    assert schemes == {
        *((f, M.V1_FOLD_SCHEME, M.V1_TICKET) for f in mf.FAMILIES),
        *((M.v2_family_of(f), M.V2_FOLD_SCHEME, M.V2_TICKET) for f in mf.FAMILIES),
    }


def pf_pool(combination: str) -> str:
    """The pool of a member-filter combination: its #713 rule's.

    A combination id is '<rule>|<member>|k<k>' and some #713 rule ids
    contain '|' themselves, so the rule is everything before the last two.
    """
    from horsetrack.countries.japan.research import predicted_final as pf

    return pf.RULES[combination.rsplit("|", 2)[0]].pool


# ---------------------------------------------------------------------- #808: mining members


def _mining_figures(ret, lo, hi) -> tuple:
    """A row's (or a table row's) figures: unmeasured, or its rounded return and bounds."""
    if ret is None or (isinstance(ret, float) and ret != ret):
        return ("unmeasured",)
    return ("measured", round(float(ret), 6), round(float(lo), 6), round(float(hi), 6))


def test_mining_families_become_member_rows_with_the_discovery_count(reg, tmp_path):
    """#808: a mining family's discovery (`mining.discover` on the early years) and its
    confirmation (`mining.confirm`, the spec frozen on '<family>-confirmation') in one registry.
    Every (checkpoint, k) of the spec is one row of kind 'member' (the real member) and one of kind
    'comparator' (its placebo), selection predicted_final@T-<checkpoint>, pool WIN, the spec's
    ticket, withheld (the frame is built from JRA-VAN boards, D21), and variants_searched the
    discovery family's size; a measured row carries the confirmation's return per 100 yen and
    bounds at D7's level (scoring.yaml), and a (checkpoint, k) the member could not score is still
    a row, unmeasured: here the T-6 members cannot predict (a survivor's feature is missing at T-6
    on every later row). The discovery records give no member or comparator row. The races are
    synthetic (mining_confirm_support.py)."""
    from collections import Counter

    import mining_confirm_support as C

    from horsetrack.core.config import load_country_yaml
    from horsetrack.countries.japan.research import mining

    family = "japan-mining-808-rows"
    spec = C.spec(family)
    frame = C.blank_feature(C.make_frame(), "feat_up", checkpoint=6, after=C.DISCOVERY_END)
    out_dir = tmp_path / "guard-data" / "reports"
    discovery = mining.discover(C.early(frame), spec, registry=reg, out_dir=out_dir)
    assert C.survivor_set(discovery) == C.SURVIVORS
    reg.freeze_family(f"{family}-confirmation", mining.confirmation_spec(spec, discovery))
    table = mining.confirm(frame, spec, discovery, registry=reg, out_dir=out_dir).table

    searched = reg.family_size(f"{family}-discovery")
    assert searched == discovery.tested == len(C.NAMES) * len(C.CHECKPOINTS)
    assert reg.family_size(f"{family}-placebo-discovery") == searched
    assert searched != len(C.CHECKPOINTS) * len(spec.k_grid)  # the counts are told apart
    level = float(load_country_yaml("japan", "scoring")["bootstrap"]["level"])
    real_t11 = table.loc[(table["run"] == "real") & (table["checkpoint"] == 11), "n_bets"]
    assert len(real_t11) == len(spec.k_grid) and (real_t11 > 0).all()  # measured at every k

    rows = [r for r in read(reg).values() if r.family_id.startswith(family)]
    for kind, run in (("member", "real"), ("comparator", "placebo")):
        mine = [r for r in rows if r.kind == kind]
        selections = Counter(r.selection for r in mine)
        assert selections == {f"predicted_final@T-{cp}": len(spec.k_grid) for cp in C.CHECKPOINTS}
        for r in mine:
            assert r.variants_searched == searched, r.option_id
            assert r.pool == "WIN" and r.ticket == C.TICKET, r.option_id
            assert r.withheld, "built on JRA-VAN: withheld from the public leaderboard (D21)"
            if r.measured:
                assert r.ci_level == pytest.approx(level), r.option_id
        for cp in C.CHECKPOINTS:
            at = table.loc[(table["run"] == run) & (table["checkpoint"] == cp)]
            expected = sorted(
                _mining_figures(t.return_per_100, t.ci_lo, t.ci_hi) for t in at.itertuples()
            )
            got = sorted(
                _mining_figures(r.return_per_100, r.ci_lo, r.ci_hi)
                for r in mine
                if r.selection == f"predicted_final@T-{cp}"
            )
            assert got == expected, (kind, cp)
        t6 = [r for r in mine if r.selection == "predicted_final@T-6"]
        assert t6 and not any(r.measured for r in t6), "the unscored T-6 runs are still rows"
    assert any(r.measured for r in rows if r.kind == "member")
