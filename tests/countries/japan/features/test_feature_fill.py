"""Ticket #1215: the chosen fill per family in the feature registry (docs/feature-spec.md 1.2).

Contract pinned here:

- `features.registry.Fill` is an Enum, the study's menu (spec 1.2 step 3), with the values
  "fold_mean" (training-fold mean plus flag), "median" (training median plus flag), "race_mean"
  (race mean plus flag, training-median fallback), "neutral" (the natural neutral plus flag) and
  "native_nan" (NaN left for the GBM).
- `Concept` takes `fill`, default None (no study has chosen one yet); a `Fill` member is kept as
  given, anything else (a text outside the menu, a number, a Reason) is a ValueError.
- The wave-1 concepts of `default_registry()` (market, jrdb, form) each carry the fill the
  missing-value study chose: a `Fill` member. Which member each family gets comes from the study
  and is not pinned here.
- #1240: the wave-2 concepts (connections, workouts, body_weight, pedigree, attributes) each carry
  the fill wave 2's run of the same protocol chose, a `Fill` member (which one is not pinned).
"""

from __future__ import annotations

from enum import Enum

import pandas as pd
import pytest

from horsetrack.countries.japan.features.registry import (
    Concept,
    Fill,
    Reason,
    default_registry,
)

# isort: split
# (its own block: the sibling helper module)
from feature_store_synth import feature

MENU = {"fold_mean", "median", "race_mean", "neutral", "native_nan"}
WAVE_ONE = ("market", "jrdb", "form")


def _history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    raise AssertionError("declaration never builds")


def _concept(**kwargs) -> Concept:
    return Concept(
        name="probe",
        features=(feature("probe_x", "probe", frozenset({Reason.NOT_PUBLISHED})),),
        history=_history,
        **kwargs,
    )


def test_fill_is_the_study_menu() -> None:
    assert issubclass(Fill, Enum)
    assert {m.value for m in Fill} == MENU


def test_a_concept_without_a_study_has_no_fill() -> None:
    assert _concept().fill is None


@pytest.mark.parametrize("fill", list(Fill), ids=lambda f: f.value)
def test_a_menu_fill_is_kept(fill) -> None:
    assert _concept(fill=fill).fill is fill


@pytest.mark.parametrize("bad", ["zero", "mean", "", 0, Reason.NOT_PUBLISHED])
def test_a_fill_outside_the_menu_is_refused(bad) -> None:
    with pytest.raises(ValueError):
        _concept(fill=bad)


@pytest.mark.parametrize("name", WAVE_ONE)
def test_wave_one_families_carry_the_chosen_fill(name) -> None:
    fill = default_registry().concept(name).fill
    assert isinstance(fill, Fill), (name, fill)


WAVE_TWO = ("connections", "workouts", "body_weight", "pedigree", "attributes")


@pytest.mark.parametrize("name", WAVE_TWO)
def test_wave_two_families_carry_the_chosen_fill(name) -> None:
    # #1240: each wave-2 concept declares the fill its run of the frozen protocol chose; which
    # member comes from the real run and is not pinned here.
    fill = default_registry().concept(name).fill
    assert isinstance(fill, Fill), (name, fill)


# #1272: a fill per decision time. `Concept(..., fill_by_decision={decision: Fill})` (optional;
# decisions "T-10" and "T-3" only, values Fill members, else ValueError) and
# `concept.fill_at(decision)`: the per-decision fill when declared, else `fill`; a decision outside
# ("T-10", "T-3") is a ValueError there too.


@pytest.mark.parametrize(
    ("fill", "by_decision", "expected"),
    [
        (Fill.MEDIAN, {"T-3": Fill.FOLD_MEAN}, {"T-10": Fill.MEDIAN, "T-3": Fill.FOLD_MEAN}),
        (Fill.NEUTRAL, {"T-3": Fill.NATIVE_NAN}, {"T-10": Fill.NEUTRAL, "T-3": Fill.NATIVE_NAN}),
        (Fill.RACE_MEAN, {"T-10": Fill.MEDIAN}, {"T-10": Fill.MEDIAN, "T-3": Fill.RACE_MEAN}),
        (Fill.MEDIAN, None, {"T-10": Fill.MEDIAN, "T-3": Fill.MEDIAN}),
        (Fill.FOLD_MEAN, {}, {"T-10": Fill.FOLD_MEAN, "T-3": Fill.FOLD_MEAN}),
        (None, None, {"T-10": None, "T-3": None}),
    ],
    ids=["t3-own", "t3-own-other", "t10-own", "none-declared", "empty", "no-study"],
)
def test_fill_at_returns_the_per_decision_fill_else_the_fill(fill, by_decision, expected) -> None:
    kwargs = {} if by_decision is None else {"fill_by_decision": by_decision}
    concept = _concept(fill=fill, **kwargs)
    assert concept.fill is fill
    for decision, value in expected.items():
        assert concept.fill_at(decision) is value, decision


@pytest.mark.parametrize(
    "by_decision",
    [
        {"T-5": Fill.MEDIAN},
        {"T3": Fill.MEDIAN},
        {"T-3": "median"},
        {"T-3": None},
        {"T-3": Reason.NOT_PUBLISHED},
    ],
    ids=["other-decision", "misspelt-decision", "text", "none", "reason"],
)
def test_a_bad_per_decision_fill_is_refused(by_decision) -> None:
    with pytest.raises(ValueError):
        _concept(fill=Fill.MEDIAN, fill_by_decision=by_decision)


@pytest.mark.parametrize("decision", ["T-5", "T3", "t-3", ""])
def test_fill_at_refuses_a_decision_outside_the_study(decision) -> None:
    concept = _concept(fill=Fill.MEDIAN, fill_by_decision={"T-3": Fill.FOLD_MEAN})
    with pytest.raises(ValueError):
        concept.fill_at(decision)


def test_every_declared_fill_holds_at_t10_and_each_concept_answers_at_t3() -> None:
    registry = default_registry()
    filled = [registry.concept(n) for n in registry.concepts() if registry.concept(n).fill]
    assert {c.name for c in filled} >= {*WAVE_ONE, *WAVE_TWO}
    for concept in filled:
        assert concept.fill_at("T-10") is concept.fill, concept.name
        assert isinstance(concept.fill_at("T-3"), Fill), concept.name


# #1290: the betting-time decision BET is declared once, next to T-10 and T-3: the registry's
# decisions are the store's. A per-decision fill may name BET, and `fill_at("BET")` follows the
# same rule (its own fill when declared, else `fill`); no study has chosen one at BET yet.


def test_the_registry_and_the_store_declare_the_same_decision_times() -> None:
    from horsetrack.countries.japan.features import registry, store

    assert set(registry.DECISIONS) == set(store.DECISIONS) == {"T-10", "T-3", "BET"}


@pytest.mark.parametrize(
    ("fill", "by_decision", "at_bet"),
    [
        (Fill.MEDIAN, {"BET": Fill.FOLD_MEAN}, Fill.FOLD_MEAN),
        (Fill.MEDIAN, {"T-3": Fill.FOLD_MEAN}, Fill.MEDIAN),
        (Fill.NEUTRAL, None, Fill.NEUTRAL),
    ],
    ids=["bet-own", "t3-own-only", "none-declared"],
)
def test_fill_at_the_betting_decision(fill, by_decision, at_bet) -> None:
    kwargs = {} if by_decision is None else {"fill_by_decision": by_decision}
    concept = _concept(fill=fill, **kwargs)
    assert concept.fill_at("BET") is at_bet
    assert concept.fill_at("T-10") is (by_decision or {}).get("T-10", fill)


# #1287: every concept declares a fill (owner 2026-12-07). `debut` and `jrdb_joa` declare the fold
# mean, and the registry check below refuses any registered concept without one, so a new concept
# that declares none cannot land. `Concept(...)` itself still defaults to None (see
# test_a_concept_without_a_study_has_no_fill): the guard is this registry-wide check.


def _undeclared_fills(registry) -> list[tuple[str, str, object]]:
    """(concept, decision, fill) for each registered concept whose fill is not a Fill."""
    from horsetrack.countries.japan.features.registry import DECISIONS

    gaps = []
    for name in registry.concepts():
        concept = registry.concept(name)
        if not isinstance(concept.fill, Fill):
            gaps.append((name, "fill", concept.fill))
        for decision in ("T-10", "T-3", *DECISIONS):
            at = concept.fill_at(decision)
            if not isinstance(at, Fill):
                gaps.append((name, decision, at))
    return gaps


def test_every_registered_concept_declares_a_fill() -> None:
    assert _undeclared_fills(default_registry()) == []


@pytest.mark.parametrize("name", ["debut", "jrdb_joa"])
def test_debut_and_joa_declare_the_fold_mean(name) -> None:
    concept = default_registry().concept(name)
    assert concept.fill is Fill.FOLD_MEAN, (name, concept.fill)
    assert concept.fill_at("T-10") is Fill.FOLD_MEAN, name
    assert concept.fill_at("T-3") is Fill.FOLD_MEAN, name


def _probe_registry(*concepts: Concept):
    from horsetrack.countries.japan.features.registry import Registry

    registry = Registry()
    for concept in concepts:
        registry.register(concept)
    return registry


def _named(name: str, **kwargs) -> Concept:
    return Concept(
        name=name,
        features=(feature(f"{name}_x", name, frozenset({Reason.NOT_PUBLISHED})),),
        history=_history,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("concepts", "missing"),
    [
        ((_named("probe_a", fill=Fill.MEDIAN), _named("probe_b")), {"probe_b"}),
        ((_named("probe_a"), _named("probe_b", fill=Fill.NEUTRAL)), {"probe_a"}),
        ((_named("probe_a"), _named("probe_b")), {"probe_a", "probe_b"}),
        (
            (_named("probe_a", fill_by_decision={"T-3": Fill.FOLD_MEAN}),),
            {"probe_a"},
        ),
        ((_named("probe_a", fill=Fill.MEDIAN), _named("probe_b", fill=Fill.FOLD_MEAN)), set()),
    ],
    ids=["second-none", "first-none", "both-none", "t3-only", "all-declared"],
)
def test_the_registry_check_catches_a_concept_without_a_fill(concepts, missing) -> None:
    # The guard above is only as good as this check: it names exactly the concepts that declare no
    # fill (a per-decision fill at T-3 alone leaves T-10 and the base fill undeclared).
    gaps = _undeclared_fills(_probe_registry(*concepts))
    assert {name for name, _, _ in gaps} == missing
