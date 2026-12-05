"""Ticket #1211: the feature registry (`countries/japan/features/registry.py`).

Contract pinned here (the coder follows it):

- `Reason` is an Enum of the spec's 1.2 taxonomy (docs/feature-spec.md), exactly seven members:
  STRUCTURALLY_UNDEFINED, HISTORY_ABSENT, NOT_PUBLISHED, SOURCE_NOT_YET_EXISTING,
  NOT_YET_AVAILABLE, OBSERVED_ABSENCE, BUILD_FAILURE; each `.value` a distinct non-empty str (what
  a `<feature>__reason` column and a manifest hold).
- `Feature(name, concept, formula, inputs, availability, reasons, transform, era_note)` is one
  declaration: `inputs` the frame blocks or store tables read, `availability` the rule in words
  (`board_available` for a board, the block's rule otherwise), `reasons` the Reasons that can
  apply (a frozenset of Reason).
- `Concept(name, features, history, live)` is one concept module's entry: `history(year,
  decision, spine) -> DataFrame` its history builder, `live(inputs, decision) -> DataFrame` its
  live builder, or None when it has none.
- `Registry()`: `register(concept)` (ValueError when refused, and nothing of it registered),
  `concept(name)` and `feature(name)` (KeyError when unknown), `concepts()` the registered names.
  A feature without an availability rule (None, empty or blank) or without a reason set (None,
  empty, or holding anything that is not a Reason) cannot be registered: ValueError, raised when
  the Feature is built or when it is registered. Refused too: a feature named after a frame key
  or ending in `__reason`, a feature whose `concept` is not its concept's name, a concept without
  features, a concept or feature name already registered.
- `default_registry()` holds the reference concept `debut` (spec 1.5) with the features
  `is_debut` and `first_jra_run`, each declared in full, reading the frame's `runs`, with a live
  builder.
"""

from __future__ import annotations

from enum import Enum

import pandas as pd
import pytest

# isort: split
# (its own block: the package this ticket creates)
from horsetrack.countries.japan.features.registry import (
    Concept,
    Reason,
    Registry,
    default_registry,
)

# isort: split
# (its own block: the sibling helper module)
from feature_store_synth import feature

TAXONOMY = {
    "STRUCTURALLY_UNDEFINED",
    "HISTORY_ABSENT",
    "NOT_PUBLISHED",
    "SOURCE_NOT_YET_EXISTING",
    "NOT_YET_AVAILABLE",
    "OBSERVED_ABSENCE",
    "BUILD_FAILURE",
}
SOME = frozenset({Reason.HISTORY_ABSENT})


def _history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
    raise AssertionError("registration never builds")


def concept(name: str, *features, live=None) -> Concept:
    return Concept(name=name, features=tuple(features), history=_history, live=live)


def test_reason_is_the_spec_taxonomy() -> None:
    assert issubclass(Reason, Enum)
    assert {m.name for m in Reason} == TAXONOMY
    values = [m.value for m in Reason]
    assert all(isinstance(v, str) and v.strip() for v in values)
    assert len(set(values)) == len(TAXONOMY)


def test_declared_concepts_are_registered_and_looked_up() -> None:
    reg = Registry()
    reg.register(
        concept(
            "alpha",
            feature("alpha_one", "alpha", frozenset({Reason.STRUCTURALLY_UNDEFINED})),
            feature(
                "alpha_two", "alpha", frozenset({Reason.NOT_YET_AVAILABLE, Reason.BUILD_FAILURE})
            ),
        )
    )
    reg.register(
        concept(
            "beta",
            feature(
                "beta_one",
                "beta",
                frozenset({Reason.OBSERVED_ABSENCE}),
                inputs=("store:jravan/runners",),
            ),
            live=lambda inputs, decision: pd.DataFrame(),
        )
    )

    assert set(reg.concepts()) == {"alpha", "beta"}
    assert [f.name for f in reg.concept("alpha").features] == ["alpha_one", "alpha_two"]
    assert [f.name for f in reg.concept("beta").features] == ["beta_one"]
    assert reg.concept("alpha").live is None
    assert callable(reg.concept("beta").live)

    two = reg.feature("alpha_two")
    assert (two.name, two.concept) == ("alpha_two", "alpha")
    assert set(two.reasons) == {Reason.NOT_YET_AVAILABLE, Reason.BUILD_FAILURE}
    assert two.availability.startswith("block: spine")
    beta = reg.feature("beta_one")
    assert beta.concept == "beta"
    assert tuple(beta.inputs) == ("store:jravan/runners",)
    assert set(beta.reasons) == {Reason.OBSERVED_ABSENCE}

    with pytest.raises(KeyError):
        reg.concept("gamma")
    with pytest.raises(KeyError):
        reg.feature("gamma_one")


@pytest.mark.parametrize("availability", [None, "", "   "], ids=["none", "empty", "blank"])
def test_a_feature_without_an_availability_rule_cannot_be_registered(availability) -> None:
    reg = Registry()
    with pytest.raises(ValueError):
        reg.register(concept("c", feature("c_one", "c", SOME, availability=availability)))
    assert "c" not in set(reg.concepts())
    with pytest.raises(KeyError):
        reg.feature("c_one")


@pytest.mark.parametrize(
    "reasons",
    [
        None,
        frozenset(),
        (),
        frozenset({"history_absent"}),
        frozenset({Reason.HISTORY_ABSENT, "bogus"}),
    ],
    ids=["none", "empty-frozenset", "empty-tuple", "a-string", "a-reason-and-a-string"],
)
def test_a_feature_without_a_reason_set_cannot_be_registered(reasons) -> None:
    reg = Registry()
    with pytest.raises(ValueError):
        reg.register(concept("c", feature("c_one", "c", reasons)))
    assert "c" not in set(reg.concepts())
    with pytest.raises(KeyError):
        reg.feature("c_one")


def test_a_valid_feature_beside_an_invalid_one_is_not_registered_either() -> None:
    reg = Registry()
    with pytest.raises(ValueError):
        reg.register(
            concept(
                "c",
                feature("c_good", "c", SOME),
                feature("c_bad", "c", SOME, availability=""),
            )
        )
    assert "c" not in set(reg.concepts())
    with pytest.raises(KeyError):
        reg.feature("c_good")


@pytest.mark.parametrize(
    "build",
    [
        lambda: concept("c", feature("race_id", "c", SOME)),
        lambda: concept("c", feature("horse_id", "c", SOME)),
        lambda: concept("c", feature("c_one__reason", "c", SOME)),
        lambda: concept("c", feature("", "c", SOME)),
        lambda: concept("c", feature("c_one", "other", SOME)),
        lambda: concept("c"),
        lambda: concept("c", feature("c_one", "c", SOME), feature("c_one", "c", SOME)),
    ],
    ids=[
        "named-race_id",
        "named-horse_id",
        "named-__reason",
        "no-name",
        "another-concepts-feature",
        "no-features",
        "a-name-twice",
    ],
)
def test_the_registry_refuses_an_inconsistent_concept(build) -> None:
    reg = Registry()
    with pytest.raises(ValueError):
        reg.register(build())
    assert "c" not in set(reg.concepts())


def test_a_concept_or_feature_name_is_registered_once() -> None:
    reg = Registry()
    reg.register(concept("c1", feature("shared", "c1", SOME)))

    with pytest.raises(ValueError):  # the feature name again, in another concept
        reg.register(concept("c2", feature("shared", "c2", SOME), feature("c2_own", "c2", SOME)))
    assert set(reg.concepts()) == {"c1"}
    assert reg.feature("shared").concept == "c1"
    with pytest.raises(KeyError):
        reg.feature("c2_own")

    with pytest.raises(ValueError):  # the concept name again
        reg.register(concept("c1", feature("c1_more", "c1", SOME)))
    assert [f.name for f in reg.concept("c1").features] == ["shared"]
    with pytest.raises(KeyError):
        reg.feature("c1_more")


def test_the_default_registry_declares_the_debut_concept() -> None:
    reg = default_registry()
    debut = reg.concept("debut")
    names = [f.name for f in debut.features]
    assert {"is_debut", "first_jra_run"} <= set(names)
    for name in ("is_debut", "first_jra_run"):
        declared = reg.feature(name)
        assert declared.concept == "debut"
        assert declared.formula.strip()
        assert declared.availability.strip()
        assert declared.transform.strip()
        assert declared.era_note.strip()
        assert declared.reasons and all(isinstance(r, Reason) for r in declared.reasons)
        assert any("runs" in str(i) for i in declared.inputs), declared.inputs
    assert callable(debut.history)
    assert callable(debut.live)
    # every registered feature is declared in full (the registry refuses anything less)
    for name in reg.concepts():
        for declared in reg.concept(name).features:
            assert declared.availability.strip() and declared.reasons
