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
