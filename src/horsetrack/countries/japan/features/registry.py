"""The feature registry (#1211, docs/specs/features.md; the rules in docs/feature-spec.md 1.1, 1.2).

- `Reason`: why a value is missing, the spec's 1.2 taxonomy; a `<feature>__reason` column and a
  manifest hold its `.value`.
- `Feature`: one declaration (name, concept, formula in words, the frame blocks or store tables it
  reads, its availability rule, the Reasons that can apply, its transform and era note). A feature
  without an availability rule or a reason set, or with a blank field, is a ValueError when built.
- `Fill`: the missing-value study's fill menu (spec 1.2 step 3, #1215).
- `Concept`: one concept module's entry, its features with `history(year, decision, spine)` (the
  history builder: the year's spine rows, holdout days dropped, in, one row per spine row out),
  `live(inputs, decision)` (the live builder, or None when the concept has none), `fill` (the
  `Fill` the missing-value study chose for the concept; None until a study has chosen one) and
  `fill_by_decision` (a `Fill` per decision time, "T-10", "T-3" or "BET" (#1290), where a study at
  that decision chose otherwise, #1272); `fill_at(decision)` is that decision's fill, else `fill`.
- `Registry`: `register` refuses a concept whose features are not its own, an empty concept or a
  name already registered (ValueError, nothing of it registered); `concept` and `feature` look up
  (KeyError). `default_registry()` holds every concept built (`debut`, the reference concept,
  `jrdb`, `jrdb_joa`, `form`, `market`, `connections`, `body_weight`, `workouts`, `pedigree`,
  `attributes`, `going` and `course_draw`; `field_relative` after its inputs).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import pandas as pd

from horsetrack.countries.japan.frame.spec import KEYS

REASON_SUFFIX = "__reason"
DAY = "race_date"  # the store file's one column besides the keys and the features
RESERVED = (*KEYS, DAY)
DECISIONS = ("T-10", "T-3", "BET")  # the decision times a fill is chosen at (features.store's)
_NAME = re.compile(r"[a-z][a-z0-9_]*")  # a concept is a folder of the store, a feature a column


class Reason(Enum):
    """Why a feature's value is missing (docs/feature-spec.md 1.2, in its order)."""

    STRUCTURALLY_UNDEFINED = "structurally_undefined"  # a true debut has no previous run
    HISTORY_ABSENT = "history_absent"  # NAR transfer, unmatched horse, truncated history
    NOT_PUBLISHED = "not_published"  # the source did not print the runner or item
    SOURCE_NOT_YET_EXISTING = "source_not_yet_existing"  # before the source's coverage starts
    NOT_YET_AVAILABLE = "not_yet_available"  # nothing eligible at the decision time
    OBSERVED_ABSENCE = "observed_absence"  # a fully observed window without the event
    BUILD_FAILURE = "build_failure"  # a missing file, malformed field or unmatched key


class Fill(Enum):
    """The missing-value study's fill menu (docs/feature-spec.md 1.2 step 3, #1215)."""

    FOLD_MEAN = "fold_mean"  # the training-fold mean plus a missing flag
    MEDIAN = "median"  # the training median plus a missing flag
    RACE_MEAN = "race_mean"  # the race's present mean plus a flag; training median if all miss
    NEUTRAL = "neutral"  # the feature's natural neutral plus a flag
    NATIVE_NAN = "native_nan"  # NaN left for the model, no flag


History = Callable[[int, str, pd.DataFrame], pd.DataFrame]
Live = Callable[[dict, str], pd.DataFrame | None]


def _text(owner: str, field: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{owner}: {field} must be a non-blank text, got {value!r}")


def _reasons(owner: str, value: object) -> frozenset[Reason]:
    if value is None or isinstance(value, (str, Reason)) or not isinstance(value, Iterable):
        raise ValueError(f"{owner}: reasons must be a non-empty set of Reason, got {value!r}")
    items = list(value)
    if not items or not all(isinstance(r, Reason) for r in items):
        raise ValueError(f"{owner}: reasons must be a non-empty set of Reason, got {value!r}")
    return frozenset(items)


@dataclass(frozen=True)
class Feature:
    """One feature's declaration; validated when built."""

    name: str
    concept: str
    formula: str
    inputs: tuple[str, ...]
    availability: str
    reasons: frozenset[Reason]
    transform: str
    era_note: str

    def __post_init__(self) -> None:
        name = self.name
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"a feature name is lower_snake_case, got {name!r}")
        if name in RESERVED or name.endswith(REASON_SUFFIX):
            raise ValueError(f"feature {name!r}: a store column ({RESERVED}) or a reason column")
        owner = f"feature {name!r}"
        for field in ("concept", "formula", "availability", "transform", "era_note"):
            _text(owner, field, getattr(self, field))
        inputs = self.inputs
        if isinstance(inputs, str) or not isinstance(inputs, Iterable):
            raise ValueError(f"{owner}: inputs must be a sequence of block or table names")
        inputs = tuple(inputs)
        if not inputs:
            raise ValueError(f"{owner}: inputs must name the frame blocks or store tables read")
        for item in inputs:
            _text(owner, "an input", item)
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "reasons", _reasons(owner, self.reasons))


@dataclass(frozen=True)
class Concept:
    """One concept: its features, its history builder and its live builder (None: none)."""

    name: str
    features: tuple[Feature, ...]
    history: History
    live: Live | None = None
    fill: Fill | None = None
    fill_by_decision: Mapping[str, Fill] | None = dataclasses.field(default=None, hash=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError(f"a concept name is lower_snake_case, got {self.name!r}")
        features = tuple(self.features)
        if not features:
            raise ValueError(f"concept {self.name!r} declares no feature")
        for f in features:
            if not isinstance(f, Feature):
                raise ValueError(f"concept {self.name!r}: {f!r} is not a Feature")
            if f.concept != self.name:
                raise ValueError(f"feature {f.name!r} belongs to {f.concept!r}, not {self.name!r}")
        names = [f.name for f in features]
        if len(set(names)) != len(names):
            raise ValueError(f"concept {self.name!r} declares a feature name twice: {names}")
        if not callable(self.history) or not (self.live is None or callable(self.live)):
            raise ValueError(f"concept {self.name!r}: history is a builder, live one or None")
        if self.fill is not None and not isinstance(self.fill, Fill):
            raise ValueError(f"concept {self.name!r}: fill is a Fill or None, got {self.fill!r}")
        by_decision = dict(self.fill_by_decision or {})
        for decision, fill in by_decision.items():
            if decision not in DECISIONS or not isinstance(fill, Fill):
                raise ValueError(
                    f"concept {self.name!r}: fill_by_decision maps {DECISIONS} to a Fill, "
                    f"got {decision!r}: {fill!r}"
                )
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "fill_by_decision", MappingProxyType(by_decision))

    def fill_at(self, decision: str) -> Fill | None:
        """The fill at `decision` (one of DECISIONS, else ValueError): its own, else `fill`."""
        if decision not in DECISIONS:
            raise ValueError(f"concept {self.name!r}: no decision {decision!r}, only {DECISIONS}")
        return self.fill_by_decision.get(decision, self.fill)


class Registry:
    """The registered concepts and their features, each name once."""

    def __init__(self) -> None:
        self._concepts: dict[str, Concept] = {}
        self._features: dict[str, Feature] = {}

    def register(self, concept: Concept) -> Concept:
        if not isinstance(concept, Concept):
            raise ValueError(f"{concept!r} is not a Concept")
        if concept.name in self._concepts:
            raise ValueError(f"concept {concept.name!r} is already registered")
        taken = [f.name for f in concept.features if f.name in self._features]
        if taken:
            raise ValueError(f"concept {concept.name!r}: feature(s) {taken} already registered")
        self._concepts[concept.name] = concept
        self._features.update((f.name, f) for f in concept.features)
        return concept

    def concept(self, name: str) -> Concept:
        if name not in self._concepts:
            raise KeyError(f"no concept {name!r}: the concepts are {list(self._concepts)}")
        return self._concepts[name]

    def feature(self, name: str) -> Feature:
        if name not in self._features:
            raise KeyError(f"no feature {name!r} in a registered concept")
        return self._features[name]

    def concepts(self) -> tuple[str, ...]:
        return tuple(self._concepts)


def default_registry() -> Registry:
    """Every concept built: `debut` (the reference concept, spec 1.5), `jrdb` (#1213, spec 2.7),
    `jrdb_joa` (#1225, spec 2.7), `form` (#1214, spec 2.2), `market` (#1212, spec 2.1),
    `connections` (#1236, spec 2.3), `body_weight` (#1238, spec 2.4), `workouts` (#1237, spec 2.4),
    `pedigree` and `attributes` (#1239, spec 2.6), `going` (#1276, spec 2.5; after the two
    neighbours it reads), `course_draw` (#1275, spec 2.5 and 2.8). The wave-1 concepts (market,
    jrdb, form) declare the fill the missing-value study chose (#1215), the wave-2 concepts
    (connections, workouts, body_weight, pedigree, attributes) the fill its wave 2 chose (#1240);
    the wave-3 concepts declare the fold mean from the start (owner 2026-12-07). `course_draw`
    reads form's style, so it comes after form; `field_relative` (#1277, spec 2.8) reads form,
    jrdb and connections, so it comes after them."""
    # the concepts declare through this module
    from horsetrack.countries.japan.features import (
        attributes,
        body_weight,
        connections,
        course_draw,
        debut,
        form,
        going,
        jrdb,
        jrdb_joa,
        market,
        pedigree,
        workouts,
    )

    registry = Registry()
    registry.register(debut.CONCEPT)
    registry.register(jrdb.CONCEPT)
    registry.register(jrdb_joa.CONCEPT)
    registry.register(form.CONCEPT)
    registry.register(market.CONCEPT)
    registry.register(connections.CONCEPT)
    registry.register(body_weight.CONCEPT)
    registry.register(workouts.CONCEPT)
    registry.register(pedigree.CONCEPT)
    registry.register(attributes.CONCEPT)
    registry.register(going.CONCEPT)
    registry.register(course_draw.CONCEPT)
    from horsetrack.countries.japan.features import field_relative  # reads form, jrdb, connections

    registry.register(field_relative.CONCEPT)
    return registry
