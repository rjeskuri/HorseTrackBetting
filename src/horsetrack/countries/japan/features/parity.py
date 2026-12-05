"""The live parity harness (#1211, docs/specs/features.md; docs/feature-spec.md 3).

`parity(concept, day, inputs, *, decision, registry=None)` runs the concept's live builder
`live(inputs, decision)` on a logged day's inputs (for a board concept: our logs resampled to the
grid) and compares it with the history store's rows of `day` (the built file of its year and
decision). `status` is "parity" when the same rows hold the same value and reason for every feature
(a missing value equal to a missing value), "mismatch" otherwise, and "no_live_builder" when the
concept has none; `mismatches` maps each feature to the (race_id, horse_id) where its value or
reason differs, and `only_live` / `only_history` name the rows on one side only. A holdout day is
refused: its history is never built and its logs are never opened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

import horsetrack.core.eval.holdout as holdout
from horsetrack.countries.japan.features.read import features_of, read_rows
from horsetrack.countries.japan.features.registry import REASON_SUFFIX, Registry, default_registry
from horsetrack.countries.japan.features.store import COUNTRY
from horsetrack.countries.japan.frame.spec import KEYS

Key = tuple[str, str]


@dataclass(frozen=True)
class ParityReport:
    concept: str
    day: date
    decision: str
    status: str  # "parity", "mismatch" or "no_live_builder"
    mismatches: dict[str, list[Key]] = field(default_factory=dict)
    only_live: list[Key] = field(default_factory=list)
    only_history: list[Key] = field(default_factory=list)


def parity(
    concept: str,
    day: date,
    inputs: dict,
    *,
    decision: str,
    registry: Registry | None = None,
) -> ParityReport:
    """The concept's live builder on `inputs` against its history build of `day`."""
    registry = default_registry() if registry is None else registry
    names = features_of(concept, decision, None, registry)
    if holdout.is_holdout_day(COUNTRY, day):
        raise ValueError(f"{day} is a holdout day: it is never built nor compared")
    live = registry.concept(concept).live
    if live is None:
        return ParityReport(concept, day, decision, "no_live_builder")
    columns = [*KEYS, *(c for n in names for c in (n, n + REASON_SUFFIX))]
    built = live(inputs, decision)
    if not isinstance(built, pd.DataFrame) or [c for c in columns if c not in built.columns]:
        raise ValueError(f"concept {concept!r}: the live builder must return the columns {columns}")
    history = _keyed(read_rows(concept, decision, names, years=[day.year], day=day), columns)
    current = _keyed(built, columns)
    shared = history.index.intersection(current.index, sort=False).sort_values()
    mismatches = {}
    for name in names:
        differs = pd.Series(False, index=shared)
        for column in (name, name + REASON_SUFFIX):
            a, b = history.loc[shared, column], current.loc[shared, column]
            differs |= ~((a.isna() & b.isna()) | (a == b).fillna(False).astype(bool))
        mismatches[name] = [tuple(k) for k in shared[differs.to_numpy()]]
    only_live = sorted(tuple(k) for k in current.index.difference(history.index))
    only_history = sorted(tuple(k) for k in history.index.difference(current.index))
    agree = not only_live and not only_history and not any(mismatches.values())
    status = "parity" if agree else "mismatch"
    return ParityReport(concept, day, decision, status, mismatches, only_live, only_history)


def _keyed(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """`frame`'s `columns` indexed by its keys (as text); a repeated key is a ValueError."""
    out = frame.loc[:, columns].astype({k: str for k in KEYS}).set_index(list(KEYS))
    if out.index.has_duplicates:
        raise ValueError(f"a (race_id, horse_id) repeats among {len(out)} rows")
    return out.astype(object)
