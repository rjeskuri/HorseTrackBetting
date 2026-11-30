"""The model boundary (#417): only explicitly approved columns enter a feature frame.

`core.store.asof.read_asof` returns every column of a table outside its label exclusions, so a
column added to a known table would reach a model by default. At this boundary a column is a
feature at t only when both configs say so:

- the input inventory (`config/model_inputs.yaml`, `research.coverage.load_inputs`) names it in a
  supply `{source, table, column}` of an input whose role is `feature_at_t`, and
- the availability rules (`config/availability.yaml`, `core.store.asof.load_availability`) let
  the table into the views and do not make the column a label (`Availability.is_label`).

Nothing else is approved, and no list is kept in code. A supply's `filter` (a pool, say) does not
narrow the approval: the boundary is per column. `feature_view` reads a table at t through
`read_asof` and returns only the caller's keys and approved features; a column neither config
names is `UnclassifiedColumn`, a classified one that is not a feature at t `FeatureNotApproved`.
`approximations` names the documented approximations a column's availability carries, from the
availability rules only; `availability_fallback` names a column rule's stand-in timestamp (a
board capture without `fetched_utc` is in the views at its `snapshot_utc`), an approximation of
some rows rather than of a column. `frame_features` approves columns of the master frame by its
data dictionary (#898): a column of kind `feature` or `has` in a block whose rule is `avail` or
`static`, never a `y_` column. docs/specs/as-of.md, "The model boundary", says how a study
adopts it.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime

import pandas as pd

from horsetrack.core.store.asof import (
    Availability,
    NoAvailabilityRule,
    load_availability,
    read_asof,
)
from horsetrack.countries.japan.research.coverage import ModelInput, load_inputs

COUNTRY = "japan"
FEATURE_AT_T = "feature_at_t"
# a card column taken from the results page, in the views from 00:00 JST of the race date: the
# accepted leak of docs/specs/as-of.md (an availability rule's `results_derived` list)
RESULTS_DERIVED = "results-derived"
# a gated column: in the view from an anchor + offset (post_utc - 60 min, say) that stands in for
# its unrecorded publication time (an availability rule's `gated_columns`)
PUBLICATION_PROXY = "publication-proxy"
# a row in the views at its column rule's `fallback` timestamp because its own `column` is null
# (an odds_timeseries capture without its fetch time, at its snapshot time)
TIMESTAMP_FALLBACK = "timestamp-fallback"

__all__ = [
    "PUBLICATION_PROXY",
    "RESULTS_DERIVED",
    "TIMESTAMP_FALLBACK",
    "FeatureNotApproved",
    "UnclassifiedColumn",
    "approved_features",
    "approximations",
    "availability_fallback",
    "feature_view",
    "frame_features",
]


class FeatureNotApproved(ValueError):
    """A requested feature is not approved at t: a label, or an input that is no feature at t."""


class UnclassifiedColumn(FeatureNotApproved):
    """A requested feature that neither the inventory nor the availability rules name."""


def _rules(rules: Mapping[str, Availability] | None) -> Mapping[str, Availability]:
    return load_availability(COUNTRY) if rules is None else rules


def _rule(table: str, rules: Mapping[str, Availability]) -> Availability:
    rule = rules.get(table)
    if rule is None:
        raise NoAvailabilityRule(f"table {table!r} has no availability rule")
    return rule


def _supplied(table: str, source: str, inputs: Iterable[ModelInput]) -> dict[str, set[str]]:
    """Each column of `table` the inventory supplies from `source`, with the roles it has."""
    roles: dict[str, set[str]] = {}
    for inp in inputs:
        for s in inp.supplies:
            if s.source == source and s.table == table:
                roles.setdefault(s.column, set()).add(inp.role)
    return roles


def approved_features(
    table: str,
    *,
    source: str = "jra",
    rules: Mapping[str, Availability] | None = None,
    inputs: Sequence[ModelInput] | None = None,
) -> frozenset[str]:
    """The columns of `table` approved as features at t for `source`: supplied by a
    `feature_at_t` input of the inventory, in a table that enters the views, and no label column
    of its rule. A table that never enters a view has none."""
    rule = _rule(table, _rules(rules))
    if not rule.enters_view:
        return frozenset()
    supplied = _supplied(table, source, load_inputs() if inputs is None else inputs)
    return frozenset(
        c for c, roles in supplied.items() if FEATURE_AT_T in roles and not rule.is_label(c)
    )


def feature_view(
    con,
    table: str,
    at_utc: datetime,
    *,
    features: Sequence[str],
    keys: Sequence[str] = (),
    source: str = "jra",
    rules: Mapping[str, Availability] | None = None,
    inputs: Sequence[ModelInput] | None = None,
) -> pd.DataFrame:
    """The as-of view of `table` at `at_utc` (`read_asof`) with exactly `[*keys, *features]`.

    `keys` are the caller's identifiers, returned as they are; a label column as a key is a
    ValueError. Every feature must be approved (`approved_features`), or nothing is read: a column
    neither config names is `UnclassifiedColumn`, a classified one that is not a feature at t
    `FeatureNotApproved`; the message names every refused column as `table.column`."""
    if isinstance(features, str) or isinstance(keys, str):
        raise TypeError("features and keys are sequences of column names, not a string")
    features, keys = list(features), list(keys)
    rules = _rules(rules)
    inputs = load_inputs() if inputs is None else inputs
    rule = _rule(table, rules)
    labelled = [k for k in keys if rule.is_label(k)]
    if labelled:
        named = ", ".join(f"{table}.{k}" for k in labelled)
        raise ValueError(f"label columns cannot enter a feature frame as keys: {named}")
    both = sorted(set(keys) & set(features))
    if both or len(set(keys)) != len(keys) or len(set(features)) != len(features):
        raise ValueError(f"{table}: a column is asked for twice (keys {keys}, features {features})")

    approved = approved_features(table, source=source, rules=rules, inputs=inputs)
    supplied = _supplied(table, source, inputs)
    refused = [f for f in features if f not in approved]
    unclassified = [f for f in refused if f not in supplied and not rule.is_label(f)]
    if refused:
        parts = []
        if unclassified:
            parts.append(
                "unclassified (in no inventory supply of "
                f"{source} and no label column): {', '.join(f'{table}.{f}' for f in unclassified)}"
            )
        classified = [f for f in refused if f not in unclassified]
        if classified:
            parts.append(
                "classified, not a feature at t (a label, or supplied only as a label or a "
                f"conditioner): {', '.join(f'{table}.{f}' for f in classified)}"
            )
        error = UnclassifiedColumn if unclassified else FeatureNotApproved
        raise error(f"refused at the model boundary: {'; '.join(parts)}")

    frame = read_asof(con, table, at_utc, rules=rules)
    missing = [c for c in [*keys, *features] if c not in frame.columns]
    if missing:
        raise ValueError(f"the view of {table!r} has no columns {missing}")
    return frame[[*keys, *features]]


def approximations(
    table: str, columns: Iterable[str], *, rules: Mapping[str, Availability] | None = None
) -> dict[str, frozenset[str]]:
    """Per column, the documented approximations its availability carries, read from the
    availability rules only: RESULTS_DERIVED for a column of the rule's `results_derived` list,
    PUBLICATION_PROXY for a gated column; an empty set for neither."""
    rule = _rule(table, _rules(rules))
    out = {}
    for column in columns:
        tags = set()
        if column in rule.results_derived:
            tags.add(RESULTS_DERIVED)
        if column in rule.gated:
            tags.add(PUBLICATION_PROXY)
        out[column] = frozenset(tags)
    return out


def availability_fallback(
    table: str, *, rules: Mapping[str, Availability] | None = None
) -> tuple[str, str] | None:
    """`(column, fallback)` of a `column` rule with a `fallback`, read from the availability
    rules: a row whose `column` is null is in the views at its `fallback` timestamp instead
    (TIMESTAMP_FALLBACK); None for any other rule. The approximation is per row, so
    `approximations` does not tag the table's columns with it: a report built on the boundary
    discloses it, with the rows or races that use it."""
    rule = _rule(table, _rules(rules))
    if rule.kind != "column" or rule.fallback is None:
        return None
    return rule.column, rule.fallback


FRAME_KINDS = frozenset({"feature", "has"})
FRAME_RULES = frozenset({"avail", "static"})
FRAME_LABEL_PREFIX = "y_"


@functools.lru_cache(maxsize=1)
def _frame_block_rules() -> dict[str, str]:
    """Each block's rule, by name (the registry builds every block's columns: once per process)."""
    from horsetrack.countries.japan.frame.blocks import registry

    return {name: block.rule for name, block in registry().items()}


@functools.lru_cache(maxsize=1)
def _default_frame_declarations() -> dict[str, tuple[bool, ...]]:
    from horsetrack.countries.japan.frame.dictionary import dictionary

    return _frame_declarations(dictionary())


def _frame_declarations(table: pd.DataFrame) -> dict[str, tuple[bool, ...]]:
    """Per column, whether each of its declarations is approvable: a kind of FRAME_KINDS in a
    block of FRAME_RULES. The block's rule is the table's `block_rule` column when it has one,
    else the registry's rule of the row's `block` (an unknown block approves nothing)."""
    if "block_rule" in table.columns:
        rules = table["block_rule"].tolist()
    else:
        known = _frame_block_rules()
        rules = [known.get(b) for b in table["block"]]
    found: dict[str, list[bool]] = {}
    for column, kind, rule in zip(table["column"], table["kind"], rules, strict=True):
        found.setdefault(column, []).append(kind in FRAME_KINDS and rule in FRAME_RULES)
    return {c: tuple(v) for c, v in found.items()}


def frame_features(columns: Sequence[str], *, dictionary: pd.DataFrame | None = None) -> list[str]:
    """The master frame's `columns` unchanged (a new list, in the given order) when each is of
    kind `feature` or `has` in a block whose rule is `avail` or `static`; otherwise none are
    approved and the error names every refused column as `frame.<column>`.

    `dictionary` is `frame.dictionary.dictionary()` by default. A block's rule is read from the
    table's optional `block_rule` column, else looked up by the row's `block` in
    `frame.blocks.registry()`. A column starting with `y_` is never approved (a label, whatever
    the dictionary says), and a name declared in several blocks needs every declaration
    approvable (a key of one block that is a feature of another is refused). A column the
    dictionary lacks is `UnclassifiedColumn`; any other refusal is `FeatureNotApproved`."""
    if dictionary is None:
        declared = _default_frame_declarations()
    else:
        declared = _frame_declarations(dictionary)
    refused: list[str] = []
    unclassified = False
    for column in columns:
        if column.startswith(FRAME_LABEL_PREFIX):
            refused.append(column)
        elif column not in declared:
            refused.append(column)
            unclassified = True
        elif not all(declared[column]):
            refused.append(column)
    if refused:
        names = ", ".join(f"frame.{c}" for c in dict.fromkeys(refused))
        error = UnclassifiedColumn if unclassified else FeatureNotApproved
        raise error(
            f"not approved as a frame feature at t: {names} (only a feature or has column of an "
            "avail or static block; never a y_ label, a key, an avail column or a pending block)"
        )
    return list(columns)
