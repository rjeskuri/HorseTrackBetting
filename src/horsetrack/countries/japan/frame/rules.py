"""The availability rules as frame metadata (#893), read from `core.store.asof.load_availability`
('japan', `config/availability.yaml`; docs/specs/as-of.md), never restated in code.

- `block_rule(table)`: the block rule a block following `table`'s rule takes. `column` and
  `offset` give 'avail'; `static`, and `current_value` with `in_view`, give 'static' (the latter
  carrying ACCEPTED_LOOK_AHEAD, `approximations(table)`); `label_only` gives 'label'; a table
  without a rule 'pending'. A `current_value` rule without `in_view` is never in the frame.
- `avail_utc(table, frame, columns=...)`: when `frame`'s rows of `table`, or its gated `columns`,
  are known, as the as-of views reckon it: a date anchor opens at local midnight in the rule's tz
  plus the offset (a duration, in UTC); a column rule at its column, else its fallback; a gate at
  its anchor (the spine's `post_utc`) plus its offset, never before the row itself; a `via` time
  never before the via table's row is known. A null anchor is a null time.
- `derived_utc(table, frame, name)`: a rule's derived column, such as races' `post_utc` (the local
  date at an "H:MM" wall-clock time in the rule's tz, null where the time is missing or malformed).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta

import pandas as pd

from horsetrack.core.store.asof import Availability, NoAvailabilityRule, Via, load_availability

COUNTRY = "japan"
# a `current_value` rule with `in_view`: the export's values at any t, their look-ahead accepted
# (docs/specs/as-of.md, "Accepted look-ahead"); a block following one tags its columns with it
ACCEPTED_LOOK_AHEAD = "accepted-look-ahead"
_CLOCK = r"[0-9]{1,2}:[0-9]{2}"  # "H:MM" or "HH:MM", as core.store.asof reads a wall clock
_UTC = "datetime64[us, UTC]"

Rules = Mapping[str, Availability]


def _rules(rules: Rules | None) -> Rules:
    return load_availability(COUNTRY) if rules is None else rules


def block_rule(table: str, *, rules: Rules | None = None) -> str:
    """'avail', 'static', 'label' or 'pending' for `table`'s availability rule; ValueError for a
    `current_value` rule without `in_view`."""
    rule = _rules(rules).get(table)
    if rule is None:
        return "pending"
    if rule.kind in ("column", "offset"):
        return "avail"
    if rule.kind == "static" or rule.in_view:
        return "static"
    if rule.kind == "label_only":
        return "label"
    raise ValueError(f"table {table!r} holds current values with no history: never in the frame")


def approximations(table: str, *, rules: Rules | None = None) -> tuple[str, ...]:
    """The approximations a block following `table`'s rule declares on its columns:
    (ACCEPTED_LOOK_AHEAD,) for a `current_value` rule with `in_view`, else ()."""
    rule = _rules(rules).get(table)
    return (ACCEPTED_LOOK_AHEAD,) if rule is not None and rule.in_view else ()


def avail_utc(
    table: str,
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    rules: Rules | None = None,
) -> pd.Series:
    """When `frame`'s rows of `table` are known, or, with `columns`, when those columns are (the
    latest of the row's time and each of their gates'): a UTC Series on `frame`'s index."""
    rules = _rules(rules)
    rule = rules.get(table)
    if rule is None:
        raise NoAvailabilityRule(f"table {table!r} has no availability rule")
    if block_rule(table, rules=rules) != "avail":
        raise ValueError(f"table {table!r} has a {rule.kind!r} rule: no availability time")
    labels = [c for c in columns or () if rule.is_label(c)]
    if labels:
        raise ValueError(f"{table}: {labels} are label columns, never known at t")
    if rule.kind == "column":
        assert rule.column is not None
        times = [_utc(frame, rule.column)]
        if rule.fallback is not None:
            times[0] = times[0].where(times[0].notna(), _utc(frame, rule.fallback))
    else:
        assert rule.anchor is not None and rule.offset is not None
        times = [_reached(frame, rule.anchor, rule.offset, rule.tz, rule.via, rules)]
    for i in sorted({rule.gated[c] for c in columns or () if c in rule.gated}):
        gate = rule.gates[i]
        times.append(_reached(frame, gate.anchor, gate.offset, None, gate.via, rules))
    return _latest(times).rename(None)


def derived_utc(
    table: str, frame: pd.DataFrame, name: str, *, rules: Rules | None = None
) -> pd.Series:
    """The derived column `name` of `table`'s rule over `frame` (its date and wall-clock columns),
    a UTC Series on `frame`'s index; null where either is null or the time is malformed."""
    derived = {d.name: d for d in _rules(rules)[table].derived}.get(name)
    if derived is None:
        raise ValueError(f"{table}'s rule derives no column {name!r}")
    clock = frame[derived.time].astype("string")
    valid = clock.str.fullmatch(_CLOCK).fillna(False).astype(bool)
    text = pd.to_datetime(frame[derived.date]).dt.strftime("%Y-%m-%d") + " " + clock
    local = pd.to_datetime(text.where(valid), format="%Y-%m-%d %H:%M", errors="coerce")
    return local.dt.tz_localize(derived.tz).dt.tz_convert("UTC").astype(_UTC).rename(name)


def _utc(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if not isinstance(values.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{column} is {values.dtype}, not a timezone-aware time")
    return values.dt.tz_convert("UTC").astype(_UTC)


def _reached(
    frame: pd.DataFrame,
    anchor: str,
    offset: timedelta,
    tz: str | None,
    via: Via | None,
    rules: Rules,
) -> pd.Series:
    """`anchor + offset` per row: a date anchor at local midnight in `tz`, else an instant (read
    from `frame`, the spine's `post_utc` for a via anchor); through `via`, never before the via
    table's row is known."""
    if tz is None:
        when = _utc(frame, anchor)
    elif isinstance(frame[anchor].dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{anchor} is an instant, not a date: its rule takes no tz")
    else:
        when = pd.to_datetime(frame[anchor]).dt.tz_localize(tz).dt.tz_convert("UTC").astype(_UTC)
    when = when + offset
    if via is not None:
        when = _latest([when, avail_utc(via.table, frame, rules=rules)])
    return when


def _latest(times: list[pd.Series]) -> pd.Series:
    """The elementwise latest of `times`, null where any is null."""
    out = times[0]
    for other in times[1:]:
        missing = out.isna() | other.isna()
        out = out.where(out >= other, other).mask(missing)
    return out
