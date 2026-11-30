"""The frame as known at a decision time (#894, docs/specs/frame.md, "Loading and masking").

`mask_at(frame, t)` returns a copy of a loaded frame with each present `runners` block masked by
its rule (a `pairs` or `long` block is never present):
an `avail` block's features are null (or `fill`) and its `has_` flag 0 in every row whose
`<block>_avail_utc` is null or after that row's t; a `pending` block is masked in every row; a
`static` or `label` block, the spine, the keys and every `avail` column are kept.
`keep_labels=False` also nulls every `y_` column. `decision_times(frame, k)` is each row's
`post_utc - k minutes`, a t for `mask_at`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import pandas as pd

from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.blocks.spine import SPINE
from horsetrack.countries.japan.frame.spec import LABEL_PREFIX, Block, Column


class UnknownFrameColumn(KeyError):
    """A frame column that no block declares (and that is not the spine's)."""


def decision_times(frame: pd.DataFrame, minutes_before_post: float) -> pd.Series:
    """`post_utc - minutes_before_post` minutes per row: a UTC Series on the frame's index."""
    post = pd.to_datetime(frame["post_utc"], utc=True)
    return (post - pd.Timedelta(minutes=minutes_before_post)).rename("decision_utc")


def mask_at(
    frame: pd.DataFrame,
    t: datetime | pd.Series,
    *,
    fill: float | None = None,
    keep_labels: bool = True,
    blocks: Mapping[str, Block] | None = None,
) -> pd.DataFrame:
    """A copy of `frame` as known at `t`: an aware datetime, or a Series of aware times on the
    frame's index, one per row. `fill` replaces the masked numeric features' nulls."""
    every = registry() if blocks is None else blocks
    found = {n: b for n, b in every.items() if b.panel == "runners"}  # a pairs/long row is not ours
    t = _utc(t, frame)
    kept = {c.name for c in found[SPINE].columns()} if SPINE in found else set()
    owners: dict[str, list[Column]] = {}
    for name, block in found.items():
        kept.update(block.key)
        if name != SPINE:
            owners[name] = [c for c in block.columns() if c.name not in block.key]
    declared = {c.name for cs in owners.values() for c in cs}
    unknown = [c for c in frame.columns if c not in declared and c not in kept]
    if unknown:
        raise UnknownFrameColumn(f"no frame block declares the columns {unknown}")
    out = frame.copy(deep=True)
    for name, own in owners.items():
        present = [c for c in own if c.name in frame.columns]
        if not present or found[name].rule in ("static", "label"):
            continue
        if found[name].rule == "pending":
            known = pd.Series(False, index=frame.index)
        else:
            avail = f"{name}_avail_utc"
            if avail not in frame.columns:
                raise KeyError(f"block {name!r} is in the frame without its {avail!r}")
            known = pd.to_datetime(frame[avail], utc=True).le(t)  # a null avail: False
        for c in present:
            if c.kind == "feature":
                numeric = pd.api.types.is_numeric_dtype(out[c.name])
                if fill is not None and numeric and not pd.api.types.is_bool_dtype(out[c.name]):
                    out[c.name] = out[c.name].where(known, fill)
                else:
                    out[c.name] = out[c.name].where(known)
            elif c.kind == "has":
                out[c.name] = out[c.name].where(known, 0)
    if not keep_labels:
        for column in out.columns:
            if column.startswith(LABEL_PREFIX):
                out[column] = out[column].where(pd.Series(False, index=out.index))
    return out


def _utc(t: datetime | pd.Series, frame: pd.DataFrame) -> pd.Timestamp | pd.Series:
    """`t` in UTC; a TypeError for a naive or non-time t, a ValueError for a Series off the
    frame's index."""
    if isinstance(t, pd.Series):
        if not isinstance(t.dtype, pd.DatetimeTZDtype):
            raise TypeError(f"t is a Series of {t.dtype}, not of aware times")
        if not t.index.equals(frame.index):
            raise ValueError("t is a Series on another index than the frame's")
        return t.dt.tz_convert("UTC")
    if not isinstance(t, datetime):
        raise TypeError(f"t is a {type(t).__name__}, not an aware datetime or Series")
    if t.tzinfo is None or t.utcoffset() is None:
        raise TypeError(f"t {t!r} is naive: give it a time zone")
    return pd.Timestamp(t).tz_convert("UTC")
