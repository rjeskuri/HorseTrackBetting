"""A race-day cap on a research policy's tickets (#1066).

D19 as amended 2026-12-05 (owner): research scoring has no race-day cap. In code (#1162),
`research_cap_yen()` reads betting.yaml's `research_day_cap_yen` (committed null: no cap), and a
family of watch_confirm's protocol 1 (its placebo too), mining's confirmation, plans_run or
hedge_run frozen from then on records it in its spec body under that key (`cap_record`). A body of
theirs without the key was frozen before and scores as it did then (`frozen_cap`: `CAP_YEN`; the
hedge, betting.yaml's `day_cap_yen`). The other studies still cap: watch_confirm's protocol 2 at
its spec's `day_cap_yen` (its uncapped scoring is #1148's), board_shape and move_interaction at
theirs, late_confirm, late_innovation, cross_pool_lead and absorption_interactions at `CAP_YEN`.
The live and played limits are `bets/log.py`'s and `bets/pat.py`'s, not set here.

`apply_day_cap(bets, *, cap_yen)` (None: every ticket; omitted: `research_cap_yen()`) keeps, per
race day over every venue, the tickets in the order a bettor would meet them on the day: by
decision time (`decision_utc`, the post time known then less the checkpoint's minutes), then venue
code and race number; tickets at one decision time of one race by the higher `ratio` first (NaN
last), then the lower `horse_no` (the frozen tie rule). Tickets are kept while the day's kept
stake stays within the cap; the first ticket that would take the day past it ends the day's
keeping, so a later race, whatever its ratio, never displaces an earlier one and nothing decided
after the cap closed is kept. Which tickets of the races decided before t are kept depends only on
the tickets decided before t.

`cap_bets(bets, *, checkpoint, ratio, cap_yen)` is the policies' entry point
(research/watch_confirm.py, research/mining.py's confirmation, research/plans_run.py): `bets` with
race_date, stake and the spine's post_utc, venue, race_no and horse_no; `decision_utc` is post_utc
less `checkpoint` minutes. Under a cap, a frame without those columns (or with a null in one) is
capped only when it must be: when no day's stake exceeds the cap nothing is dropped, else it is
refused (ValueError naming the columns), never scored silently uncapped.

No I/O beyond reading betting.yaml; nothing here places or sizes a bet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from horsetrack.core.config import load_country_yaml

CAP_YEN = 30000  # D19's cap of 2026-11-27: families frozen before #1162, and those still capped
KEY = "research_day_cap_yen"  # betting.yaml's and a frozen family body's research cap (#1162)
_CONFIGURED = object()  # an omitted `cap_yen`: `research_cap_yen()`
ORDER = ("race_date", "decision_utc", "venue", "race_no", "ratio", "horse_no", "stake")
SPINE = ("post_utc", "venue", "race_no", "horse_no")
# a capped policy's descriptive figures: its uncapped return, the days the cap bound, the drops
FIGURES = ("return_per_100_uncapped", "cap_days_bound", "cap_tickets_dropped")
_EPS = 1e-9


@dataclass(frozen=True)
class Capped:
    """The kept tickets (rows of the input, its index and columns), the race days where a ticket
    was dropped and the tickets dropped."""

    bets: pd.DataFrame
    days_bound: int
    tickets_dropped: int


def _checked(value) -> int | None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{KEY} must be null or a whole number of yen above 0: {value!r}")
    return value


def research_cap_yen() -> int | None:
    """Research scoring's race-day cap, betting.yaml's `research_day_cap_yen`, read at the call;
    None: no cap."""
    raw = load_country_yaml("japan", "betting")
    if KEY not in raw:
        raise ValueError(f"betting.yaml needs {KEY} (null: no cap)")
    return _checked(raw[KEY])


def cap_record(frozen: Mapping | None = None) -> dict:
    """The cap record of a family's spec body: that of `frozen`, its frozen body (empty for one
    frozen before #1162, so the body is rebuilt as it was); for a family not frozen (None),
    betting.yaml's research cap."""
    if frozen is None:
        return {KEY: research_cap_yen()}
    return {KEY: frozen[KEY]} if KEY in frozen else {}


def frozen_cap(body: Mapping, *, legacy: int = CAP_YEN) -> int | None:
    """The race-day cap a family's spec body means, in yen (None: no cap): its
    `research_day_cap_yen`. A body without the key was frozen before #1162 and is capped at
    `legacy`."""
    return _checked(body[KEY]) if KEY in body else legacy


def cap_text(cap_yen: int | None) -> str:
    """A report's words for a run's cap."""
    return "no race-day cap" if cap_yen is None else f"a {cap_yen} yen race-day cap"


def _days(values: pd.Series) -> np.ndarray:
    """Each row's race day as a group code."""
    stamps = pd.to_datetime(pd.Series(np.asarray(values, dtype=object)))
    return pd.factorize(stamps.dt.normalize())[0]


def _stakes(values: pd.Series) -> np.ndarray:
    stake = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(stake) & (stake >= 0)):
        raise ValueError("every ticket needs a finite stake of 0 yen or more")
    return stake


def _kept(bets: pd.DataFrame, cap_yen: float) -> np.ndarray:
    """The kept mask of `bets` (every `ORDER` column present)."""
    decision = pd.to_datetime(bets["decision_utc"])
    if not isinstance(decision.dtype, pd.DatetimeTZDtype):
        raise ValueError("decision_utc must be tz-aware UTC")
    nulls = [c for c in ORDER if c != "ratio" and bets[c].isna().any()]
    if nulls:
        raise ValueError(f"a ticket has no value in {nulls}")
    keys = pd.DataFrame(
        {
            "day": _days(bets["race_date"]),
            "decision": decision.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(),
            "venue": bets["venue"].astype(str).to_numpy(dtype=object),
            "race_no": bets["race_no"].to_numpy(dtype=np.int64),
            "ratio": -pd.to_numeric(bets["ratio"], errors="coerce").to_numpy(dtype=float),
            "horse_no": bets["horse_no"].to_numpy(dtype=np.int64),
            "stake": _stakes(bets["stake"]),
        }
    )
    ordered = keys.sort_values(
        ["day", "decision", "venue", "race_no", "ratio", "horse_no"],
        kind="mergesort",
        na_position="last",
    )
    spent = ordered.groupby("day", sort=False)["stake"].cumsum().to_numpy(dtype=float)
    kept = np.zeros(len(bets), dtype=bool)
    kept[ordered.index.to_numpy()] = spent <= float(cap_yen) + _EPS
    return kept


def apply_day_cap(bets: pd.DataFrame, *, cap_yen: float | None = _CONFIGURED) -> pd.DataFrame:
    """The tickets of `bets` the cap keeps (module docstring), as rows of `bets` in their order,
    index labels and columns unchanged. A missing `ORDER` column is a KeyError."""
    if cap_yen is _CONFIGURED:
        cap_yen = research_cap_yen()
    missing = [c for c in ORDER if c not in bets.columns]
    if missing:
        raise KeyError(f"the tickets lack the column(s) {missing}")
    if cap_yen is None:
        return bets
    if bets.empty:
        return bets.iloc[0:0]
    return bets.iloc[np.flatnonzero(_kept(bets.reset_index(drop=True), cap_yen))]


def cap_bets(
    bets: pd.DataFrame, *, checkpoint: int, ratio, cap_yen: float | None = _CONFIGURED
) -> Capped:
    """A policy's tickets capped per race day (module docstring); `ratio` aligned with the rows."""
    if cap_yen is _CONFIGURED:
        cap_yen = research_cap_yen()
    for column in ("race_date", "stake"):
        if column not in bets.columns:
            raise ValueError(f"the tickets lack {column}: the day cap cannot be applied")
    if bets.empty or cap_yen is None:
        return Capped(bets, 0, 0)
    days = _days(bets["race_date"])
    missing = [c for c in SPINE if c not in bets.columns or bets[c].isna().any()]
    if missing:
        spent = np.bincount(days, weights=_stakes(bets["stake"]))
        if spent.max() <= float(cap_yen) + _EPS:
            return Capped(bets, 0, 0)
        raise ValueError(
            f"a race day's tickets stake {spent.max():.0f} yen, past the {cap_yen} yen day cap, "
            f"and the tickets lack {missing} (or hold a null there) to order the day by"
        )
    post = pd.to_datetime(bets["post_utc"].reset_index(drop=True), utc=True)
    keys = pd.DataFrame(
        {
            "race_date": bets["race_date"].to_numpy(),
            "decision_utc": post - pd.Timedelta(minutes=int(checkpoint)),
            "venue": bets["venue"].to_numpy(),
            "race_no": bets["race_no"].to_numpy(),
            "ratio": np.asarray(ratio, dtype=float),
            "horse_no": bets["horse_no"].to_numpy(),
            "stake": bets["stake"].to_numpy(),
        }
    )
    kept = _kept(keys, cap_yen)
    dropped = ~kept
    return Capped(
        bets.iloc[np.flatnonzero(kept)],
        len(np.unique(days[dropped])),
        int(dropped.sum()),
    )
