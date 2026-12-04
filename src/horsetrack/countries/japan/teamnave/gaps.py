"""The vendor's documented history gaps (#1129): the days and races for which Team-Nave serves only
the final odds (`final_only`) or a history with a hole (`partial`), from `vendor_gaps` in
`config/teamnave.yaml`. A gap is missing data, never "no change": no row is made up for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from functools import cache

from horsetrack.core.config import load_country_yaml

COUNTRY, CONFIG = "japan", "teamnave"
FINAL_ONLY, PARTIAL = "final_only", "partial"


@dataclass(frozen=True)
class Gap:
    gap: str  # FINAL_ONLY or PARTIAL
    start: date
    end: date  # inclusive
    venue: str | None = None  # None: every venue
    race_no: int | None = None  # None: every race


def _day(value: object, where: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{where} is not a date: {value!r}")
    return value


@cache
def vendor_gaps() -> tuple[Gap, ...]:
    """The gaps of config/teamnave.yaml, checked; ValueError for a malformed entry."""
    entries = load_country_yaml(COUNTRY, CONFIG).get("vendor_gaps") or []
    out = []
    for i, entry in enumerate(entries):
        where = f"config/{CONFIG}.yaml vendor_gaps[{i}]"
        if not isinstance(entry, dict) or entry.get("gap") not in (FINAL_ONLY, PARTIAL):
            raise ValueError(f"{where} needs gap: {FINAL_ONLY} or {PARTIAL}")
        if "day" in entry:
            start = end = _day(entry["day"], f"{where}.day")
        else:
            start, end = (
                _day(entry.get("from"), f"{where}.from"),
                _day(entry.get("to"), f"{where}.to"),
            )
        race_no = entry.get("race_no")
        out.append(Gap(entry["gap"], start, end, entry.get("venue"),
                       None if race_no is None else int(race_no)))  # fmt: skip
    return tuple(out)


def vendor_gap(race_date: date, venue: str, race_no: int) -> str | None:
    """`final_only`, `partial` or None for one race (its local race day, venue code, number)."""
    if isinstance(race_date, datetime):
        race_date = race_date.date()
    for gap in vendor_gaps():
        if gap.start <= race_date <= gap.end and gap.venue in (None, venue):
            if gap.race_no is None or gap.race_no == int(race_no):
                return gap.gap
    return None
