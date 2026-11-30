"""The AMeDAS station of each JRA venue (#906), read from `stations.yaml` beside this module.

`station_for_venue(venue)` is the station id (a string, leading zeros kept) whose hourly
observations stand for the venue's weather; an unknown venue is a KeyError. `all_stations()` is
every station the file names, each venue's `station` then its `alternates`, each once (#926).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml


@cache
def _entries() -> dict[str, dict]:
    text = Path(__file__).with_name("stations.yaml").read_text(encoding="utf-8")
    return {str(venue): entry for venue, entry in yaml.safe_load(text).items()}


def station_for_venue(venue: str) -> str:
    """The station id chosen for the JRA venue code (SAP, HAK, FKS, NII, TOK, NAK, CKY, KYO, HSN,
    KOK); KeyError for any other."""
    try:
        return str(_entries()[venue]["station"])
    except KeyError:
        raise KeyError(f"no AMeDAS station for venue {venue!r}: {sorted(_entries())}") from None


def all_stations() -> tuple[str, ...]:
    """Every station id of stations.yaml in file order: each venue's station, then its
    alternates, each once."""
    out: dict[str, None] = {}
    for entry in _entries().values():
        for station in (entry["station"], *(entry.get("alternates") or ())):
            out.setdefault(str(station), None)
    return tuple(out)
