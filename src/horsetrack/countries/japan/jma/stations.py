"""The AMeDAS station of each JRA venue (#906), read from `stations.yaml` beside this module.

`station_for_venue(venue)` is the station id (a string, leading zeros kept) whose hourly
observations stand for the venue's weather; an unknown venue is a KeyError.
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
