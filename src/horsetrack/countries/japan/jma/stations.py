"""The AMeDAS station of each JRA venue (#906), read from `stations.yaml` beside this module.

`station_for_venue(venue)` is the station id (a string, leading zeros kept) whose hourly
observations stand for the venue's weather; an unknown venue is a KeyError. `all_stations()` is
every station the file names, each venue's `station` then its `alternates`, each once (#926).
`venue_stations(venue)` is one venue's station then its alternates, and `station_meta(station)` a
station's JMA ids and place (the entry's `points`, #1282): the etrn page type, prec_no and
block_no, bosai's amdno, latitude and longitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml


@dataclass(frozen=True)
class StationMeta:
    station_id: str
    page_type: str  # the etrn 10-minute page: "s1" official (SYNOP) station, "a1" AMeDAS
    prec_no: str  # etrn 府県 number, 2 digits
    block_no: str  # etrn block number: the station id as written
    amdno: str  # bosai amedastable.json key, 5 digits
    lat: float
    lon: float


@cache
def _entries() -> dict[str, dict]:
    text = Path(__file__).with_name("stations.yaml").read_text(encoding="utf-8")
    return {str(venue): entry for venue, entry in yaml.safe_load(text).items()}


@cache
def _points() -> dict[str, StationMeta]:
    out = {}
    for entry in _entries().values():
        for station, point in (entry.get("points") or {}).items():
            out[str(station)] = StationMeta(
                station_id=str(station),
                page_type=str(point["page_type"]),
                prec_no=str(point["prec_no"]),
                block_no=str(station),
                amdno=str(point["amdno"]),
                lat=float(point["lat"]),
                lon=float(point["lon"]),
            )
    return out


def station_for_venue(venue: str) -> str:
    """The station id chosen for the JRA venue code (SAP, HAK, FKS, NII, TOK, NAK, CKY, KYO, HSN,
    KOK); KeyError for any other."""
    try:
        return str(_entries()[venue]["station"])
    except KeyError:
        raise KeyError(f"no AMeDAS station for venue {venue!r}: {sorted(_entries())}") from None


def venue_stations(venue: str) -> tuple[str, ...]:
    """The venue's station, then its alternates; KeyError for an unknown venue."""
    station = station_for_venue(venue)
    return (station, *(str(s) for s in _entries()[venue].get("alternates") or ()))


def all_stations() -> tuple[str, ...]:
    """Every station id of stations.yaml in file order: each venue's station, then its
    alternates, each once."""
    out: dict[str, None] = {}
    for entry in _entries().values():
        for station in (entry["station"], *(entry.get("alternates") or ())):
            out.setdefault(str(station), None)
    return tuple(out)


def station_meta(station_id: str) -> StationMeta:
    """The JMA ids and place of a station of `all_stations()`; KeyError for any other id."""
    try:
        return _points()[station_id]
    except (KeyError, TypeError):
        raise KeyError(f"no JMA metadata for station {station_id!r}") from None
