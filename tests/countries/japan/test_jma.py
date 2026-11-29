"""Ticket #906: one JMA AMeDAS station per JRA venue (`countries/japan/jma/stations.py` and
`stations.yaml`).

Contract pinned here (the coder follows it):

- `station_for_venue(venue: str) -> str` returns the station id (a string, leading zeros kept) of
  one of the 10 JRA venues (SAP, HAK, FKS, NII, TOK, NAK, CKY, KYO, HSN, KOK), always from the
  stations the local `weather.parquet` holds; an unknown venue raises KeyError or ValueError.
- `stations.yaml`, beside `stations.py`, maps each of the 10 venues (at the top level or one
  mapping down) to an entry. An entry that is a mapping may carry `alternates`, a list of other
  candidate station ids (strings, from the same set, never the chosen station).

The 12 candidate ids are restated here, not read from local data (CI has none). The test does not
pin which station a venue gets, only that the choice is one station of the set per venue and that
venues in different regions do not share one.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# isort: split
# (its own block: the package this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.jma import stations

CANDIDATES = frozenset(
    {
        "0598",
        "0602",
        "0780",
        "1133",
        "1236",
        "1469",
        "1638",
        "47412",  # SYNOP stations
        "47430",
        "47595",
        "47604",
        "47770",
    }
)
VENUES = ("SAP", "HAK", "FKS", "NII", "TOK", "NAK", "CKY", "KYO", "HSN", "KOK")
# Eight venues in eight different cities: none of them may share a station.
DISTINCT_PLACES = ("SAP", "HAK", "FKS", "NII", "TOK", "CKY", "KYO", "KOK")


def _entries() -> dict:
    document = yaml.safe_load(Path(stations.__file__).with_name("stations.yaml").read_text("utf-8"))
    assert isinstance(document, dict), "stations.yaml must be a mapping"
    if set(VENUES) <= {str(key) for key in document}:
        return {str(key): value for key, value in document.items()}
    for value in document.values():
        if isinstance(value, dict) and set(VENUES) <= {str(key) for key in value}:
            return {str(key): item for key, item in value.items()}
    pytest.fail("stations.yaml does not map each JRA venue (SAP ... KOK) to an entry")


def test_each_venue_maps_to_one_station() -> None:
    chosen = {venue: stations.station_for_venue(venue) for venue in VENUES}

    for venue, station in chosen.items():
        assert isinstance(station, str), (venue, station)
        assert station in CANDIDATES, (venue, station)
    # one answer per venue, however often it is asked
    assert chosen == {venue: stations.station_for_venue(venue) for venue in reversed(VENUES)}
    # a station per place, not one station for the whole country
    places = [chosen[venue] for venue in DISTINCT_PLACES]
    assert len(set(places)) == len(places), dict(zip(DISTINCT_PLACES, places, strict=True))

    entries = _entries()
    assert set(entries) == set(VENUES)


@pytest.mark.parametrize("venue", ["XXX", "OOI", "", "TOKYO", "JRA", "0598"])
def test_an_unknown_venue_is_refused(venue: str) -> None:
    with pytest.raises((KeyError, ValueError)):
        stations.station_for_venue(venue)


def test_alternates_are_other_candidate_stations() -> None:
    entries = _entries()
    for venue in VENUES:
        entry = entries[venue]
        if not isinstance(entry, dict) or "alternates" not in entry:
            continue
        alternates = entry["alternates"] or []
        chosen = stations.station_for_venue(venue)
        assert all(isinstance(a, str) for a in alternates), (venue, alternates)
        assert set(alternates) <= CANDIDATES, (venue, alternates)
        assert chosen not in alternates, (venue, chosen, alternates)
        assert len(set(alternates)) == len(alternates), (venue, alternates)
