"""The JMA weather table read at a decision time t through the as-of views (ticket #831).

Contract pinned here (the coder follows it):

- `processed/jra/weather.parquet` (built by `countries/japan/jma/weather.py`, #925, with its
  `SCHEMA`; not by the store build) is the store table `weather` (`schemas.TABLES["weather"]`,
  pinned in tests/core/test_store_tables.py::test_weather_is_a_store_table), so
  `core.store.tables.connect("jra")` exposes it as the view `weather`.
- The shipped Japan rule (`countries/japan/config/availability.yaml`) is the owner's answer on #89
  (2026-11-25): `kind: column` on `available_utc`, no fallback, no label columns. A row is in the
  view at t iff its `available_utc` <= t; its `obs_utc` alone never opens it (the publication lag
  matters), and a null `available_utc` never opens.
- `core.store.asof.read_asof(con, "weather", t, rules=load_availability("japan"))` returns every
  station's rows available by t, with every column of the table.
- `countries.japan.jma.weather.read_weather_asof(con, at_utc, *, venue, rules=None)` is the
  venue's read: the same view kept to the rows whose `station_id` is
  `jma.stations.station_for_venue(venue)` (another station's rows, the venue's `alternates`
  included, are absent), with the same columns. `rules` defaults to the shipped Japan rules. An
  unknown venue is a KeyError, as `station_for_venue`'s.

Every table is synthetic, written under tmp_path with the build's own schema; expected rows are
derived by brute force from the rows written, never from the code under test.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from horsetrack.core import paths
from horsetrack.core.store import tables
from horsetrack.core.store.asof import load_availability, read_asof
from horsetrack.countries.japan.jma import stations
from horsetrack.countries.japan.jma import weather as jma_weather

UTC = timezone.utc
US = timedelta(microseconds=1)
JRA_VENUES = ("SAP", "HAK", "FKS", "NII", "TOK", "NAK", "CKY", "KYO", "HSN", "KOK")
FOREIGN = "99999"  # a station no venue names
DAY = datetime(2026, 11, 28, tzinfo=UTC)
INGESTED = datetime(2026, 11, 30, 1, 2, 3, tzinfo=UTC)


@pytest.fixture
def data(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(d))
    return d


def _row(i: int, station: str, obs: datetime, available: datetime | None) -> dict:
    return {
        "jurisdiction": "jra",
        "station_id": station,
        "obs_utc": obs,
        "temp_c": 10.0 + 0.1 * i,
        "precip_mm": 0.5 * i,  # unique per row: identifies it in the view
        "wind_ms": None if i % 4 == 3 else 1.0 + i,
        "wind_dir_deg": 22.5 * (i % 16),
        "sunshine_h": None if i % 5 == 2 else 0.1 * (i % 11),
        "available_utc": available,
        "ingested_utc": INGESTED,
    }


def _write(rows: list[dict]) -> Path:
    path = paths.processed_dir("jra") / "weather.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=jma_weather.SCHEMA), path)
    return path


def _utc(value) -> datetime:
    return pd.Timestamp(value).tz_convert("UTC").to_pydatetime()


def _keys(frame: pd.DataFrame) -> set[tuple[str, datetime]]:
    return {(str(s), _utc(o)) for s, o in zip(frame["station_id"], frame["obs_utc"], strict=True)}


def _expected(rows: list[dict], t: datetime, station: str | None = None) -> set:
    return {
        (r["station_id"], r["obs_utc"])
        for r in rows
        if r["available_utc"] is not None
        and r["available_utc"] <= t
        and (station is None or r["station_id"] == station)
    }


def _read_weather_asof():
    """The venue read this ticket creates; looked up per call so the core-path test fails alone."""
    return jma_weather.read_weather_asof


def _station_map() -> dict[str, str]:
    """venue -> station id, read straight from stations.yaml (not through station_for_venue)."""
    text = Path(stations.__file__).with_name("stations.yaml").read_text(encoding="utf-8")
    return {str(v): str(e["station"]) for v, e in yaml.safe_load(text).items()}


# ---------------------------------------------------------------------------------------------
# DoD: weather reads at t through the as-of views, under the owner's rule (available_utc)
# ---------------------------------------------------------------------------------------------

# minutes from obs_utc to available_utc, varied per row so neither obs_utc nor obs_utc + a fixed
# lag can stand in for the column; None: a row never published
LAGS = [120, 90, 150, 0, 125, 60, None, 240, 120, 30, 119, 121]


def test_only_observations_available_by_t_are_returned(data):
    venue_stations = [stations.station_for_venue("TOK"), stations.station_for_venue("KYO")]
    station_ids = [*venue_stations, FOREIGN]
    rows = []
    for s, station in enumerate(station_ids):
        for h in range(6):
            i = 6 * s + h
            obs = DAY + timedelta(hours=h)
            lag = LAGS[i % len(LAGS)]
            rows.append(
                _row(i, station, obs, None if lag is None else obs + timedelta(minutes=lag))
            )
    assert any(r["available_utc"] is None for r in rows)
    _write(rows)
    rules = load_availability("japan")
    con = tables.connect("jra")
    try:
        opens = sorted({r["available_utc"] for r in rows if r["available_utc"] is not None})
        probes = [DAY - timedelta(days=1), DAY + timedelta(days=30)]
        probes += [*opens, *(a - US for a in opens)]
        by_key = {(r["station_id"], r["obs_utc"]): r for r in rows}
        for t in probes:
            view = read_asof(con, "weather", t, rules=rules)
            assert set(view.columns) == set(jma_weather.SCHEMA.names), t.isoformat()
            assert _keys(view) == _expected(rows, t), t.isoformat()
            assert len(view) == len(_expected(rows, t)), t.isoformat()  # no row twice
            for _, got in view.iterrows():  # the values pass through unchanged
                want = by_key[(str(got["station_id"]), _utc(got["obs_utc"]))]
                assert got["precip_mm"] == pytest.approx(want["precip_mm"])
                assert _utc(got["available_utc"]) == want["available_utc"]

        # the lag matters: observed before t but published after it is not in the view
        late = next(r for r in rows if r["available_utc"] is not None
                    and r["available_utc"] - r["obs_utc"] >= timedelta(minutes=120))  # fmt: skip
        key = (late["station_id"], late["obs_utc"])
        between = late["obs_utc"] + (late["available_utc"] - late["obs_utc"]) / 2
        assert key not in _keys(read_asof(con, "weather", between, rules=rules))
        assert key not in _keys(read_asof(con, "weather", late["available_utc"] - US, rules=rules))
        assert key in _keys(read_asof(con, "weather", late["available_utc"], rules=rules))
        # a lag of 0: open at its own observation time
        prompt = next(r for r in rows if r["available_utc"] == r["obs_utc"])
        assert (prompt["station_id"], prompt["obs_utc"]) in _keys(
            read_asof(con, "weather", prompt["obs_utc"], rules=rules)
        )
        # a row with no available_utc never opens
        never = next(r for r in rows if r["available_utc"] is None)
        assert (never["station_id"], never["obs_utc"]) not in _keys(
            read_asof(con, "weather", DAY + timedelta(days=3650), rules=rules)
        )
        # t in JST names the same instant
        t = opens[len(opens) // 2]
        jst = read_asof(con, "weather", t.astimezone(ZoneInfo("Asia/Tokyo")), rules=rules)
        assert _keys(jst) == _expected(rows, t)
    finally:
        con.close()


# ---------------------------------------------------------------------------------------------
# DoD: the venue mapping is tested (read_weather_asof(venue=V) reads station_for_venue(V))
# ---------------------------------------------------------------------------------------------


def test_each_venue_maps_to_its_station(data):
    mapping = _station_map()
    assert set(mapping) == set(JRA_VENUES)
    # known pairs, leading zeros kept
    assert stations.station_for_venue("TOK") == "1133"
    assert stations.station_for_venue("KYO") == "0598"
    assert stations.station_for_venue("SAP") == "47412"
    for venue in JRA_VENUES:
        assert stations.station_for_venue(venue) == mapping[venue], venue

    # every station of the file (alternates too) and one no venue names, each with its own lag
    # and its own hours, so each venue's rows at t differ
    every = [*stations.all_stations(), FOREIGN]
    assert {"47604", "47770"} <= set(every)  # NII's and HSN's alternates are in the table
    rows = []
    for s, station in enumerate(every):
        for h in range(2 + s % 4):
            i = 10 * s + h
            obs = DAY + timedelta(hours=h + s % 3)
            rows.append(_row(i, station, obs, obs + timedelta(minutes=60 + 7 * s + 13 * h)))
    _write(rows)
    read_weather_asof = _read_weather_asof()
    con = tables.connect("jra")
    try:
        opens = sorted({r["available_utc"] for r in rows})
        probes = [opens[0] - US, opens[len(opens) // 3], opens[2 * len(opens) // 3] - US]
        probes.append(DAY + timedelta(days=30))
        seen: dict[str, set] = {}
        for venue in JRA_VENUES:
            station = mapping[venue]
            for t in probes:
                view = read_weather_asof(con, t, venue=venue)
                assert set(view.columns) == set(jma_weather.SCHEMA.names), (venue, t)
                assert _keys(view) == _expected(rows, t, station), (venue, t.isoformat())
                assert len(view) == len(_expected(rows, t, station)), (venue, t.isoformat())
            seen[venue] = _keys(read_weather_asof(con, probes[-1], venue=venue))
            assert {s for s, _ in seen[venue]} == {station}, venue
        # no two venues read the same rows, and the alternates and the foreign station are read
        # by no venue
        read = {s for keys in seen.values() for s, _ in keys}
        assert read == set(mapping.values())
        assert not read & {"47604", "47770", FOREIGN}
        # an explicit rules argument is the same read
        rules = load_availability("japan")
        t = probes[1]
        assert _keys(read_weather_asof(con, t, venue="NII", rules=rules)) == _expected(
            rows, t, mapping["NII"]
        )
        with pytest.raises(KeyError):
            read_weather_asof(con, t, venue="XXX")
    finally:
        con.close()
