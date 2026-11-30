"""Ticket #906: the frame's weather blocks `wx_t180`, `wx_t60` and `wx_t0`.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds the blocks `wx_t180`, `wx_t60` and `wx_t0` (panel "runners",
  rule "avail", `first_year` 2003 or earlier: every year is built). Each is built from the
  venue's station (`jma.stations.station_for_venue`) in `<data dir>/processed/jra/weather.parquet`
  (columns jurisdiction, station_id, obs_utc, temp_c, precip_mm, wind_ms, wind_dir_deg,
  sunshine_h, available_utc, ingested_utc), the station's latest observation with
  `obs_utc <= post_utc - k minutes` (the boundary counts), no matter how old it is.
- Columns of block k, in this order after the keys: `wx_t<k>_obs_utc` (timestamp[us, UTC]),
  `wx_t<k>_temp_c`, `_precip_mm`, `_wind_ms`, `_wind_dir_deg`, `_sunshine_h` (float64),
  `wx_t<k>_avail_utc` (timestamp[us, UTC]; the chosen row's own `available_utc`, which is not
  always obs_utc + 2 h) and `has_wx_t<k>` (int8). Kinds: key, feature, avail, has.
- `has_wx_t<k>` is 1 when an observation was found, even if some of its values are null; 0 when
  the station has none at or before the anchor (the race is before its table, the station has no
  rows, or post_utc is null), and then every other wx_t<k> column is null. A null value of the
  chosen row stays null (never 0, never carried from an earlier hour); a real 0.0 stays 0.0.
- Rows are the spine's, in the spine's order. The weather file is a build input of each block
  (the record's `inputs` hold `processed/jra/weather.parquet`). Observations before the year's
  first day still count (a January 1 race looks back into December).

All data is synthetic and written under tmp_path. Expected values are worked out here from the
rows written, by flooring hours and comparing instants, never by calling the block.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year

# isort: split
# (its own block: the package this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.jma.stations import station_for_venue

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

STATIONS = (
    "0598",
    "0602",
    "0780",
    "1133",
    "1236",
    "1469",
    "1638",
    "47412",
    "47430",
    "47595",
    "47604",
    "47770",
)
VENUES = ("SAP", "HAK", "FKS", "NII", "TOK", "NAK", "CKY", "KYO", "HSN", "KOK")
ANCHORS = (180, 60, 0)
FIELDS = ("temp_c", "precip_mm", "wind_ms", "wind_dir_deg", "sunshine_h")
KEYS = ("race_id", "horse_id")
EPOCH = datetime(2014, 12, 1, tzinfo=timezone.utc)
STAMP = pa.timestamp("us", tz="UTC")
WEATHER_SCHEMA = pa.schema(
    [
        ("jurisdiction", pa.string()),
        ("station_id", pa.string()),
        ("obs_utc", STAMP),
        ("temp_c", pa.float64()),
        ("precip_mm", pa.float64()),
        ("wind_ms", pa.float64()),
        ("wind_dir_deg", pa.float64()),
        ("sunshine_h", pa.float64()),
        ("available_utc", STAMP),
        ("ingested_utc", STAMP),
    ]
)


def block_name(k: int) -> str:
    return f"wx_t{k}"


def wx_columns(k: int) -> list[str]:
    return [
        f"wx_t{k}_obs_utc",
        *(f"wx_t{k}_{field}" for field in FIELDS),
        f"wx_t{k}_avail_utc",
        f"has_wx_t{k}",
    ]


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    return root


# ---------------------------------------------------------------------------------------------
# Synthetic weather.parquet, worked out here
# ---------------------------------------------------------------------------------------------


def at(text: str) -> datetime:
    return fs.utc(text)


def values(station: str, obs: datetime) -> dict[str, float]:
    """A value per field that differs by station and by minute, exact in binary."""
    base = STATIONS.index(station) * 10_000_000 + int((obs - EPOCH).total_seconds() // 60)
    return {
        "temp_c": float(base),
        "precip_mm": base + 0.25,
        "wind_ms": base + 0.5,
        "wind_dir_deg": float((base * 7) % 360),
        "sunshine_h": base + 0.75,
    }


def avail_of(obs: datetime) -> datetime:
    """The row's available_utc: obs + 2 h plus a varying delay, so obs + 2 h is not the answer."""
    return obs + timedelta(hours=2, minutes=17 * (int(obs.timestamp() // 3600) % 4))


def obs_row(station: str, obs: datetime, **override) -> dict:
    row = {
        "jurisdiction": "jra",
        "station_id": station,
        "obs_utc": obs,
        **values(station, obs),
        "available_utc": avail_of(obs),
        "ingested_utc": avail_of(obs) + timedelta(minutes=1),
    }
    row.update(override)
    return row


def hourly(stations: tuple[str, ...], first: datetime, last: datetime, skip=()) -> list[dict]:
    rows = []
    moment = first
    while moment <= last:
        if moment not in skip:
            rows += [obs_row(s, moment) for s in stations]
        moment += timedelta(hours=1)
    return rows


def write_weather(data: Path, rows: list[dict], omit: tuple[str, ...] = ()) -> Path:
    """The rows newest first (so file order is no help), without the columns in `omit`."""
    schema = pa.schema([f for f in WEATHER_SCHEMA if f.name not in omit])
    ordered = sorted(rows, key=lambda r: (r["obs_utc"], r["station_id"]), reverse=True)
    table = pa.Table.from_pylist(
        [{k: v for k, v in r.items() if k not in omit} for r in ordered], schema=schema
    )
    path = data / "processed" / "jra" / "weather.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="none")
    return path


def make_races(specs: list[tuple[str, str]]) -> tuple[list[Race], list[Runner]]:
    """`specs`: (race_id, post "H:MM" or None); two runners per race."""
    races = [Race(race_id, post) for race_id, post in specs]
    runners = [
        Runner(race.race_id, f"20{n:03d}0000{j}", j) for n, race in enumerate(races) for j in (1, 2)
    ]
    return races, runners


# ---------------------------------------------------------------------------------------------
# Reading the blocks back
# ---------------------------------------------------------------------------------------------


def frame_root(data: Path) -> Path:
    return data / "processed" / "japan" / "frame"


def block_file(data: Path, block: str, year: int) -> Path:
    return frame_root(data) / "runners" / block / f"{year}.parquet"


def norm(value):
    return None if isinstance(value, float) and math.isnan(value) else value


class Built:
    """The three blocks' rows of a year: `race(race_id)` gives {k: {column: value}}, after
    checking every runner of the race carries the same weather."""

    def __init__(self, data: Path, year: int) -> None:
        self.data, self.year = data, year
        self.rows = {
            k: fs.plain_rows(pq.read_table(block_file(data, block_name(k), year))) for k in ANCHORS
        }

    def race(self, race_id: str) -> dict[int, dict]:
        out = {}
        for k in ANCHORS:
            picked = [
                {c: norm(r[c]) for c in wx_columns(k)}
                for r in self.rows[k]
                if r["race_id"] == race_id
            ]
            assert picked, f"{block_name(k)} has no row of {race_id}"
            assert all(p == picked[0] for p in picked), f"{race_id}: runners differ in {k}"
            out[k] = picked[0]
        return out


def build(
    data: Path,
    specs: list[tuple[str, str]],
    weather: list[dict],
    *,
    year: int = 2015,
    omit: tuple[str, ...] = (),
) -> Built:
    races, runners = make_races(specs)
    fs.write_store(data, races, runners)
    write_weather(data, weather, omit)
    assert set(map(block_name, ANCHORS)) <= set(frame_blocks.registry()), "no wx blocks declared"
    build_year(year, blocks=[block_name(k) for k in ANCHORS])
    return Built(data, year)


def found(k: int, station: str, obs: datetime, avail: datetime | None = None, **over) -> dict:
    """The columns of block k when the chosen row is `station`'s row at `obs`."""
    vals = {**values(station, obs), **over}
    return {
        f"wx_t{k}_obs_utc": obs,
        **{f"wx_t{k}_{field}": vals[field] for field in FIELDS},
        f"wx_t{k}_avail_utc": avail if avail is not None else avail_of(obs),
        f"has_wx_t{k}": 1,
    }


def nothing(k: int) -> dict:
    return {**dict.fromkeys(wx_columns(k)), f"has_wx_t{k}": 0}


def floor_hour(moment: datetime) -> datetime:
    return moment.replace(minute=0, second=0, microsecond=0)


# ---------------------------------------------------------------------------------------------
# DoD: each anchor takes the latest observation at or before it
# ---------------------------------------------------------------------------------------------


def test_the_latest_observation_at_or_before_each_anchor(data: Path) -> None:
    # The ticket's example: TOK:11 posts at 15:40 JST = 06:40Z; hourly observations 03:00Z-07:00Z.
    race_id = "jra:2015-03-14:TOK:11"
    weather = hourly(STATIONS, at("2015-03-14T03:00:00Z"), at("2015-03-14T07:00:00Z"))

    built = build(data, [(race_id, "15:40")], weather)

    station = station_for_venue("TOK")
    got = built.race(race_id)
    assert got[180] == found(180, station, at("2015-03-14T03:00:00Z"))
    assert got[60] == found(60, station, at("2015-03-14T05:00:00Z"))
    assert got[0] == found(0, station, at("2015-03-14T06:00:00Z"))
    # the 07:00Z observation is after the post: no block takes it
    assert all(got[k][f"wx_t{k}_obs_utc"] != at("2015-03-14T07:00:00Z") for k in ANCHORS)

    # the blocks hold the spine's rows in the spine's order
    spine = fs.plain_rows(pq.read_table(block_file(data, "spine", 2015)))
    for k in ANCHORS:
        keys = [(r["race_id"], r["horse_id"]) for r in built.rows[k]]
        assert keys == [(r["race_id"], r["horse_id"]) for r in spine]
        assert list(pq.read_schema(block_file(data, block_name(k), 2015)).names)[:2] == list(KEYS)


def test_every_venue_and_post_time_takes_its_own_stations_hour(data: Path) -> None:
    stations_used = {station_for_venue(v) for v in VENUES}
    assert len(stations_used) > 1
    specs, posts = [], {}
    for i, venue in enumerate(VENUES):
        for number, post in (
            (1, f"{9 + i % 3}:{13 * i % 60:02d}"),
            (2, f"{13 + i % 3}:{(29 * i + 5) % 60:02d}"),
        ):
            race_id = f"jra:2015-03-14:{venue}:{number}"
            specs.append((race_id, post))
            posts[race_id] = fs.post_utc_of(fs.day_of(race_id), post)
    weather = hourly(STATIONS, at("2015-03-13T12:00:00Z"), at("2015-03-14T12:00:00Z"))

    built = build(data, specs, weather)

    for race_id, post in posts.items():
        station = station_for_venue(fs.venue_of(race_id))
        got = built.race(race_id)
        for k in ANCHORS:
            # observations are hourly, so the latest one at or before the anchor is its hour
            obs = floor_hour(post - timedelta(minutes=k))
            assert got[k] == found(k, station, obs), (race_id, k)


@pytest.mark.parametrize(
    "exact", [True, False], ids=["observation-on-the-anchor", "off-by-a-minute"]
)
def test_the_anchor_itself_counts_but_the_next_minute_does_not(data: Path, exact: bool) -> None:
    # post 06:40Z; anchors 03:40Z, 05:40Z and 06:40Z
    race_id = "jra:2015-03-14:TOK:11"
    minutes = ("39", "40", "41") if exact else ("39", "41")
    weather = [
        obs_row(s, at(f"2015-03-14T{hour}:{minute}:00Z"))
        for s in STATIONS
        for hour in ("03", "05", "06")
        for minute in minutes
    ]

    built = build(data, [(race_id, "15:40")], weather)

    station = station_for_venue("TOK")
    got = built.race(race_id)
    wanted = "40" if exact else "39"
    for k, hour in ((180, "03"), (60, "05"), (0, "06")):
        assert got[k] == found(k, station, at(f"2015-03-14T{hour}:{wanted}:00Z")), k


def test_a_missing_hour_falls_back_to_the_latest_earlier_observation(data: Path) -> None:
    race_id = "jra:2015-03-14:KYO:11"
    weather = hourly(
        STATIONS,
        at("2015-03-14T01:00:00Z"),
        at("2015-03-14T07:00:00Z"),
        skip={at("2015-03-14T05:00:00Z")},
    )

    built = build(data, [(race_id, "15:40")], weather)

    station = station_for_venue("KYO")
    got = built.race(race_id)
    assert got[180] == found(180, station, at("2015-03-14T03:00:00Z"))
    assert got[60] == found(60, station, at("2015-03-14T04:00:00Z"))  # 05:00Z is missing
    assert got[0] == found(0, station, at("2015-03-14T06:00:00Z"))


def test_a_january_race_looks_back_into_the_previous_year(data: Path) -> None:
    # 2015-01-01 08:50 JST = 2014-12-31 23:50Z
    specs = [("jra:2015-01-01:NAK:01", "8:50"), ("jra:2015-01-01:NAK:02", "9:20")]
    weather = hourly(STATIONS, at("2014-12-31T12:00:00Z"), at("2015-01-01T06:00:00Z"))

    built = build(data, specs, weather)

    station = station_for_venue("NAK")
    first = built.race("jra:2015-01-01:NAK:01")
    assert first[180] == found(180, station, at("2014-12-31T20:00:00Z"))
    assert first[60] == found(60, station, at("2014-12-31T22:00:00Z"))
    assert first[0] == found(0, station, at("2014-12-31T23:00:00Z"))
    second = built.race("jra:2015-01-01:NAK:02")  # 00:20Z
    assert second[180] == found(180, station, at("2014-12-31T21:00:00Z"))
    assert second[60] == found(60, station, at("2014-12-31T23:00:00Z"))
    assert second[0] == found(0, station, at("2015-01-01T00:00:00Z"))


# ---------------------------------------------------------------------------------------------
# DoD: each anchor carries that row's avail
# ---------------------------------------------------------------------------------------------


def test_avail_is_the_observations_available_utc(data: Path) -> None:
    race_id = "jra:2015-03-14:TOK:11"
    other = "jra:2015-03-14:HAK:09"  # 13:25 JST = 04:25Z
    weather = hourly(STATIONS, at("2015-03-14T00:00:00Z"), at("2015-03-14T08:00:00Z"))
    # one row published a day late, one with a given avail that is nobody's obs + 2 h
    late = {(station_for_venue("TOK"), at("2015-03-14T05:00:00Z")): at("2015-03-15T09:30:00Z")}
    for row in weather:
        row["available_utc"] = late.get((row["station_id"], row["obs_utc"]), row["available_utc"])

    built = build(data, [(race_id, "15:40"), (other, "13:25")], weather)

    hak = station_for_venue("HAK")
    got = built.race(race_id)
    assert got[60]["wx_t60_obs_utc"] == at("2015-03-14T05:00:00Z")
    assert got[60]["wx_t60_avail_utc"] == at("2015-03-15T09:30:00Z")  # the row's own, a day late
    assert got[180]["wx_t180_avail_utc"] == avail_of(at("2015-03-14T03:00:00Z"))
    assert got[0]["wx_t0_avail_utc"] == avail_of(at("2015-03-14T06:00:00Z"))
    # the delays differ by row, so no fixed offset from obs_utc fits all three
    delays = {got[k][f"wx_t{k}_avail_utc"] - got[k][f"wx_t{k}_obs_utc"] for k in ANCHORS}
    assert len(delays) == 3
    other_rows = built.race(other)
    for k in ANCHORS:
        obs = floor_hour(at("2015-03-14T04:25:00Z") - timedelta(minutes=k))
        assert other_rows[k] == found(k, hak, obs)

    # the columns are timestamps in UTC
    for k in ANCHORS:
        schema = pq.read_schema(block_file(data, block_name(k), 2015))
        assert schema.field(f"wx_t{k}_avail_utc").type == STAMP
        assert schema.field(f"wx_t{k}_obs_utc").type == STAMP


# ---------------------------------------------------------------------------------------------
# DoD: has_ flags, before the table, without a station, without a post time
# ---------------------------------------------------------------------------------------------


def test_races_before_the_table_have_has_zero(data: Path) -> None:
    # every station's first observation is 05:00Z on 2015-03-14 (14:00 JST)
    weather = hourly(STATIONS, at("2015-03-14T05:00:00Z"), at("2015-03-14T07:00:00Z"))
    specs = [
        ("jra:2015-03-14:TOK:01", "15:40"),  # 06:40Z: t180 before the table, t60 and t0 not
        ("jra:2015-03-14:TOK:02", "14:00"),  # 05:00Z: t0 is the first observation, exactly
        ("jra:2015-03-14:TOK:03", "13:59"),  # 04:59Z: even t0 is a minute early
        ("jra:2015-03-14:TOK:04", "17:00"),  # 08:00Z: all three found, 07:00Z is the latest
        ("jra:2015-03-14:TOK:05", None),  # no post time
        ("jra:2015-03-07:TOK:06", "12:00"),  # a week before the table
        ("jra:2015-03-14:HAK:07", "15:40"),  # another venue, same clock
    ]
    built = build(data, specs, weather)

    tok = station_for_venue("TOK")
    first, seven = at("2015-03-14T05:00:00Z"), at("2015-03-14T07:00:00Z")
    expected = {
        "jra:2015-03-14:TOK:01": {
            180: nothing(180),
            60: found(60, tok, first),
            0: found(0, tok, at("2015-03-14T06:00:00Z")),
        },
        "jra:2015-03-14:TOK:02": {180: nothing(180), 60: nothing(60), 0: found(0, tok, first)},
        "jra:2015-03-14:TOK:03": {k: nothing(k) for k in ANCHORS},
        "jra:2015-03-14:TOK:04": {
            180: found(180, tok, first),
            60: found(60, tok, seven),
            0: found(0, tok, seven),
        },
        "jra:2015-03-14:TOK:05": {k: nothing(k) for k in ANCHORS},
        "jra:2015-03-07:TOK:06": {k: nothing(k) for k in ANCHORS},
    }
    for race_id, want in expected.items():
        assert built.race(race_id) == want, race_id
    hak = station_for_venue("HAK")
    assert built.race("jra:2015-03-14:HAK:07")[180] == nothing(180)
    assert built.race("jra:2015-03-14:HAK:07")[60] == found(60, hak, first)

    for k in ANCHORS:
        schema = pq.read_schema(block_file(data, block_name(k), 2015))
        assert schema.field(f"has_wx_t{k}").type == pa.int8()


def test_a_year_before_the_table_is_built_with_has_zero(data: Path) -> None:
    weather = hourly(STATIONS, at("2015-03-14T00:00:00Z"), at("2015-03-14T12:00:00Z"))
    built = build(
        data,
        [("jra:2005-03-12:TOK:11", "15:40"), ("jra:2005-03-12:KYO:03", "10:15")],
        weather,
        year=2005,
    )

    registry = frame_blocks.registry()
    for k in ANCHORS:
        assert registry[block_name(k)].first_year <= 2003
        assert len(built.rows[k]) == 4
        path = block_file(data, block_name(k), 2005)
        schema = pq.read_schema(path)
        assert schema.field(f"has_wx_t{k}").type == pa.int8()
        assert schema.field(f"wx_t{k}_obs_utc").type == STAMP
        assert schema.field(f"wx_t{k}_avail_utc").type == STAMP
        for field in FIELDS:
            assert pa.types.is_floating(schema.field(f"wx_t{k}_{field}").type), (k, field)
    for race_id in ("jra:2005-03-12:TOK:11", "jra:2005-03-12:KYO:03"):
        assert built.race(race_id) == {k: nothing(k) for k in ANCHORS}


def test_a_venue_whose_station_has_no_rows_gets_has_zero(data: Path) -> None:
    missing = station_for_venue("KOK")
    kept = tuple(s for s in STATIONS if s != missing)
    weather = hourly(kept, at("2015-03-14T01:00:00Z"), at("2015-03-14T09:00:00Z"))
    specs = [(f"jra:2015-03-14:{venue}:11", "15:40") for venue in VENUES]

    built = build(data, specs, weather)

    posted = at("2015-03-14T06:40:00Z")
    sharing = [v for v in VENUES if station_for_venue(v) == missing]
    assert "KOK" in sharing and len(sharing) < len(VENUES)
    for venue in VENUES:
        got = built.race(f"jra:2015-03-14:{venue}:11")
        if venue in sharing:
            assert got == {k: nothing(k) for k in ANCHORS}, venue
        else:
            station = station_for_venue(venue)
            for k in ANCHORS:
                assert got[k] == found(k, station, floor_hour(posted - timedelta(minutes=k)))


# ---------------------------------------------------------------------------------------------
# DoD: missing values stay null
# ---------------------------------------------------------------------------------------------


def test_missing_values_stay_null(data: Path) -> None:
    race_id = "jra:2015-03-14:TOK:11"
    tok = station_for_venue("TOK")
    weather = hourly(STATIONS, at("2015-03-14T02:00:00Z"), at("2015-03-14T07:00:00Z"))
    holes = {
        at("2015-03-14T03:00:00Z"): {"wind_dir_deg": None, "sunshine_h": None},
        at("2015-03-14T05:00:00Z"): {"temp_c": None, "precip_mm": 0.0, "wind_dir_deg": 0.0},
        at("2015-03-14T06:00:00Z"): dict.fromkeys(FIELDS),
    }
    for row in weather:
        if row["station_id"] == tok:
            row.update(holes.get(row["obs_utc"], {}))

    built = build(data, [(race_id, "15:40")], weather)

    got = built.race(race_id)
    three, five, six = (at(f"2015-03-14T0{h}:00:00Z") for h in (3, 5, 6))
    # 03:00Z: two values missing, the rest present
    assert got[180] == found(180, tok, three, wind_dir_deg=None, sunshine_h=None)
    # 05:00Z: temperature missing (04:00Z had one: nothing is carried), real zeros stay zeros
    assert got[60] == found(60, tok, five, temp_c=None, precip_mm=0.0, wind_dir_deg=0.0)
    assert got[60]["wx_t60_precip_mm"] == 0.0 and got[60]["wx_t60_precip_mm"] is not None
    # 06:00Z: every value missing; the row was found, so has_ is 1 with its obs and avail
    assert got[0] == found(0, tok, six, **dict.fromkeys(FIELDS))
    assert got[0]["has_wx_t0"] == 1
    assert got[0]["wx_t0_obs_utc"] == six and got[0]["wx_t0_avail_utc"] == avail_of(six)
    for field in FIELDS:
        assert got[0][f"wx_t0_{field}"] is None, field


def test_the_block_reads_only_the_columns_it_needs(data: Path) -> None:
    race_id = "jra:2015-03-14:TOK:11"
    weather = hourly(STATIONS, at("2015-03-14T03:00:00Z"), at("2015-03-14T07:00:00Z"))

    built = build(data, [(race_id, "15:40")], weather, omit=("jurisdiction", "ingested_utc"))

    station = station_for_venue("TOK")
    got = built.race(race_id)
    assert got[60] == found(60, station, at("2015-03-14T05:00:00Z"))


def test_the_weather_file_is_an_input_of_each_block(data: Path) -> None:
    race_id = "jra:2015-03-14:TOK:11"
    weather = hourly(STATIONS, at("2015-03-14T03:00:00Z"), at("2015-03-14T07:00:00Z"))
    build(data, [(race_id, "15:40")], weather)
    source = data / "processed" / "jra" / "weather.parquet"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    for k in ANCHORS:
        record = fs.read_json(frame_root(data) / "_build" / f"{block_name(k)}-2015.json")
        assert record["rows"] == 2
        entry = record["inputs"]["processed/jra/weather.parquet"]
        assert entry == {"sha256": digest, "of": "file"}, k

    # the same inputs give the same bytes
    first = {k: block_file(data, block_name(k), 2015).read_bytes() for k in ANCHORS}
    build_year(2015, blocks=[block_name(k) for k in ANCHORS])
    assert first == {k: block_file(data, block_name(k), 2015).read_bytes() for k in ANCHORS}


# ---------------------------------------------------------------------------------------------
# DoD: the blocks' own dictionary
# ---------------------------------------------------------------------------------------------

DTYPES = {
    "string": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
    "float64": pa.types.is_float64,
    "double": pa.types.is_float64,
    "int8": lambda t: t == pa.int8(),
    "timestamp[us, UTC]": lambda t: t == STAMP,
}


def test_describe_covers_every_built_column(data: Path) -> None:
    registry = frame_blocks.registry()  # raises on a block or column declared twice
    assert set(map(block_name, ANCHORS)) <= set(registry)
    race_id = "jra:2015-03-14:TOK:11"
    weather = hourly(STATIONS, at("2015-03-14T03:00:00Z"), at("2015-03-14T07:00:00Z"))
    build(data, [(race_id, "15:40")], weather)

    for k in ANCHORS:
        block = registry[block_name(k)]
        assert block.panel == "runners" and block.rule == "avail"
        assert block.first_year <= 2003
        assert tuple(block.key) == KEYS
        assert block.sources, "a block names its sources"
        declared = block.columns()
        assert [c.name for c in declared] == [*KEYS, *wx_columns(k)]
        kinds = {c.name: c.kind for c in declared}
        assert kinds[KEYS[0]] == kinds[KEYS[1]] == "key"
        assert kinds[f"wx_t{k}_avail_utc"] == "avail"
        assert kinds[f"has_wx_t{k}"] == "has"
        assert {kinds[f"wx_t{k}_{f}"] for f in ("obs_utc", *FIELDS)} == {"feature"}
        for column in declared:
            assert column.source.strip(), (block.name, column.name, "no source")
            assert column.rule.strip(), (block.name, column.name, "no rule")
            assert column.dtype in DTYPES, (block.name, column.name, column.dtype)

        schema = pq.read_schema(block_file(data, block.name, 2015))
        assert schema.names == [c.name for c in declared]
        for column in declared:
            assert DTYPES[column.dtype](schema.field(column.name).type), (
                block.name,
                column.name,
                column.dtype,
                schema.field(column.name).type,
            )
        by_name = {c.name: c.dtype for c in declared}
        assert by_name[f"has_wx_t{k}"] == "int8"
        assert by_name[f"wx_t{k}_obs_utc"] == by_name[f"wx_t{k}_avail_utc"] == "timestamp[us, UTC]"
        assert {by_name[f"wx_t{k}_{f}"] for f in FIELDS} <= {"float64", "double"}
