"""The weather blocks (#906): `wx_t180`, `wx_t60` and `wx_t0`, the venue's AMeDAS station at 180,
60 and 0 minutes before the post.

Each block takes, per runner, the latest observation of the venue's station
(`jma.stations.station_for_venue`) in `processed/jra/weather.parquet` with
`post_utc - k minutes - TOLERANCE <= obs_utc <= post_utc - k minutes` (the boundary counts). Its
columns are that row's `wx_t<k>_obs_utc`, `_temp_c`, `_precip_mm`, `_wind_ms`, `_wind_dir_deg` and
`_sunshine_h`, `wx_t<k>_avail_utc` (the row's own `available_utc`, normally obs_utc + 2 h) and
`has_wx_t<k>` (1 when a row was found, even if some of its values are null; 0 when the station has
none at or before the anchor and within TOLERANCE of it, the venue has no station or the race has
no post time, and then every other column is null). A null value of the row stays null.

TOLERANCE is 6 hours: an observation older than that before the anchor is not the race's weather.
Inside the table the ages never exceed 3.9 h; the limit matters past the end of the table (a race
after the file's last hour would otherwise read it, however old) and for a station outage. The rows
past it are counted (`wx_t<k>_no_observation_in_tolerance`, which also covers a station with no
row at all).

availability.yaml has no entry for the weather file, so the blocks declare `rule='avail'` and read
the time from the row. The file is read column-scoped, for the year's stations, up to the year's
last anchor, and from the year's first anchor minus TOLERANCE, so a January race still looks back
into December. The file is a build input of each block.
"""

from __future__ import annotations

import pandas as pd

from horsetrack.countries.japan.frame.spec import Block, Column, count, read_file
from horsetrack.countries.japan.jma.stations import station_for_venue

WEATHER = "processed/jra/weather.parquet"
ANCHORS = (180, 60, 0)  # minutes before the post
TOLERANCE = pd.Timedelta(hours=6)  # the oldest observation, before the anchor, a block takes
FIELDS = ("temp_c", "precip_mm", "wind_ms", "wind_dir_deg", "sunshine_h")
_READ = ["station_id", "obs_utc", *FIELDS, "available_utc"]
_UTC = "datetime64[us, UTC]"
_RULE = "avail: the observation's own available_utc (obs_utc + 2 h; no availability.yaml entry)"


def _station(venue: object) -> str | None:
    try:
        return station_for_venue(str(venue))
    except KeyError:
        return None


def build_weather(year: int, spine: pd.DataFrame, k: int) -> pd.DataFrame:
    """The `wx_t<k>` rows of `year`: the spine's keys and the venue station's latest observation
    at or before `post_utc - k minutes`, no older than TOLERANCE before it."""
    name = f"wx_t{k}"
    station = spine["venue"].map(_station).astype("object").reset_index(drop=True)
    post = pd.to_datetime(spine["post_utc"], utc=True).astype(_UTC).reset_index(drop=True)
    anchor = (post - pd.Timedelta(minutes=k)).astype(_UTC)
    usable = station.notna() & anchor.notna()
    count(f"{name}_no_station", int(station.isna().sum()))
    count(f"{name}_no_post_time", int(anchor.isna().sum()))

    out = pd.DataFrame(
        {
            **{key: spine[key].reset_index(drop=True) for key in ("race_id", "horse_id")},
            f"{name}_obs_utc": pd.Series(pd.NaT, index=station.index, dtype=_UTC),
            **{f"{name}_{f}": pd.Series(float("nan"), index=station.index) for f in FIELDS},
            f"{name}_avail_utc": pd.Series(pd.NaT, index=station.index, dtype=_UTC),
            f"has_{name}": pd.Series(0, index=station.index, dtype="int8"),
        }
    )
    if usable.any():
        table = read_file(
            WEATHER,
            columns=_READ,
            filters=[
                ("station_id", "in", sorted(set(station[usable]))),
                ("obs_utc", ">=", anchor[usable].min() - TOLERANCE),
                ("obs_utc", "<=", anchor[usable].max()),
            ],
        )
        obs = table.to_pandas()
        obs["station_id"] = obs["station_id"].astype(object)  # the merge key, as `station` is
        obs["obs_utc"] = obs["obs_utc"].astype(_UTC)
        obs["available_utc"] = obs["available_utc"].astype(_UTC)
        # one row per (station, obs_utc), the earliest published, so the choice is deterministic
        obs = obs.sort_values(["station_id", "obs_utc", "available_utc"], kind="stable")
        repeated = obs.duplicated(["station_id", "obs_utc"])
        count(f"{name}_repeated_observations", int(repeated.sum()))
        obs = obs.loc[~repeated].sort_values("obs_utc", kind="stable")
        asked = pd.DataFrame(
            {"station_id": station[usable], "at": anchor[usable], "row": station[usable].index}
        ).sort_values("at", kind="stable")
        picked = pd.merge_asof(
            asked,
            obs,
            left_on="at",
            right_on="obs_utc",
            by="station_id",
            direction="backward",
            allow_exact_matches=True,
            tolerance=TOLERANCE,
        )
        count(f"{name}_no_observation_in_tolerance", int(picked["obs_utc"].isna().sum()))
        picked = picked.loc[picked["obs_utc"].notna()].set_index("row")
        rows = picked.index
        out.loc[rows, f"{name}_obs_utc"] = picked["obs_utc"].astype(_UTC)
        for field in FIELDS:
            out.loc[rows, f"{name}_{field}"] = picked[field].astype("float64")
        out.loc[rows, f"{name}_avail_utc"] = picked["available_utc"].astype(_UTC)
        out.loc[rows, f"has_{name}"] = 1
    # a column set through .loc keeps its declared dtype; restate them so the file's types hold
    for col in (f"{name}_obs_utc", f"{name}_avail_utc"):
        out[col] = out[col].astype(_UTC)
    out[f"has_{name}"] = out[f"has_{name}"].astype("int8")
    return out


def _columns(k: int) -> list[Column]:
    name = f"wx_t{k}"
    anchor = f"the venue's station, latest observation at or before post_utc - {k} min"

    def column(col: str, kind: str, dtype: str, source: str, note: str = "") -> Column:
        return Column(col, kind, dtype, source, _RULE, note=note)

    return [
        Column("race_id", "key", "string", "jravan/runners.race_id", "spine key"),
        Column("horse_id", "key", "string", "jravan/runners.horse_id", "spine key"),
        column(f"{name}_obs_utc", "feature", "timestamp[us, UTC]", "jma/weather.obs_utc", anchor),
        *(
            column(f"{name}_{f}", "feature", "float64", f"jma/weather.{f}", "null if missing")
            for f in FIELDS
        ),
        column(
            f"{name}_avail_utc",
            "avail",
            "timestamp[us, UTC]",
            "jma/weather.available_utc",
            "that row's available_utc",
        ),
        column(
            f"has_{name}",
            "has",
            "int8",
            "jma/weather",
            "1 when an observation was found at or before the anchor, within 6 h of it, else 0",
        ),
    ]


def _block(k: int) -> Block:
    return Block(
        name=f"wx_t{k}",
        panel="runners",
        rule="avail",
        sources=("jma",),
        build=lambda year, spine, k=k: build_weather(year, spine, k),
        columns=lambda k=k: _columns(k),
    )


BLOCKS = tuple(_block(k) for k in ANCHORS)
