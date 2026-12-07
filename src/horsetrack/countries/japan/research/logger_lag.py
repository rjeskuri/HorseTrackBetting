"""The logger's board lag by official stamp, the carrier identity check and coverage (#1257).

#791 (`research/board_lag.py`) paired JRA-VAN boards with logged captures by their WIN prices, so
two boards with identical prices paired wrongly (negative delays). Here a board is keyed by its
official stamp and never by its prices:

- `logged_boards`: a logged board is one (race_id, pool, stamp_utc), `stamp_utc` the page clock
  (`source_update_utc`) floored to the minute; a capture without one (the final board, 最終オッズ)
  is no board and `__pool__` rows never make or price one. Its `first_fetch_utc` is the earliest
  fetch among its captures (teamnave/parity.py's definition, `_fetched_frame`: `fetched_utc`, else
  `snapshot_utc`), `delay_s` that less the stamp. Price equality validates a stamp and never
  establishes one: a stamp whose captures price a combination differently is kept, "quarantined"
  with the reason "conflicting_captures", and enters no statistic.
- `lag_summary`: #791's statistic on the ok WIN boards (the numpy-linear 0.75 quantile of the
  delays of the boards stamped at T-6 or earlier, rounded up to a multiple of 15 s; the post-close
  rule), and the same per pool where the pool has a counted board. `write_lag_file` writes
  `$HORSETRACK_DATA_DIR/reports/logger-board-lag.json`, which `board.snapshot.load_board_lag`
  prefers over #791's file.
- `carrier_identity`: JRA-VAN and Team-Nave boards against the logged ones by (race, pool, stamp):
  "agree", "conflict" with its causes (membership, odds, odds_hi, scratch, unpriced),
  "carrier_only" (a board the logger never fetched: coverage, never a delay) or "logged_only".
  Ordered pools (FORECAST, TIERCE) compare combinations in order, the others sorted.
- `outages`: per venue and day, the gaps between the logger's fetches longer than OUTAGE_GAP_S in
  the racing window, reported apart from the delay.

The family `japan-logger-lag-v1` is frozen with `family_spec()` before any file is read
(`horsetrack japan logger-lag freeze`); `run` refuses otherwise. A holdout day is dropped on its
name before any of its files is opened. Every run after the freeze is one registry record, failed
runs included. D21: the identity check reads JRA-VAN and Team-Nave, so the report, the lag file
and the identity file go through `write_report`, which refuses the repository.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Any, NamedTuple, NoReturn

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _canonical,
    _record_data,
    _sha256,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.availability import LAG_BANDS, lag_band
from horsetrack.countries.japan.board.snapshot import (
    LOGGER_LAG_FILE,
    SCRATCH_TEXTS,
    post_times_for,
)
from horsetrack.countries.japan.research.board_lag import (
    COUNTED_FROM_MIN,
    POST_CLOSE_FLOOR_MIN,
    QUANTILE,
    ROUND_TO_S,
    _frame_hash,
    _parse_day,
)
from horsetrack.countries.japan.teamnave import parity

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 1300, "P1300"
# #1300: the statistic gained the bands, so the family is v2 (v1, #1257's, stays in the record)
FAMILY_ID = "japan-logger-lag-v2"
VARIANT = "first-fetch-by-stamp-q75-ceil15-by-band"
LAG_FILE_VERSION = 2
MIN_BAND_BOARDS = 10  # a pool's band with fewer ok boards is thin: it takes the next band out's lag
POOL_FALLBACK = "pool"  # the outermost band, thin: the pool's #1257 lag (boards at T-6 or earlier)
SOURCES = ("jra", "jravan", "teamnave")
CARRIERS = ("jravan", "teamnave")
FOLD_SCHEME = "in-sample:development-days"
DEVELOPMENT = "development"
FIRST_DAY = date(2026, 11, 28)  # the first logged day with fetch times
WIN = "WIN"
LAG_FILE = LOGGER_LAG_FILE
IDENTITY_FILE = "logger-carrier-identity.json"
LAG_KEYS = ("version", "lag_s", "post_close_min", "statistic", "band_statistic", "bands", "pools",
            "days", "n_races", "development_only", "caveat", "family_id", "run_id")  # fmt: skip
SMALL_SAMPLE = (
    "development days only (holdout days never opened, owner decision 2026-12-07 on #1300): a "
    "small sample, to be refreshed as new race days are logged"
)
ORDERED = ("FORECAST", "TIERCE")
CAUSES = ("membership", "odds", "odds_hi", "scratch", "unpriced")
STATUSES = ("agree", "conflict", "carrier_only", "logged_only")
DECIMALS = 6
CONFLICTING = "conflicting_captures"
OUTAGE_GAP_S = 300  # logger.yaml's coarsest cadence: every race at least every 5 minutes
OUTAGE_FROM_MIN = 20  # the window opens at the venue's first post - 20 min (every pool each minute)
BOARD_COLUMNS = ("race_id", "pool", "stamp_utc", "first_fetch_utc", "delay_s", "status", "reason")
IDENTITY_COLUMNS = ("source", "race_id", "pool", "stamp_utc", "status", "causes", "delay_s")
LOG_KEYS = ("race_id", "pool", "combination", "odds", "odds_hi", "status_raw", "snapshot_utc",
            "fetched_utc", "source_update_utc")  # fmt: skip
JRAVAN_COLUMNS = ["race_id", "pool", "combination", "snapshot_utc", "odds", "odds_hi", "status_raw"]
_KEY = ["race_id", "pool", "stamp"]
STAMPED_COLUMNS = [*_KEY, "combination", "odds", "odds_hi", "fetched", "scratched"]
_CHUNK_ROWS = 200_000  # venue-log rows made into a frame at a time while a day is read
_VENUE_LOG = re.compile(r"([A-Z]{3})\.jsonl\.gz")
_DAY_DIR = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class FamilyNotFrozen(RuntimeError):
    """The family is not frozen with `family_spec()`: nothing was read or written."""


class NoLoggedBoard(RuntimeError):
    """No logged board (or no ok WIN board to measure) on the run's days."""


# --------------------------------------------------------------------------- the spec


def family_spec() -> dict[str, Any]:
    """The plain-JSON spec the family is frozen with (static: it reads nothing)."""
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": (
            "how long after its official stamp a JRA board is first fetched by our logger, per "
            "pool; whether JRA-VAN and Team-Nave carry the same boards as the logger; and where "
            "the logger missed boards or stopped fetching"
        ),
        "days": (
            f"every logged development day from {FIRST_DAY.isoformat()} (the first with fetch "
            "times), a folder of odds_snapshots/jra/, or the --day days among them; a holdout day "
            "(is_holdout_day on the folder name) is skipped before any of its files is opened"
        ),
        "board": (
            "one (race_id, pool, stamp_utc) of the logged combination rows (no __pool__ row), "
            "stamp_utc the row's source_update_utc floored to the minute; a capture without one "
            "(the final board) is no board; boards are never keyed or merged by price"
        ),
        "first_fetch": (
            "the earliest fetch time among the board's captures: fetched_utc, else snapshot_utc "
            "(teamnave/parity.py _fetched_frame); delay = first fetch - stamp_utc, seconds"
        ),
        "quarantine": (
            "a board two of whose captures price a combination differently (odds, odds_hi or "
            f"scratch, to {DECIMALS} decimals) is quarantined ({CONFLICTING}): kept and reported, "
            "in no statistic"
        ),
        "post_times": "board.snapshot.post_times_for (the venue sidecar, else the stored card)",
        "statistic": {
            "quantile": QUANTILE,
            "method": "numpy percentile, method linear",
            "boards": f"ok WIN boards with minutes to post >= {COUNTED_FROM_MIN}",
            "rounding": f"rounded up to a multiple of {ROUND_TO_S} s",
            "per_pool": "the same rules on each pool's ok boards, where the pool has one counted",
        },
        "bands": {
            "ticket": 1300,
            "bands": list(LAG_BANDS),
            "band_of_board": (
                "board.availability.lag_band of the minutes from its stamp to its post: > 20 "
                "pre_t20, (6, 20] t20_t6, (2, 6] t6_t2, <= 2 t2_close (after the post included); "
                "a board without a post time is in no band"
            ),
            "boards": (
                "each pool with a counted board: its ok boards of the band, those first fetched "
                "after the post included (counted apart as n_after_post); quarantined boards in "
                "no band"
            ),
            "quantiles": "p50, p75, p95 (numpy percentile, method linear) and the max of delays",
            "lag": f"the band's p75 rounded up to a multiple of {ROUND_TO_S} s",
            "thin": (
                f"a band with fewer than {MIN_BAND_BOARDS} ok boards takes the lag of the nearest "
                "band further out that is not thin (fallback names it); with none, the pool's "
                f"single lag above (fallback '{POOL_FALLBACK}')"
            ),
            "sample": SMALL_SAMPLE,
        },
        "post_close_rule": (
            f"post_close_min is the smallest whole minute m >= {POST_CLOSE_FLOOR_MIN} such that "
            "no ok board stamped m or more minutes before its post was first fetched after it"
        ),
        "identity": {
            "carriers": (
                "JRA-VAN processed/jravan/odds_timeseries/<day>.parquet (stamp snapshot_utc, "
                "'****'/'----' a scratch) and Team-Nave teamnave_odds (stamp stamp_utc, kind "
                "mapped by teamnave.parity.POOLS, scratched), development rows only"
            ),
            "pairing": (
                "by (race_id, pool, stamp floored to the minute), never by price, on the logged "
                "races the carrier carries and the pools it carries that day; the logged board's "
                "prices are its first capture's"
            ),
            "combinations": f"ordered in {list(ORDERED)}, sorted legs otherwise",
            "statuses": list(STATUSES),
            "causes": {
                "membership": "a combination on one side only",
                "odds": "priced on both sides at different odds",
                "odds_hi": "a range end differs",
                "scratch": "scratched on one side only",
                "unpriced": "priced on one side, unpriced and not scratched on the other",
            },
        },
        "coverage": (
            "missed boards are the carrier_only boards; an outage is a gap longer than "
            f"{OUTAGE_GAP_S} s between the logger's fetches of a venue (any pool) in the window "
            f"from its first post - {OUTAGE_FROM_MIN} min to its last post; both reported apart "
            "from the delay"
        ),
        "outputs": (
            f"the private report, reports/logger-board-lag.json (version {LAG_FILE_VERSION}: "
            f"{', '.join(LAG_KEYS[1:])}) and reports/logger-carrier-identity.json "
            "under $HORSETRACK_DATA_DIR through write_report; one registry record per run, failed "
            "runs included; nothing in the repository (D21)"
        ),
        "caveat": "an upper bound, no finer than the logger's cadence",
    }


def spec_hash() -> str:
    return _spec_hash(family_spec())


def _check_frozen(registry: Registry) -> None:
    if registry.frozen_spec_hash(FAMILY_ID) != spec_hash():
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan logger-lag freeze` "
            "first; nothing was read"
        )


# --------------------------------------------------------------------------- logged boards

_utc = parity._utc


def _stamped_rows(logged: pd.DataFrame) -> pd.DataFrame:
    """The logged combination rows with a page clock: parity's `_fetched_frame` (`stamp`,
    `fetched`) with the stamp floored to the minute and `scratched`."""
    pools = logged["pool"].dropna().unique().tolist()
    frame = parity._fetched_frame(logged, pools)
    status = frame["status_raw"] if "status_raw" in frame.columns else None
    scratched = (
        status.astype("string").str.strip().isin(SCRATCH_TEXTS).fillna(False).astype(bool)
        if status is not None
        else pd.Series(False, index=frame.index)
    )
    return frame.assign(stamp=frame["stamp"].dt.floor("min"), scratched=scratched)


def _numbers(frame: pd.DataFrame, name: str) -> pd.Series:
    return parity._column(frame, name).round(DECIMALS)


def _empty(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})


def _boards(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return _empty(BOARD_COLUMNS)

    # each combination's distinct (odds, odds_hi, scratched) states per stamp; NaN equals NaN
    states = rows[[*_KEY, "combination"]].assign(
        odds=_numbers(rows, "odds"), odds_hi=_numbers(rows, "odds_hi"), scratched=rows["scratched"]
    )
    states = states.dropna(subset=[*_KEY, "combination"]).drop_duplicates()
    clash = states.duplicated([*_KEY, "combination"])
    conflicted = set(states.loc[clash, _KEY].itertuples(index=False, name=None))
    del states, clash
    out = rows.groupby(_KEY, sort=True)["fetched"].min().reset_index()
    out = out.rename(columns={"stamp": "stamp_utc", "fetched": "first_fetch_utc"})
    out["delay_s"] = (out["first_fetch_utc"] - out["stamp_utc"]).dt.total_seconds()
    keys = out[["race_id", "pool", "stamp_utc"]].itertuples(index=False, name=None)
    bad = [key in conflicted for key in keys]
    out["status"] = np.where(bad, "quarantined", "ok")
    out["reason"] = [CONFLICTING if b else None for b in bad]
    out["delay_s"] = out["delay_s"].astype("float64")
    return out.loc[:, list(BOARD_COLUMNS)].reset_index(drop=True)


def logged_boards(logged: pd.DataFrame) -> pd.DataFrame:
    """One row per logged board (race_id, pool, stamp_utc): `first_fetch_utc`, `delay_s`,
    `status` ("ok" or "quarantined") and `reason` (None or "conflicting_captures")."""
    return _boards(_stamped_rows(logged))


# --------------------------------------------------------------------------- the lag


def _race_day(race_id: str) -> str:
    return date.fromisoformat(str(race_id).split(":")[1]).isoformat()


def _statistic(delay: pd.Series, mtp: pd.Series) -> dict[str, Any] | None:
    """#791's lag and post-close rule over boards' delays and minutes to post; None when no
    board is stamped at T-6 or earlier."""
    counted = delay[mtp >= COUNTED_FROM_MIN].to_numpy(dtype=float)
    if counted.size == 0:
        return None
    value = float(np.percentile(counted, QUANTILE * 100, method="linear"))
    after = mtp[delay > mtp * 60.0]
    post_close = POST_CLOSE_FLOOR_MIN
    if not after.empty:
        post_close = max(POST_CLOSE_FLOOR_MIN, int(math.floor(after.max())) + 1)
    return {
        "lag_s": int(math.ceil(value / ROUND_TO_S) * ROUND_TO_S),
        "post_close_min": int(post_close),
        "quantile_value_s": value,
        "n_counted": int(counted.size),
        "n_seen_after_post": int(after.size),
    }


def statistic_text() -> str:
    return (
        f"the {QUANTILE * 100:g}th percentile (numpy, method linear) of the first-fetch delays of "
        f"the ok logged WIN boards stamped at T-{COUNTED_FROM_MIN} or earlier, keyed by official "
        f"stamp, rounded up to a multiple of {ROUND_TO_S} s"
    )


def _band_stats(delay: pd.Series, mtp: pd.Series) -> dict[str, Any]:
    """One band's ok boards: n, the quantiles, n_after_post and its own lag (None without one)."""
    values = delay.to_numpy(dtype=float)
    out: dict[str, Any] = {"n": int(values.size)}
    q = {k: float(np.percentile(values, k, method="linear")) if values.size else None
         for k in (50, 75, 95)}  # fmt: skip
    out.update(p50_s=q[50], p75_s=q[75], p95_s=q[95])
    out["max_s"] = float(values.max()) if values.size else None
    out["n_after_post"] = int((delay > mtp * 60.0).sum())
    out["lag_s"] = None if q[75] is None else int(math.ceil(q[75] / ROUND_TO_S) * ROUND_TO_S)
    out["fallback"] = None
    return out


def _bands(delay: pd.Series, mtp: pd.Series, band: pd.Series, pool_lag: int) -> dict[str, Any]:
    """Per band of LAG_BANDS its statistic; a thin band (< MIN_BAND_BOARDS boards) takes the lag
    of the nearest band further out that is not thin, else the pool's single lag."""
    out = {b: _band_stats(delay[band == b], mtp[band == b]) for b in LAG_BANDS}
    for i, b in enumerate(LAG_BANDS):
        if out[b]["n"] >= MIN_BAND_BOARDS:
            continue
        outer = [o for o in reversed(LAG_BANDS[:i]) if out[o]["n"] >= MIN_BAND_BOARDS]
        source = outer[0] if outer else POOL_FALLBACK
        out[b]["lag_s"] = out[source]["lag_s"] if outer else int(pool_lag)
        out[b]["fallback"] = source
    return out


def band_statistic_text() -> str:
    return (
        "per pool and time-to-post band (board.availability.lag_band: pre_t20, t20_t6, t6_t2, "
        f"t2_close) the {QUANTILE * 100:g}th percentile (numpy, linear) of the ok boards' "
        f"first-fetch delays, rounded up to a multiple of {ROUND_TO_S} s; a band with fewer than "
        f"{MIN_BAND_BOARDS} boards takes the nearest band further out that is not thin, else the "
        "pool's single lag"
    )


def lag_summary(boards: pd.DataFrame, posts: Mapping[str, datetime]) -> dict[str, Any]:
    """`lag_s` and `post_close_min` of the ok WIN boards, `pools` (the same per pool with a
    counted board, and #1300's `bands`: per time-to-post band the quantiles, counts and lag),
    the top-level `bands` (WIN's), `days`, `n_races` (races with an ok board in a band), the
    board counts and `n_quarantined`. ValueError when no ok WIN board is stamped at T-6 or
    earlier."""
    stamp = _utc(boards["stamp_utc"])
    post = _utc(pd.Series([posts.get(str(r)) for r in boards["race_id"]], index=boards.index,
                          dtype=object))  # fmt: skip
    mtp = (post - stamp).dt.total_seconds() / 60.0
    delay = boards["delay_s"].astype(float)
    ok = boards["status"] == "ok"
    band = mtp.map(lambda m: None if pd.isna(m) else lag_band(float(m)))
    pools: dict[str, dict[str, Any]] = {}
    for pool in sorted(boards["pool"].dropna().unique().tolist()):
        mask = ok & (boards["pool"] == pool)
        stat = _statistic(delay[mask], mtp[mask])
        if stat is not None:
            inband = mask & mtp.notna()
            stat["bands"] = _bands(delay[inband], mtp[inband], band[inband], stat["lag_s"])
            pools[str(pool)] = stat
    if WIN not in pools:
        raise ValueError(f"no ok WIN board is stamped at T-{COUNTED_FROM_MIN} or earlier")
    by_pool = {
        str(pool): {
            "boards": int(len(group)),
            "ok": int((group["status"] == "ok").sum()),
            "quarantined": int((group["status"] == "quarantined").sum()),
        }
        for pool, group in boards.groupby("pool", sort=True)
    }
    return {
        "lag_s": pools[WIN]["lag_s"],
        "post_close_min": pools[WIN]["post_close_min"],
        "statistic": statistic_text(),
        "quantile_value_s": pools[WIN]["quantile_value_s"],
        "n_counted": pools[WIN]["n_counted"],
        "band_statistic": band_statistic_text(),
        "bands": pools[WIN]["bands"],
        "pools": pools,
        "days": sorted({_race_day(r) for r in boards["race_id"].tolist()}),
        "n_races": int(boards.loc[ok & mtp.notna(), "race_id"].nunique()),
        "boards_by_pool": by_pool,
        "n_boards": int(len(boards)),
        "n_quarantined": int((boards["status"] == "quarantined").sum()),
        "n_without_post": int(post.isna().sum()),
    }


def write_lag_file(summary: Mapping[str, Any], path: Path | str | None = None) -> Path:
    """The lag file (JSON, `version` LAG_FILE_VERSION: the LAG_KEYS of `summary`, the bands top
    level and per pool) at `path`, default `$HORSETRACK_DATA_DIR/reports/logger-board-lag.json`;
    `LicensedOutputInRepo`, and no file, for a path inside the repository."""
    target = paths.reports_dir() / LAG_FILE if path is None else Path(path)
    payload = {key: summary[key] for key in LAG_KEYS if key in summary}
    payload["version"] = LAG_FILE_VERSION
    payload["days"] = list(payload.get("days", []))
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return write_report(target, text, sources=SOURCES)


# --------------------------------------------------------------------------- carrier identity


def _combination(pool: str, text: Any) -> str:
    try:
        legs = [int(p) for p in re.split(r"[-,]", str(text)) if p.strip()]
    except ValueError:
        return str(text)
    return ",".join(str(p) for p in (legs if pool in ORDERED else sorted(legs)))


def _priced_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame`'s rows keyed (race_id, pool, stamp, combination) with odds, odds_hi, scratched."""
    combos = [_combination(p, c) for p, c in zip(frame["pool"], frame["combination"], strict=True)]
    out = pd.DataFrame(
        {
            "race_id": frame["race_id"].astype(str).to_numpy(),
            "pool": frame["pool"].astype(str).to_numpy(),
            "stamp": frame["stamp"].to_numpy(),
            "combination": combos,
            "odds": _numbers(frame, "odds").to_numpy(),
            "odds_hi": _numbers(frame, "odds_hi").to_numpy(),
            "scratched": frame["scratched"].astype(bool).to_numpy(),
        }
    )
    out["stamp"] = _utc(out["stamp"])
    return out.drop_duplicates([*_KEY, "combination"], keep="first")


def _carrier_rows(carrier: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "jravan":
        frame = carrier[carrier["combination"] != odds_log.POOL_TOTAL]
        status = frame["status_raw"].astype("string").str.strip()
        frame = frame.assign(
            stamp=_utc(frame["snapshot_utc"]).dt.floor("min"),
            scratched=status.isin(SCRATCH_TEXTS).fillna(False).astype(bool),
        )
    elif source == "teamnave":
        frame = carrier[carrier["kind"].isin(list(parity.POOLS))]
        scratched = (
            frame["scratched"].fillna(False).astype(bool)
            if "scratched" in frame.columns
            else pd.Series(False, index=frame.index)
        )
        frame = frame.assign(
            pool=frame["kind"].map(parity.POOLS),
            stamp=_utc(frame["stamp_utc"]).dt.floor("min"),
            scratched=scratched,
        )
    else:
        raise ValueError(f"source must be one of {CARRIERS}, got {source!r}")
    return _priced_rows(frame[frame["stamp"].notna()])


def carrier_identity(carrier: pd.DataFrame, logged: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """One row per board (race_id, pool, stamp_utc) of either side in the races and pools the
    carrier carries: `status` (agree, conflict, carrier_only, logged_only), `causes` (a sorted
    tuple, empty unless a conflict) and `delay_s` (the logger's first fetch of the stamp less the
    stamp, NaN without a logged board). Boards pair by stamp, never by price."""
    if carrier.empty:
        return _empty(IDENTITY_COLUMNS)
    return _identity(carrier, _stamped_rows(logged), source)


def _identity(carrier: pd.DataFrame, stamped: pd.DataFrame, source: str) -> pd.DataFrame:
    """`carrier_identity` on logged rows already stamped (`_stamped_rows` or `_read_day`)."""
    theirs = _carrier_rows(carrier, source)
    stamped = stamped[
        stamped["race_id"].astype(str).isin(set(theirs["race_id"]))
        & stamped["pool"].astype(str).isin(set(theirs["pool"]))
    ]
    measured = _boards(stamped)
    delays = dict(
        zip(
            measured[["race_id", "pool", "stamp_utc"]].itertuples(index=False, name=None),
            measured["delay_s"].tolist(),
            strict=True,
        )
    )
    first = stamped.groupby(_KEY, sort=False)["fetched"].transform("min")
    ours = _priced_rows(stamped[stamped["fetched"] == first])

    on = [*_KEY, "combination"]
    merged = ours.merge(theirs, on=on, how="outer", suffixes=("_l", "_c"), indicator=True)
    both = merged["_merge"] == "both"
    scr_l = merged["scratched_l"].fillna(False).astype(bool)
    scr_c = merged["scratched_c"].fillna(False).astype(bool)
    neither = both & ~scr_l & ~scr_c
    priced_l, priced_c = merged["odds_l"].notna(), merged["odds_c"].notna()
    priced = neither & priced_l & priced_c
    hi_l, hi_c = merged["odds_hi_l"], merged["odds_hi_c"]
    flags = pd.DataFrame(
        {
            "membership": ~both,
            "odds": priced & (merged["odds_l"] != merged["odds_c"]),
            "odds_hi": priced & ~((hi_l == hi_c) | (hi_l.isna() & hi_c.isna())),
            "scratch": both & (scr_l != scr_c),
            "unpriced": neither & (priced_l != priced_c),
        }
    )
    per_board = pd.concat([merged[_KEY], flags], axis=1).groupby(_KEY, sort=True).any()
    our_boards = set(ours[_KEY].itertuples(index=False, name=None))
    their_boards = set(theirs[_KEY].itertuples(index=False, name=None))

    rows = []
    for key, cells in zip(per_board.index, per_board.to_dict("records"), strict=True):
        if key not in their_boards:
            status, causes = "logged_only", ()
        elif key not in our_boards:
            status, causes = "carrier_only", ()
        else:
            causes = tuple(c for c in CAUSES if cells[c])
            status = "conflict" if causes else "agree"
        rows.append((source, *key, status, causes, delays.get(key, math.nan)))
    out = pd.DataFrame(rows, columns=list(IDENTITY_COLUMNS))
    out["delay_s"] = out["delay_s"].astype("float64")
    return out


# --------------------------------------------------------------------------- coverage


def outages(logged: pd.DataFrame, posts: Mapping[str, datetime]) -> list[dict[str, Any]]:
    """Per venue and day: each gap longer than OUTAGE_GAP_S between the logger's fetches (any
    pool, any row) in the window from the venue's first post - OUTAGE_FROM_MIN to its last post,
    the window's edges included (a late start or an early stop is an outage)."""
    if logged.empty:
        return []
    return _outages(_fetch_times(logged), posts)


def _fetch_times(logged: pd.DataFrame) -> pd.DataFrame:
    """Each row's meeting ("day:venue") and fetch time; a row without a readable time left out."""
    fetched = _utc(logged["snapshot_utc"])
    if "fetched_utc" in logged.columns:
        fetched = _utc(logged["fetched_utc"]).fillna(fetched)
    meeting = [":".join(str(r).split(":")[1:3]) for r in logged["race_id"]]
    return pd.DataFrame({"meeting": meeting, "at": fetched}).dropna()


def _outages(times: pd.DataFrame, posts: Mapping[str, datetime]) -> list[dict[str, Any]]:
    """`outages` on `_fetch_times`'s frame (repeated times allowed)."""
    by_meeting: dict[str, list[pd.Timestamp]] = {}
    for race_id, post in posts.items():
        key = ":".join(str(race_id).split(":")[1:3])
        by_meeting.setdefault(key, []).append(pd.Timestamp(post).tz_convert("UTC"))
    out = []
    for key in sorted(by_meeting):
        start = min(by_meeting[key]) - pd.Timedelta(minutes=OUTAGE_FROM_MIN)
        end = max(by_meeting[key])
        seen = times.loc[times["meeting"] == key, "at"]
        inside = sorted(set(seen[(seen >= start) & (seen <= end)].tolist()))
        edges = [start, *inside, end]
        day, venue = key.split(":")
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            gap = (b - a).total_seconds()
            if gap > OUTAGE_GAP_S:
                out.append({"day": day, "venue": venue, "from_utc": a.isoformat(),
                            "to_utc": b.isoformat(), "gap_s": gap})  # fmt: skip
    return out


# --------------------------------------------------------------------------- the inputs


def logged_days() -> list[date]:
    """The logged JRA days from FIRST_DAY, from the folder names of odds_snapshots/jra/ alone."""
    root = paths.data_dir() / "odds_snapshots" / "jra"
    if not root.is_dir():
        return []
    days = [date.fromisoformat(p.name) for p in root.iterdir()
            if p.is_dir() and _DAY_DIR.fullmatch(p.name)]  # fmt: skip
    return sorted(day for day in days if day >= FIRST_DAY)


def _day_folder(day: date) -> Path:
    return paths.odds_snapshot_path("jra", day.isoformat(), "X").parent


def resolve_days(requested: list[date] | None) -> tuple[list[date], list[str]]:
    """The development days to read (of `requested` when given) and notes on the days skipped.
    A holdout day is dropped on its name, before anything is opened."""
    notes: list[str] = []
    candidates = logged_days() if requested is None else sorted(set(requested))
    days = []
    for day in candidates:
        if is_holdout_day(COUNTRY, day):
            if requested is not None:
                notes.append(f"{day.isoformat()}: a holdout day, not opened")
            continue
        if day < FIRST_DAY:
            notes.append(f"{day.isoformat()}: before {FIRST_DAY.isoformat()} (no fetch times)")
            continue
        if not _day_folder(day).is_dir():
            notes.append(f"{day.isoformat()}: no logged day folder")
            continue
        days.append(day)
    return days, notes


class _Day(NamedTuple):
    """A logged day reduced while it is read: `stamped` (`_stamped_rows`' rows, STAMPED_COLUMNS
    only), `fetches` (`_fetch_times`, each (meeting, time) once), the race ids in log order and
    their post times."""

    stamped: pd.DataFrame
    fetches: pd.DataFrame
    race_ids: list[str]
    posts: dict[str, datetime]


def _compact(stamped: pd.DataFrame) -> pd.DataFrame:
    """`_stamped_rows`' frame kept to STAMPED_COLUMNS, the prices as numbers (`_numbers` later
    rounds them exactly as it rounds the logged text)."""
    out = stamped.loc[:, STAMPED_COLUMNS]
    return out.assign(
        odds=parity._column(out, "odds").astype("float64"),
        odds_hi=parity._column(out, "odds_hi").astype("float64"),
    ).reset_index(drop=True)


def _read_day(day: date, builds: dict[str, str]) -> _Day:
    """The day's logged rows (every venue log of the folder), streamed: each block of
    _CHUNK_ROWS rows is stamped, kept to the board columns and its fetch times as it is read, so
    no day is ever held as raw rows. The build hash is chained over the blocks' row hashes."""
    if is_holdout_day(COUNTRY, day):  # never reached through resolve_days; a guard all the same
        raise RuntimeError(f"{day} is a holdout day")
    folder = _day_folder(day)
    columns: dict[str, list[Any]] = {key: [] for key in LOG_KEYS}
    stamped: list[pd.DataFrame] = []
    fetches: list[pd.DataFrame] = []
    races: dict[str, None] = {}
    digest = hashlib.sha256()

    def flush() -> None:
        if not columns["race_id"]:
            return
        chunk = pd.DataFrame(columns, columns=list(LOG_KEYS))
        for values in columns.values():
            values.clear()
        hashed = pd.util.hash_pandas_object(chunk.astype(str), index=False).to_numpy()
        digest.update(hashed.tobytes())  # _frame_hash's sha256 over row hashes, fed per block
        rows = _compact(_stamped_rows(chunk))
        if not rows.empty:
            stamped.append(rows)
        times = _fetch_times(chunk).drop_duplicates()
        if not times.empty:
            fetches.append(times)

    venues = []
    for log in sorted(folder.iterdir()):
        found = _VENUE_LOG.fullmatch(log.name)
        if found is None:
            continue
        venues.append(found[1])
        for member in odds_log.iter_members(log):
            for row in member:
                race_id = str(row.get("race_id", ""))
                if race_id.startswith("jra:"):
                    races[race_id] = None
                    for key in LOG_KEYS:
                        columns[key].append(row.get(key))
            if len(columns["race_id"]) >= _CHUNK_ROWS:
                flush()
    flush()
    builds[f"jra:{day.isoformat()}"] = f"odds_log@{digest.hexdigest()[:16]}"
    if stamped:
        rows = pd.concat(stamped, ignore_index=True)
    else:
        rows = _compact(_stamped_rows(pd.DataFrame({key: [] for key in LOG_KEYS})))
    times = pd.concat(fetches, ignore_index=True).drop_duplicates() if fetches else None
    if times is None:
        times = pd.DataFrame({"meeting": pd.Series(dtype=object),
                              "at": pd.Series(dtype="datetime64[ns, UTC]")})  # fmt: skip
    by_venue = {venue: post_times_for(day, venue) for venue in venues}
    posts: dict[str, datetime] = {}
    for race_id in races:
        _, _, venue, number = race_id.split(":")
        post = by_venue.get(venue, {}).get(int(number))
        if post is not None:
            posts[race_id] = post
    return _Day(rows, times, list(races), posts)


def _read_carriers(
    day: date, race_ids: list[str], builds: dict[str, str]
) -> dict[str, pd.DataFrame]:
    """The JRA-VAN day file's and Team-Nave's rows of the logged `race_ids` (development rows
    only): a meeting the logger never logged is out of the check, not a run of missed boards."""
    out: dict[str, pd.DataFrame] = {}
    path = paths.processed_dir("jravan") / "odds_timeseries" / f"{day.isoformat()}.parquet"
    if path.is_file() and race_ids:
        logged_races = [("race_id", "in", race_ids)]
        jravan = pq.read_table(path, columns=JRAVAN_COLUMNS, filters=logged_races).to_pandas()
        builds[f"jravan:{day.isoformat()}"] = f"odds_timeseries@{_frame_hash(jravan)}"
        out["jravan"] = jravan
    teamnave = parity.read_teamnave(race_ids, tuple(parity.POOLS), extra=("scratched",))
    if not teamnave.empty:
        builds[f"teamnave:{day.isoformat()}"] = f"teamnave_odds@{_frame_hash(teamnave)}"
        out["teamnave"] = teamnave
    return out


# --------------------------------------------------------------------------- the run


def _record(
    days: list[date], builds: dict, metrics: list[FoldMetric], status: str, notes: dict
) -> RunRecord:
    try:
        git_sha = _git_sha()
    except RuntimeError:
        git_sha = "unknown"
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=VARIANT,
        ticket=TICKET,
        git_sha=git_sha,
        data_builds=dict(builds),
        sources=SOURCES,
        fold_scheme=FOLD_SCHEME,
        components={
            "boards": "research.logger_lag.logged_boards",
            "identity": "research.logger_lag.carrier_identity",
        },
        params={
            "spec_hash": spec_hash(),
            "days": [d.isoformat() for d in days],
            "quantile": QUANTILE,
            "round_to_s": ROUND_TO_S,
            "outage_gap_s": OUTAGE_GAP_S,
        },
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def _agreement(identity: pd.DataFrame) -> list[dict[str, Any]]:
    """Per source, pool and status: the boards."""
    if identity.empty:
        return []
    counts = identity.groupby(["source", "pool", "status"], sort=True).size()
    return [{"source": s, "pool": p, "status": st, "boards": int(n)}
            for (s, p, st), n in counts.items()]  # fmt: skip


def _identity_payload(
    identity: pd.DataFrame, outs: list[dict], summary: Mapping[str, Any]
) -> dict[str, Any]:
    def stamp(value: Any) -> str:
        return pd.Timestamp(value).isoformat()

    conflicts, missed, by_cause = [], [], {}
    for row in identity.sort_values(["source", "race_id", "pool", "stamp_utc"]).itertuples():
        if row.status == "conflict":
            conflicts.append({"source": row.source, "race_id": row.race_id, "pool": row.pool,
                              "stamp_utc": stamp(row.stamp_utc), "causes": list(row.causes),
                              "delay_s": float(row.delay_s)})  # fmt: skip
            for cause in row.causes:
                by_cause[(row.source, cause)] = by_cause.get((row.source, cause), 0) + 1
        elif row.status == "carrier_only":
            missed.append({"source": row.source, "race_id": row.race_id, "pool": row.pool,
                           "stamp_utc": stamp(row.stamp_utc)})  # fmt: skip
    return {
        "family_id": FAMILY_ID,
        "run_id": summary.get("run_id"),
        "days": list(summary.get("days", [])),
        "agreement": _agreement(identity),
        "causes": [
            {"source": s, "cause": c, "boards": n} for (s, c), n in sorted(by_cause.items())
        ],
        "conflicts": conflicts,
        "missed": missed,
        "outages": outs,
    }


def _metrics(summary: Mapping[str, Any], payload: Mapping[str, Any]) -> list[FoldMetric]:
    n, n_days, n_out = summary["n_boards"], len(summary["days"]), float(len(payload["outages"]))
    out = [
        FoldMetric(DEVELOPMENT, "lag_s", float(summary["lag_s"]), None, None, summary["n_counted"]),
        FoldMetric(DEVELOPMENT, "post_close_min", float(summary["post_close_min"]), None, None, n),
        FoldMetric(DEVELOPMENT, "n_quarantined", float(summary["n_quarantined"]), None, None, n),
        FoldMetric(DEVELOPMENT, "n_outages", n_out, None, None, n_days),
    ]
    for pool, stat in summary["pools"].items():
        out.append(FoldMetric(pool, "lag_s", float(stat["lag_s"]), None, None, stat["n_counted"]))
        for band, cell in stat.get("bands", {}).items():
            out.append(FoldMetric(pool, f"lag_s_{band}", float(cell["lag_s"]), None, None,
                                  cell["n"]))  # fmt: skip
    for source in CARRIERS:
        cells = [a for a in payload["agreement"] if a["source"] == source]
        paired = sum(a["boards"] for a in cells if a["status"] in ("agree", "conflict"))
        agree = sum(a["boards"] for a in cells if a["status"] == "agree")
        missed = sum(a["boards"] for a in cells if a["status"] == "carrier_only")
        if paired:
            out.append(FoldMetric(source, "agree_share", agree / paired, None, None, paired))
        if cells:
            boards = sum(a["boards"] for a in cells)
            out.append(FoldMetric(source, "n_missed", float(missed), None, None, boards))
    return out


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _report(
    summary: Mapping[str, Any], payload: Mapping[str, Any] | None, run_id: str, skipped: list[str]
) -> str:
    lines = [
        f"# The logger's board lag by official stamp ({FAMILY_ID})",
        "",
        f"Ticket #{TICKET}. Run `{run_id}`, spec sha256 `{spec_hash()}`. D21: built on JRA-VAN "
        "and Team-Nave too; private, never copy a figure into the repository.",
        "",
        f"Days: {', '.join(summary.get('days', [])) or 'none'}.",
    ]
    lines += [f"Skipped: {note}." for note in skipped]
    lines += [
        "",
        "Boards are keyed by (race, pool, official stamp); price equality only validates a stamp. "
        "Each delay is an upper bound: it includes the wait for our next poll.",
        "",
    ]
    if "lag_s" not in summary:
        lines.append(f"- failed: {summary.get('error', 'no lag')}; no lag file written")
        return "\n".join(lines) + "\n"
    lines += [
        f"- lag_s (WIN): {summary['lag_s']} ({summary['statistic']}; unrounded "
        f"{summary['quantile_value_s']:.2f} s over {summary['n_counted']} boards)",
        f"- post_close_min (WIN): {summary['post_close_min']}",
        f"- boards: {summary['n_boards']}, quarantined {summary['n_quarantined']}, without a "
        f"post time {summary['n_without_post']}",
        "",
        "## Lag per pool",
        "",
    ]
    counts = summary.get("boards_by_pool", {})
    rows = []
    for pool, cell in counts.items():
        stat = summary["pools"].get(pool, {})
        rows.append([pool, cell["boards"], cell["ok"], cell["quarantined"], stat.get("lag_s", ""),
                     stat.get("post_close_min", ""), stat.get("n_counted", "")])  # fmt: skip
    head = ["pool", "boards", "ok", "quarantined", "lag_s", "post_close_min", "counted"]
    lines += _table(head, rows)
    lines += ["", "## Lag per pool and time-to-post band (#1300)", "",
              f"{summary.get('band_statistic', '')}. {SMALL_SAMPLE}.", ""]  # fmt: skip
    keys = ["n", "n_after_post", "p50_s", "p75_s", "p95_s", "max_s", "lag_s", "fallback"]
    band_rows = [
        [pool, band, *("" if cell[k] is None else cell[k] for k in keys)]
        for pool, stat in summary["pools"].items()
        for band, cell in stat.get("bands", {}).items()
    ]
    lines += _table(["pool", "band", *keys], band_rows)
    if payload is not None:
        lines += ["", "## Carrier identity (by race, pool and stamp)", ""]
        lines += _table(["source", "pool", "status", "boards"],
                        [list(a.values()) for a in payload["agreement"]])  # fmt: skip
        lines += ["", "Conflicts by cause:", ""]
        lines += _table(
            ["source", "cause", "boards"], [list(c.values()) for c in payload["causes"]]
        )
        lines += [
            "",
            f"Every conflict ({len(payload['conflicts'])}) and missed board "
            f"({len(payload['missed'])}) is listed in reports/{IDENTITY_FILE}.",
            "",
            "## Coverage: logger outages (apart from the delay)",
            "",
            f"Gaps over {OUTAGE_GAP_S} s between fetches of a venue, from its first post - "
            f"{OUTAGE_FROM_MIN} min to its last post.",
            "",
        ]
        lines += _table(["day", "venue", "from_utc", "to_utc", "gap_s"],
                        [list(o.values()) for o in payload["outages"]])  # fmt: skip
    return "\n".join(lines) + "\n"


def _write_run_report(
    summary: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
    run_id: str,
    skipped: list[str],
    stamp: str,
) -> Path:
    path = paths.reports_dir() / f"logger-board-lag-{stamp}-{run_id[:12]}.md"
    return write_report(path, _report(summary, payload, run_id, skipped), sources=SOURCES)


def _fail(
    registry: Registry,
    summary: dict,
    days: list[date],
    builds: dict,
    notes: dict,
    skipped: list[str],
    stamp: str,
) -> NoReturn:
    """Write the private failure report, append the run as failed and raise NoLoggedBoard."""
    record = _record(days, builds, [], "failed", {**notes, "error": summary["error"]})
    run_id = _sha256(_canonical(_record_data(record)))
    report = _write_run_report(summary, None, run_id, skipped, stamp)
    registry.append(record)
    raise NoLoggedBoard(f"{summary['error']}; report {report}")


def run(requested: list[date] | None = None) -> dict[str, Any]:
    """Refuse unless the family is frozen (before any read); then read the logged days, measure
    the lag, check the carriers and count the outages; write the private report, the lag file and
    the identity file and append one registry record. A run with no day, no logged board or no ok
    WIN board to measure is appended as failed and raises NoLoggedBoard after its report."""
    registry = default_registry(COUNTRY)
    _check_frozen(registry)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    builds: dict[str, str] = {}
    days: list[date] = []
    notes = {"run_utc": stamp}
    try:
        days, skipped = resolve_days(requested)
        if not days:
            error = f"no logged development day from {FIRST_DAY.isoformat()}"
            _fail(registry, {"days": [], "error": error}, days, builds, notes, skipped, stamp)
        boards, identity, outs = [], [], []
        posts: dict[str, datetime] = {}
        for day in days:
            logged = _read_day(day, builds)
            posts.update(logged.posts)
            boards.append(_boards(logged.stamped))
            outs += _outages(logged.fetches, logged.posts)
            for source, carrier in _read_carriers(day, logged.race_ids, builds).items():
                if not carrier.empty:
                    identity.append(_identity(carrier, logged.stamped, source))
            del logged
        found = pd.concat(boards, ignore_index=True)
        if found.empty:
            _fail(registry, {"days": [d.isoformat() for d in days], "error": "no logged board"},
                  days, builds, notes, skipped, stamp)  # fmt: skip
        try:
            summary = lag_summary(found, posts)
        except ValueError as exc:
            _fail(registry, {"days": [d.isoformat() for d in days], "error": str(exc)},
                  days, builds, notes, skipped, stamp)  # fmt: skip
        checked = pd.concat(identity, ignore_index=True) if identity else _empty(IDENTITY_COLUMNS)
        payload = _identity_payload(checked, outs, summary)
        record = _record(days, builds, _metrics(summary, payload), "scored", notes)
        run_id = _sha256(_canonical(_record_data(record)))
        summary = {**summary, "development_only": True, "caveat": SMALL_SAMPLE,
                   "family_id": FAMILY_ID, "run_id": run_id}  # fmt: skip
        payload = {**payload, "run_id": run_id}
        report = _write_run_report(summary, payload, run_id, skipped, stamp)
        written = write_lag_file(summary)
        identity_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        identity_file = write_report(
            paths.reports_dir() / IDENTITY_FILE, identity_text, sources=SOURCES
        )
        appended = registry.append(record)
    except NoLoggedBoard:
        raise
    except Exception as exc:
        failed_notes = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record(days, builds, [], "failed", failed_notes))
        raise
    if appended != run_id:
        raise RuntimeError(f"the registry gave run {appended}; the files name {run_id}")
    return {
        **summary,
        "report": str(report),
        "lag_file": str(written),
        "identity_file": str(identity_file),
    }


# --------------------------------------------------------------------------- the command

logger_lag_app = typer.Typer(
    no_args_is_help=True,
    help="#1257: the logger's board lag by official stamp, carrier identity and coverage.",
)


@logger_lag_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    frozen = default_registry(COUNTRY).freeze_family(FAMILY_ID, family_spec())
    typer.echo(f"frozen {FAMILY_ID} {frozen}")


@logger_lag_app.command("run")
def run_command(
    day: Annotated[
        list[str] | None, typer.Option("--day", help="A race day YYYY-MM-DD (repeatable).")
    ] = None,
) -> None:
    """Measure the lag on the logged development days from 2026-11-28 (or the --day days), check
    JRA-VAN and Team-Nave against them and count the outages; writes the private report,
    reports/logger-board-lag.json and reports/logger-carrier-identity.json under the data
    directory. D21: no figure is printed."""
    requested = [_parse_day(d) for d in day] if day else None
    try:
        result = run(requested)
    except FamilyNotFrozen as exc:
        typer.echo(f"ERROR {exc}", err=True)
        raise typer.Exit(2) from exc
    except NoLoggedBoard as exc:
        typer.echo(f"ERROR logger-lag failed (recorded): {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"days: {', '.join(result['days'])}")
    typer.echo(f"report: {result['report']}")
    typer.echo(f"lag file: {result['lag_file']}")
    typer.echo(f"identity file: {result['identity_file']}")
