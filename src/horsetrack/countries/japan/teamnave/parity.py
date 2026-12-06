"""The live logger against Team-Nave, board by board and per checkpoint (#1132, #1147; docs/specs/
teamnave.md, Forward capture).

A board is one (race_id, pool, JRA stamp): Team-Nave's `stamp_utc` (rlsdttm; PRE-LAST-ODDS and
LAST-ODDS have no stamp and are no board) and the logger's `source_update_utc` (a capture without
one, the final board, is no board). Its prices are its priced combinations (odds not null; the
logger's `__pool__` rows never) with `odds` and `odds_hi`; the logger's prices of a stamp are its
first capture's. The pools both sources carry are COMPARED (Team-Nave kind -> logger pool).

- `match_boards`: every board of either source once, "identical", "different", "teamnave_only"
  or "logged_only", and `lag_s`, the seconds from the stamp to the logger's first fetch of it.
- `lag_calibration` (#1147): Team-Nave's own lag from the WIN boards both sources carry (whatever
  their prices): `lag_s` the median of their first-fetch lags, `adverse_lag_s` their
  ADVERSE_QUANTILE (numpy, linear), `n_boards` their count; no such board is a ValueError.
  `write_lag_file` writes it privately through `write_report` (`$HORSETRACK_DATA_DIR/reports/
  teamnave-board-lag.json`, LAG_FILE) and `load_lag` reads it back (`TeamNaveLagUnknown` without
  it): the lag the Team-Nave blocks (`frame/blocks/tn_late.py`, rule 2) decide with.
- `checkpoint_agreement`: per race and pool both sources carry and k in CHECKPOINTS.
  - `rule` 2 (#1147, the default): availability parity at the decision post - k + lag_s, cutoff
    post - k. Each side's board is the one `board.availability.board_available` names (a
    Team-Nave row out at its stamp + lag_s, a logged row at its first fetch, `fetched_utc` else
    `snapshot_utc`; inclusive at the decision). `same` when the two stamps are equal (neither
    side with a board: same), else `reason`: "logger_miss" (Team-Nave's is the later and the
    logger never fetched that stamp), "late_publication" (Team-Nave's is the later and the logger
    fetched that stamp only after the decision), "teamnave_cadence" (the logger's is the later).
    `lag_s` None reads `load_lag()`.
  - `rule` 1 (#1132's stamp parity, kept for FAMILY_ID): each side's latest stamp <= post - k
    (inclusive), `same` when equal, else "logger_miss" (Team-Nave's is the later),
    "late_publication" (the logger's is the later and its first fetch came more than
    LATE_PUBLICATION_S after its stamp), "teamnave_cadence" (the logger's is the later, fetched
    on time: Team-Nave's 2-minute cadence has no board at that stamp).
  `stamp_gap_min`, the logger's chosen stamp less Team-Nave's in minutes (> 0: Team-Nave's board
  at k is older).
- `as_teamnave`: a live series thinned to the stamps Team-Nave has (POOLS, every kind it carries).
- `run`: every logged day from FIRST_DAY, a holdout day counted and never read; the private report
  through `write_report` and one registry record per run, failures included. `rule` 2 (family
  FAMILY_ID_V2) calibrates the lag on the run's development days, writes the lag file and scores
  availability parity at `lag_s` and, the adverse-lag sensitivity, at `adverse_lag_s`; `rule` 1
  is #1132's run (FAMILY_ID).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day, read_development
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
from horsetrack.countries.japan.board.availability import board_available, stamp_of
from horsetrack.countries.japan.teamnave import cache, fetch, tables

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 1132, "P1132"
FAMILY_ID = "japan-teamnave-parity-v1"
VARIANT = "latest-stamp-at-or-before-post-minus-k"
FAMILY_ID_V2 = "japan-teamnave-parity-v2"  # #1147: availability parity at Team-Nave's own lag
VARIANT_V2 = "board-available-at-post-minus-k-plus-lag"
RULES = (1, 2)
SOURCES = ("teamnave", "jra", "jravan")
FOLD_SCHEME = "in-sample:development-days"
FIRST_DAY = date(2026, 11, 21)
CHECKPOINTS = (11, 6, 5, 4, 3, 2, 1)
COMPARED = {"TAN": "WIN", "FUKU": "PLACE", "UMAFUKU": "QUINELLA", "WIDE": "QUINELLA_PLACE"}
POOLS = {**COMPARED, "WAKU": "BRACKET_QUINELLA", "UMATAN": "FORECAST", "SANFUKU": "TRIO"}
ORDERED = ("FORECAST",)  # combinations in finishing order; the others sorted
LATE_PUBLICATION_S = 120.0
LAG_FILE = "teamnave-board-lag.json"
LAG_SOURCES = ("teamnave", "jra")  # the overlap: Team-Nave's stamps and our logs' fetch times
LAG_COMMAND = "horsetrack japan teamnave parity"
ADVERSE_QUANTILE = 0.9
DECIMALS = 6
REPORT_NAME = "teamnave-parity.md"
STATUSES = ("identical", "different", "teamnave_only", "logged_only")
MATCH_COLUMNS = ("race_id", "pool", "stamp_utc", "status", "lag_s")
AGREEMENT_COLUMNS = ("race_id", "pool", "k", "teamnave_stamp", "logged_stamp", "same", "reason",
                     "stamp_gap_min")  # fmt: skip
_VENUE_LOG = re.compile(r"([A-Z]{3})\.jsonl\.gz")
_DAY_DIR = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_KEY = ["race_id", "pool", "stamp"]


class NoComparableRace(RuntimeError):
    """No race and pool carried by both sources on the run's development days."""


class TeamNaveLagUnknown(FileNotFoundError):
    """The private Team-Nave lag file is missing: `horsetrack japan teamnave parity` writes it."""


@dataclass(frozen=True)
class TeamNaveLag:
    """Team-Nave's calibrated lag, seconds from a stamp to its board being out: `lag_s` (the
    median over the overlap) and `adverse_lag_s` (the sensitivity's upper quantile)."""

    lag_s: float
    adverse_lag_s: float


# --------------------------------------------------------------------------- boards


def _utc(values: pd.Series) -> pd.Series:
    """Timestamps (ISO text, datetimes or a datetime column) as UTC nanoseconds; NaT unread."""
    out = pd.to_datetime(values, utc=True, format="ISO8601", errors="coerce")
    return out.dt.as_unit("ns")


def _combination(pool: str, text: Any) -> str:
    parts = [int(p) for p in re.split(r"[-,]", str(text)) if p.strip()]
    return ",".join(str(p) for p in (parts if pool in ORDERED else sorted(parts)))


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce")
    return pd.Series(np.nan, index=frame.index, dtype="float64")


def _signatures(frame: pd.DataFrame) -> dict[tuple, str]:
    """(race_id, pool, stamp) -> its priced combinations and prices as one text (every board of
    `frame`, one without a priced combination as "")."""
    odds, high = _column(frame, "odds"), _column(frame, "odds_hi")
    priced = odds.notna()
    text = [
        f"{_combination(p, c)}={round(o, DECIMALS)}/{round(h, DECIMALS)}"
        for p, c, o, h in zip(frame["pool"], frame["combination"], odds, high, strict=True)
    ]
    signed = frame[_KEY].assign(sig=text)[priced]
    grouped = signed.groupby(_KEY, sort=False)["sig"].agg(lambda s: "|".join(sorted(s)))
    out = {key: "" for key in frame[_KEY].drop_duplicates().itertuples(index=False, name=None)}
    out.update(grouped.to_dict())
    return out


def _teamnave_frame(teamnave: pd.DataFrame, pools: Mapping[str, str]) -> pd.DataFrame:
    """Team-Nave's stamped rows of `pools`' kinds with `pool` and `stamp`."""
    frame = teamnave[teamnave["kind"].isin(list(pools))]
    frame = frame.assign(pool=frame["kind"].map(dict(pools)), stamp=_utc(frame["stamp_utc"]))
    return frame[frame["stamp"].notna()]


def _fetched_frame(logged: pd.DataFrame, pools: Iterable[str]) -> pd.DataFrame:
    """The logger's stamped combination rows of `pools` with `stamp` and `fetched` (fetched_utc,
    else snapshot_utc)."""
    keep = logged["pool"].isin(list(pools)) & (logged["combination"] != odds_log.POOL_TOTAL)
    frame = logged[keep]
    fetched = _utc(frame["snapshot_utc"])
    if "fetched_utc" in frame.columns:
        fetched = _utc(frame["fetched_utc"]).fillna(fetched)
    frame = frame.assign(stamp=_utc(frame["source_update_utc"]), fetched=fetched)
    return frame[frame["stamp"].notna()]


def _logged_frame(logged: pd.DataFrame, pools: Iterable[str]) -> pd.DataFrame:
    """`_fetched_frame`, each stamp kept to its first capture."""
    frame = _fetched_frame(logged, pools)
    first = frame.groupby(_KEY, sort=False)["fetched"].transform("min")
    frame = frame[frame["fetched"] == first]
    return frame.drop_duplicates([*_KEY, "combination"], keep="first")


def _first_fetch(frame: pd.DataFrame) -> dict[tuple, pd.Timestamp]:
    return frame.groupby(_KEY, sort=False)["fetched"].min().to_dict()


def match_boards(teamnave: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """Every board of either source in COMPARED's pools once (see the module docstring)."""
    tn = _signatures(_teamnave_frame(teamnave, COMPARED))
    lg_frame = _logged_frame(logged, COMPARED.values())
    lg, fetched = _signatures(lg_frame), _first_fetch(lg_frame)
    rows = []
    for key in sorted(set(tn) | set(lg)):
        if key not in lg:
            status, lag = "teamnave_only", math.nan
        else:
            lag = (fetched[key] - key[2]).total_seconds()
            if key not in tn:
                status = "logged_only"
            else:
                status = "identical" if tn[key] == lg[key] else "different"
        rows.append((*key, status, lag))
    frame = pd.DataFrame(rows, columns=list(MATCH_COLUMNS))
    frame["lag_s"] = frame["lag_s"].astype("float64")
    return frame


# --------------------------------------------------------------------------- Team-Nave's lag


def _calibration(matches: pd.DataFrame, quantile: float) -> dict[str, Any]:
    """The lag over `matches`' WIN boards both sources carry (identical or different)."""
    both = matches["status"].isin(["identical", "different"]) & (matches["pool"] == "WIN")
    lags = matches.loc[both, "lag_s"].to_numpy(dtype=float)
    lags = lags[np.isfinite(lags)]
    if not len(lags):
        raise ValueError("no WIN board carried by both sources: Team-Nave's lag is not calibrated")
    return {
        "lag_s": float(np.median(lags)),
        "adverse_lag_s": float(np.quantile(lags, quantile, method="linear")),
        "quantile": float(quantile),
        "n_boards": int(len(lags)),
    }


def lag_calibration(
    teamnave: pd.DataFrame, logged: pd.DataFrame, *, quantile: float = ADVERSE_QUANTILE
) -> dict[str, Any]:
    """Team-Nave's lag on the WIN boards both sources carry (module docstring): `lag_s`,
    `adverse_lag_s`, `quantile` and `n_boards`."""
    return _calibration(match_boards(teamnave, logged), quantile)


def lag_path() -> Path:
    """`$HORSETRACK_DATA_DIR/reports/teamnave-board-lag.json`, resolved at the call."""
    return paths.reports_dir() / LAG_FILE


def write_lag_file(calibration: Mapping[str, Any], path: str | Path | None = None) -> Path:
    """`calibration` as JSON through `write_report` (default `lag_path()`; refused inside the
    repository: `LicensedOutputInRepo`)."""
    target = lag_path() if path is None else Path(path)
    text = json.dumps(dict(calibration), indent=2, sort_keys=True) + "\n"
    return write_report(target, text, sources=LAG_SOURCES)


def load_lag(path: str | Path | None = None) -> TeamNaveLag:
    """Team-Nave's lag from `path`, else `lag_path()`; only `lag_s` and `adverse_lag_s` are read.
    A missing file is `TeamNaveLagUnknown`, a value that is not a number of at least 0 a
    ValueError."""
    target = lag_path() if path is None else Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TeamNaveLagUnknown(
            f"no Team-Nave board lag at {target}: run `{LAG_COMMAND}`"
        ) from exc
    values = {}
    for name in ("lag_s", "adverse_lag_s"):
        value = raw.get(name) if isinstance(raw, dict) else None
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value < 0:
            raise ValueError(f"{target}: {name} is not a number of at least 0: {value!r}")
        values[name] = float(value)
    return TeamNaveLag(**values)


# --------------------------------------------------------------------------- checkpoints


def _stamps(keys: Iterable[tuple]) -> dict[tuple[str, str], list[pd.Timestamp]]:
    out: dict[tuple[str, str], list[pd.Timestamp]] = {}
    for race_id, pool, stamp in keys:
        out.setdefault((race_id, pool), []).append(stamp)
    return {pair: sorted(stamps) for pair, stamps in out.items()}


def _latest(stamps: list[pd.Timestamp], cutoff: pd.Timestamp) -> pd.Timestamp | None:
    found = [s for s in stamps if s <= cutoff]
    return found[-1] if found else None


def _agreement_frame(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(AGREEMENT_COLUMNS))
    for name in ("teamnave_stamp", "logged_stamp"):
        frame[name] = pd.to_datetime(frame[name], utc=True).dt.as_unit("ns")
    return frame.astype({"k": "int64", "same": "bool", "stamp_gap_min": "float64"})


def _gap(a: Any, b: Any) -> float:
    return (b - a).total_seconds() / 60 if a is not None and b is not None else math.nan


def _stamp_agreement(
    teamnave: pd.DataFrame,
    logged: pd.DataFrame,
    posts: Mapping[str, datetime],
    checkpoints: Iterable[int],
) -> pd.DataFrame:
    """Rule 1, #1132's stamp parity (module docstring)."""
    tn_frame = _teamnave_frame(teamnave, COMPARED)
    lg_frame = _logged_frame(logged, COMPARED.values())
    tn = _stamps(tn_frame[_KEY].drop_duplicates().itertuples(index=False, name=None))
    lg = _stamps(lg_frame[_KEY].drop_duplicates().itertuples(index=False, name=None))
    fetched = _first_fetch(lg_frame)
    rows = []
    for race_id, pool in sorted(set(tn) & set(lg)):
        if race_id not in posts:
            continue
        post = pd.Timestamp(posts[race_id]).tz_convert("UTC").as_unit("ns")
        for k in checkpoints:
            cutoff = post - pd.Timedelta(minutes=k)
            a, b = _latest(tn[(race_id, pool)], cutoff), _latest(lg[(race_id, pool)], cutoff)
            same = a == b
            if same:
                reason = None
            elif b is None or (a is not None and a > b):
                reason = "logger_miss"
            else:
                lag = (fetched[(race_id, pool, b)] - b).total_seconds()
                reason = "late_publication" if lag > LATE_PUBLICATION_S else "teamnave_cadence"
            rows.append((race_id, pool, int(k), a, b, bool(same), reason, _gap(a, b)))
    return _agreement_frame(rows)


def _none(values: Iterable[Any]) -> list[Any]:
    """`values` with every missing value (None, NaN, NaT) as None."""
    return [None if v is None or (not isinstance(v, str) and pd.isna(v)) else v for v in values]


def _when(values: pd.Series) -> list[datetime | None]:
    return [None if pd.isna(v) else v.to_pydatetime() for v in values]


def _board_rows(frame: pd.DataFrame, fetched: pd.Series | None) -> dict[tuple, list[dict]]:
    """Per (race_id, pool), `frame`'s rows (with `pool` and `stamp`) as `board_available` reads
    them: the stamp the page clock, out at `fetched` (None: no fetch time, out at stamp + the
    caller's lag), a scratched row "SCR", a missing price None; in `frame`'s order."""
    n = len(frame)
    status = _none(frame["status_raw"]) if "status_raw" in frame.columns else [None] * n
    if "scratched" in frame.columns:
        gone = [isinstance(v, bool | np.bool_) and bool(v) for v in frame["scratched"]]
        status = ["SCR" if g else s for g, s in zip(gone, status, strict=True)]
    columns = {
        "race_id": [str(v) for v in frame["race_id"]],
        "pool": [str(v) for v in frame["pool"]],
        "combination": [str(v) for v in frame["combination"]],
        "odds": _none(_column(frame, "odds")),
        "odds_hi": _none(_column(frame, "odds_hi")),
        "status_raw": status,
        "source_update_utc": _when(frame["stamp"]),
        "fetched_utc": [None] * n if fetched is None else _when(fetched),
    }
    out: dict[tuple, list[dict]] = {}
    for values in zip(*columns.values(), strict=True):
        row = dict(zip(columns, values, strict=True))
        out.setdefault((row["race_id"], row["pool"]), []).append(row)
    return out


def _availability_agreement(
    teamnave: pd.DataFrame,
    logged: pd.DataFrame,
    posts: Mapping[str, datetime],
    checkpoints: Iterable[int],
    lag_s: float,
) -> pd.DataFrame:
    """Rule 2, availability parity through `board_available` (module docstring)."""
    tn = _board_rows(_teamnave_frame(teamnave, COMPARED), None)
    lg_frame = _fetched_frame(logged, COMPARED.values()).sort_values("fetched", kind="stable")
    lg = _board_rows(lg_frame, lg_frame["fetched"])
    shift = timedelta(seconds=float(lag_s))
    rows = []
    for race_id, pool in sorted(set(tn) & set(lg)):
        if race_id not in posts:
            continue
        post = pd.Timestamp(posts[race_id]).tz_convert("UTC").to_pydatetime()
        tn_rows, lg_rows = tn[(race_id, pool)], lg[(race_id, pool)]
        logged_stamps = {stamp_of(row) for row in lg_rows}
        for k in checkpoints:
            cutoff = post - timedelta(minutes=k)
            decision = cutoff + shift
            a = board_available(tn_rows, race_id, pool, decision, lag_s=lag_s, cutoff_utc=cutoff)
            b = board_available(lg_rows, race_id, pool, decision, lag_s=0, cutoff_utc=cutoff)
            a, b = a.stamp_utc, b.stamp_utc
            same = a == b
            if same:
                reason = None
            elif b is None or (a is not None and a > b):  # Team-Nave's board is the later
                reason = "late_publication" if a in logged_stamps else "logger_miss"
            else:
                reason = "teamnave_cadence"
            rows.append((race_id, pool, int(k), a, b, bool(same), reason, _gap(a, b)))
    return _agreement_frame(rows)


def checkpoint_agreement(
    teamnave: pd.DataFrame,
    logged: pd.DataFrame,
    posts: Mapping[str, datetime],
    checkpoints: Iterable[int] = CHECKPOINTS,
    *,
    rule: int = 2,
    lag_s: float | None = None,
) -> pd.DataFrame:
    """One row per race of `posts` x pool both sources carry x k (module docstring): `rule` 2
    availability parity at `lag_s` (None: `load_lag()`'s), `rule` 1 #1132's stamp parity."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == 1:
        return _stamp_agreement(teamnave, logged, posts, checkpoints)
    lag = load_lag().lag_s if lag_s is None else float(lag_s)
    return _availability_agreement(teamnave, logged, posts, checkpoints, lag)


# --------------------------------------------------------------------------- the thinning


def read_teamnave(
    race_ids: Iterable[str], kinds: Iterable[str] = tuple(POOLS), *, extra: Iterable[str] = ()
) -> pd.DataFrame:
    """`teamnave_odds` rows of `race_ids` (JRA ids; others skipped) and `kinds`, development days
    only (`read_development`: a holdout day is never read); `extra` names further columns of
    `tables.SCHEMA` to read (#1257 reads `scratched`)."""
    columns = ["race_id", "kind", "stamp_label", "stamp_utc", "combination", "odds", "odds_hi"]
    columns += [name for name in extra if name not in columns]
    items = {}
    for race_id in dict.fromkeys(str(r) for r in race_ids):
        try:
            items[race_id] = cache.race(race_id)
        except ValueError:
            continue
    parts = []
    for year in sorted({item.day.year for item in items.values()}):
        ids = [r for r, item in items.items() if item.day.year == year]
        days = [items[r].day for r in ids]
        for kind in kinds:
            path = tables.table_path(kind, year)
            if not path.is_file():
                continue
            with pa.memory_map(str(path)) as handle:
                table = read_development(handle, COUNTRY, columns=columns, start=min(days),
                                         end=max(days), dated=True,
                                         where=ds.field("race_id").isin(pa.array(ids)))  # fmt: skip
            parts.append(table.to_pandas())
    if not parts:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})
    return pd.concat(parts, ignore_index=True)


def as_teamnave(rows: pd.DataFrame, teamnave: pd.DataFrame | None = None) -> pd.DataFrame:
    """The logged `rows` whose capture's (race_id, pool, source_update_utc) is a Team-Nave stamp of
    that race and pool, unchanged and in order: the series on Team-Nave's cadence. A row without a
    stamp (the final board) and a pool Team-Nave does not carry (POOLS) keep nothing. `teamnave`
    None: `read_teamnave` for the rows' races."""
    if rows.empty:
        return rows.copy()
    if teamnave is None:
        teamnave = read_teamnave(rows["race_id"])
    stamped = _teamnave_frame(teamnave, POOLS)
    have = set(stamped[_KEY].drop_duplicates().itertuples(index=False, name=None))
    stamps = _utc(rows["source_update_utc"])
    keep = [
        not pd.isna(s) and (str(r), str(p), s) in have
        for r, p, s in zip(rows["race_id"], rows["pool"], stamps, strict=True)
    ]
    return rows[np.asarray(keep, dtype=bool)]


# --------------------------------------------------------------------------- the run


@dataclass
class ParityRun:
    path: Path
    run_id: str
    holdout_days: int
    shares: pd.DataFrame
    gaps: pd.DataFrame
    days: list[date] = field(default_factory=list)
    adverse_shares: pd.DataFrame | None = None  # rule 2: the shares at adverse_lag_s
    lag: dict[str, Any] | None = None  # rule 2: the calibration written to the lag file


def family_spec(rule: int = 1) -> dict[str, Any]:
    """The plain-JSON spec a rule's family is frozen with (static): FAMILY_ID's for `rule` 1,
    FAMILY_ID_V2's for `rule` 2."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == 2:
        return {
            "family_id": FAMILY_ID_V2,
            "ticket": TICKET,
            "amended_by": 1147,
            "question": "is the board available by post - k + Team-Nave's lag, stamped <= post - "
            "k, the same board live and on Team-Nave",
            "days": f"every logged JRA day from {FIRST_DAY.isoformat()}; holdout days counted only",
            "pools": dict(COMPARED),
            "board": "(race_id, pool, JRA stamp): Team-Nave rlsdttm, the logger's "
            "source_update_utc",
            "rule": "board.availability.board_available at decision post - k + lag_s, cutoff "
            "post - k: Team-Nave out at stamp + lag_s, the logger at its first fetch",
            "lag": "the median first-fetch lag of the WIN boards both sources carry on the run's "
            "development days; the adverse lag their quantile (numpy, linear)",
            "adverse_quantile": ADVERSE_QUANTILE,
            "checkpoints": list(CHECKPOINTS),
            "reasons": ["logger_miss", "late_publication", "teamnave_cadence"],
            "metrics": [
                "agree_share at lag_s and at adverse_lag_s",
                "stamp_gap_min mean and median (logged less Team-Nave) at lag_s",
            ],
        }
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": "is the latest board stamped <= post - k the same board live and on Team-Nave",
        "days": f"every logged JRA day from {FIRST_DAY.isoformat()}; holdout days counted only",
        "pools": dict(COMPARED),
        "board": "(race_id, pool, JRA stamp): Team-Nave rlsdttm, the logger's source_update_utc",
        "checkpoints": list(CHECKPOINTS),
        "reasons": ["logger_miss", "late_publication", "teamnave_cadence"],
        "late_publication_s": LATE_PUBLICATION_S,
        "metrics": ["agree_share", "stamp_gap_min mean and median (logged less Team-Nave)"],
    }


def logged_days() -> list[date]:
    """The logged JRA days from FIRST_DAY (a folder of odds_snapshots/jra/)."""
    root = paths.data_dir() / "odds_snapshots" / "jra"
    if not root.is_dir():
        return []
    days = [date.fromisoformat(p.name) for p in root.iterdir()
            if p.is_dir() and _DAY_DIR.fullmatch(p.name)]  # fmt: skip
    return sorted(day for day in days if day >= FIRST_DAY)


def _jravan_posts(day: date) -> dict[str, datetime]:
    path = paths.processed_dir("jravan") / "races.parquet"
    if not path.is_file():
        return {}
    keep = ds.field("race_date") == pa.scalar(day, pa.date32())
    table = pq.read_table(path, columns=["race_id", "post_time_local"], filters=keep)
    out = {}
    for race_id, post in zip(table["race_id"].to_pylist(), table["post_time_local"].to_pylist(),
                             strict=True):  # fmt: skip
        at = fetch.post_utc(day, post)
        if at is not None:
            out[str(race_id)] = at
    return out


def _read_day(day: date) -> tuple[pd.DataFrame, dict[str, datetime]]:
    """A development day's logged rows of COMPARED's pools and its post times (each meeting's
    sidecar, else the jravan races table)."""
    folder = paths.odds_snapshot_path("jra", day.isoformat(), "X").parent
    rows: list[dict[str, Any]] = []
    sidecars: dict[str, dict[int, datetime]] = {}
    wanted = set(COMPARED.values())
    keys = ("race_id", "pool", "combination", "odds", "odds_hi", "snapshot_utc", "fetched_utc",
            "source_update_utc")  # fmt: skip
    for log in sorted(folder.iterdir()):
        found = _VENUE_LOG.fullmatch(log.name)
        if found is None:
            continue
        sidecars[found[1]] = odds_log.read_post_times(folder / f"{found[1]}.races.json")
        for row in odds_log.read_rows(log):
            if row.get("pool") in wanted and str(row.get("race_id", "")).startswith("jra:"):
                rows.append({key: row.get(key) for key in keys})
    logged = pd.DataFrame(rows, columns=list(keys))
    posts: dict[str, datetime] = {}
    stored: dict[str, datetime] | None = None
    for race_id in dict.fromkeys(logged["race_id"]):
        _, _, venue, number = str(race_id).split(":")
        at = sidecars.get(venue, {}).get(int(number))
        if at is None:
            stored = _jravan_posts(day) if stored is None else stored
            at = stored.get(str(race_id))
        if at is not None:
            posts[str(race_id)] = at
    return logged, posts


def shares(agreement: pd.DataFrame) -> pd.DataFrame:
    """Per pool and k: `races`, `agree` and `share` of `agreement`'s rows."""
    columns = ["pool", "k", "races", "agree", "share"]
    if agreement.empty:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})
    out = agreement.groupby(["pool", "k"], sort=False)["same"].agg(["size", "sum"]).reset_index()
    out = out.rename(columns={"size": "races", "sum": "agree"})
    out = out.astype({"races": "int64", "agree": "int64"})
    out["share"] = out["agree"] / out["races"]
    return _ordered(out)[columns]


def stamp_gaps(agreement: pd.DataFrame) -> pd.DataFrame:
    """Per pool and k, `stamp_gap_min` over the rows with a board on both sides: n, mean, median
    (minutes, the logger's chosen stamp less Team-Nave's; > 0: Team-Nave's is older)."""
    columns = ["pool", "k", "n", "mean_min", "median_min"]
    both = agreement[agreement["stamp_gap_min"].notna()]
    if both.empty:
        return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})
    grouped = both.groupby(["pool", "k"], sort=False)["stamp_gap_min"]
    out = grouped.agg(["size", "mean", "median"]).reset_index()
    out = out.rename(columns={"size": "n", "mean": "mean_min", "median": "median_min"})
    return _ordered(out)[columns]


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    order = {pool: n for n, pool in enumerate(COMPARED.values())}
    ranked = frame.assign(_p=frame["pool"].map(order), _k=-frame["k"].astype("int64"))
    return ranked.sort_values(["_p", "_k"], kind="stable").drop(columns=["_p", "_k"])


def _markdown(frame: pd.DataFrame, formats: Mapping[str, str] | None = None) -> list[str]:
    formats = formats or {}
    head = list(frame.columns)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in frame.itertuples(index=False):
        cells = []
        for name, value in zip(head, row, strict=True):
            if value is None or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
                cells.append("")
            elif isinstance(value, pd.Timestamp):
                cells.append(value.tz_convert(fetch.TOKYO).strftime("%H:%M"))
            else:
                cells.append(format(value, formats.get(name, "")))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _method(rule: int, calibration: Mapping[str, Any] | None) -> list[str]:
    """The report's paragraph on how a checkpoint's boards are chosen and compared."""
    if rule == 1:
        return [
            "A board is (race, pool, JRA stamp). At post - k each side's board is its latest "
            "stamped at or before post - k; `share` is the share of races where both are the same "
            "board. Reasons: logger_miss (Team-Nave's is later), teamnave_cadence (the logger's is "
            f"later, fetched on time), late_publication (the logger's is later, first fetched over "
            f"{LATE_PUBLICATION_S:.0f} s after its stamp).",
        ]
    lag = calibration or {}
    return [
        "A board is (race, pool, JRA stamp). At post - k each side's board is the one "
        "board_available names at the decision post - k + lag_s, cutoff post - k: Team-Nave's out "
        "at its stamp + lag_s, the logger's at its first fetch. `share` is the share of races "
        "where both are the same board. Reasons: logger_miss (Team-Nave's is later and the logger "
        "never fetched it), late_publication (Team-Nave's is later and the logger fetched it only "
        "after the decision), teamnave_cadence (the logger's is later).",
        "",
        "## Team-Nave's lag",
        "",
        f"Calibrated on the WIN boards both sources carry ({lag.get('n_boards')} boards): lag_s "
        f"{lag.get('lag_s', math.nan):.1f} s (the median first-fetch lag), adverse_lag_s "
        f"{lag.get('adverse_lag_s', math.nan):.1f} s (quantile {lag.get('quantile')}). Written "
        f"privately to `reports/{LAG_FILE}`.",
    ]


def _render(
    run_id: str,
    days: list[date],
    held: int,
    matches: pd.DataFrame,
    agreement: pd.DataFrame,
    *,
    rule: int = 1,
    calibration: Mapping[str, Any] | None = None,
    adverse: pd.DataFrame | None = None,
) -> str:
    status = matches.groupby(["pool", "status"]).size().unstack(fill_value=0)
    status = status.reindex(columns=list(STATUSES), fill_value=0).reset_index()
    lags = matches[matches["lag_s"].notna()].groupby("pool")["lag_s"]
    lag = lags.agg(lag_s_median="median", lag_s_p90=lambda s: s.quantile(0.9)).reset_index()
    per_day = agreement.assign(day=[r.split(":")[1] for r in agreement["race_id"]])
    per_day = per_day.pivot_table(index=["day", "pool"], columns="k", values="same",
                                  aggfunc="mean").reset_index()  # fmt: skip
    per_day.columns = [c if isinstance(c, str) else f"share_t{c}" for c in per_day.columns]
    flagged = agreement[~agreement["same"]][
        ["race_id", "pool", "k", "teamnave_stamp", "logged_stamp", "reason"]
    ]
    family, ticket = (FAMILY_ID, "#1132") if rule == 1 else (FAMILY_ID_V2, "#1132, #1147")
    sensitivity = []
    if adverse is not None:
        sensitivity = [
            "## Adverse-lag sensitivity: share agreeing at adverse_lag_s",
            "",
            *_markdown(shares(adverse), {"share": ".3f"}),
            "",
        ]
    lines = [
        f"# The live logger against Team-Nave ({ticket})",
        "",
        f"Run `{run_id}`, family `{family}`. Private: built on Team-Nave (withheld), our JRA "
        "odds logs and the jravan post times; never copy a figure into the repository.",
        "",
        f"Development days: {', '.join(d.isoformat() for d in days) or 'none'}. "
        f"Holdout days: {held} (counted only, never read).",
        "",
        *_method(rule, calibration),
        "",
        "## Share agreeing per checkpoint",
        "",
        *_markdown(shares(agreement), {"share": ".3f"}),
        "",
        *sensitivity,
        "## stamp_gap_min: is Team-Nave's board at post - k older?",
        "",
        "The logger's chosen stamp less Team-Nave's, minutes, over the races with a board on both "
        "sides (> 0: Team-Nave's is older).",
        "",
        *_markdown(stamp_gaps(agreement), {"mean_min": ".2f", "median_min": ".2f"}),
        "",
        "## Boards matched by stamp",
        "",
        *_markdown(status),
        "",
        "lag_s: seconds from a board's stamp to the logger's first fetch of it.",
        "",
        *_markdown(lag, {"lag_s_median": ".1f", "lag_s_p90": ".1f"}),
        "",
        "## Per day",
        "",
        *_markdown(per_day, {c: ".3f" for c in per_day.columns if c.startswith("share_")}),
        "",
        "## Races whose checkpoint boards differ",
        "",
        "Stamps in JST.",
        "",
        *_markdown(flagged),
        "",
    ]
    return "\n".join(lines)


def _metrics(agreement: pd.DataFrame, adverse: pd.DataFrame | None = None) -> list[FoldMetric]:
    out = []
    for row in shares(agreement).itertuples(index=False):
        out.append(FoldMetric(row.pool, f"agree_share_t{row.k}", float(row.share), None, None,
                              int(row.races)))  # fmt: skip
    for row in stamp_gaps(agreement).itertuples(index=False):
        for name in ("mean_min", "median_min"):
            out.append(FoldMetric(row.pool, f"stamp_gap_{name}_t{row.k}", float(getattr(row, name)),
                                  None, None, int(row.n)))  # fmt: skip
    if adverse is not None:
        for row in shares(adverse).itertuples(index=False):
            out.append(FoldMetric(row.pool, f"adverse_agree_share_t{row.k}", float(row.share),
                                  None, None, int(row.races)))  # fmt: skip
    return out


def _record(
    days: list[date],
    held: int,
    metrics: list[FoldMetric],
    status: str,
    notes: dict[str, str],
    *,
    rule: int = 1,
    calibration: Mapping[str, Any] | None = None,
) -> RunRecord:
    try:
        git_sha = _git_sha()
    except RuntimeError:
        git_sha = "unknown"
    params: dict[str, Any] = {
        "spec_hash": _spec_hash(family_spec(rule)),
        "days": [d.isoformat() for d in days],
        "holdout_days": held,
        "checkpoints": list(CHECKPOINTS),
    }
    if rule == 1:
        params["late_publication_s"] = LATE_PUBLICATION_S
    else:
        lag = calibration or {}
        params.update(
            lag_s=lag.get("lag_s"),
            adverse_lag_s=lag.get("adverse_lag_s"),
            adverse_quantile=ADVERSE_QUANTILE,
            n_boards=lag.get("n_boards"),
        )
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID if rule == 1 else FAMILY_ID_V2,
        variant=VARIANT if rule == 1 else VARIANT_V2,
        ticket=TICKET,
        git_sha=git_sha,
        data_builds={},
        sources=SOURCES,
        fold_scheme=FOLD_SCHEME,
        components={"matcher": "teamnave.parity.checkpoint_agreement"},
        params=params,
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def _day_frames(day: date) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, datetime]] | None:
    """A development day's Team-Nave rows, logged rows and posts; None without both."""
    logged, posts = _read_day(day)
    teamnave = read_teamnave(logged["race_id"], COMPARED)
    if teamnave.empty or logged.empty:
        return None
    return teamnave, logged, posts


def run(
    *,
    days: Iterable[date] | None = None,
    registry: Registry | None = None,
    path: str | Path | None = None,
    rule: int = 2,
) -> ParityRun:
    """The parity run over `days` (None: `logged_days()`): a holdout day counted and never read,
    the report through `write_report` (default `$HORSETRACK_DATA_DIR/reports/teamnave-parity.md`),
    one registry record. `rule` 2 (FAMILY_ID_V2) first calibrates Team-Nave's lag on the
    development days and writes it to `lag_path()`, then scores availability parity at `lag_s`
    (`shares`) and at `adverse_lag_s` (`adverse_shares`); `rule` 1 is #1132's stamp parity
    (FAMILY_ID). A failure is recorded as a failed run, then raised."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    registry = default_registry(COUNTRY) if registry is None else registry
    registry.freeze_family(FAMILY_ID if rule == 1 else FAMILY_ID_V2, family_spec(rule))
    notes = {"run_utc": datetime.now(timezone.utc).isoformat()}
    developed: list[date] = []
    held = 0
    calibration: dict[str, Any] | None = None
    try:
        for day in logged_days() if days is None else sorted(set(days)):
            if is_holdout_day(COUNTRY, day):
                held += 1
            else:
                developed.append(day)
        matches, agreement, adverse, compared = [], [], [], []
        for day in developed:
            frames = _day_frames(day)
            if frames is None:
                continue
            teamnave, logged, posts = frames
            matches.append(match_boards(teamnave, logged))
            if rule == 1:
                agreement.append(checkpoint_agreement(teamnave, logged, posts, rule=1))
            else:
                compared.append(day)
        if compared:  # rule 2: the lag is known only once every development day is matched
            calibration = _calibration(pd.concat(matches, ignore_index=True), ADVERSE_QUANTILE)
            for day in compared:  # read again rather than held: a day's logs are large
                frames = _day_frames(day)
                if frames is None:
                    continue
                teamnave, logged, posts = frames
                for lag_s, into in ((calibration["lag_s"], agreement),
                                    (calibration["adverse_lag_s"], adverse)):  # fmt: skip
                    into.append(checkpoint_agreement(teamnave, logged, posts, lag_s=lag_s))
        agreed = pd.concat(agreement, ignore_index=True) if agreement else pd.DataFrame()
        if agreed.empty:
            raise NoComparableRace("no race and pool carried by both sources on the days read")
        flipped = pd.concat(adverse, ignore_index=True) if rule == 2 else None
        matched = pd.concat(matches, ignore_index=True)
        metrics = _metrics(agreed, flipped)
        record = _record(developed, held, metrics, "scored", notes, rule=rule,
                         calibration=calibration)  # fmt: skip
        run_id = _sha256(_canonical(_record_data(record)))
        target = Path(path) if path is not None else paths.reports_dir() / REPORT_NAME
        text = _render(run_id, developed, held, matched, agreed, rule=rule,
                       calibration=calibration, adverse=flipped)  # fmt: skip
        written = write_report(target, text, sources=SOURCES)
        if calibration is not None:
            write_lag_file({**calibration, "days": [d.isoformat() for d in compared]})
        registry.append(record)
    except Exception as exc:
        error = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record(developed, held, [], "failed", error, rule=rule,
                                calibration=calibration))  # fmt: skip
        raise
    return ParityRun(
        written,
        run_id,
        held,
        shares(agreed),
        stamp_gaps(agreed),
        developed,
        None if flipped is None else shares(flipped),
        calibration,
    )


def summary_lines(result: ParityRun) -> list[str]:
    """The command's lines: the report, the run, Team-Nave's lag (rule 2) and the shares agreeing
    per pool and k (and at the adverse lag)."""
    lines = [f"wrote {result.path}", f"run {result.run_id}; holdout days {result.holdout_days}"]
    if result.lag is not None:
        lines.append(
            f"Team-Nave lag_s {result.lag['lag_s']:.1f}, adverse_lag_s "
            f"{result.lag['adverse_lag_s']:.1f} over {result.lag['n_boards']} boards; wrote "
            f"{lag_path()}"
        )
    adverse = {}
    if result.adverse_shares is not None:
        adverse = {(r.pool, r.k): r for r in result.adverse_shares.itertuples(index=False)}
    for row in result.shares.itertuples(index=False):
        line = f"  {row.pool} t-{row.k}: {row.agree}/{row.races} agree ({row.share:.3f})"
        other = adverse.get((row.pool, row.k))
        if other is not None:
            line += f"; at the adverse lag {other.agree}/{other.races} ({other.share:.3f})"
        lines.append(line)
    return lines
