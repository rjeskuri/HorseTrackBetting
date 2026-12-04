"""The live logger against Team-Nave, board by board and per checkpoint (#1132; docs/specs/
teamnave.md, Forward capture).

A board is one (race_id, pool, JRA stamp): Team-Nave's `stamp_utc` (rlsdttm; PRE-LAST-ODDS and
LAST-ODDS have no stamp and are no board) and the logger's `source_update_utc` (a capture without
one, the final board, is no board). Its prices are its priced combinations (odds not null; the
logger's `__pool__` rows never) with `odds` and `odds_hi`; the logger's prices of a stamp are its
first capture's. The pools both sources carry are COMPARED (Team-Nave kind -> logger pool).

- `match_boards`: every board of either source once, "identical", "different", "teamnave_only"
  or "logged_only", and `lag_s`, the seconds from the stamp to the logger's first fetch of it.
- `checkpoint_agreement`: per race and pool both sources carry and k in CHECKPOINTS, each side's
  latest stamp <= post - k (inclusive); `same` when they are equal (both without one: same, there
  is no board on either side), else `reason`: "logger_miss" (Team-Nave's is the later: the logger
  never had that board), "late_publication" (the logger's is the later and its first fetch came
  more than LATE_PUBLICATION_S after its stamp: JRA's page showed it late, so a 2-minute poll
  could pass it by), "teamnave_cadence" (the logger's is the later, fetched on time: Team-Nave's
  2-minute cadence has no board at that stamp). `stamp_gap_min`, the logger's chosen stamp less
  Team-Nave's in minutes (> 0: Team-Nave's board at k is older).
- `as_teamnave`: a live series thinned to the stamps Team-Nave has (POOLS, every kind it carries).
- `run`: every logged day from FIRST_DAY, a holdout day counted and never read; the private report
  through `write_report` and one registry record per run, failures included.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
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
from horsetrack.countries.japan.teamnave import cache, fetch, tables

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 1132, "P1132"
FAMILY_ID = "japan-teamnave-parity-v1"
VARIANT = "latest-stamp-at-or-before-post-minus-k"
SOURCES = ("teamnave", "jra", "jravan")
FOLD_SCHEME = "in-sample:development-days"
FIRST_DAY = date(2026, 11, 21)
CHECKPOINTS = (11, 6, 5, 4, 3, 2, 1)
COMPARED = {"TAN": "WIN", "FUKU": "PLACE", "UMAFUKU": "QUINELLA", "WIDE": "QUINELLA_PLACE"}
POOLS = {**COMPARED, "WAKU": "BRACKET_QUINELLA", "UMATAN": "FORECAST", "SANFUKU": "TRIO"}
ORDERED = ("FORECAST",)  # combinations in finishing order; the others sorted
LATE_PUBLICATION_S = 120.0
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


def _logged_frame(logged: pd.DataFrame, pools: Iterable[str]) -> pd.DataFrame:
    """The logger's stamped combination rows of `pools` with `stamp` and `fetched` (fetched_utc,
    else snapshot_utc), each stamp kept to its first capture."""
    keep = logged["pool"].isin(list(pools)) & (logged["combination"] != odds_log.POOL_TOTAL)
    frame = logged[keep]
    fetched = _utc(frame["snapshot_utc"])
    if "fetched_utc" in frame.columns:
        fetched = _utc(frame["fetched_utc"]).fillna(fetched)
    frame = frame.assign(stamp=_utc(frame["source_update_utc"]), fetched=fetched)
    frame = frame[frame["stamp"].notna()]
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


# --------------------------------------------------------------------------- checkpoints


def _stamps(keys: Iterable[tuple]) -> dict[tuple[str, str], list[pd.Timestamp]]:
    out: dict[tuple[str, str], list[pd.Timestamp]] = {}
    for race_id, pool, stamp in keys:
        out.setdefault((race_id, pool), []).append(stamp)
    return {pair: sorted(stamps) for pair, stamps in out.items()}


def _latest(stamps: list[pd.Timestamp], cutoff: pd.Timestamp) -> pd.Timestamp | None:
    found = [s for s in stamps if s <= cutoff]
    return found[-1] if found else None


def checkpoint_agreement(
    teamnave: pd.DataFrame,
    logged: pd.DataFrame,
    posts: Mapping[str, datetime],
    checkpoints: Iterable[int] = CHECKPOINTS,
) -> pd.DataFrame:
    """One row per race of `posts` x pool both sources carry x k (see the module docstring)."""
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
            gap = (b - a).total_seconds() / 60 if a is not None and b is not None else math.nan
            rows.append((race_id, pool, int(k), a, b, bool(same), reason, gap))
    frame = pd.DataFrame(rows, columns=list(AGREEMENT_COLUMNS))
    for name in ("teamnave_stamp", "logged_stamp"):
        frame[name] = pd.to_datetime(frame[name], utc=True).dt.as_unit("ns")
    return frame.astype({"k": "int64", "same": "bool", "stamp_gap_min": "float64"})


# --------------------------------------------------------------------------- the thinning


def read_teamnave(race_ids: Iterable[str], kinds: Iterable[str] = tuple(POOLS)) -> pd.DataFrame:
    """`teamnave_odds` rows of `race_ids` (JRA ids; others skipped) and `kinds`, development days
    only (`read_development`: a holdout day is never read)."""
    columns = ["race_id", "kind", "stamp_label", "stamp_utc", "combination", "odds", "odds_hi"]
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


def family_spec() -> dict[str, Any]:
    """The plain-JSON spec the family is frozen with (static)."""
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


def _render(
    run_id: str,
    days: list[date],
    held: int,
    matches: pd.DataFrame,
    agreement: pd.DataFrame,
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
    lines = [
        "# The live logger against Team-Nave (#1132)",
        "",
        f"Run `{run_id}`, family `{FAMILY_ID}`. Private: built on Team-Nave (withheld), our JRA "
        "odds logs and the jravan post times; never copy a figure into the repository.",
        "",
        f"Development days: {', '.join(d.isoformat() for d in days) or 'none'}. "
        f"Holdout days: {held} (counted only, never read).",
        "",
        "A board is (race, pool, JRA stamp). At post - k each side's board is its latest stamped "
        "at or before post - k; `share` is the share of races where both are the same board. "
        "Reasons: logger_miss (Team-Nave's is later), teamnave_cadence (the logger's is later, "
        f"fetched on time), late_publication (the logger's is later, first fetched over "
        f"{LATE_PUBLICATION_S:.0f} s after its stamp).",
        "",
        "## Share agreeing per checkpoint",
        "",
        *_markdown(shares(agreement), {"share": ".3f"}),
        "",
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


def _metrics(agreement: pd.DataFrame) -> list[FoldMetric]:
    out = []
    for row in shares(agreement).itertuples(index=False):
        out.append(FoldMetric(row.pool, f"agree_share_t{row.k}", float(row.share), None, None,
                              int(row.races)))  # fmt: skip
    for row in stamp_gaps(agreement).itertuples(index=False):
        for name in ("mean_min", "median_min"):
            out.append(FoldMetric(row.pool, f"stamp_gap_{name}_t{row.k}", float(getattr(row, name)),
                                  None, None, int(row.n)))  # fmt: skip
    return out


def _record(
    days: list[date], held: int, metrics: list[FoldMetric], status: str, notes: dict[str, str]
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
        data_builds={},
        sources=SOURCES,
        fold_scheme=FOLD_SCHEME,
        components={"matcher": "teamnave.parity.checkpoint_agreement"},
        params={
            "spec_hash": _spec_hash(family_spec()),
            "days": [d.isoformat() for d in days],
            "holdout_days": held,
            "checkpoints": list(CHECKPOINTS),
            "late_publication_s": LATE_PUBLICATION_S,
        },
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def run(
    *,
    days: Iterable[date] | None = None,
    registry: Registry | None = None,
    path: str | Path | None = None,
) -> ParityRun:
    """The parity run over `days` (None: `logged_days()`): a holdout day counted and never read,
    the report through `write_report` (default `$HORSETRACK_DATA_DIR/reports/teamnave-parity.md`),
    one registry record. A failure is recorded as a failed run, then raised."""
    registry = default_registry(COUNTRY) if registry is None else registry
    registry.freeze_family(FAMILY_ID, family_spec())
    notes = {"run_utc": datetime.now(timezone.utc).isoformat()}
    developed: list[date] = []
    held = 0
    try:
        for day in logged_days() if days is None else sorted(set(days)):
            if is_holdout_day(COUNTRY, day):
                held += 1
            else:
                developed.append(day)
        matches, agreement = [], []
        for day in developed:
            logged, posts = _read_day(day)
            teamnave = read_teamnave(logged["race_id"], COMPARED)
            if teamnave.empty or logged.empty:
                continue
            matches.append(match_boards(teamnave, logged))
            agreement.append(checkpoint_agreement(teamnave, logged, posts))
        agreed = pd.concat(agreement, ignore_index=True) if agreement else pd.DataFrame()
        if agreed.empty:
            raise NoComparableRace("no race and pool carried by both sources on the days read")
        matched = pd.concat(matches, ignore_index=True)
        record = _record(developed, held, _metrics(agreed), "scored", notes)
        run_id = _sha256(_canonical(_record_data(record)))
        target = Path(path) if path is not None else paths.reports_dir() / REPORT_NAME
        text = _render(run_id, developed, held, matched, agreed)
        written = write_report(target, text, sources=SOURCES)
        registry.append(record)
    except Exception as exc:
        error = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record(developed, held, [], "failed", error))
        raise
    return ParityRun(written, run_id, held, shares(agreed), stamp_gaps(agreed), developed)


def summary_lines(result: ParityRun) -> list[str]:
    """The command's lines: the report, the run and the shares agreeing per pool and k."""
    lines = [f"wrote {result.path}", f"run {result.run_id}; holdout days {result.holdout_days}"]
    for row in result.shares.itertuples(index=False):
        lines.append(f"  {row.pool} t-{row.k}: {row.agree}/{row.races} agree ({row.share:.3f})")
    return lines
