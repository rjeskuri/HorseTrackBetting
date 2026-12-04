"""The private Team-Nave coverage report (#1129; docs/specs/teamnave.md, Coverage).

`board_shares(races)`, per year: `races`, the development races of `races` (race_list's shape)
with a Win (TAN) reply in `teamnave_odds` and in no vendor gap; `share_t1` ... `share_t4`, the
share of those with a timed Win snapshot stamped exactly at post - k minutes (the post from the
race day and `post_time_local`, JST); `final_only` and `partial`, the development races with a Win
reply in each kind of vendor gap (`gaps.vendor_gap`), kept out of `races` and the shares whole. The
table is read through `core.eval.holdout.read_development`, so a holdout day is never read, and a
holdout day's race counts nowhere. `write(races)` writes the report, with the races pulled per year
and kind (`fetch.status` of the development races), through `write_report` under
`$HORSETRACK_DATA_DIR/reports/` (Team-Nave and the jravan post times: withheld).
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day, read_development
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.teamnave import cache, fetch, gaps, tables

COUNTRY = "japan"
TOKYO = ZoneInfo("Asia/Tokyo")
OFFSETS = (1, 2, 3, 4)  # minutes before the post
REPORT_NAME = "teamnave-coverage.md"
SOURCES = ("teamnave", "jravan")
SHARE_COLUMNS = ("year", "races", *(f"share_t{k}" for k in OFFSETS), "final_only", "partial")


def _development(races: pd.DataFrame) -> pd.DataFrame:
    """The rows of `races` on development days, each race once."""
    frame = races.drop_duplicates("race_id")
    days = [cache.race(r).day for r in frame["race_id"]]
    held = {day: bool(is_holdout_day(COUNTRY, day)) for day in set(days)}
    return frame[[not held[day] for day in days]]


def _post_utc(day: date, post: object) -> datetime | None:
    try:
        hours, minutes = (int(part) for part in str(post).strip().split(":"))
        local = datetime.combine(day, dtime(hours, minutes), TOKYO)
    except (TypeError, ValueError):
        return None
    return local.astimezone(timezone.utc)


def _win_stamps(years: set[int]) -> dict[str, set[datetime]]:
    """race_id -> its timed Win stamps, for every development race with a Win row."""
    out: dict[str, set[datetime]] = defaultdict(set)
    for year in sorted(years):
        path = tables.table_path("TAN", year)
        if not path.is_file():
            continue
        with pa.memory_map(str(path)) as handle:
            table = read_development(handle, COUNTRY, columns=["race_id", "stamp_utc"], dated=True)
        pairs = table.group_by(["race_id", "stamp_utc"]).aggregate([])
        for race_id, stamp in zip(
            pairs["race_id"].to_pylist(), pairs["stamp_utc"].to_pylist(), strict=True
        ):
            stamps = out[str(race_id)]
            if stamp is not None:
                stamps.add(stamp.astimezone(timezone.utc))
    return out


def board_shares(races: pd.DataFrame) -> pd.DataFrame:
    """Per year, the Win board's coverage at post - k (see the module docstring)."""
    dev = _development(races)
    items = [cache.race(r) for r in dev["race_id"]]
    stamps = _win_stamps({item.day.year for item in items})
    tally: dict[int, dict[str, float]] = {}
    for item, post in zip(items, dev["post_time_local"], strict=True):
        if item.race_id not in stamps:
            continue
        year = tally.setdefault(item.day.year, defaultdict(float))
        gap = gaps.vendor_gap(item.day, item.venue, item.race_no)
        if gap is not None:
            year[gap] += 1
            continue
        year["races"] += 1
        at = _post_utc(item.day, post)
        for k in OFFSETS:
            if at is not None and at - timedelta(minutes=k) in stamps[item.race_id]:
                year[f"hit_t{k}"] += 1
    rows = []
    for year, counts in sorted(tally.items()):
        n = int(counts["races"])
        row: dict[str, float] = {"year": year, "races": n}
        for k in OFFSETS:
            row[f"share_t{k}"] = counts[f"hit_t{k}"] / n if n else math.nan
        row["final_only"], row["partial"] = int(counts[gaps.FINAL_ONLY]), int(counts[gaps.PARTIAL])
        rows.append(row)
    return pd.DataFrame(rows, columns=list(SHARE_COLUMNS))


def _markdown(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> list[str]:
    formats = formats or {}
    head = list(frame.columns)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in frame.itertuples(index=False):
        cells = [
            format(value, formats.get(name, "")) for name, value in zip(head, row, strict=True)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(races: pd.DataFrame) -> str:
    """The report's text: development races only."""
    dev = _development(races)
    pulled = fetch.status(dev)
    shares = board_shares(dev)
    lines = [
        "# Team-Nave odds history: coverage",
        "",
        "Private: built on Team-Nave (withheld) and the jravan post times; holdout days left out.",
        "",
        "## Races pulled per year and kind",
        "",
        "pulled: a reply with rows; empty: a reply with none (the pool not sold); failed: no "
        "reply, a failure recorded; pending: neither; abandoned: a race jravan marks abandoned "
        "(never asked for); no_race: the vendor answered ret -100, no such race (#1137); "
        "not_pulled: SANTAN (#1131). Vendor gaps are in the next table.",
        "",
        *_markdown(pulled),
        "",
        "## The Win board at post - k",
        "",
        "races: development races with a Win reply outside the vendor's gaps; share_tk: the share "
        "with a Win snapshot stamped exactly at post - k minutes; final_only, partial: the races "
        "with a Win reply in each kind of vendor gap, kept out of races and the shares.",
        "",
        *_markdown(shares, {f"share_t{k}": ".3f" for k in OFFSETS}),
        "",
    ]
    return "\n".join(lines)


def write(races: pd.DataFrame, *, path: str | Path | None = None) -> Path:
    """The report through `write_report` (default `$HORSETRACK_DATA_DIR/reports/`)."""
    target = Path(path) if path is not None else paths.reports_dir() / REPORT_NAME
    return write_report(target, render(races), sources=SOURCES)
