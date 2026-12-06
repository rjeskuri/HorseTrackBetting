"""Synthetic rows and a file-open spy for the #1257 tests (test_logger_lag*.py).

Everything is made up here (D21): no real JRA, JRA-VAN or Team-Nave figure. Logged rows mirror
the raw venue log (`odds_log.append_capture`: ISO text instants, `source_update_utc` the page
clock, `fetched_utc` the response time, `__pool__` rows); JRA-VAN rows mirror
`logger.compact.SCHEMA` (`snapshot_utc` the 発表 minute, `fetched_utc` null); Team-Nave rows mirror
`teamnave.tables.SCHEMA` (`kind`, `stamp_utc`, `scratched`).
"""

from __future__ import annotations

import builtins
import gzip
import io
import os
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

UTC = timezone.utc
FINAL_TEXT = "最終オッズ"
LOGGED_COLUMNS = ("race_id", "pool", "combination", "odds", "odds_hi", "investment", "status_raw",
                  "snapshot_utc", "fetched_utc", "source_update_utc", "page_state")  # fmt: skip
SNAPSHOT_AFTER_FETCH_S = 2  # the logger's snapshot_utc trails its fetch; only fetched_utc times


def at(day: date, hh: int, mm: int, ss: float = 0.0) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC) + timedelta(seconds=ss)


def ts(value: datetime | str) -> pd.Timestamp:
    out = pd.Timestamp(value)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def iso(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).isoformat()


Price = float | tuple[float, float] | str | None  # odds, (odds, odds_hi), "SCR", None unpriced


def capture(
    race_id: str,
    pool: str,
    stamp: datetime | None,
    fetched: datetime | None,
    prices: Mapping[str, Price],
    *,
    final: bool = False,
) -> list[dict[str, Any]]:
    """One logged capture of one pool, as the raw venue log holds it: per combination a row
    (`prices[c]` a price, (low, high), "SCR" scratched, or None unpriced) and a `__pool__` row.
    `stamp` None with `final` is the final board (no page clock, 最終オッズ)."""
    snapshot = None if fetched is None else fetched + timedelta(seconds=SNAPSHOT_AFTER_FETCH_S)
    base = {
        "race_id": race_id,
        "pool": pool,
        "snapshot_utc": iso(snapshot),
        "fetched_utc": iso(fetched),
        "source_update_utc": iso(stamp),
        "page_state": FINAL_TEXT if final else None,
        "investment": None,
    }
    rows = []
    for combination, price in prices.items():
        odds, high, status = price, None, None
        if isinstance(price, tuple):
            odds, high = price
        elif price == "SCR":
            odds, status = None, "SCR"
        rows.append(
            {
                **base,
                "combination": combination,
                "odds": odds,
                "odds_hi": high,
                "status_raw": status,
            }  # fmt: skip
        )
    rows.append(
        {
            **base,
            "combination": "__pool__",
            "odds": None,
            "odds_hi": None,
            "status_raw": None,
            "investment": 1_000_000.0,
        }  # fmt: skip
    )
    return rows


def logged_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Raw log rows as the run reads them (`odds_log.read_rows`, one dict per row) in a frame."""
    return pd.DataFrame(rows, columns=list(LOGGED_COLUMNS))


def jravan_rows(
    race_id: str,
    pool: str,
    stamp: datetime,
    prices: Mapping[str, Price],
    *,
    post: datetime | None = None,
) -> list[dict[str, Any]]:
    """One JRA-VAN board of one pool in `logger.compact.SCHEMA`'s columns: "****" a scratched
    runner (odds null), "0000" an unpriced one (no votes; odds null)."""
    _, _, venue, number = race_id.split(":")
    base = {
        "race_id": race_id,
        "venue": venue,
        "race_no": int(number),
        "pool": pool,
        "snapshot_utc": stamp,
        "fetched_utc": None,
        "post_utc": post,
        "minutes_to_post": None if post is None else (post - stamp).total_seconds() / 60,
        "investment": None,
        "is_final_capture": False,
        "dividend": None,
        "is_refund": None,
    }
    rows = []
    for combination, price in prices.items():
        odds, high, status = price, None, None
        if isinstance(price, tuple):
            odds, high = price
        elif price == "SCR":
            odds, status = None, "****"
        elif price is None:
            status = "0000"
        rows.append(
            {
                **base,
                "combination": combination,
                "odds": odds,
                "odds_hi": high,
                "status_raw": status,
            }  # fmt: skip
        )
    rows.append(
        {
            **base,
            "combination": "__pool__",
            "odds": None,
            "odds_hi": None,
            "status_raw": None,
            "investment": 2_000_000.0,
        }  # fmt: skip
    )
    return rows


def teamnave_rows(
    race_id: str, kind: str, stamp: datetime, prices: Mapping[str, Price]
) -> list[dict[str, Any]]:
    """One Team-Nave timed snapshot of one kind in `teamnave.tables.SCHEMA`'s columns: "SCR" a
    scratched combination (取消: odds null, scratched), None an unpriced one."""
    day = date.fromisoformat(race_id.split(":")[1])
    label = stamp.astimezone(timezone(timedelta(hours=9))).strftime("%Y%m%d%H%M")
    rows = []
    for combination, price in prices.items():
        odds, high, scratched = price, None, False
        if isinstance(price, tuple):
            odds, high = price
        elif price == "SCR":
            odds, scratched = None, True
        rows.append(
            {
                "race_id": race_id,
                "race_date": day,
                "kind": kind,
                "seq": 0,
                "stamp_label": label,
                "stamp_utc": stamp,
                "combination": combination,
                "odds": odds,
                "odds_hi": high,
                "scratched": scratched,
                "is_holdout_day": False,
            }  # fmt: skip
        )
    return rows


# --------------------------------------------------------------------------- file spies


class ForbiddenRead(BaseException):
    """A holdout day's file was opened. A BaseException, so `except Exception` cannot hide it."""


_PATH_KEYS = ("source", "path", "where", "file", "filename", "path_or_paths")


def _paths(value: Any) -> list[Path]:
    if isinstance(value, (list, tuple)):
        return [p for v in value for p in _paths(v)]
    if not isinstance(value, (str, os.PathLike)):
        return []
    path = Path(os.fsdecode(os.fspath(value)))
    if path.is_dir():  # a directory read reads every file under it
        return [p for p in path.rglob("*") if p.is_file()]
    return [path]


def spy_opens(mp: pytest.MonkeyPatch, data: Path, forbidden: str | None = None) -> list[str]:
    """Every file under the data dir's `processed/` or `odds_snapshots/` handed to a file opener
    or a parquet reader; one whose path names `forbidden` raises ForbiddenRead."""
    watched = [os.path.realpath(data / "processed"), os.path.realpath(data / "odds_snapshots")]
    opened: list[str] = []

    def guard(args: tuple, kwargs: dict) -> None:
        value = args[0] if args else next((kwargs[k] for k in _PATH_KEYS if k in kwargs), None)
        for path in _paths(value):
            real = os.path.realpath(path)
            if any(real == w or real.startswith(w + os.sep) for w in watched):
                opened.append(real)
                if forbidden is not None and forbidden in real:
                    raise ForbiddenRead(real)

    def wrap(func):
        def spy(*args, **kwargs):
            guard(args, kwargs)
            return func(*args, **kwargs)

        return spy

    readers = [
        (builtins, "open"), (io, "open"), (os, "open"), (gzip, "open"), (pq, "read_table"),
        (pq, "read_schema"), (pq, "read_metadata"), (ds, "dataset"), (pa, "memory_map"),
        (pa, "OSFile"), (pd, "read_parquet"),
    ]  # fmt: skip
    for module, name in readers:
        if hasattr(module, name):
            mp.setattr(module, name, wrap(getattr(module, name)))
    for name in ("ParquetFile", "ParquetDataset"):
        original = getattr(pq, name)

        def init(self, *args, _original=original, **kwargs):
            guard(args, kwargs)
            _original.__init__(self, *args, **kwargs)

        mp.setattr(pq, name, type(name, (original,), {"__init__": init}))
    return opened
