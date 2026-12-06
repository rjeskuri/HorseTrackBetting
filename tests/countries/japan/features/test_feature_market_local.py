"""Ticket #1212, the market concept's two parity tests on the real logged days (docs/feature-spec.md
2.1 as amended 2026-12-06): the development days 2026-11-28 and 2026-12-05, whose logs carry fetch
times (holdout days are never named, read or opened here; `parity` and `emulation_report` refuse
them).

Local only (marker `local`): it reads `$HORSETRACK_DATA_DIR` (the 2026 frame, the market store
built at T-3 and T-10, and each day's compacted log `processed/jra/odds_timeseries/<day>.parquet`)
and is skipped where no data directory is set. With the data directory present, a missing
compacted log or store is a failure: the definition of done asks for parity on both days.

D21: no figure of a real board appears in an assertion or a message, only feature names, counts
and keys.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.features import market
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.store import DECISIONS
from horsetrack.countries.japan.frame.spec import frame_dir

LOGGED_DAYS = (date(2026, 11, 28), date(2026, 12, 5))
CATEGORIES = ("same", "conflict", "older", "newer", "carrier_missing", "logged_missing")


def data_or_skip() -> Path:
    try:
        return paths.data_dir()
    except paths.DataDirNotSet:
        pytest.skip(f"{paths.DATA_DIR_VAR} is not set: the real logged days are unavailable")


def log_file(data: Path, day: date) -> Path:
    path = data / "processed" / "jra" / "odds_timeseries" / f"{day.isoformat()}.parquet"
    assert path.is_file(), f"{path} is missing: compact {day}'s logs first (logger.compact)"
    return path


def real_inputs(data: Path, day: date) -> dict:
    """The day's card (spine rows plus the card block's bracket) and its compacted logs."""
    year = f"{day.year}.parquet"
    spine = pq.read_table(frame_dir() / "runners" / "spine" / year)
    spine = spine.filter(pc.equal(spine["race_date"], day)).to_pandas()
    columns = ["race_id", "horse_id", "bracket"]
    card = pq.read_table(frame_dir() / "runners" / "card" / year, columns=columns).to_pandas()
    card = card.drop_duplicates(["race_id", "horse_id"])
    rows = spine.merge(card, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    logs = pq.read_table(log_file(data, day)).to_pandas()
    assert logs["fetched_utc"].notna().any(), f"{day}'s log carries no fetch time"
    return {"card": rows, "logs": logs}


@pytest.mark.local
@pytest.mark.parametrize("decision", DECISIONS)
@pytest.mark.parametrize("day", LOGGED_DAYS, ids=lambda d: d.isoformat())
def test_a_real_logged_day_replays_exactly(day: date, decision: str) -> None:
    data = data_or_skip()
    assert not is_holdout_day("japan", day), f"{day} is a holdout day"
    report = parity("market", day, real_inputs(data, day), decision=decision)
    differing = {name: len(keys) for name, keys in report.mismatches.items() if keys}
    assert report.status == "parity", {
        "features": len(differing),
        "first": sorted(differing)[:10],
        "only_live": len(report.only_live),
        "only_history": len(report.only_history),
    }


@pytest.mark.local
def test_the_emulation_report_covers_the_real_logged_days(tmp_path: Path) -> None:
    data = data_or_skip()
    for day in LOGGED_DAYS:
        assert not is_holdout_day("japan", day), f"{day} is a holdout day"
        log_file(data, day)
    out = tmp_path / "market-emulation.json"  # outside the repository
    market.emulation_report(list(LOGGED_DAYS), path=out)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["days"] == [d.isoformat() for d in LOGGED_DAYS]
    for pool in ("WIN", "PLACE"):
        for decision in DECISIONS:
            counts = written["pools"][pool][decision]
            assert set(CATEGORIES) <= set(counts), (pool, decision)
            assert all(isinstance(counts[c], int) and counts[c] >= 0 for c in CATEGORIES)
            assert sum(counts[c] for c in CATEGORIES) > 0, (pool, decision)
