"""Ticket #1212, the market concept's two parity tests on the real logged days (docs/feature-spec.md
2.1 as amended 2026-12-06): the development days 2026-11-28 and 2026-12-05, whose logs carry fetch
times (holdout days are never named, read or opened here; `parity` and `emulation_report` refuse
them).

Local only (marker `local`): it reads `$HORSETRACK_DATA_DIR` (the 2026 frame, the market store
built at T-3, T-10 and BET (#1290: post - 66 s), and each day's compacted log
`processed/jra/odds_timeseries/<day>.parquet`) and is skipped where no data directory is set.
With the data directory present, a missing compacted log or store is a failure: the definition
of done asks for parity on both days.

The exact replay hands the live builder, per race, only the log rows fetched by that race's
decision time d = post - k (the card's post; a row without a fetch time never reaches it), as live
holds them at d; history keeps its normal inputs (the whole day). So any history dependence on rows
fetched after d shows as a mismatch.

A comparison that covers nothing proves nothing, so each day must reach both sides: the frame
spine holds every race of the day's compacted log (races with fetch times), the market store holds
rows of each of them, the rows fetched by d are a non-empty, strict part of the day's log, and the
parity compares a non-zero number of rows; each day alone adds races to the emulation report. A day
short of one of these fails, its message naming the missing input.

D21: no figure of a real board appears in an assertion or a message, only feature names, counts
and keys.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.countries.japan.features import market
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.read import read_rows
from horsetrack.countries.japan.frame.spec import frame_dir

# The decision times: T-3, T-10 and the betting-time decision BET (#1290, post - 66 s), each with
# its market store built locally.
DECISIONS = ("T-3", "T-10", "BET")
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


def spine_of(day: date) -> pd.DataFrame:
    spine = pq.read_table(frame_dir() / "runners" / "spine" / f"{day.year}.parquet")
    return spine.filter(pc.equal(spine["race_date"], day)).to_pandas()


OFFSET = {
    "T-3": timedelta(minutes=3),
    "T-10": timedelta(minutes=10),
    "BET": timedelta(seconds=66),
}


def seen_by(logs: pd.DataFrame, card: pd.DataFrame, decision: str) -> pd.DataFrame:
    """The log rows the logger had fetched by their race's decision time d = post - k (the card's
    post): what live holds at d. A row without a fetch time, or of a race off the card, never
    reaches live."""
    post = card.drop_duplicates("race_id").set_index("race_id")["post_utc"]
    race = logs["race_id"].astype(str)
    d = pd.to_datetime(race.map(post), utc=True) - OFFSET[decision]
    fetched = pd.to_datetime(logs["fetched_utc"], utc=True)
    keep = (fetched.notna() & d.notna() & (fetched <= d)).to_numpy()
    return logs.loc[keep].reset_index(drop=True)


def real_inputs(data: Path, day: date) -> dict:
    """The day's card (spine rows plus the card block's bracket) and its whole compacted log."""
    spine = spine_of(day)
    columns = ["race_id", "horse_id", "bracket"]
    card_path = frame_dir() / "runners" / "card" / f"{day.year}.parquet"
    card = pq.read_table(card_path, columns=columns).to_pandas()
    card = card.drop_duplicates(["race_id", "horse_id"])
    rows = spine.merge(card, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    logs = pq.read_table(log_file(data, day)).to_pandas()
    assert logs["fetched_utc"].notna().any(), f"{day}'s log carries no fetch time"
    return {"card": rows, "logs": logs}


def logged_races(day: date, logs: pd.DataFrame) -> set[str]:
    """The races of the day's compacted log whose rows carry fetch times (at least one)."""
    races = set(logs.loc[logs["fetched_utc"].notna(), "race_id"].astype(str))
    assert races, f"{day}: the compacted log holds no race with a fetch time"
    return races


def spine_gap(day: date, logged: set[str], spine_races: set[str]) -> str | None:
    """What the frame spine lacks of the day's logged races, None when it holds them all."""
    if not spine_races:
        return (
            f"{day}: the frame spine holds no races for this day (JRA-VAN runners/races not "
            "exported)"
        )
    lacking = sorted(logged - spine_races)
    if lacking:
        return (
            f"{day}: the frame spine lacks {len(lacking)} of the {len(logged)} races in the day's "
            f"compacted log (JRA-VAN runners/races not exported for them), e.g. {lacking[:3]}"
        )
    return None


def store_gap(day: date, decision: str, logged: set[str], history: pd.DataFrame) -> str | None:
    """What the market store at `decision` lacks of the day's logged races, None when none."""
    lacking = sorted(logged - set(history["race_id"].astype(str)))
    if not lacking:
        return None
    build = f"horsetrack japan features build --concept market --decision {decision} --year"
    return (
        f"{day}: the market store at {decision} holds no rows of {len(lacking)} of the "
        f"{len(logged)} logged races (rebuild: `{build} {day.year}`), e.g. {lacking[:3]}"
    )


@pytest.mark.local
@pytest.mark.parametrize("decision", DECISIONS)
@pytest.mark.parametrize("day", LOGGED_DAYS, ids=lambda d: d.isoformat())
def test_a_real_logged_day_replays_exactly(day: date, decision: str) -> None:
    data = data_or_skip()
    assert not is_holdout_day("japan", day), f"{day} is a holdout day"
    inputs = real_inputs(data, day)
    logged = logged_races(day, inputs["logs"])
    gap = spine_gap(day, logged, set(inputs["card"]["race_id"].astype(str)))
    assert gap is None, gap
    probe = market.CONCEPT.features[0].name
    history = read_rows("market", decision, [probe], years=[day.year], day=day)
    gap = store_gap(day, decision, logged, history)
    assert gap is None, gap
    seen = seen_by(inputs["logs"], inputs["card"], decision)
    assert 0 < len(seen) < len(inputs["logs"]), (
        f"{day}: the live builder at {decision} would get {len(seen)} of the day's "
        f"{len(inputs['logs'])} log rows; the replay needs the rows fetched by each race's d, a "
        "non-empty, strict part of the day's log"
    )
    report = parity("market", day, {"card": inputs["card"], "logs": seen}, decision=decision)
    compared = len(history) - len(report.only_history)
    assert compared > 0, f"{day}: the parity at {decision} compared no row"
    differing = {name: len(keys) for name, keys in report.mismatches.items() if keys}
    assert report.status == "parity", {
        "features": len(differing),
        "first": sorted(differing)[:10],
        "only_live": len(report.only_live),
        "only_history": len(report.only_history),
        "compared": compared,
    }


@pytest.mark.local
@pytest.mark.parametrize("day", LOGGED_DAYS, ids=lambda d: d.isoformat())
def test_the_emulation_report_covers_each_real_logged_day(day: date, tmp_path: Path) -> None:
    data = data_or_skip()
    assert not is_holdout_day("japan", day), f"{day} is a holdout day"
    columns = ["race_id", "fetched_utc"]
    logged = logged_races(day, pq.read_table(log_file(data, day), columns=columns).to_pandas())
    gap = spine_gap(day, logged, set(spine_of(day)["race_id"].astype(str)))
    out = tmp_path / f"market-emulation-{day.isoformat()}.json"  # outside the repository
    market.emulation_report([day], path=out)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["days"] == [day.isoformat()]
    for pool in ("WIN", "PLACE"):
        for decision in DECISIONS:
            counts = written["pools"][pool][decision]
            assert set(CATEGORIES) <= set(counts), (pool, decision)
            assert all(isinstance(counts[c], int) and counts[c] >= 0 for c in CATEGORIES)
            why = gap or f"{day}: the emulation counted no race"
            assert sum(counts[c] for c in CATEGORIES) > 0, f"{why} ({pool} at {decision})"
    assert gap is None, gap  # every logged race is one the emulation can count
