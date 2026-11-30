"""Ticket #832: JRDB TYB's release lag, the delay from TYB's odds time to our first fetch of it, on
synthetic data only.

Contract pinned here for `horsetrack.countries.japan.research.tyb_lag` (new):

- `FAMILY_ID == "japan-tyb-lag-v1"`; `family_spec() -> dict`, the plain-JSON spec the family is
  frozen with (`Registry.freeze_family(FAMILY_ID, family_spec())`); `FamilyNotFrozen`, raised by
  `run` before anything is read when the family is not frozen with that spec.
- `measure(rows) -> pd.DataFrame`: `rows` are jrdb_pre_race-shaped runner rows with the race's
  post beside them: `race_id`, `race_date` (the local race date, `datetime.date`), `horse_no`,
  `tyb_odds_time` (TYB's "HHMM" on the Asia/Tokyo clock of race_date; null, empty or unparseable
  on some rows), `tyb_fetched_utc` (UTC timestamp, null where unrecorded) and `post_utc` (UTC
  timestamp, null where unknown). One output row per measured race, any row order in:
  - `odds_utc`: race_date + the race's odds time (the latest parseable one among its rows), JST,
    as UTC;
  - `first_fetch_utc`: the earliest `tyb_fetched_utc` among its rows;
  - `delay_s`: first_fetch_utc - odds_utc, in seconds;
  - `post_utc`, and `fetch_to_post_s`: post_utc - first_fetch_utc in seconds (negative when the
    first fetch came after the off; NaN without a post).
  A race is measured when it has a parseable odds time and a fetch time, and its first fetch is a
  timed nightly or day-of fetch (#718): the first fetch's Asia/Tokyo date is race_date or the day
  after. A later first fetch (a year pack, a backfill) is not measured.
- `run(requested: list[date] | None = None) -> dict`: refuses with `FamilyNotFrozen` unless frozen,
  before any file is read; reads `processed/jra/jrdb_pre_race.parquet` (race_id, race_date,
  horse_no, tyb_odds_time, tyb_fetched_utc) and each race's post from `processed/jra/races.parquet`
  (race_date + post_time_local "HH:MM", Asia/Tokyo), development rows only: a holdout day's rows
  are never read (no byte of its row group decoded: both files are written a row group per race
  day, D14), even when the day is asked for by name. `requested` keeps those days. It writes a
  private report through `core.eval.reports.write_report` under the data directory and appends one
  registry record (family `FAMILY_ID`, status "scored", `params["days"]` the ISO days with a
  measured race); it writes nothing inside the repository (no registry summary: D21). It returns a
  dict with `days` (the ISO days with a measured race, sorted) and `report` (the report's path).

Every frame and file is synthetic and built here; expected values are worked out below from the
plan by datetime arithmetic (JST is UTC+9), never from the module under test. D21: the numbers are
made up.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
import random
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import default_registry
from horsetrack.core.store import schemas
from horsetrack.core.store.tables import ARROW_TYPES
from horsetrack.countries.japan.research import tyb_lag

UTC = timezone.utc
JST = timedelta(hours=9)
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_VAR = "HORSETRACK_DATA_DIR"


def jst(day: date, hh: int, mm: int, ss: int = 0) -> datetime:
    """The UTC instant of hh:mm:ss on the Asia/Tokyo clock of `day`."""
    return datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=UTC) - JST


def hhmm_utc(day: date, hhmm: str) -> datetime:
    return jst(day, int(hhmm[:2]), int(hhmm[2:]))


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


# --------------------------------------------------------------------------- measure

D1, D2, D3 = date(2026, 11, 21), date(2026, 11, 22), date(2026, 11, 23)

# race_id -> runner rows (horse_no, tyb_odds_time, tyb_fetched_utc) and the race's post (UTC)
MEASURE_PLAN: dict[str, tuple[list[tuple[int, str | None, datetime | None]], datetime | None]] = {
    # a day-of fetch; one runner's row came from a later delivery: the first fetch is the earliest
    "jra:2026-11-21:TOK:01": (
        [
            (1, "1005", jst(D1, 10, 7, 30)),
            (2, "1005", jst(D1, 10, 7, 30)),
            (3, "1005", jst(D1, 12, 12)),
        ],
        jst(D1, 10, 10),
    ),
    # a nightly fetch the same JST day, after the off
    "jra:2026-11-21:TOK:11": (
        [(1, "1532", jst(D1, 23, 50)), (2, "1532", jst(D1, 23, 50))],
        jst(D1, 15, 45),
    ),
    # a nightly fetch after midnight JST: the next day, still measured
    "jra:2026-11-22:KYO:03": (
        [(1, "0930", jst(D3, 2, 10)), (4, "0930", jst(D3, 2, 10))],
        jst(D2, 11, 20),
    ),
    # one runner has no odds time, one an unparseable one; no post time
    "jra:2026-11-22:KYO:04": (
        [(1, "1001", jst(D2, 10, 2, 5)), (2, None, jst(D2, 10, 2, 5)), (3, "ab:c", None)],
        None,
    ),
    # a first fetch a month later (a year pack): not a timed fetch, not measured
    "jra:2026-11-22:KYO:05": (
        [(1, "1105", datetime(2026, 12, 22, 6, 0, tzinfo=UTC))],
        jst(D2, 11, 30),
    ),
    # no fetch time on any row: not measured
    "jra:2026-11-22:KYO:06": ([(1, "1140", None), (2, "1140", None)], jst(D2, 12, 5)),
    # no parseable odds time on any row: not measured
    "jra:2026-11-22:KYO:07": (
        [(1, None, jst(D2, 12, 30)), (2, "", jst(D2, 12, 30))],
        jst(D2, 12, 40),
    ),
    # fetched in the odds minute itself: a zero delay
    "jra:2026-11-23:NAK:01": ([(1, "1440", jst(D3, 14, 40)), (2, "1440", None)], jst(D3, 14, 50)),
    # 23:59 JST of the next day: still the day after, measured
    "jra:2026-11-23:NAK:02": ([(1, "1500", jst(D3 + timedelta(days=1), 23, 59))], jst(D3, 15, 25)),
    # 00:00:30 JST two days on (still the next day in UTC): not measured
    "jra:2026-11-23:NAK:03": (
        [(1, "1530", jst(D3 + timedelta(days=2), 0, 0, 30))],
        jst(D3, 15, 55),
    ),
}
MEASURED = {
    "jra:2026-11-21:TOK:01",
    "jra:2026-11-21:TOK:11",
    "jra:2026-11-22:KYO:03",
    "jra:2026-11-22:KYO:04",
    "jra:2026-11-23:NAK:01",
    "jra:2026-11-23:NAK:02",
}


def measure_rows(order: str) -> pd.DataFrame:
    rows = [
        {
            "race_id": race_id,
            "race_date": day_of(race_id),
            "horse_no": horse_no,
            "tyb_odds_time": odds,
            "tyb_fetched_utc": fetched,
            "post_utc": post,
        }
        for race_id, (runners, post) in MEASURE_PLAN.items()
        for horse_no, odds, fetched in runners
    ]
    if order == "reversed":
        rows.reverse()
    elif order == "shuffled":
        random.Random(832).shuffle(rows)
    frame = pd.DataFrame(rows)
    frame["tyb_fetched_utc"] = pd.to_datetime(frame["tyb_fetched_utc"], utc=True)
    frame["post_utc"] = pd.to_datetime(frame["post_utc"], utc=True)
    frame["tyb_odds_time"] = frame["tyb_odds_time"].astype(object)
    return frame


def expected_race(race_id: str) -> dict:
    """The race's expected row, worked out from the plan: the odds time is the race's parseable
    one, the first fetch the earliest fetch time."""
    runners, post = MEASURE_PLAN[race_id]
    day = day_of(race_id)
    odds = max(
        hhmm_utc(day, o) for _, o, _ in runners if o is not None and len(o) == 4 and o.isdigit()
    )
    first = min(f for _, _, f in runners if f is not None)
    return {
        "odds_utc": odds,
        "first_fetch_utc": first,
        "delay_s": (first - odds).total_seconds(),
        "post_utc": post,
        "fetch_to_post_s": None if post is None else (post - first).total_seconds(),
    }


def test_the_measure_plan_is_what_it_claims() -> None:
    """Guards the fixture: the measured races' delays differ from each other, include a zero, a
    next-day nightly fetch and a fetch after the off; the excluded boundary case is the next day
    in UTC but two days on in JST."""
    want = {r: expected_race(r) for r in MEASURED}
    delays = [w["delay_s"] for w in want.values()]
    assert len(set(delays)) == len(delays) and 0.0 in delays
    assert any(w["fetch_to_post_s"] is not None and w["fetch_to_post_s"] < 0 for w in want.values())
    assert want["jra:2026-11-21:TOK:01"]["delay_s"] == 150.0
    assert want["jra:2026-11-21:TOK:01"]["fetch_to_post_s"] == 150.0
    late = MEASURE_PLAN["jra:2026-11-23:NAK:03"][0][0][2]
    assert late is not None
    assert late.date() == D3 + timedelta(days=1)  # the UTC date is the next day
    assert (late + JST).date() == D3 + timedelta(days=2)  # the JST date is two days on


@pytest.mark.parametrize("order", ["sorted", "reversed", "shuffled"])
def test_delay_is_first_fetch_minus_odds_time(order: str) -> None:
    """One row per measured race: the delay from TYB's odds time (HHMM, JST, of race_date) to the
    race's first fetch, and the first fetch's time to the post; races without a parseable odds
    time or a fetch time, or whose first fetch is not a timed nightly or day-of fetch, are not
    measured. Every measured race has its own delay, so no constant passes."""
    out = tyb_lag.measure(measure_rows(order))
    assert sorted(out["race_id"].astype(str)) == sorted(MEASURED)
    for row in out.to_dict("records"):
        race_id = str(row["race_id"])
        want = expected_race(race_id)
        assert pd.Timestamp(row["race_date"]).date() == day_of(race_id), race_id
        assert pd.Timestamp(row["odds_utc"]) == pd.Timestamp(want["odds_utc"]), race_id
        assert pd.Timestamp(row["first_fetch_utc"]) == pd.Timestamp(want["first_fetch_utc"]), (
            race_id
        )
        assert float(row["delay_s"]) == pytest.approx(want["delay_s"], abs=1e-6), race_id
        if want["post_utc"] is None:
            assert pd.isna(row["post_utc"]), race_id
            assert row["fetch_to_post_s"] is None or math.isnan(float(row["fetch_to_post_s"]))
        else:
            assert pd.Timestamp(row["post_utc"]) == pd.Timestamp(want["post_utc"]), race_id
            assert float(row["fetch_to_post_s"]) == pytest.approx(
                want["fetch_to_post_s"], abs=1e-6
            ), race_id


# --------------------------------------------------------------------------- the store

# race_id -> (tyb odds "HHMM", post "HH:MM", the TYB delivery's fetch time, runners)
STORE_PLAN: dict[str, tuple[str, str, datetime, int]] = {
    "jra:2026-11-21:TOK:01": ("1005", "10:10", jst(D1, 10, 7, 30), 3),
    "jra:2026-11-21:TOK:02": ("1033", "10:40", jst(D1, 10, 7, 30), 2),
    "jra:2026-11-22:KYO:01": ("0950", "10:05", jst(D2, 23, 40), 3),
    # D3's TYB came only in a year pack fetched weeks later: no timed fetch, no measured race
    "jra:2026-11-23:NAK:01": ("1010", "10:20", datetime(2026, 12, 20, 3, 0, tzinfo=UTC), 2),
}
DEV_DAYS = ["2026-11-21", "2026-11-22"]


def first_holdout_day() -> date:
    days = [date(2026, 11, 28) + timedelta(days=k) for k in range(30)]
    return next(d for d in days if is_holdout_day("japan", d))


def held_plan(held: date) -> dict[str, tuple[str, str, datetime, int]]:
    """Two races of the holdout day, fetched day-of: they would be measured if read."""
    return {
        f"jra:{held.isoformat()}:TOK:01": ("1001", "10:05", jst(held, 10, 3), 3),
        f"jra:{held.isoformat()}:TOK:02": ("1031", "10:35", jst(held, 10, 33), 2),
    }


def _write_by_day(path: Path, table: pa.Table) -> None:
    """One row group per race day, in race_date order, as the store writes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(set(table["race_date"].to_pylist()))
    with pq.ParquetWriter(path, table.schema) as writer:
        for day in days:
            mask = pa.array([d == day for d in table["race_date"].to_pylist()])
            writer.write_table(table.filter(mask))


def write_store(data: Path, plan: dict[str, tuple[str, str, datetime, int]]) -> None:
    pre_rows, race_rows = [], []
    for race_id in sorted(plan, key=lambda r: (day_of(r), r)):
        odds, post, fetched, n = plan[race_id]
        day = day_of(race_id)
        venue, race_no = race_id.split(":")[2], int(race_id.split(":")[3])
        for horse_no in range(1, n + 1):
            pre_rows.append(
                {
                    "jurisdiction": "jra",
                    "race_id": race_id,
                    "race_date": day,
                    "horse_no": horse_no,
                    "horse_id": f"20{horse_no:08d}",
                    "race_key": f"{race_no:02d}",
                    "jrdb_horse_id": f"{horse_no:08d}",
                    "matched_by": "race_key",
                    "tyb_odds_time": odds,
                    "tyb_win_odds": 2.0 + horse_no,
                    "tyb_fetched_utc": fetched,
                }
            )
        race = {name: None for name in schemas.TABLES["races"].columns}
        race.update(
            jurisdiction="jra",
            race_id=race_id,
            meeting_id=f"jra:{day.isoformat()}:{venue}",
            race_date=day,
            venue=venue,
            race_no=race_no,
            post_time_local=post,
            status="run",
        )
        race_rows.append(race)
    pre_schema = pa.schema(
        [
            *[(c, ARROW_TYPES[t]) for c, t in schemas.TABLES["jrdb_pre_race"].columns.items()],
            ("tyb_odds_time", pa.string()),
            ("tyb_win_odds", pa.float64()),
            ("tyb_fetched_utc", pa.timestamp("us", tz="UTC")),
        ]
    )
    race_schema = pa.schema(
        [(c, ARROW_TYPES[t]) for c, t in schemas.TABLES["races"].columns.items()]
    )
    jra = data / "processed" / "jra"
    _write_by_day(jra / "jrdb_pre_race.parquet", pa.Table.from_pylist(pre_rows, schema=pre_schema))
    _write_by_day(jra / "races.parquet", pa.Table.from_pylist(race_rows, schema=race_schema))


def store(tmp_path: Path, monkeypatch, plan: dict | None = None) -> Path:
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    for day in (D1, D2, D3):
        assert not is_holdout_day("japan", day)
    write_store(data, STORE_PLAN if plan is None else plan)
    return data


def freeze() -> None:
    default_registry("japan").freeze_family(tyb_lag.FAMILY_ID, tyb_lag.family_spec())


def run_entries(data: Path) -> list[dict]:
    path = data / "registry" / "japan.jsonl"
    if not path.is_file():
        return []
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [
        e for e in lines if e.get("kind") == "run" and e["record"]["family_id"] == tyb_lag.FAMILY_ID
    ]


def repo_status() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def assert_private(report: str, data: Path) -> None:
    path = Path(report).resolve()
    assert path.is_file() and path.read_text(encoding="utf-8").strip()
    assert path.is_relative_to(data.resolve()), path
    assert not path.is_relative_to(REPO_ROOT.resolve()), path


# --------------------------------------------------------------------------- the run


def test_a_run_writes_a_private_report_and_one_registry_record(tmp_path, monkeypatch) -> None:
    """A frozen run over every development day measures D1 and D2 (D3's TYB came only in a late
    year pack), writes its report under the data directory and one scored registry record per
    run, and leaves the repository untouched (no registry summary, D21)."""
    data = store(tmp_path, monkeypatch)
    freeze()
    before = repo_status()

    result = tyb_lag.run()
    assert list(result["days"]) == DEV_DAYS
    assert_private(result["report"], data)
    entries = run_entries(data)
    assert len(entries) == 1
    assert entries[0]["record"]["status"] == "scored"
    assert list(entries[0]["record"]["params"]["days"]) == DEV_DAYS

    result = tyb_lag.run([D2])
    assert list(result["days"]) == ["2026-11-22"]
    assert_private(result["report"], data)
    entries = run_entries(data)
    assert len(entries) == 2
    assert list(entries[-1]["record"]["params"]["days"]) == ["2026-11-22"]
    assert repo_status() == before, "nothing is written inside the repository"


GARBAGE = b"not a parquet file: nothing is read before the freeze\n"


@pytest.mark.parametrize("state", ["unfrozen", "frozen with another spec"])
def test_run_refuses_before_the_family_is_frozen(state, tmp_path, monkeypatch) -> None:
    """Unfrozen, or frozen with another spec: `FamilyNotFrozen`, before any file is read (the
    store files are garbage, so a read would raise something else), no report and no record."""
    data = tmp_path / "data"
    monkeypatch.setenv(DATA_VAR, str(data))
    jra = data / "processed" / "jra"
    jra.mkdir(parents=True)
    for name in ("jrdb_pre_race.parquet", "races.parquet"):
        (jra / name).write_bytes(GARBAGE)
    if state != "unfrozen":
        default_registry("japan").freeze_family(tyb_lag.FAMILY_ID, {"not": "the spec"})
    with pytest.raises(tyb_lag.FamilyNotFrozen):
        tyb_lag.run()
    assert run_entries(data) == []
    assert not (data / "reports").exists() or not any((data / "reports").rglob("*"))


# --------------------------------------------------------------------------- holdout days


def poison_day_groups(path: Path, day: date) -> None:
    """Overwrite every column chunk of the row groups holding only `day` with 0xFF, leaving the
    footer (and its statistics) intact: a reader that skips the group by its statistics reads the
    rest as before; one that decodes any of its bytes fails."""
    meta = pq.ParquetFile(path).metadata
    data = bytearray(path.read_bytes())
    stamp = (day - date(1970, 1, 1)).days
    hit = 0
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        names = [group.column(j).path_in_schema for j in range(group.num_columns)]
        stats = group.column(names.index("race_date")).statistics
        low, high = stats.min, stats.max
        as_days = [
            (v - date(1970, 1, 1)).days if isinstance(v, date) else int(v) for v in (low, high)
        ]
        if as_days != [stamp, stamp]:
            continue
        hit += 1
        for j in range(group.num_columns):
            chunk = group.column(j)
            offsets = [o for o in (chunk.dictionary_page_offset, chunk.data_page_offset) if o]
            start, size = min(offsets), chunk.total_compressed_size
            data[start : start + size] = b"\xff" * size
    assert hit == 1, f"{path.name}: {hit} row groups hold only {day}"
    path.write_bytes(bytes(data))
    with pytest.raises((OSError, pa.ArrowException)):  # armed: reading the whole file fails
        pq.read_table(path)


def test_holdout_days_are_never_read(tmp_path, monkeypatch) -> None:
    """D14: a holdout day's rows of jrdb_pre_race and races (each a row group of its own, its
    bytes poisoned) are never read: a run over every day measures the development days alone, and
    a run that asks for the holdout day by name skips it without reading it."""
    held = first_holdout_day()
    data = store(tmp_path, monkeypatch, {**STORE_PLAN, **held_plan(held)})
    jra = data / "processed" / "jra"
    for name in ("jrdb_pre_race.parquet", "races.parquet"):
        poison_day_groups(jra / name, held)
    freeze()

    result = tyb_lag.run()
    assert list(result["days"]) == DEV_DAYS
    entries = run_entries(data)
    assert len(entries) == 1 and entries[0]["record"]["status"] == "scored"
    assert list(entries[0]["record"]["params"]["days"]) == DEV_DAYS

    result = tyb_lag.run([held, D1])  # asked for by name: still never read
    assert list(result["days"]) == ["2026-11-21"]
    entries = run_entries(data)
    assert len(entries) == 2
    assert list(entries[-1]["record"]["params"]["days"]) == ["2026-11-21"]
