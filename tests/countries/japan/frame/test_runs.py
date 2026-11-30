"""Ticket #907: the form-history runs table (`frame/blocks/runs.py`) and `load_runs`.

Contract pinned here (the coder follows it):

- `frame.blocks.runs` declares the block `runs` in its `BLOCKS`: panel "long", rule "avail" (the
  horse_runs rule of availability.yaml), key `("horse_id", "race_date", "race_id")`. It holds one
  row per run with a horse_id: every runner of the jravan `runners` (with its `races` row), and
  every NAR or overseas runner of `form_runners` (with its `form_races` row), read through
  `read_store_table(..., source="jravan", full_era=True)` so no holdout day's row group is read.
  Runs before FRAME_START (2003-10-04) are rows too: the form history starts long before the
  frame's rows do, and `build_year(year, blocks=["runs"])` builds the runs of any such year (a year
  with only NAR or overseas runs included) into `<frame_dir>/long/runs/<YYYY>.parquet`.
- Its columns are exactly the ticket's: the keys `horse_id, race_id, race_date, jurisdiction,
  venue, race_no`; the race's `distance_m, surface, course_config, going, race_class,
  race_class_raw, weight_type, prize, field_size, post_time_local, status`; the runner's
  `horse_no, bracket, draw, sex, age, jockey_code, jockey_name, trainer_code, trainer_name,
  actual_wt_kg, horse_wt_kg, horse_wt_change_kg, is_scratched, finish_pos, placing_code,
  dead_heat, lbw_lengths, running_positions, finish_time_s, last_3f_s, win_odds, win_fav_rank`
  (the runner's own `finish_time_s`, not the race's winning time; a JRA run's `win_odds` kept in
  every era); and `avail_utc`, 00:00 Asia/Tokyo of the day after race_date, in UTC.
- `load_runs(years=None, *, columns=None, horse_ids=None, before=None) -> pd.DataFrame` (in
  `frame.blocks.runs`) reads the built files: `years` (None: every built year), `columns` (None:
  every declared column; else exactly those, in the order named, and no other column decoded),
  `horse_ids` (only those horses' runs), `before` (an aware time: only the runs with
  `avail_utc <= before`).

Every value is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there). The
holdout days are a stand-in for `is_holdout_day`; the holdout is never opened. Expected rows are
worked out from the fixture below, never by the code under test.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema

# isort: split
# (its own block: the frame package)
from horsetrack.countries.japan.frame.blocks import registry
from horsetrack.countries.japan.frame.build import build_year

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.blocks.runs import load_runs

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs

KEY = ("horse_id", "race_date", "race_id")
TICKET_COLUMNS = (
    # keys
    "horse_id", "race_id", "race_date", "jurisdiction", "venue", "race_no",
    # the race
    "distance_m", "surface", "course_config", "going", "race_class", "race_class_raw",
    "weight_type", "prize", "field_size", "post_time_local", "status",
    # the runner
    "horse_no", "bracket", "draw", "sex", "age", "jockey_code", "jockey_name", "trainer_code",
    "trainer_name", "actual_wt_kg", "horse_wt_kg", "horse_wt_change_kg", "is_scratched",
    "finish_pos", "placing_code", "dead_heat", "lbw_lengths", "running_positions", "finish_time_s",
    "last_3f_s", "win_odds", "win_fav_rank",
    # availability
    "avail_utc",
)  # fmt: skip
RACE_FIELDS = (
    "distance_m", "surface", "course_config", "going", "race_class", "race_class_raw",
    "weight_type", "prize", "field_size", "post_time_local", "status",
)  # fmt: skip
SCRATCHED, UNDRAWN = "*", "#"  # marks on a horse id in RACES below

# race_id -> (post_time_local, distance_m, surface, going, race_class, the field in draw order).
# A horse id marked "*" is scratched, one marked "#" was never drawn (null horse_no). 1988 and
# 1999 hold JRA and form runs, 1991 form runs only; 2003-10-03 is the day before the frame
# starts; 2003-12-31's run is known on 2004-01-01 JST; 2004 holds the holdout days of HELD, among
# them 01-11 (JRA and NAR), 01-14 (NAR only) and 01-18 (overseas only).
RACES = {
    "jra:1988-05-15:TOK:11": (
        "15:35",
        2400,
        "turf",
        "good",
        "G1",
        ["1984100001", "1984100009", "1984100010"],
    ),
    "nar:1988-05-18:30:01": ("20:10", 1600, "dirt", "heavy", "A1", ["1984100009", "1984100001"]),
    "nar:1991-06-02:30:03": ("16:00", 2000, "dirt", "good", "A2", ["1984100001", "1987100005"]),
    "jra:1999-10-02:NAK:05": (
        "12:30",
        1800,
        "dirt",
        "yielding",
        "allowance",
        ["1995100002", "1995100003"],
    ),
    "overseas:1999-10-03:A4:09": (
        "23:35",
        2400,
        "turf",
        "soft",
        "G1",
        ["1995100003", "1995100002"],
    ),
    "jra:2003-10-03:NAK:01": (
        "10:00",
        1200,
        "dirt",
        "good",
        "maiden",
        ["2000100101", "2000100105"],
    ),
    "jra:2003-10-04:TOK:11": (
        "15:40",
        2000,
        "turf",
        "firm",
        "G2",
        ["2000100101", "2000100102", "*2000300301"],
    ),
    "nar:2003-10-04:44:11": ("20:50", 2000, "dirt", "sloppy", "S1", ["2000200201", "2000100105"]),
    "jra:2003-12-28:NAK:09": (
        "14:25",
        1600,
        "turf",
        "good",
        "allowance",
        ["2000100101", "#2000400401"],
    ),
    "nar:2003-12-31:44:11": ("16:30", 1800, "dirt", "good", "S2", ["2000100102", "2000200201"]),
    "jra:2004-01-10:TOK:01": (
        "10:05",
        1400,
        "dirt",
        "good",
        "maiden",
        ["2000100101", "2000500501"],
    ),
    "jra:2004-01-11:NAK:01": (
        "10:10",
        1200,
        "dirt",
        "heavy",
        "maiden",
        ["2000100102", "2000500502"],
    ),
    "nar:2004-01-11:44:03": ("15:15", 1400, "dirt", "heavy", "C1", ["2000300301", "2000200202"]),
    "nar:2004-01-13:30:05": ("17:45", 1500, "dirt", "good", "B2", ["2000200201", "2000200202"]),
    "nar:2004-01-14:30:02": ("15:00", 1200, "dirt", "good", "C2", ["2000200201", "2000500502"]),
    "jra:2004-01-17:KYO:03": (
        "11:00",
        1800,
        "turf",
        "good",
        "allowance",
        ["2000100102", "2000400401"],
    ),
    "overseas:2004-01-18:B6:04": (
        "21:00",
        1600,
        "turf",
        "good",
        "G3",
        ["2000100101", "2000200203"],
    ),
    "overseas:2004-01-25:B6:04": (
        "21:30",
        2000,
        "turf",
        "firm",
        "G2",
        ["2000200201", "2000600601"],
    ),
}
YEARS = (1988, 1991, 1999, 2003, 2004)
HELD = frozenset({date(2004, 1, 11), date(2004, 1, 14), date(2004, 1, 18)})
PAD_DAY = date(2005, 12, 25)
PAD_CHARS = 3000
PAD_ROWS = 40


# ---------------------------------------------------------------------------------------------
# The synthetic store and the expected runs, from RACES alone
# ---------------------------------------------------------------------------------------------


def jurisdiction_of(race_id: str) -> str:
    return race_id.split(":")[0]


def day_of(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def avail_of(day: date) -> datetime:
    """00:00 Asia/Tokyo of the day after `day`, in UTC (the horse_runs rule, offset 1440 min)."""
    nxt = day + timedelta(days=1)
    return datetime(nxt.year, nxt.month, nxt.day, tzinfo=fs.TOKYO).astimezone(timezone.utc)


def runner_values(race_id: str, pos: int, entry: str, k: int) -> dict:
    """The runner fields of the `pos`-th entry (0-based) of a race, `k` its index over the whole
    fixture: every field differs from runner to runner, so a mixed-up join shows."""
    scratched, undrawn = entry.startswith(SCRATCHED), entry.startswith(UNDRAWN)
    horse_no = None if undrawn else pos + 1
    placed = not scratched
    jra = jurisdiction_of(race_id) == "jra"
    distance = RACES[race_id][1]
    return {
        "horse_id": entry.lstrip(SCRATCHED + UNDRAWN),
        "horse_no": horse_no,
        "bracket": None if horse_no is None else (horse_no + 1) // 2,
        "draw": horse_no,
        "sex": "HMG"[k % 3],
        "age": 2 + k % 6,
        "jockey_code": f"{1000 + k:05d}",
        "jockey_name": f"Jockey{k:02d}",
        "trainer_code": f"{2000 + k:05d}",
        "trainer_name": f"Trainer{k:02d}",
        "actual_wt_kg": 52.0 + 0.5 * (k % 9),
        "horse_wt_kg": 420 + 2 * k,
        "horse_wt_change_kg": k % 7 - 3,
        "is_scratched": scratched,
        "finish_pos": pos + 1 if placed else None,
        "placing_code": "WX" if scratched else None,
        "dead_heat": False if placed else None,
        "lbw_lengths": 0.5 * pos + 0.25 * (k % 3) if placed and pos else (0.0 if placed else None),
        "running_positions": [k % 12 + 1, (k + 3) % 12 + 1] if placed else None,
        "finish_time_s": round(distance / 16.0 + 0.3 * pos + 0.1 * (k % 4), 1) if placed else None,
        "last_3f_s": round(33.0 + 0.1 * k, 1) if placed else None,
        "win_odds": round(1.4 + 1.1 * k, 1) if jra and placed else None,
        "win_fav_rank": k % 5 + 1 if placed else None,
    }


def runner_table() -> list[tuple[str, dict]]:
    """Every runner of RACES as (race_id, its runner fields), in fixture order."""
    out, k = [], 0
    for race_id, (_post, _dist, _surface, _going, _cls, field) in RACES.items():
        for pos, entry in enumerate(field):
            out.append((race_id, runner_values(race_id, pos, entry, k)))
            k += 1
    return out


def race_values(race_id: str, i: int) -> dict:
    post, distance, surface, going, race_class, field = RACES[race_id]
    times = [v["finish_time_s"] for r, v in runner_table() if r == race_id]
    return {
        "distance_m": distance,
        "surface": surface,
        "course_config": ("inner", "outer", None)[i % 3],
        "going": going,
        "race_class": race_class,
        "race_class_raw": f"C{i:02d}",
        "weight_type": ("handicap", "weight_for_age", "set")[i % 3],
        "prize": 10_000_000 + 1_000_000 * i,
        "field_size": len(field),
        "post_time_local": post,
        "status": "run",
        # the race's winning time: the runs take the runner's own time instead
        "finish_time_s": min(t for t in times if t is not None),
    }


def race_ids_meta(race_id: str) -> dict:
    jurisdiction, day, venue, no = race_id.split(":")
    return {
        "jurisdiction": jurisdiction,
        "race_id": race_id,
        "meeting_id": race_id.rsplit(":", 1)[0],
        "race_date": date.fromisoformat(day),
        "venue": venue,
        "race_no": int(no),
        "season": day[:4],
    }


def full_row(schema: pa.Schema, values: dict) -> dict:
    return {name: values.get(name) for name in schema.names}


def pad_rows(jurisdiction: str) -> tuple[list[dict], list[dict]]:
    """A padding day at the end of a file: rows with long uncompressed strings, so the footer's
    tail read reaches no day before it."""
    venues = ("SAP", "HAK", "FKS", "NII") if jurisdiction == "jra" else ("30", "44", "45", "47")
    races, runners = [], []
    for k in range(PAD_ROWS):
        race_id = f"{jurisdiction}:{PAD_DAY.isoformat()}:{venues[k % 4]}:{k // 4 + 1:02d}"
        meta = race_ids_meta(race_id)
        races.append(
            {**meta, "race_name": f"{k:04d}" + "R" * PAD_CHARS, "post_time_local": "12:00"}
        )
        runners.append(
            {**meta, "horse_id": f"PAD{k:07d}", "horse_no": 1, "horse_name": "H" * PAD_CHARS}
        )
    return races, runners


def write_runs_store(root: Path, *, pad: bool = False) -> Path:
    """`root/processed/jravan/{races,runners,form_races,form_runners}.parquet`, one row group per
    race day, in the store's schemas; returns the folder."""
    folder = root / "processed" / "jravan"
    races_schema, runners_schema = arrow_schema("races"), arrow_schema("runners")
    race_rows: dict[bool, list[dict]] = {True: [], False: []}  # is JRA -> rows
    runner_rows: dict[bool, list[dict]] = {True: [], False: []}
    for i, race_id in enumerate(RACES):
        jra = jurisdiction_of(race_id) == "jra"
        meta = race_ids_meta(race_id)
        race_rows[jra].append(full_row(races_schema, {**meta, **race_values(race_id, i)}))
    for race_id, values in runner_table():
        jra = jurisdiction_of(race_id) == "jra"
        row = {**race_ids_meta(race_id), **values, "is_scratched": values["is_scratched"]}
        runner_rows[jra].append(full_row(runners_schema, row))
    if pad:
        for jra, jurisdiction in ((True, "jra"), (False, "nar")):
            races, runners = pad_rows(jurisdiction)
            race_rows[jra] += [full_row(races_schema, r) for r in races]
            runner_rows[jra] += [full_row(runners_schema, r) for r in runners]
    fs._write_days(folder / "races.parquet", race_rows[True], races_schema)
    fs._write_days(folder / "runners.parquet", runner_rows[True], runners_schema)
    fs._write_days(folder / "form_races.parquet", race_rows[False], races_schema)
    fs._write_days(folder / "form_runners.parquet", runner_rows[False], runners_schema)
    return folder


def expected_runs(*, held: frozenset[date] = frozenset()) -> list[dict]:
    """Every run of the fixture not on a held day, with the ticket's columns, sorted by KEY."""
    race_index = {race_id: i for i, race_id in enumerate(RACES)}
    rows = []
    for race_id, values in runner_table():
        day = day_of(race_id)
        if day in held:
            continue
        meta = race_ids_meta(race_id)
        race = race_values(race_id, race_index[race_id])
        row = {
            **{c: meta[c] for c in ("race_id", "race_date", "jurisdiction", "venue", "race_no")},
            **{c: race[c] for c in RACE_FIELDS},
            **values,
            "avail_utc": avail_of(day),
        }
        rows.append({c: row[c] for c in TICKET_COLUMNS})
    return sorted(rows, key=lambda r: tuple(r[k] for k in KEY))


# ---------------------------------------------------------------------------------------------
# Reading what came back
# ---------------------------------------------------------------------------------------------


def plain(value: object) -> object:
    """A value of a DataFrame or Arrow row as a plain Python value: nulls as None, arrays as
    lists, numpy scalars as Python, times as aware UTC datetimes."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(timezone.utc)
    return value


def rows_of(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for record in frame.to_dict("records"):
        row = {k: plain(v) for k, v in record.items()}
        day = row.get("race_date")
        if isinstance(day, datetime):
            row["race_date"] = day.date()
        rows.append(row)
    return rows


def keyed(rows: list[dict]) -> list[tuple]:
    return sorted(tuple(r[k] for k in KEY) for r in rows)


def by_key(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: tuple(r[k] for k in KEY))


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


def runs_file(data: Path, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "long" / "runs" / f"{year}.parquet"


def runs_files(data: Path) -> set[str]:
    folder = data / "processed" / "japan" / "frame" / "long" / "runs"
    return {p.name for p in folder.glob("*.parquet")} if folder.exists() else set()


def build_runs(data: Path, monkeypatch: pytest.MonkeyPatch, years=YEARS) -> None:
    """The store, then the runs of `years`, with no holdout day."""
    write_runs_store(data)
    with monkeypatch.context() as mp:
        fs.stand_in(mp, frozenset())
        for year in years:
            build_year(year, blocks=["runs"])


# ---------------------------------------------------------------------------------------------
# DoD: every development-day JRA, NAR and overseas run is a row, with its availability
# ---------------------------------------------------------------------------------------------


def test_every_jra_and_form_run_is_a_row_with_its_jurisdiction(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    want = expected_runs()
    tally = Counter(r["jurisdiction"] for r in want)
    assert tally == {"jra": 18, "nar": 14, "overseas": 6}, tally  # the fixture's own spread
    build_runs(data, monkeypatch)

    # one file per race year, the years before the frame's first day and a form-only year included
    assert runs_files(data) == {f"{year}.parquet" for year in YEARS}
    for year in YEARS:
        on_disk = fs.plain_rows(pq.read_table(runs_file(data, year)))
        assert keyed(on_disk) == keyed([r for r in want if r["race_date"].year == year]), year

    got = by_key(rows_of(load_runs()))
    assert keyed(got) == keyed(want)
    assert len(got) == len(want), "a run is repeated"
    for row in got:
        assert row["jurisdiction"] == jurisdiction_of(row["race_id"]), row["race_id"]
    assert Counter(r["jurisdiction"] for r in got) == tally
    # every value of every run: the race's attributes from its own race, the rest its runner's
    for have, expect in zip(got, want, strict=True):
        assert {c: have.get(c) for c in TICKET_COLUMNS} == expect, (
            expect["race_id"],
            expect["horse_id"],
        )

    # the runs before 2003-10-04 and of a year with only form runs are there
    assert {r["race_id"] for r in got if r["race_date"] < date(2003, 10, 4)} >= {
        "jra:1988-05-15:TOK:11",
        "nar:1991-06-02:30:03",
        "overseas:1999-10-03:A4:09",
        "jra:2003-10-03:NAK:01",
    }
    # the scratched runner and the undrawn one are runs too
    scratched = [r for r in got if r["is_scratched"]]
    assert [(r["race_id"], r["horse_id"]) for r in scratched] == [
        ("jra:2003-10-04:TOK:11", "2000300301")
    ]
    undrawn = [r for r in got if r["horse_no"] is None]
    assert [(r["race_id"], r["horse_id"]) for r in undrawn] == [
        ("jra:2003-12-28:NAK:09", "2000400401")
    ]


def test_avail_is_the_next_day_at_midnight_jst(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build_runs(data, monkeypatch)

    got = rows_of(load_runs(columns=["horse_id", "race_id", "race_date", "avail_utc"]))
    avail = {(r["race_id"], r["horse_id"]): r["avail_utc"] for r in got}
    # by hand, in UTC: JST is UTC+9 with no daylight saving, so the next day's 00:00 JST is
    # race_date at 15:00Z, whatever the post time or the jurisdiction
    by_hand = {
        ("jra:2003-10-04:TOK:11", "2000100101"): "2003-10-04T15:00:00Z",
        ("nar:2003-10-04:44:11", "2000200201"): "2003-10-04T15:00:00Z",  # posts 20:50 JST
        ("jra:2003-10-03:NAK:01", "2000100101"): "2003-10-03T15:00:00Z",
        ("nar:2003-12-31:44:11", "2000100102"): "2003-12-31T15:00:00Z",  # 2004-01-01 JST
        ("jra:1988-05-15:TOK:11", "1984100001"): "1988-05-15T15:00:00Z",
        ("overseas:1999-10-03:A4:09", "1995100002"): "1999-10-03T15:00:00Z",
        ("overseas:2004-01-25:B6:04", "2000600601"): "2004-01-25T15:00:00Z",
    }
    for key, text in by_hand.items():
        assert avail[key] == fs.utc(text), key
    for row in got:
        assert row["avail_utc"] == avail_of(row["race_date"]), row
    # a UTC time in the file, and the 2003-12-31 run in the 2003 file (the race's year)
    for year in YEARS:
        kind = pq.read_schema(runs_file(data, year)).field("avail_utc").type
        assert pa.types.is_timestamp(kind) and str(kind.tz).upper() == "UTC", (year, kind)
    in_2003 = fs.plain_rows(pq.read_table(runs_file(data, 2003), columns=["race_id"]))
    assert "nar:2003-12-31:44:11" in {r["race_id"] for r in in_2003}


# ---------------------------------------------------------------------------------------------
# D14: a run on a holdout day is never read
# ---------------------------------------------------------------------------------------------


def test_runs_on_holdout_days_are_never_read(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = write_runs_store(data, pad=True)
    held_runs = [r for r in expected_runs() if r["race_date"] in HELD]
    assert {r["jurisdiction"] for r in held_runs} == {"jra", "nar", "overseas"}

    with monkeypatch.context() as mp:
        asked = fs.stand_in(mp, HELD)
        spy = fs.ByteSpy(mp, folder)
        build_year(2004, blocks=["runs"])

        assert HELD <= set(asked), "the holdout rule was not asked about the held days"
        for name in (
            "runners.parquet",
            "races.parquet",
            "form_runners.parquet",
            "form_races.parquet",
        ):
            layout, read = spy.groups_read(name)
            held_groups = {g for g, days in enumerate(layout.days) if days & HELD}
            dev_groups = {
                g
                for g, days in enumerate(layout.days)
                if days and min(days).year == 2004 and not days & HELD
            }
            assert held_groups and dev_groups, (name, layout.days)
            assert not layout.touched(layout.footer) & held_groups, (
                f"{name}: the fixture is too small, its footer read covers a held day"
            )
            assert not read & held_groups, (
                f"{name}: the runs build read the row groups of holdout days "
                f"{sorted(d.isoformat() for g in read & held_groups for d in layout.days[g])}"
            )
            assert dev_groups <= read, (
                f"{name}: the 2004 development days' row groups were not read through the store "
                "reader's handle"
            )

    want = [r for r in expected_runs(held=HELD) if r["race_date"].year == 2004]
    on_disk = fs.plain_rows(pq.read_table(runs_file(data, 2004)))
    assert keyed(on_disk) == keyed(want)
    assert not {r["race_date"] for r in on_disk} & HELD
    got = rows_of(load_runs(years=[2004]))
    assert keyed(got) == keyed(want)
    assert {r["jurisdiction"] for r in got} == {"jra", "nar", "overseas"}


# ---------------------------------------------------------------------------------------------
# DoD: load_runs never returns a run unknown at `before`
# ---------------------------------------------------------------------------------------------


def test_load_runs_before_t_returns_only_runs_known_by_t(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_runs(data, monkeypatch)
    want = expected_runs()
    known = lambda t, rows=want: keyed([r for r in rows if r["avail_utc"] <= t])  # noqa: E731

    instants = sorted({r["avail_utc"] for r in want})
    assert len(instants) == len({r["race_date"] for r in want}) >= 15
    for at in instants:
        for t in (at, at - timedelta(seconds=1), at + timedelta(hours=12)):
            got = rows_of(load_runs(before=t))
            assert keyed(got) == known(t), t
            assert all(r["avail_utc"] <= t for r in got), t

    # the boundary by hand: a 2003-10-04 run, NAR at 20:50 JST included, is unknown until 15:00Z
    edge = fs.utc("2003-10-04T15:00:00Z")
    on_the_day = {("nar:2003-10-04:44:11", "2000200201"), ("jra:2003-10-04:TOK:11", "2000100102")}
    just_before = {
        (r["race_id"], r["horse_id"])
        for r in rows_of(load_runs(before=edge - timedelta(seconds=1)))
    }
    at_edge = {(r["race_id"], r["horse_id"]) for r in rows_of(load_runs(before=edge))}
    assert not on_the_day & just_before
    assert on_the_day <= at_edge
    assert ("jra:2003-10-03:NAK:01", "2000100101") in just_before

    # before all runs, after all runs; a pandas Timestamp reads the same as a datetime
    assert rows_of(load_runs(before=fs.utc("1980-01-01T00:00:00Z"))) == []
    assert keyed(rows_of(load_runs(before=fs.utc("2030-01-01T00:00:00Z")))) == keyed(want)
    stamp = pd.Timestamp("2004-01-13T15:00:00Z")
    assert keyed(rows_of(load_runs(before=stamp))) == known(stamp.to_pydatetime())

    # with years, horse_ids and columns too
    horses = ["2000100101", "2000200201", "1984100001"]
    t = fs.utc("2004-01-12T00:00:00Z")
    got = rows_of(load_runs(years=[2003, 2004], horse_ids=horses, before=t))
    subset = [r for r in want if r["horse_id"] in horses and r["race_date"].year in (2003, 2004)]
    assert keyed(got) == known(t, subset)
    assert {r["horse_id"] for r in got} == {"2000100101", "2000200201"}
    got = load_runs(horse_ids=horses, before=t, columns=["race_id", "finish_pos"])
    assert list(got.columns) == ["race_id", "finish_pos"]
    expect = sorted(
        (r["race_id"], r["finish_pos"])
        for r in want
        if r["horse_id"] in horses and r["avail_utc"] <= t
    )
    assert sorted((r["race_id"], r["finish_pos"]) for r in rows_of(got)) == expect


# ---------------------------------------------------------------------------------------------
# Memory: load_runs decodes only the columns it is asked for
# ---------------------------------------------------------------------------------------------


def spoil_columns_except(path: Path, keep: set[str]) -> None:
    """Overwrite every column chunk of `path` not in `keep` with 0xFF bytes, the footer left
    whole: reading such a column fails, reading the others does not."""
    meta = pq.read_metadata(path)
    data = bytearray(path.read_bytes())
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        for c in range(group.num_columns):
            chunk = group.column(c)
            if chunk.path_in_schema.split(".")[0] in keep:
                continue
            first = chunk.data_page_offset
            if chunk.has_dictionary_page and chunk.dictionary_page_offset is not None:
                first = min(first, chunk.dictionary_page_offset)
            data[first : first + chunk.total_compressed_size] = (
                b"\xff" * chunk.total_compressed_size
            )
    path.write_bytes(bytes(data))


def test_load_runs_reads_only_named_columns(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build_runs(data, monkeypatch)
    want = expected_runs()

    named = ["jurisdiction", "horse_id", "finish_pos", "race_date"]
    for year in YEARS:
        spoil_columns_except(runs_file(data, year), set(named))
        with pytest.raises(OSError):  # the spoiled columns cannot be read: the probe can fail
            pq.read_table(runs_file(data, year)).to_pylist()
        assert pq.read_table(runs_file(data, year), columns=named).num_rows > 0

    got = load_runs(columns=named)
    assert list(got.columns) == named
    assert sorted(tuple(r[c] for c in named) for r in rows_of(got)) == sorted(
        tuple(r[c] for c in named) for r in want
    )
    got = load_runs(years=[1988, 2004], columns=["horse_id", "race_date"])
    assert list(got.columns) == ["horse_id", "race_date"]
    assert sorted((r["horse_id"], r["race_date"]) for r in rows_of(got)) == sorted(
        (r["horse_id"], r["race_date"]) for r in want if r["race_date"].year in (1988, 2004)
    )

    # with the filters: their columns may be read, nothing else, and only the named come back
    for year in YEARS:
        build_year(year, blocks=["runs"])
        spoil_columns_except(
            runs_file(data, year), {"race_id", "last_3f_s", "horse_id", "avail_utc"}
        )
    horses = ["2000100102", "1995100003"]
    t = fs.utc("2004-01-01T00:00:00Z")
    got = load_runs(columns=["race_id", "last_3f_s"], horse_ids=horses, before=t)
    assert list(got.columns) == ["race_id", "last_3f_s"]
    assert sorted((r["race_id"], r["last_3f_s"]) for r in rows_of(got)) == sorted(
        (r["race_id"], r["last_3f_s"])
        for r in want
        if r["horse_id"] in horses and r["avail_utc"] <= t
    )


# ---------------------------------------------------------------------------------------------
# The dictionary: the block declares every column it builds
# ---------------------------------------------------------------------------------------------

_SYNONYMS = {"float64": "double", "boolean": "bool", "utf8": "string", "largestring": "string"}


def dtype_words(text: str) -> str:
    """A dtype's text without punctuation or Arrow's filler words, so `timestamp[us, UTC]` and
    `timestamp[us, tz=UTC]`, `date32` and `date32[day]`, `list<int32>` and
    `list<item: int32>` read the same."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = [_SYNONYMS.get(w, w) for w in words if w not in ("tz", "item", "day", "element")]
    return " ".join(words)


def test_describe_covers_every_built_column(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = registry()["runs"]
    assert block.panel == "long"
    assert block.rule == "avail"
    assert tuple(block.key) == KEY
    declared = block.columns()
    names = [c.name for c in declared]
    assert len(names) == len(set(names)), "a column is declared twice"
    assert set(names) == set(TICKET_COLUMNS), (
        sorted(set(TICKET_COLUMNS) - set(names)),
        sorted(set(names) - set(TICKET_COLUMNS)),
    )
    kinds = {c.name: c.kind for c in declared}
    assert {n for n in KEY} <= {n for n, k in kinds.items() if k == "key"}
    assert kinds["avail_utc"] == "avail"
    assert all(c.source.strip() and c.rule.strip() for c in declared), (
        "a column without its source or rule"
    )

    build_runs(data, monkeypatch)
    for year in YEARS:
        schema = pq.read_schema(runs_file(data, year))
        built = [n for n in schema.names if not n.startswith("__index_level_")]
        assert built == names, year
        for column in declared:
            assert dtype_words(column.dtype) == dtype_words(str(schema.field(column.name).type)), (
                year,
                column.name,
                column.dtype,
                str(schema.field(column.name).type),
            )
    assert list(load_runs().columns) == names
