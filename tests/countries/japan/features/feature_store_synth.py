"""Synthetic frame files and a test concept for the feature-store tests (#1211).

Nothing here calls the feature store: every expected value in the tests is worked out from the
fixtures below, by hand or from first principles.

- `Starter` is one spine row (a JRA runner of a race day), `Run` one row of the frame's long block
  `runs` (a run of a horse in any jurisdiction: "jra", "nar" or "overseas").
- `write_spine(data, year, starters)` writes `<frame>/runners/spine/<YYYY>.parquet` (`<frame>` is
  `<data>/processed/japan/frame`) in the spine block's columns and types, sorted as the spine is
  (race_id, horse_no, horse_id).
- `write_runs(data, year, runs)` writes `<frame>/long/runs/<YYYY>.parquet` in `runs.SCHEMA`, every
  run finished (finish_pos set, not scratched) and `avail_utc` 00:00 JST of the day after its
  race_date (the horse_runs rule).
- `write_record(data, block, year, path)` writes the frame build record
  `<frame>/_build/<block>-<YYYY>.json` as `frame.build` does, its `sha256` the file's own; it
  returns that sha256, the input's build id a manifest names.
- `stand_in(monkeypatch, held)` makes exactly `held` the holdout days: the rule is looked up at
  call time as `horsetrack.core.eval.holdout.is_holdout_day` (as `development_filter` does).
- `probe_concept(...)` is a concept of the test's own, two features whose values, missing values
  and reasons are worked out from the spine rows handed to its history builder (`probe_rows`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.countries.japan.frame.blocks.runs import SCHEMA as RUNS_SCHEMA

# isort: split
# (its own block: the package this ticket creates)
from horsetrack.countries.japan.features.registry import Concept, Feature, Reason

COUNTRY = "japan"
TOKYO = ZoneInfo("Asia/Tokyo")
KEYS = ("race_id", "horse_id")
FRAME = Path("processed") / "japan" / "frame"
STORE = Path("features") / "japan" / "store"
SPINE_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("horse_id", pa.string()),
        ("race_date", pa.date32()),
        ("venue", pa.string()),
        ("race_no", pa.int64()),
        ("horse_no", pa.int64()),
        ("post_utc", pa.timestamp("us", tz="UTC")),
        ("era_pre_reform", pa.int8()),
    ]
)


@dataclass(frozen=True)
class Starter:
    """A spine row: `race_id` is `jra:<YYYY-MM-DD>:<VENUE>:<NN>`, `post` the JST post time."""

    race_id: str
    horse_id: str
    horse_no: int
    post: str

    @property
    def day(self) -> date:
        return date.fromisoformat(self.race_id.split(":")[1])

    @property
    def key(self) -> tuple[str, str]:
        return (self.race_id, self.horse_id)

    @property
    def post_utc(self) -> datetime:
        hh, mm = (int(x) for x in self.post.split(":"))
        return datetime.combine(self.day, time(hh, mm), TOKYO).astimezone(timezone.utc)


@dataclass(frozen=True)
class Run:
    """A run of the frame's `runs` block in `jurisdiction` ('jra', 'nar' or 'overseas')."""

    horse_id: str
    day: date
    jurisdiction: str
    venue: str
    race_no: int

    @property
    def race_id(self) -> str:
        return f"{self.jurisdiction}:{self.day.isoformat()}:{self.venue}:{self.race_no:02d}"


def own_run(starter: Starter) -> Run:
    """The JRA run a spine row is (every runner's own run is in `runs`)."""
    _, day, venue, number = starter.race_id.split(":")
    return Run(starter.horse_id, date.fromisoformat(day), "jra", venue, int(number))


def jst_midnight_after(day: date) -> datetime:
    """00:00 Asia/Tokyo of the day after `day`, in UTC (when a run of `day` becomes known)."""
    return datetime.combine(day + timedelta(days=1), time(0, 0), TOKYO).astimezone(timezone.utc)


def spine_order(starters: Iterable[Starter]) -> list[Starter]:
    return sorted(starters, key=lambda s: (s.race_id, s.horse_no, s.horse_id))


def frame_path(data: Path, *parts: str) -> Path:
    return data / FRAME / Path(*parts)


def write_spine(data: Path, year: int, starters: Sequence[Starter]) -> Path:
    rows = [s for s in spine_order(starters) if s.day.year == year]
    path = frame_path(data, "runners", "spine", f"{year}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "race_id": [s.race_id for s in rows],
            "horse_id": [s.horse_id for s in rows],
            "race_date": [s.day for s in rows],
            "venue": [s.race_id.split(":")[2] for s in rows],
            "race_no": [int(s.race_id.split(":")[3]) for s in rows],
            "horse_no": [s.horse_no for s in rows],
            "post_utc": [s.post_utc for s in rows],
            "era_pre_reform": [1 for _ in rows],
        },
        schema=SPINE_SCHEMA,
    )
    pq.write_table(table, path)
    return path


def write_runs(data: Path, year: int, runs: Sequence[Run]) -> Path:
    rows = sorted(
        (r for r in runs if r.day.year == year), key=lambda r: (r.horse_id, r.day, r.race_id)
    )
    path = frame_path(data, "long", "runs", f"{year}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    given = {
        "horse_id": [r.horse_id for r in rows],
        "race_id": [r.race_id for r in rows],
        "race_date": [r.day for r in rows],
        "jurisdiction": [r.jurisdiction for r in rows],
        "venue": [r.venue for r in rows],
        "race_no": [r.race_no for r in rows],
        "horse_no": [1 + i % 9 for i, _ in enumerate(rows)],
        "is_scratched": [False for _ in rows],
        "finish_pos": [1 + i % 5 for i, _ in enumerate(rows)],
        "field_size": [12 for _ in rows],
        "avail_utc": [jst_midnight_after(r.day) for r in rows],
    }
    columns = {
        f.name: pa.array(given[f.name], type=f.type)
        if f.name in given
        else pa.nulls(len(rows), f.type)
        for f in RUNS_SCHEMA
    }
    pq.write_table(pa.table(columns, schema=RUNS_SCHEMA), path)
    return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_record(data: Path, block: str, year: int, path: Path) -> str:
    """The frame build record of `block`'s file of `year`; returns the file's sha256."""
    sha = sha256_file(path)
    record = {
        "block": block,
        "year": year,
        "file": path.relative_to(data / FRAME).as_posix(),
        "rows": pq.read_metadata(path).num_rows,
        "sha256": {"sha256": sha, "of": "file"},
        "code_version": "synthetic",
        "inputs": {},
        "counts": {},
    }
    out = data / FRAME / "_build" / f"{block}-{year}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha


def write_frame(
    data: Path, starters: Sequence[Starter], runs: Sequence[Run] = ()
) -> dict[tuple[str, int], str]:
    """The spine files of the starters' years and the runs files of the runs' years (each
    starter's own JRA run added), each with its build record; returns (block, year) -> sha256."""
    every_run = list(runs) + [own_run(s) for s in starters]
    shas: dict[tuple[str, int], str] = {}
    for year in sorted({s.day.year for s in starters}):
        shas[("spine", year)] = write_record(data, "spine", year, write_spine(data, year, starters))
    for year in sorted({r.day.year for r in every_run}):
        shas[("runs", year)] = write_record(data, "runs", year, write_runs(data, year, every_run))
    return shas


def store_path(data: Path, concept: str, decision: str, year: int) -> Path:
    return data / STORE / concept / decision / f"{year}.parquet"


def manifest_path(data: Path, concept: str, decision: str) -> Path:
    return data / STORE / concept / decision / "manifest.json"


def read_store(data: Path, concept: str, decision: str, year: int) -> pd.DataFrame:
    return pq.read_table(store_path(data, concept, decision, year)).to_pandas()


def files_under(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def json_leaves(value: object) -> list[object]:
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in json_leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in json_leaves(v)]
    return [value]


def isnull(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    try:
        return bool(math.isnan(value))  # type: ignore[arg-type]
    except TypeError:
        return False


def by_key(frame: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """Rows of a store frame keyed by (race_id, horse_id); a repeated key fails."""
    out: dict[tuple[str, str], dict] = {}
    for row in frame.to_dict("records"):
        key = (str(row["race_id"]), str(row["horse_id"]))
        assert key not in out, f"key {key} repeats"
        out[key] = row
    return out


# ---------------------------------------------------------------------------------------------
# The holdout stand-in
# ---------------------------------------------------------------------------------------------


def stand_in(monkeypatch: pytest.MonkeyPatch, held: Iterable[date]) -> None:
    """Make exactly `held` the holdout days of japan (looked up at call time)."""
    days = frozenset(held)

    def is_holdout_day(country: str, day: date) -> bool:
        return country == COUNTRY and day in days

    monkeypatch.setattr(holdout_module, "is_holdout_day", is_holdout_day)


# ---------------------------------------------------------------------------------------------
# A concept of the test's own
# ---------------------------------------------------------------------------------------------

PROBE = "probe"
PROBE_X = "probe_x"  # reasons: not yet available, build failure
PROBE_FLAG = "probe_flag"  # reasons: structurally undefined
PROBE_X_REASONS = frozenset({Reason.NOT_YET_AVAILABLE, Reason.BUILD_FAILURE})
PROBE_FLAG_REASONS = frozenset({Reason.STRUCTURALLY_UNDEFINED})
SCALE = {"T-3": 3.0, "T-10": 10.0, "BET": 1.1}  # BET: the betting-time decision (#1290)


def number(horse_id: str) -> int:
    return int(horse_id[-2:])


def probe_values(race_id: str, horse_id: str, decision: str) -> dict:
    """The probe's value and reason of each feature for one row at `decision`:

    - probe_x = number(horse_id) * SCALE[decision]; missing ("not yet available") for an
      odd number at T-10 and for a number divisible by 3 at T-3.
    - probe_flag = the race day's day of month + 0.5; missing ("structurally undefined") for the
      horse ids ending in 4 or 8, at either decision time.
    """
    n = number(horse_id)
    day = date.fromisoformat(race_id.split(":")[1])
    x_missing = (n % 2 == 1) if decision == "T-10" else (n % 3 == 0)
    flag_missing = n % 4 == 0
    return {
        PROBE_X: math.nan if x_missing else n * SCALE[decision],
        f"{PROBE_X}__reason": Reason.NOT_YET_AVAILABLE.value if x_missing else None,
        PROBE_FLAG: math.nan if flag_missing else day.day + 0.5,
        f"{PROBE_FLAG}__reason": Reason.STRUCTURALLY_UNDEFINED.value if flag_missing else None,
    }


def probe_rows(spine: pd.DataFrame, decision: str) -> pd.DataFrame:
    """The probe's history output for the spine rows handed to it, in their order."""
    rows = []
    pairs = zip(spine["race_id"].astype(str), spine["horse_id"].astype(str), strict=True)
    for race_id, horse_id in pairs:
        rows.append(
            {"race_id": race_id, "horse_id": horse_id, **probe_values(race_id, horse_id, decision)}
        )
    columns = [*KEYS, PROBE_X, f"{PROBE_X}__reason", PROBE_FLAG, f"{PROBE_FLAG}__reason"]
    out = pd.DataFrame(rows, columns=columns)
    for name in (PROBE_X, PROBE_FLAG):
        out[name] = out[name].astype("float64")
    for name in (f"{PROBE_X}__reason", f"{PROBE_FLAG}__reason"):
        out[name] = out[name].astype(object)
    return out


def feature(name: str, concept: str, reasons: frozenset, **overrides: object) -> Feature:
    fields = {
        "name": name,
        "concept": concept,
        "formula": f"{name}: a synthetic test formula",
        "inputs": ("frame:spine",),
        "availability": "block: spine (runners: from 00:00 JST of race_date)",
        "reasons": reasons,
        "transform": "none",
        "era_note": "era-free",
    }
    fields.update(overrides)
    return Feature(**fields)  # type: ignore[arg-type]


def probe_concept(
    *,
    history: Callable[[int, str, pd.DataFrame], pd.DataFrame] | None = None,
    live: Callable[[dict, str], pd.DataFrame] | None = None,
) -> Concept:
    """The probe concept: `history` defaults to `probe_rows` of the spine handed over, `live`
    to none."""
    return Concept(
        name=PROBE,
        features=(
            feature(PROBE_X, PROBE, PROBE_X_REASONS),
            feature(PROBE_FLAG, PROBE, PROBE_FLAG_REASONS),
        ),
        history=history or (lambda year, decision, spine: probe_rows(spine, decision)),
        live=live,
    )


# ---------------------------------------------------------------------------------------------
# The shared frame: eight horses over 2003 and 2004 (their ids end 01..08)
# ---------------------------------------------------------------------------------------------

A, B, C, D, E, F, G, H = (f"20011000{n:02d}" for n in range(1, 9))
SAT, SUN, NEXT_SAT = date(2004, 5, 1), date(2004, 5, 2), date(2004, 5, 8)
R2003 = "jra:2003-11-01:TOK:05"
R_SAT_1 = "jra:2004-05-01:TOK:01"
R_SAT_11 = "jra:2004-05-01:TOK:11"
R_SUN_3 = "jra:2004-05-02:KYO:03"
R_NEXT_2 = "jra:2004-05-08:TOK:02"

STARTERS = (
    Starter(R2003, D, 1, "12:20"),
    Starter(R2003, E, 2, "12:20"),
    Starter(R_SAT_1, A, 1, "10:05"),
    Starter(R_SAT_1, B, 2, "10:05"),
    Starter(R_SAT_1, C, 3, "10:05"),
    Starter(R_SAT_1, D, 4, "10:05"),
    Starter(R_SAT_11, F, 1, "15:40"),
    Starter(R_SAT_11, G, 2, "15:40"),
    Starter(R_SUN_3, E, 1, "11:10"),
    Starter(R_SUN_3, G, 2, "11:10"),
    Starter(R_SUN_3, H, 3, "11:10"),
    Starter(R_NEXT_2, F, 5, "10:35"),
)
# Runs besides the starters' own JRA runs (write_frame adds those).
OTHER_RUNS = (
    Run(B, date(2003, 8, 10), "nar", "44", 5),  # B: NAR before its first JRA run
    Run(C, date(1999, 6, 1), "overseas", "LCH", 3),  # C: overseas, years before
    Run(E, date(2003, 2, 1), "nar", "45", 2),  # E: NAR, then JRA in 2003-11
    Run(F, SAT, "nar", "30", 1),  # F: a NAR run on the same day as its first JRA run
    Run(H, SAT, "nar", "42", 7),  # H: a NAR run the day before its first JRA run
    Run(A, date(2005, 1, 5), "jra", "NAK", 4),  # A: a later run, after every spine row
)


def keys_of(year: int, held: Iterable[date] = ()) -> list[tuple[str, str]]:
    """The spine keys of `year` without the `held` days, in the spine's order."""
    skip = frozenset(held)
    return [s.key for s in spine_order(STARTERS) if s.day.year == year and s.day not in skip]


def day_of_key(key: tuple[str, str]) -> date:
    return date.fromisoformat(key[0].split(":")[1])
