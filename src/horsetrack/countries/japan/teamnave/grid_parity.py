"""JRA-VAN history against Team-Nave on the checkpoint grid's overlap (#1199;
docs/specs/teamnave.md, "Grid parity"; docs/specs/frame.md, "The board checkpoint blocks" and "The
Team-Nave late-board blocks").

At each checkpoint both sources cover, `CHECKPOINTS` (the grid t-checkpoints of at most 15 minutes,
taken from `frame.checkpoints.GRID` and `MINUTES`: t15, t10, t5 to t1), the two built frame
blocks are compared runner by runner: JRA-VAN's `board_<cp>` and Team-Nave's `tn_late_<cp>`,
keyed by race_id and horse_id.

- `agreement(board, teamnave, checkpoint)`, pure, one row per pool ('WIN', 'PLACE'):
  - A runner is on a source for a pool when that source prices it there (WIN: `win_odds` not
    null; PLACE: `place_lo` not null), so a runner scratched or unpriced on one board is on the
    other source only; a race is on a source when one of its runners is. `races_*` and
    `runners_*` count both, JRA-VAN only, Team-Nave only and neither, over every race and runner
    of the two frames.
  - A race's stamp on a source is the latest `stamp_utc` among its runners on it.
    `equal_stamp_share` is the share of the races on both whose two stamps are equal; the stamp
    gap is JRA-VAN's stamp minus Team-Nave's in minutes over the races on both (negative:
    JRA-VAN's board is the older), its median and its 10% and 90% quantiles (numpy, linear).
  - Agreement (the tolerance): two prices agree when they are the same number of tenths,
    `rint(10 * odds)` equal on both sides, JRA-VAN's float32 widened to float64 first (so 2.1
    stored as 2.0999999 is 21 tenths). JRA quotes odds in tenths, so prices a tick or more apart
    disagree, and a 10% difference always does. A WIN runner agrees on `win_odds`; a PLACE runner
    when both `place_lo` and `place_hi` agree (two missing `place_hi` agree, one missing does
    not). `agree_share` is over the runners on both, `agree_share_equal_stamp` over the runners
    on both in races with equal stamps.
  - A share or gap over nothing is NaN. A checkpoint off CHECKPOINTS is a ValueError.
- `run(years=None, registry=None, path=None)`: reads `<data>/processed/japan/frame/runners/
  {board_<cp>,tn_late_<cp>}/<YYYY>.parquet` for every cp, one year at a time, column-scoped
  (keys, `_stamp_utc`, `_win_odds`, `_place_lo`, `_place_hi`). `years` None is every year from
  2020 with one of those files; a year read must have all of them (a missing one is a
  FileNotFoundError). Races before Team-Nave's first day (`teamnave.fetch.FIRST_DAY`) are
  dropped; so are a holdout day's races (`is_holdout_day` on the race_id's date, looked up at the
  call; the spine holds none, so this guards a hand-made file), counted and named nowhere. The
  report goes through `write_report` (sources teamnave and jravan; default
  `$HORSETRACK_DATA_DIR/reports/teamnave-grid-parity.md`, refused inside the repository), and
  every run appends one registry record (`family_spec()` frozen first), a failure as 'failed'
  before it is raised.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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
from horsetrack.countries.japan.frame import checkpoints
from horsetrack.countries.japan.frame.spec import KEYS, frame_dir
from horsetrack.countries.japan.teamnave.fetch import FIRST_DAY

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 1199, "P1199"
FAMILY_ID = "japan-teamnave-grid-parity-v1"
VARIANT = "frame-board-vs-tn-late-same-tenths"
SOURCES = ("teamnave", "jravan")
FOLD_SCHEME = "in-sample:development-days"
REPORT_NAME = "teamnave-grid-parity.md"
LATEST_MIN = 15  # Team-Nave's late boards run from T-15 to T-1
CHECKPOINTS = tuple(
    cp
    for cp in checkpoints.GRID
    if cp in checkpoints.MINUTES and checkpoints.MINUTES[cp] <= LATEST_MIN
)
POOLS = ("WIN", "PLACE")
FIRST_YEAR = FIRST_DAY.year
COUNTS = (
    "races_both",
    "races_jravan_only",
    "races_teamnave_only",
    "races_neither",
    "runners_both",
    "runners_jravan_only",
    "runners_teamnave_only",
    "runners_neither",
)
SHARES = (
    "equal_stamp_share",
    "stamp_gap_median_min",
    "stamp_gap_q10_min",
    "stamp_gap_q90_min",
    "agree_share",
    "agree_share_equal_stamp",
)
COLUMNS = ("checkpoint", "pool", *COUNTS, *SHARES)
_VALUES = ("stamp_utc", "win_odds", "place_lo", "place_hi")
_PRICED = {"WIN": "win_odds", "PLACE": "place_lo"}  # the price that puts a runner on a pool
_AGREE = {"WIN": ("win_odds",), "PLACE": ("place_lo", "place_hi")}


def _check(checkpoint: str) -> None:
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"no compared checkpoint {checkpoint!r} (have {CHECKPOINTS})")


# --------------------------------------------------------------------------- the agreement


def _side(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """`frame`'s keys and block `name`'s values, plain dtypes (keys object, prices float64)."""
    out = pd.DataFrame({k: frame[k].astype(object).to_numpy() for k in KEYS})
    out["stamp_utc"] = pd.to_datetime(frame[f"{name}_stamp_utc"], utc=True).array
    for value in _VALUES[1:]:
        out[value] = pd.to_numeric(frame[f"{name}_{value}"]).astype("float64").to_numpy()
    return out


def _tenths(values: pd.Series) -> pd.Series:
    return np.rint(values.astype("float64") * 10.0)


def _same(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Per row: the two prices are the same number of tenths, or both missing."""
    both_missing = a.isna().to_numpy() & b.isna().to_numpy()
    return (_tenths(a) == _tenths(b)).to_numpy(bool) | both_missing


def _four(on_jv: np.ndarray, on_tn: np.ndarray) -> tuple[int, int, int, int]:
    return (
        int((on_jv & on_tn).sum()),
        int((on_jv & ~on_tn).sum()),
        int((~on_jv & on_tn).sum()),
        int((~on_jv & ~on_tn).sum()),
    )


def _share(flags: np.ndarray) -> float:
    return float(flags.mean()) if len(flags) else math.nan


def _pool_row(joined: pd.DataFrame, checkpoint: str, pool: str) -> dict[str, Any]:
    priced = _PRICED[pool]
    on_jv = joined[f"{priced}_jv"].notna().to_numpy(bool)
    on_tn = joined[f"{priced}_tn"].notna().to_numpy(bool)
    races = joined["race_id"].to_numpy(object)
    per_race = pd.DataFrame(
        {
            "on_jv": on_jv,
            "on_tn": on_tn,
            "stamp_jv": joined["stamp_utc_jv"].where(on_jv),
            "stamp_tn": joined["stamp_utc_tn"].where(on_tn),
        }
    ).groupby(races, sort=False)
    race = per_race.agg(
        on_jv=("on_jv", "any"),
        on_tn=("on_tn", "any"),
        stamp_jv=("stamp_jv", "max"),
        stamp_tn=("stamp_tn", "max"),
    )
    race_jv, race_tn = race["on_jv"].to_numpy(bool), race["on_tn"].to_numpy(bool)
    common = race.loc[race_jv & race_tn]
    gaps = ((common["stamp_jv"] - common["stamp_tn"]).dt.total_seconds() / 60.0).to_numpy(float)
    equal_races = set(common.index[gaps == 0])
    quantiles = np.quantile(gaps, [0.1, 0.5, 0.9]) if len(gaps) else [math.nan] * 3

    both = on_jv & on_tn
    agree = np.ones(len(joined), dtype=bool)
    for value in _AGREE[pool]:
        agree &= _same(joined[f"{value}_jv"], joined[f"{value}_tn"])
    in_equal = joined["race_id"].isin(equal_races).to_numpy(bool)
    return {
        "checkpoint": checkpoint,
        "pool": pool,
        **dict(zip(COUNTS, (*_four(race_jv, race_tn), *_four(on_jv, on_tn)), strict=True)),
        "equal_stamp_share": _share(gaps == 0),
        "stamp_gap_median_min": float(quantiles[1]),
        "stamp_gap_q10_min": float(quantiles[0]),
        "stamp_gap_q90_min": float(quantiles[2]),
        "agree_share": _share(agree[both]),
        "agree_share_equal_stamp": _share(agree[both & in_equal]),
    }


def agreement(board: pd.DataFrame, teamnave: pd.DataFrame, checkpoint: str) -> pd.DataFrame:
    """JRA-VAN's `board_<checkpoint>` against Team-Nave's `tn_late_<checkpoint>`, one row per pool
    (COLUMNS); the inputs are untouched."""
    _check(checkpoint)
    jv = _side(board, f"board_{checkpoint}")
    tn = _side(teamnave, f"tn_late_{checkpoint}")
    joined = jv.merge(tn, on=list(KEYS), how="outer", suffixes=("_jv", "_tn"))
    rows = [_pool_row(joined, checkpoint, pool) for pool in POOLS]
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    return frame.astype(dict.fromkeys(COUNTS, "int64"))


# --------------------------------------------------------------------------- the run


@dataclass
class GridParityRun:
    path: Path
    run_id: str
    agreement: pd.DataFrame  # one row per (checkpoint, pool), COLUMNS
    years: list[int]
    holdout_days: int


def family_spec() -> dict[str, Any]:
    """The plain-JSON spec the family is frozen with (static)."""
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": "at each checkpoint both sources cover, do the built JRA-VAN board_<cp> and "
        "Team-Nave tn_late_<cp> blocks hold the same board: coverage, stamps and prices",
        "days": f"every development race day from {FIRST_DAY.isoformat()} in the built frame",
        "checkpoints": list(CHECKPOINTS),
        "pools": {"WIN": "win_odds", "PLACE": "place_lo and place_hi"},
        "inputs": "frame runners blocks board_<cp> (jravan) and tn_late_<cp> (teamnave, rule 2)",
        "on_a_source": "the source prices the runner (WIN win_odds, PLACE place_lo not null)",
        "race_stamp": "the latest stamp_utc among the race's runners on the source",
        "agree": "rint(10 * odds) equal on both sides (PLACE: lo and hi; two missing hi agree)",
        "metrics": [
            "races and runners on both, JRA-VAN only, Team-Nave only, neither",
            "equal_stamp_share",
            "stamp gap (JRA-VAN - Team-Nave, min) median, q10, q90 (numpy linear)",
            "agree_share, agree_share_equal_stamp",
        ],
    }


def _block_path(name: str, year: int) -> Path:
    return frame_dir() / "runners" / name / f"{year}.parquet"


def _names() -> list[str]:
    return [f"{prefix}_{cp}" for cp in CHECKPOINTS for prefix in ("board", "tn_late")]


def built_years() -> list[int]:
    """The years from FIRST_YEAR with a file of one of the compared blocks."""
    found: set[int] = set()
    for name in _names():
        folder = frame_dir() / "runners" / name
        if folder.is_dir():
            found |= {int(p.stem) for p in folder.glob("*.parquet") if p.stem.isdigit()}
    return sorted(y for y in found if y >= FIRST_YEAR)


def _race_dates(race_ids: pd.Series) -> pd.Series:
    """The date in each race_id (`jra:<YYYY-MM-DD>:<VENUE>:<NN>`)."""
    unique = pd.unique(race_ids.to_numpy(object))
    dates = {r: date.fromisoformat(str(r).split(":")[1]) for r in unique}
    return race_ids.map(dates)


def _read(name: str, year: int) -> pd.DataFrame:
    path = _block_path(name, year)
    if not path.is_file():
        raise FileNotFoundError(f"no frame file {path}: build block {name} for {year} first")
    columns = [*KEYS, *(f"{name}_{v}" for v in _VALUES)]
    return pq.read_table(path, columns=columns).to_pandas()


def _year(year: int, held: set[date]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Per checkpoint, the year's board and Team-Nave frames, kept to the development races from
    FIRST_DAY; the holdout days met are added to `held`."""
    out = {}
    for cp in CHECKPOINTS:
        frames = []
        for name in (f"board_{cp}", f"tn_late_{cp}"):
            frame = _read(name, year)
            days = _race_dates(frame["race_id"].astype(object))
            dropped = {d for d in set(days) if d < FIRST_DAY or is_holdout_day(COUNTRY, d)}
            held |= {d for d in dropped if d >= FIRST_DAY}
            frames.append(frame.loc[~days.isin(dropped).to_numpy(bool)].reset_index(drop=True))
        out[cp] = (frames[0], frames[1])
    return out


def _metrics(table: pd.DataFrame) -> list[FoldMetric]:
    out = []
    for row in table.to_dict("records"):
        fold = f"{row['pool']}_{row['checkpoint']}"
        for name, n in (
            ("agree_share", row["runners_both"]),
            ("agree_share_equal_stamp", row["runners_both"]),
            ("equal_stamp_share", row["races_both"]),
            ("stamp_gap_median_min", row["races_both"]),
        ):
            if math.isfinite(row[name]):
                out.append(FoldMetric(fold, name, float(row[name]), None, None, int(n)))
    return out


def _record(
    years: list[int], held: int, metrics: list[FoldMetric], status: str, notes: dict[str, str]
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
        components={"matcher": "teamnave.grid_parity.agreement"},
        params={
            "spec_hash": _spec_hash(family_spec()),
            "years": list(years),
            "holdout_days": held,
            "checkpoints": list(CHECKPOINTS),
            "first_day": FIRST_DAY.isoformat(),
        },
        metrics=tuple(metrics),
        status=status,
        notes=dict(notes),
    )


def _cell(value: Any, name: str) -> str:
    if isinstance(value, float) and math.isnan(value):
        return ""
    if name in COUNTS:
        return str(int(value))
    return f"{value:.3f}" if name.endswith("share") else f"{value:.2f}"


def _render(run_id: str, years: list[int], held: int, table: pd.DataFrame) -> str:
    head = list(COLUMNS)
    lines = [
        "# JRA-VAN history against Team-Nave on the checkpoint grid (#1199)",
        "",
        f"Run `{run_id}`, family `{FAMILY_ID}`. Private: built on JRA-VAN and Team-Nave "
        "(withheld, D21); never copy a figure into the repository.",
        "",
        f"Years read: {', '.join(map(str, years))}; races from {FIRST_DAY.isoformat()} on. "
        f"Holdout days dropped: {held} (counted only).",
        "",
        "Per checkpoint and pool, JRA-VAN's built `board_<cp>` against Team-Nave's "
        "`tn_late_<cp>` (rule 2). A runner is on a source when that source prices it (WIN "
        "win_odds, PLACE place_lo), a race when one of its runners is; a race's stamp is the "
        "latest among its priced runners. The stamp gap is JRA-VAN minus Team-Nave in minutes "
        "(negative: JRA-VAN's board is the older). Prices agree when they are the same number "
        "of tenths (PLACE: lo and hi).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for row in table.to_dict("records"):
        cells = [str(row[c]) if c in ("checkpoint", "pool") else _cell(row[c], c) for c in head]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(
    *,
    years: Iterable[int] | None = None,
    registry: Registry | None = None,
    path: str | Path | None = None,
) -> GridParityRun:
    """The grid parity run over `years` (None: `built_years()`): the private report through
    `write_report` (default `$HORSETRACK_DATA_DIR/reports/teamnave-grid-parity.md`) and one
    registry record; a failure is recorded as a failed run, then raised."""
    registry = default_registry(COUNTRY) if registry is None else registry
    registry.freeze_family(FAMILY_ID, family_spec())
    notes = {"run_utc": datetime.now(timezone.utc).isoformat()}
    read: list[int] = []
    held: set[date] = set()
    try:
        asked = built_years() if years is None else sorted(set(years))
        if not asked:
            raise FileNotFoundError(f"no built board_<cp> or tn_late_<cp> file from {FIRST_YEAR}")
        parts: dict[str, list[tuple[pd.DataFrame, pd.DataFrame]]] = {cp: [] for cp in CHECKPOINTS}
        for year in asked:
            for cp, frames in _year(year, held).items():
                parts[cp].append(frames)
            read.append(year)
        rows = []
        for cp in CHECKPOINTS:
            board = pd.concat([b for b, _ in parts[cp]], ignore_index=True)
            teamnave = pd.concat([t for _, t in parts[cp]], ignore_index=True)
            rows.append(agreement(board, teamnave, cp))
            parts[cp] = []
        table = pd.concat(rows, ignore_index=True)
        record = _record(read, len(held), _metrics(table), "scored", notes)
        run_id = _sha256(_canonical(_record_data(record)))
        target = Path(path) if path is not None else paths.reports_dir() / REPORT_NAME
        written = write_report(target, _render(run_id, read, len(held), table), sources=SOURCES)
        registry.append(record)
    except Exception as exc:
        error = {**notes, "error": f"{type(exc).__name__}: {exc}"[:500]}
        registry.append(_record(read, len(held), [], "failed", error))
        raise
    return GridParityRun(written, run_id, table, read, len(held))


def summary_lines(result: GridParityRun) -> list[str]:
    """The command's lines: the report, the run and each checkpoint's agreement per pool."""
    lines = [
        f"wrote {result.path}",
        f"run {result.run_id}; years {', '.join(map(str, result.years))}; "
        f"holdout days {result.holdout_days}",
    ]
    for row in result.agreement.to_dict("records"):
        share = row["agree_share"]
        text = "n/a" if math.isnan(share) else f"{share:.3f}"
        lines.append(
            f"  {row['pool']} {row['checkpoint']}: {row['runners_both']} runners on both, "
            f"agree {text}"
        )
    return lines
