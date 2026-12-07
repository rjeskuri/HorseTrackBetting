"""The feature store's build (#1211, docs/specs/features.md; docs/feature-spec.md 3).

`build_concept(concept, decision, year, *, registry=None)` (None: `default_registry()`) reads the
frame spine of `year` with its holdout days dropped in the scan (`core.eval.holdout.
development_filter`, the rule looked up at call time), hands it to the concept's
`history(year, decision, spine)` and writes what it returns to
`<store dir>/<concept>/<decision>/<YYYY>.parquet`: `race_id`, `horse_id` and `race_date` (the
spine's rows, in its order; `race_date` lets a reader drop holdout days without the frame), then
per feature its values (missing kept as null, never filled) and `<feature>__reason` (null where the
value is present, else the `.value` of one of the feature's declared Reasons). An output that breaks
this (a spine row missing or added, a column missing or undeclared, a missing value without a
reason, a reason on a present value, a reason not declared) is a ValueError and nothing is written.

The manifest `<concept>/<decision>/manifest.json` keeps, per year built: the code version
(`frame.build.code_version()`), the file's sha256, its rows, the reason counts per feature and each
input's build id (a frame file's: the sha256 its build record `_build/<block>-<YYYY>.json` gives;
another file's own sha256); no wall time. Files go through a tmp file and `os.replace`, so the same
inputs write the same bytes. The store dir is refused inside the repository before anything is
read or written. Decision times are T-3, T-10 and BET (#1290, the betting-time decision: the placer
submits around post - 1.1 min, 即PAT closes at post - 1): post_utc minus 3 min, 10 min or
`bet_offset_s` of `config/decision.yaml` (66 s), read at call time (`decision_offset`,
`decision_utc`).
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import horsetrack.core.eval.holdout as holdout
from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.features.registry import (
    DAY,
    REASON_SUFFIX,
    Concept,
    Reason,
    Registry,
    default_registry,
)
from horsetrack.countries.japan.frame.blocks.spine import BLOCKS as SPINE_BLOCKS
from horsetrack.countries.japan.frame.build import BUILD_DIR, _replace, code_version, sha256_of
from horsetrack.countries.japan.frame.spec import KEYS, add_input, block_file, collecting, frame_dir

COUNTRY = "japan"
BET = "BET"  # the betting-time decision (#1290): post_utc - bet_offset_s of config/decision.yaml
DECISIONS = ("T-3", "T-10", BET)
MINUTES = {"T-3": 3, "T-10": 10}  # the grid decisions' minutes before post
STORE_SUBDIR = Path("features") / COUNTRY / "store"  # under the data dir
MANIFEST = "manifest.json"
YEAR_FILE = re.compile(r"[0-9]{4}\.parquet")
SPINE = SPINE_BLOCKS[0]


def store_dir() -> Path:
    """`<data dir>/features/japan/store`, resolved; DataDirInsideRepo if it is in the repo."""
    return paths.outside_repo(paths.data_dir() / STORE_SUBDIR, what="the feature store dir")


def check_decision(decision: str) -> str:
    if decision not in DECISIONS:
        raise ValueError(f"no decision time {decision!r}: the decision times are {DECISIONS}")
    return decision


def decision_offset(decision: str) -> pd.Timedelta:
    """How long before post the decision is: 3 or 10 minutes; at BET `bet_offset_s` of
    `config/decision.yaml`."""
    if check_decision(decision) == BET:
        return pd.Timedelta(seconds=int(load_country_yaml(COUNTRY, "decision")["bet_offset_s"]))
    return pd.Timedelta(minutes=MINUTES[decision])


def decision_utc(rows: pd.DataFrame, decision: str) -> pd.Series:
    """Each row's decision time: its `post_utc` minus the decision's offset (NaT without one)."""
    return pd.to_datetime(rows["post_utc"], utc=True) - decision_offset(decision)


def development_days(start: date, end: date) -> ds.Expression:
    """The scan filter keeping `race_date` on the development days from `start` to `end`."""
    return holdout.development_filter(COUNTRY, start, end, column=DAY)


def year_files(folder: Path, last_year: int | None = None) -> list[Path]:
    """The `<YYYY>.parquet` files of `folder` (up to `last_year`), by year."""
    found = sorted(p for p in folder.glob("*.parquet") if YEAR_FILE.fullmatch(p.name))
    return [p for p in found if last_year is None or int(p.stem) <= last_year]


def spine_years() -> list[int]:
    """Every year with a frame spine file."""
    folder = frame_dir() / block_file(SPINE, 0).parent
    years = [int(p.stem) for p in year_files(folder)]
    if not years:
        raise FileNotFoundError(f"no spine file under {folder}: `horsetrack japan frame build`")
    return years


def read_spine(year: int) -> pa.Table:
    """The spine of `year` without its holdout days, recorded as an input of the build."""
    path = frame_dir() / block_file(SPINE, year)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: `horsetrack japan frame build --year {year} --block spine`"
        )
    add_input(path)
    keep = development_days(date(year, 1, 1), date(year, 12, 31))
    return pq.read_table(path, filters=keep)


def build_concept(
    concept: str, decision: str, year: int, *, registry: Registry | None = None
) -> int:
    """Build and write `concept` at `decision` for `year`; the rows written."""
    check_decision(decision)
    found = (default_registry() if registry is None else registry).concept(concept)
    folder = store_dir() / found.name / decision
    with collecting() as collected:
        spine = read_spine(year)
        out = found.history(year, decision, spine.to_pandas())
    table = _checked(found, out, spine)
    inputs = {key: _build_id(path) for key, path in sorted(collected.inputs.items())}
    path = folder / f"{year}.parquet"
    _replace(path, lambda tmp: pq.write_table(table, tmp, compression="zstd"))
    entry = {
        "code_version": code_version(),
        "file": path.name,
        "sha256": sha256_of(path),
        "rows": table.num_rows,
        "reasons": _reason_counts(found, table),
        "inputs": inputs,
    }
    manifest = folder / MANIFEST
    years = json.loads(manifest.read_text(encoding="utf-8"))["years"] if manifest.is_file() else {}
    years[str(year)] = entry
    text = json.dumps(
        {"concept": found.name, "decision": decision, "years": dict(sorted(years.items()))},
        indent=2,
        sort_keys=True,
    )
    _replace(manifest, lambda tmp: tmp.write_text(text + "\n", encoding="utf-8"))
    return table.num_rows


def _checked(concept: Concept, out: object, spine: pa.Table) -> pa.Table:
    """`out` as the store file's table, in the spine's order; ValueError if it breaks the
    contract."""
    where = f"concept {concept.name!r}"
    if not isinstance(out, pd.DataFrame):
        raise ValueError(f"{where}: the history builder returned {type(out).__name__}")
    wanted = [*KEYS, *(c for f in concept.features for c in (f.name, f.name + REASON_SUFFIX))]
    missing = [c for c in wanted if c not in out.columns]
    extra = [c for c in out.columns if c not in wanted]
    if missing or extra:
        raise ValueError(f"{where}: columns missing {missing}, undeclared {extra}")
    index = pd.MultiIndex.from_frame(spine.select(list(KEYS)).to_pandas().astype(str))
    got = pd.MultiIndex.from_frame(out[list(KEYS)].astype(str))
    if got.has_duplicates or len(got) != len(index) or not got.isin(index).all():
        raise ValueError(f"{where}: its {len(got)} rows are not the spine's {len(index)} {KEYS}")
    aligned = out.set_axis(got).reindex(index)
    columns = {k: spine.column(k) for k in (*KEYS, DAY)}
    for f in concept.features:
        values, reasons = aligned[f.name], aligned[f.name + REASON_SUFFIX]
        absent, given = values.isna().to_numpy(), reasons.notna().to_numpy()
        if (absent & ~given).any() or (given & ~absent).any():
            raise ValueError(
                f"{where}: {f.name} has {int((absent & ~given).sum())} missing values without a "
                f"reason and {int((given & ~absent).sum())} reasons on present values"
            )
        allowed = {r.value for r in f.reasons}
        stated = reasons[given].tolist()
        bad = sorted({repr(v) for v in stated if not isinstance(v, str) or v not in allowed})
        if bad:
            raise ValueError(
                f"{where}: {f.name}'s reasons {bad} are not among its declared {sorted(allowed)} "
                f"(the reasons: {[r.value for r in Reason]})"
            )
        array = pa.array(values, from_pandas=True)
        columns[f.name] = array.cast(pa.float64()) if pa.types.is_null(array.type) else array
        named = [r if g else None for r, g in zip(reasons.tolist(), given, strict=True)]
        columns[f.name + REASON_SUFFIX] = pa.array(named, pa.string())
    return pa.table(columns)


def _reason_counts(concept: Concept, table: pa.Table) -> dict[str, dict[str, int]]:
    """Per feature, the rows of each declared reason."""
    out = {}
    for f in concept.features:
        counts = pc.value_counts(table.column(f.name + REASON_SUFFIX)).to_pylist()
        seen = {c["values"]: c["counts"] for c in counts if c["values"] is not None}
        out[f.name] = {r.value: int(seen.get(r.value, 0)) for r in f.reasons}
    return out


def _build_id(path: Path) -> dict[str, str]:
    """A frame file's build id, the sha256 its build record gives; another file's own sha256."""
    root = frame_dir()
    if path.is_relative_to(root):
        parts = path.relative_to(root).parts
        if len(parts) == 3 and YEAR_FILE.fullmatch(parts[2]):
            record = root / BUILD_DIR / f"{parts[1]}-{Path(parts[2]).stem}.json"
            if record.is_file():
                return json.loads(record.read_text(encoding="utf-8"))["sha256"]
    return sha256_of(path)
