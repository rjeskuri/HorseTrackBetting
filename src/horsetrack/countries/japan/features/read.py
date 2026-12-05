"""The models' read API on the feature store (#1211, docs/specs/features.md).

`read_features(concept, decision, *, years=None, columns=None, registry=None)`: the built rows of a
registered concept (`years` None: every built year) with `race_id`, `horse_id` and, per feature
asked (`columns`, None: all the concept's), its value and its `__reason` column. Only the store's
files are read, never the frame or a raw table; every holdout day is dropped in the scan (by the
file's `race_date`, the rule looked up at call time). A name that is not a registered concept, a
feature of another concept and a bad decision are refused (KeyError, ValueError).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from horsetrack.countries.japan.features.registry import (
    DAY,
    REASON_SUFFIX,
    Registry,
    default_registry,
)
from horsetrack.countries.japan.features.store import (
    check_decision,
    development_days,
    store_dir,
    year_files,
)
from horsetrack.countries.japan.frame.spec import KEYS


def read_features(
    concept: str,
    decision: str,
    *,
    years: Iterable[int] | None = None,
    columns: Sequence[str] | None = None,
    registry: Registry | None = None,
) -> pd.DataFrame:
    """The store's rows of `concept` at `decision`, holdout days dropped."""
    names = features_of(concept, decision, columns, registry)
    return read_rows(concept, decision, names, years=years)


def features_of(
    concept: str, decision: str, columns: Sequence[str] | None, registry: Registry | None
) -> list[str]:
    """The features of a registered `concept` asked by `columns` (None: all of them)."""
    check_decision(decision)
    found = (default_registry() if registry is None else registry).concept(concept)
    declared = [f.name for f in found.features]
    names = declared if columns is None else list(dict.fromkeys(columns))
    unknown = [c for c in names if c not in declared]
    if unknown:
        raise KeyError(f"no feature {unknown} in concept {concept!r}: its features are {declared}")
    return names


def read_rows(
    concept: str,
    decision: str,
    names: Sequence[str],
    *,
    years: Iterable[int] | None = None,
    day: date | None = None,
) -> pd.DataFrame:
    """The keys and `names`' values and reasons from the store files of `years` (None: every
    built year), only development days (and only `day` when given)."""
    folder = store_dir() / concept / decision
    if years is None:
        wanted = [int(p.stem) for p in year_files(folder)]
    else:
        wanted = sorted({int(y) for y in years})
    columns = [*KEYS, *(c for n in names for c in (n, n + REASON_SUFFIX))]
    tables = []
    for year in wanted:
        path = folder / f"{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing: `horsetrack japan features build --concept {concept} "
                f"--decision {decision} --year {year}`"
            )
        keep = development_days(date(year, 1, 1), date(year, 12, 31))
        if day is not None:
            keep = keep & (ds.field(DAY) == pa.scalar(day, pa.date32()))
        tables.append(pq.read_table(path, columns=columns, filters=keep))
    if not tables:
        return pd.DataFrame(columns=columns)
    return pa.concat_tables(tables).to_pandas()
