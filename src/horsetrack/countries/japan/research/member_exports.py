"""The meld's level-1 members exported as C4 stack members at T-11 and T-6 (#1024, epic #1022).

#98's meld reads its members from out-of-fold exports in its own format (race_id, horse_id,
race_date, oof_fold and the member's columns, `studies.meld.MEMBER_FILES`). The C4 stack (#812,
#835) reads members in the mining harness's format (`mining.EXPORT`: race_id, horse_id, member,
logp, p, member_fold, member_train_end), one member per checkpoint. This module converts one into
the other; it fits nothing.

- `LEVEL1`: stem -> (export, column, transform, ticket). `rating_v1` (#91, logp renormalised within
  the race), `ability_v1` (#92, ln p_ability renormalised), `ix_<block>_v1` (#93's six blocks,
  u_<block> log-softmaxed within the race), `competition_v1` (#751), `lineage_v1` (#752, no export
  yet) and `p_speed_v1` (#753).
- `to_member_rows(export, *, member, folds, checkpoints)`: the export's rows as `<stem>-t<k>` for
  each checkpoint (a card-only member: the same logp at every checkpoint), member_fold the row's
  oof_fold and member_train_end that quarter's train_end (`studies.meld.population_frame`'s rule).
  A row with no oof_fold, an oof_fold naming no quarter, or one whose quarter trained on its race
  day is dropped and counted, as is every row of a race where a row has no finite value.
- `export_level1(*, members_dir=None)`: reads each export under
  `$HORSETRACK_DATA_DIR/features/japan/` (holdout days dropped by `split_off` as
  `studies.meld.read_members` does), the quarters `walk_forward` over the exports' development
  race days (min_train 1, every quarter of the exports labelled), writes each available stem to
  `<members_dir>/<stem>-t<k>.parquet` (default `features/japan/members`) and
  `level1-manifest.json` beside them: per stem the source file and its sha256, rows written, rows
  dropped by reason and the first and last race day, or why it is missing. Byte-stable: sorted
  rows, fixed columns and dtypes, sorted JSON keys. Every output stays under the data directory
  (D21: ability and lineage read JRA-VAN). The exports themselves are only read.

CLI: `horsetrack japan ensemble export-level1`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.folds import Fold, FoldScheme, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import split_off
from horsetrack.countries.japan.research.mining import EXPORT, _log_softmax, _write_member
from horsetrack.countries.japan.studies.meld import IX, MEMBER_FILES
from horsetrack.countries.japan.studies.meta import file_digest

COUNTRY = "japan"
TICKET = 1024
CHECKPOINTS = (11, 6)
KEYS = ("race_id", "horse_id", "race_date", "oof_fold")
MANIFEST = "level1-manifest.json"
RENORMALISE = "renormalised within race"
LN_RENORMALISE = "ln, renormalised within race"
LOG_SOFTMAX = "log-softmax within race"
LEVEL1 = {  # stem -> (export, column, transform, ticket)
    "rating_v1": ("rating", "logp", RENORMALISE, 91),
    "ability_v1": ("ability", "p_ability", LN_RENORMALISE, 92),
    **{f"ix_{b}_v1": ("interactions", f"u_{b}", LOG_SOFTMAX, 93) for b in IX},
    # #531's combined variant: every competition term on the pooled ability base
    "competition_v1": ("competition", "u_field_all", LOG_SOFTMAX, 751),
    # #752 has not landed: no export, so no column to name yet
    "lineage_v1": ("lineage", None, None, 752),
    # #347's Plackett-Luce scale with #97's drift, normal error (the export's only error)
    "p_speed_v1": ("p_speed", "logp_pl:drift=0.004:t_df=none", RENORMALISE, 753),
}
# Exports without a MEMBER_FILES name: written under a spec-hash name by their studies
GLOBS = {"competition": "competition-japan-*.parquet", "p_speed": "p-speed-japan-*.parquet"}
NOT_LANDED = {"lineage": "no export: #752 not landed"}
DROPS = ("no_oof_fold", "unknown_fold", "in_sample", "no_value")


def quarter_folds(days: Sequence[date], scheme: FoldScheme | None = None) -> list[Fold]:
    """D9's quarters over `days` with min_train 1 (as `studies.meld.quarters`), the first quarter
    of `days` included: a lead day well before it gives that quarter its fold, and a fold's
    train_end depends only on its own quarter's days (the embargo from its first day, never past
    the day before the quarter). The lead day's own fold is left out."""
    days = sorted(set(days))
    if not days:
        return []
    scheme = dataclasses.replace(scheme or load_country_scheme(COUNTRY), min_train=1)
    lead = days[0] - timedelta(days=800)  # over two years: beyond min_train 1 of any unit
    folds = walk_forward(pd.to_datetime([lead, *days]), scheme=scheme)
    return [f for f in folds if (np.asarray(f.test_idx) > 0).any()]


def _values(export: pd.DataFrame, column: str, transform: str) -> np.ndarray:
    v = export[column].to_numpy(dtype=float)
    if transform == LN_RENORMALISE:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.log(v)
    return v


def _member_rows(
    export: pd.DataFrame,
    *,
    member: str,
    folds: Sequence[Fold],
    checkpoints: Sequence[int] = CHECKPOINTS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """`to_member_rows` and the export rows dropped by reason (`DROPS`)."""
    _, column, transform, _ = LEVEL1[member]
    if column is None:
        raise ValueError(f"{member} has no export column yet")
    train_end = {f.test_start.isoformat(): pd.Timestamp(f.train_end) for f in folds}
    label = export["oof_fold"].astype("string")
    blank = (label.isna() | (label.str.strip() == "").fillna(True)).to_numpy(dtype=bool)
    labels = np.where(blank, None, label.astype(object).to_numpy())
    ends = pd.to_datetime(pd.Series(labels, dtype=object).map(train_end)).to_numpy()
    days = pd.to_datetime(export["race_date"]).dt.normalize().to_numpy()
    unknown = ~blank & pd.isna(ends)
    in_sample = ~blank & ~unknown & (ends >= days)
    kept = ~(blank | unknown | in_sample)
    v = _values(export, column, transform)
    races = export["race_id"].astype(str).to_numpy()
    bad_races = set(races[kept & ~np.isfinite(v)])
    no_value = kept & np.isin(races, list(bad_races))
    kept &= ~no_value
    dropped = {
        "no_oof_fold": int(blank.sum()),
        "unknown_fold": int(unknown.sum()),
        "in_sample": int(in_sample.sum()),
        "no_value": int(no_value.sum()),
    }
    rows = pd.DataFrame(
        {
            "race_id": races[kept],
            "horse_id": export["horse_id"].astype(str).to_numpy()[kept],
            "member_fold": labels[kept].astype(str),
            "member_train_end": pd.to_datetime(ends[kept]).astype("datetime64[ns]"),
        }
    )
    logp = _log_softmax(v[kept], rows["race_id"].to_numpy()) if len(rows) else v[kept]
    rows = rows.assign(logp=logp, p=np.exp(logp))
    rows = rows.sort_values(["race_id", "horse_id"], ignore_index=True)
    parts = [rows.assign(member=f"{member}-t{int(k)}") for k in checkpoints]
    out = pd.concat(parts, ignore_index=True) if parts else rows.assign(member="")
    out = out[list(EXPORT)].astype({"race_id": object, "horse_id": object, "member": object})
    return out.astype({"member_fold": object, "logp": float, "p": float}), dropped


def to_member_rows(
    export: pd.DataFrame,
    *,
    member: str,
    folds: Sequence[Fold],
    checkpoints: Sequence[int] = CHECKPOINTS,
) -> pd.DataFrame:
    """The export's rows as member `member` in `mining.EXPORT`'s columns, one copy per checkpoint
    named `<member>-t<k>`: logp the stem's transform within each race, p = exp(logp),
    member_fold the row's oof_fold and member_train_end the train_end of the fold whose
    test_start is that oof_fold. Rows without an out-of-fold quarter are dropped (module doc)."""
    return _member_rows(export, member=member, folds=folds, checkpoints=checkpoints)[0]


def _locate(export: str, features: Path) -> tuple[Path | None, str]:
    """The export's file and, when there is none, why."""
    if export in NOT_LANDED:
        return None, NOT_LANDED[export]
    if export in MEMBER_FILES:
        path = features / MEMBER_FILES[export][0]
        return (path, "") if path.is_file() else (None, f"no export: {path.name} not found")
    found = sorted(features.glob(GLOBS[export]), key=lambda p: (p.stat().st_mtime_ns, p.name))
    if not found:
        return None, f"no export: no {GLOBS[export]} under features/{COUNTRY}"
    return found[-1], ""  # the latest run's export


def _read_exports(features: Path) -> tuple[dict, dict]:
    """Each found export's development rows (keys and its stems' present columns) with its path,
    and each stem that cannot be read (stem -> reason)."""
    read: dict[str, tuple[Path, pd.DataFrame]] = {}
    missing: dict[str, str] = {}
    for export in dict.fromkeys(spec[0] for spec in LEVEL1.values()):
        stems = [s for s, spec in LEVEL1.items() if spec[0] == export]
        path, why = _locate(export, features)
        if path is None:
            missing |= dict.fromkeys(stems, why)
            continue
        have = set(pq.read_schema(path).names)
        lacking = [k for k in KEYS if k not in have]
        if lacking:
            missing |= dict.fromkeys(stems, f"{path.name} has no column(s) {', '.join(lacking)}")
            continue
        columns = []
        for stem in stems:
            column = LEVEL1[stem][1]
            if column in have:
                columns.append(column)
            else:
                missing[stem] = f"{path.name} has no column {column}"
        if not columns:
            continue
        table = pq.read_table(path, columns=[*KEYS, *columns])
        rows, _ = split_off(table.to_pandas(), "race_date", COUNTRY)
        read[export] = (path, rows.reset_index(drop=True))
    return read, missing


def _manifest_file(path: Path) -> str:
    data = paths.data_dir().resolve()
    resolved = path.resolve()
    return str(resolved.relative_to(data)) if resolved.is_relative_to(data) else str(resolved)


def _write_json(body: dict, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(body, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def export_level1(*, members_dir: Path | None = None) -> dict:
    """Write every available LEVEL1 stem as `<stem>-t<k>` member files and the manifest (module
    doc); returns the manifest."""
    features = paths.data_dir() / "features" / COUNTRY
    out_dir = features / "members" if members_dir is None else Path(members_dir)
    out_dir = paths.outside_repo(out_dir, what="members_dir")
    read, missing = _read_exports(features)
    days = {d.date() for _, rows in read.values() for d in pd.to_datetime(rows["race_date"])}
    folds = quarter_folds(sorted(days))
    entries: dict[str, dict] = {}
    for stem, (export, _, transform, ticket) in LEVEL1.items():
        base = {"export": export, "ticket": ticket, "transform": transform}
        if stem in missing or export not in read:
            reason = missing.get(stem, f"no export: {export}")
            stale = sorted(p.name for p in out_dir.glob(f"{stem}-t*.parquet"))
            if stale:
                reason += f"; earlier files left in place: {', '.join(stale)}"
            entries[stem] = base | {"status": "missing", "reason": reason}
            continue
        path, rows = read[export]
        out, dropped = _member_rows(rows, member=stem, folds=folds)
        if out.empty:
            reason = f"every row dropped: {json.dumps(dropped, sort_keys=True)}"
            entries[stem] = base | {"status": "missing", "reason": reason}
            continue
        for k in CHECKPOINTS:
            mine = out.loc[out["member"] == f"{stem}-t{k}"].reset_index(drop=True)
            _write_member(mine, out_dir / f"{stem}-t{k}.parquet")
        written = pd.to_datetime(
            rows.loc[rows["race_id"].astype(str).isin(set(out["race_id"])), "race_date"]
        )
        entries[stem] = base | {
            "status": "written",
            "column": LEVEL1[stem][1],
            "file": _manifest_file(path),
            "sha256": file_digest(path),
            "rows_written": len(out),
            "rows_dropped": dropped,
            "first_race_day": written.min().date().isoformat(),
            "last_race_day": written.max().date().isoformat(),
            "members": [f"{stem}-t{k}.parquet" for k in CHECKPOINTS],
        }
    manifest = {
        "ticket": TICKET,
        "checkpoints": list(CHECKPOINTS),
        "quarters": {f.test_start.isoformat(): f.train_end.isoformat() for f in folds},
        "members": entries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(manifest, out_dir / MANIFEST)
    return manifest
