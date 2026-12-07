"""The missing-value study at T-3, the placer's decision time (#1272; feature-spec 1.2 steps 1-7).

#1215 (`japan-missing-values-v1`) and its wave 2 #1240 (`japan-missing-values-v2`) chose each
concept's fill at T-10. This module reruns the same frozen protocol at T-3 for every family whose
T-3 store differs from its T-10 store.

- `wave_one_spec()` / `wave_two_spec()`: `missing_values_run.study_spec()` and
  `missing_values_wave2.study_spec()` unchanged except the identity (`WAVE_ONE_ID` /
  `WAVE_TWO_ID`, `HYPOTHESIS_ID`, `TICKET`), the decision `DECISION` and the pre-registered scope
  rule under "scope" (`SCOPE`).
- `store_difference(t10, t3, columns)`: per column, joined on the runner keys, the runners at both
  decisions and at one only, and among the matched the values, the missingness and (where both
  frames hold `<column>__reason`) the missing reasons that differ. `in_scope(table)`: any
  difference. `compare_store(family, columns)` sums that table over the development days of the
  store's years (T-10 and T-3 files, column-scoped, holdout days dropped in the scan).
- `run_study(...)`: refuse an in-repo `out_dir`, check the specs' identity and the declared T-10
  fills, freeze both specs, compare every wave-one family and every wave-two staged family, read
  the T-3 frame of all families once (`missing_values_run.load_frame`), score stage 1 for the
  in-scope families only (each under its wave's T-3 family), then the assembled policy jointly
  under `WAVE_TWO_ID` (in-scope families at their T-3 choice, the rest at their declared T-10
  fill), and write the private report through `write_report`. With no family in scope nothing is
  read beyond the comparison. A failure after the freeze is recorded and re-raised. The holdout
  is never opened.

The rows are wave 1's at T-3 (`missing_values_run.load_eligible`): the runners priced at T-3 of
the races kept by `missing_values_run.drop_ineligible`, the owner's rule of 2026-12-07 (#1292),
which drops (a) races with fewer than two runners priced and (b) races whose winner had no price
(outcome dependent, a known upward bias, kept knowingly). A scored report lists the dropped races
by reason per quarter.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from horsetrack.core import paths
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import REASON_SUFFIX, Fill, default_registry
from horsetrack.countries.japan.features.store import development_days, store_dir
from horsetrack.countries.japan.frame.spec import KEYS
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import missing_values_run as run
from horsetrack.countries.japan.studies import missing_values_wave2 as w2
from horsetrack.countries.japan.studies.speed_run import markdown_table

TICKET = 1272
HYPOTHESIS_ID = "E1272"
DECISION = "T-3"
WAVE_ONE_ID = "japan-missing-values-t3-v1"
WAVE_TWO_ID = "japan-missing-values-t3-v2"
SCOPE = (
    "a family (wave 1's, wave 2's staged) is rerun at T-3 when its study columns in the T-3 store "
    "differ from the T-10 store over development days: a runner at one decision only, or among "
    "the matched runners a value, a missingness or a missing reason that differs; stage 1 scores "
    "the in-scope families only, the joint holds each in-scope family at its T-3 choice and every "
    "other family at its declared T-10 fill"
)
DIFFERENCES = ("only_t10", "only_t3", "value_differs", "missing_differs", "reason_differs")
COUNTS = ("matched", *DIFFERENCES)


# ---------------------------------------------------------------------------------------------
# The specs
# ---------------------------------------------------------------------------------------------


def _at_t3(spec: dict, family_id: str) -> dict:
    identity = {"family_id": family_id, "hypothesis_id": HYPOTHESIS_ID, "ticket": TICKET}
    return json.loads(json.dumps(spec | identity | {"decision": DECISION, "scope": SCOPE}))


def wave_one_spec() -> dict:
    return _at_t3(run.study_spec(), WAVE_ONE_ID)


def wave_two_spec() -> dict:
    return _at_t3(w2.study_spec(), WAVE_TWO_ID)


# ---------------------------------------------------------------------------------------------
# The store comparison
# ---------------------------------------------------------------------------------------------


def store_difference(t10: pd.DataFrame, t3: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """One row per column of `columns` (module docstring), counts in `COUNTS`."""
    columns, keys = list(columns), list(KEYS)
    reasons = [
        c + REASON_SUFFIX
        for c in columns
        if c + REASON_SUFFIX in t10.columns and c + REASON_SUFFIX in t3.columns
    ]
    both = t10[[*keys, *columns, *reasons]].merge(
        t3[[*keys, *columns, *reasons]],
        on=keys,
        how="outer",
        suffixes=("@t10", "@t3"),
        indicator=True,
        validate="one_to_one",
    )
    side = both.pop("_merge")
    matched = both[side == "both"]
    rows = []
    for c in columns:
        a, b = matched[f"{c}@t10"], matched[f"{c}@t3"]
        absent_a, absent_b = a.isna(), b.isna()
        row = {
            "column": c,
            "matched": len(matched),
            "only_t10": int((side == "left_only").sum()),
            "only_t3": int((side == "right_only").sum()),
            "value_differs": int((~absent_a & ~absent_b & (a != b)).fillna(False).sum()),
            "missing_differs": int((absent_a != absent_b).sum()),
            "reason_differs": 0,
        }
        reason = c + REASON_SUFFIX
        if reason in reasons:
            ra = matched[f"{reason}@t10"].astype("string").fillna("")
            rb = matched[f"{reason}@t3"].astype("string").fillna("")
            row["reason_differs"] = int((ra != rb).sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=["column", *COUNTS])


def in_scope(table: pd.DataFrame) -> bool:
    """Any runner at one decision only, or any differing value, missingness or reason."""
    return bool((table[list(DIFFERENCES)].to_numpy() > 0).any())


def _store_years(specs: Sequence[dict]) -> list[int]:
    last = max(int(q[:4]) for spec in specs for q in spec["quarters"])
    return list(range(run.FIRST_YEAR, last + 1))


def compare_store(family: str, columns: Sequence[str], years: Sequence[int]) -> pd.DataFrame:
    """`store_difference` of the family's T-10 and T-3 store files, summed over `years`'
    development days (column-scoped reads, holdout days dropped in the scan)."""
    columns, tables = list(columns), []
    for year in years:
        keep = development_days(date(year, 1, 1), date(year, 12, 31))
        files = {d: store_dir() / family / d / f"{year}.parquet" for d in (run.DECISION, DECISION)}
        names = {}
        for decision, path in files.items():
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing")
            names[decision] = set(pq.read_schema(path).names)
        reasons = [
            c + REASON_SUFFIX
            for c in columns
            if all(c + REASON_SUFFIX in n for n in names.values())
        ]
        read = [*KEYS, *columns, *reasons]
        t10, t3 = (pq.read_table(p, columns=read, filters=keep).to_pandas() for p in files.values())
        tables.append(store_difference(t10, t3, columns))
    summed = pd.concat(tables).groupby("column", sort=False)[list(COUNTS)].sum()
    return summed.loc[columns].reset_index()


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class T3Outcome:
    spec_hashes: dict[str, str]
    report_path: Path
    scope: dict[str, bool]
    fills: dict[str, dict[str, str]]
    comparison: dict[str, pd.DataFrame]
    failed: int


def _families(one: dict, two: dict) -> dict[str, list[str]]:
    """Every wave-one family and every wave-two staged family with its study columns."""
    return {**one["families"], **two["families"]}


def declared_fills(families: Sequence[str]) -> dict[str, str]:
    """Each family's T-10 fill as its Concept declares it (#1215, #1240)."""
    features = default_registry()
    out = {}
    for family in families:
        fill = features.concept(family).fill_at(run.DECISION)
        if not isinstance(fill, Fill):
            raise ValueError(f"concept {family!r} declares no T-10 fill")
        out[family] = fill.value
    return out


def _checked(specs, declared) -> tuple[dict, dict, dict[str, str]]:
    one, two = specs
    if one.get("family_id") != WAVE_ONE_ID or two.get("family_id") != WAVE_TWO_ID:
        raise ValueError(
            f"the T-3 run takes ({WAVE_ONE_ID}, {WAVE_TWO_ID}) specs, got "
            f"({one.get('family_id')!r}, {two.get('family_id')!r})"
        )
    if one.get("decision") != DECISION or two.get("decision") != DECISION:
        raise ValueError(f"the T-3 run's specs decide at {DECISION}")
    families = _families(one, two)
    declared = declared_fills(list(families)) if declared is None else dict(declared)
    absent = [f for f in families if f not in declared]
    if absent:
        raise ValueError(f"no declared T-10 fill for {absent}")
    declared = {f: ms._fill(declared[f]).value for f in families}
    for family, policy in two["fixed"].items():
        if family in declared and declared[family] != policy["fill"]:
            raise ValueError(
                f"family {family!r}: declared {declared[family]!r}, wave 2 froze {policy['fill']!r}"
            )
    return one, two, declared


def _merged(results: Sequence[ms.StudyResult]) -> ms.StudyResult:
    return ms.StudyResult(
        losses={k: v for r in results for k, v in r.losses.items()},
        table=pd.concat([r.table for r in results], ignore_index=True),
        chosen={k: v for r in results for k, v in r.chosen.items()},
        fits=[f for r in results for f in r.fits],
        failures={k: v for r in results for k, v in r.failures.items()},
        predictions={k: v for r in results for k, v in r.predictions.items()},
    )


def render_scope(comparison: Mapping[str, pd.DataFrame], fills: Mapping[str, dict]) -> str:
    summary = []
    for family, table in comparison.items():
        totals = {c: int(table[c].sum()) for c in DIFFERENCES}
        summary.append(
            {"family": family, "in_scope": in_scope(table), "columns": len(table), **totals}
        )
    lines = [
        f"# Missing-value study at {DECISION} (Japan, #{TICKET})",
        "",
        "Private report (D21: built on JRA-VAN, JRDB and Team-Nave).",
        "",
        "## Scope: each family's T-10 and T-3 store columns over development days",
        "",
        f"Rule: {SCOPE}.",
        "",
        markdown_table(summary),
        "",
        "## Fill per decision time",
        "",
        markdown_table([{"family": f, **v} for f, v in fills.items()]),
        "",
    ]
    for family, table in comparison.items():
        lines += [f"### {family}: per column", "", markdown_table(table), ""]
    return "\n".join(lines) + "\n"


def run_study(
    *,
    out_dir: Path | None,
    registry: Registry,
    specs: tuple[dict, dict] | None = None,
    load: Callable[[dict], pd.DataFrame] | None = None,
    compare: Callable[[str, Sequence[str]], pd.DataFrame] | None = None,
    declared: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> T3Outcome:
    """Check, freeze, compare, read, stage 1, joint, record, report (module docstring)."""
    out_dir = paths.reports_dir() if out_dir is None else paths.outside_repo(out_dir, what="out")
    specs = (wave_one_spec(), wave_two_spec()) if specs is None else specs
    one, two, declared = _checked(specs, declared)
    families = _families(one, two)
    if compare is None:
        years = _store_years((one, two))

        def compare(family: str, columns: Sequence[str]) -> pd.DataFrame:
            return compare_store(family, columns, years)

    git_sha = _git_sha()
    # both frozen before any store file is opened
    hashes = {spec["family_id"]: registry.freeze_family(spec["family_id"], spec) for spec in specs}

    builds: dict[str, str] = {}
    counts: dict = {}
    dropped = None
    stage = None
    try:
        comparison = {}
        for family, columns in families.items():
            comparison[family] = compare(family, list(columns))
            if log is not None:
                log(f"compare:{family}: in scope {in_scope(comparison[family])}")
        scope = {f: in_scope(t) for f, t in comparison.items()}
        wide = w2.load_spec(two)
        if any(scope.values()):
            if load is None:
                builds = run.store_builds(wide)
                frame, dropped = run.load_eligible(wide, counts)
            else:
                frame = load(wide)
                counts = {"model_rows": len(frame), "model_races": int(frame["race_id"].nunique())}
            if log is not None:
                log(f"frame: {counts.get('model_rows')} rows, {counts.get('model_races')} races")
            keep = dict(git_sha=git_sha, sources=run.SOURCES, data_builds=builds, log=log)
            results = []
            for spec in (one, two):
                scored = [f for f in spec["families"] if scope[f]]
                if scored:
                    results.append(
                        ms.score_study(frame, spec=spec, registry=registry, families=scored, **keep)
                    )
            result = _merged(results)
            chosen = {f: result.chosen.get(f, declared[f]) for f in two["families"]}
            overrides = {
                f: {"fill": result.chosen[f], "neutral": one["neutral"].get(f)}
                for f in two["fixed"]
                if f in result.chosen
            }
            joint = w2.score_joint(
                frame, spec=two, chosen=chosen, registry=registry, overrides=overrides, **keep
            )
            stage = (result, joint, run.coverage(frame, wide))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        for spec in specs:
            registry.append_many(run._failed_records(error, git_sha, builds, spec))
        raise
    t3_choice = stage[0].chosen if stage else {}
    fills = {
        f: {run.DECISION: declared[f], DECISION: t3_choice.get(f, declared[f])} for f in families
    }
    about = {
        "families": ", ".join(f"`{k}` spec sha256 `{v}`" for k, v in hashes.items()),
        "hypothesis": HYPOTHESIS_ID,
        "git": git_sha,
        "store": ", ".join(builds.values()) or "handed frame",
        "specs": "; ".join("`" + json.dumps(s, sort_keys=True) + "`" for s in specs),
        "written (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    text = render_scope(comparison, fills)
    if stage is None:
        text += "\nNo family is in scope: nothing was scored.\n\n"
        text += "\n".join(f"- {key}: {value}" for key, value in about.items()) + "\n"
    else:
        result, joint, panel = stage
        text += "\n" + w2.render_report(
            result, joint, panel, counts, about, ticket=TICKET, dropped=dropped
        )
    report = write_report(
        out_dir / "missing-values" / f"{WAVE_TWO_ID}-{hashes[WAVE_TWO_ID][:16]}.md",
        text,
        sources=run.SOURCES,
    )
    failed = len(stage[0].failures) + len(stage[1].failures) if stage else 0
    return T3Outcome(
        spec_hashes=hashes,
        report_path=report,
        scope=scope,
        fills=fills,
        comparison=comparison,
        failed=failed,
    )
