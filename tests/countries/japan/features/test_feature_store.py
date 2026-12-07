"""Ticket #1211: the feature store's build, manifest, CLI, read API and parity harness.

Contract pinned here (the coder follows it):

- `features.store`: `DECISIONS` holds T-3, T-10 and, since #1290, the betting-time decision `BET`
  (`decision_utc`: post_utc minus 3 min, 10 min, or `bet_offset_s` of
  `countries/japan/config/decision.yaml`, 66 s); `store_dir()` is
  `<data dir>/features/japan/store`, resolved, refused inside the repository
  (`paths.DataDirInsideRepo`, as `frame_dir()`), before anything is read or written.
  `build_concept(concept, decision, year, *, registry=None)` (None: `default_registry()`) reads the
  frame spine of `year` (`<frame dir>/runners/spine/<YYYY>.parquet`) with its holdout days dropped,
  hands it to the concept's `history(year, decision, spine)` and writes what it returns to
  `<store dir>/<concept>/<decision>/<YYYY>.parquet`: the frame keys (`race_id`, `horse_id`, the
  spine's rows in the spine's order), each feature's values with NaN kept (never filled) and one
  `<feature>__reason` column per feature, null where the value is present and the `.value` of one
  of the feature's declared Reasons where it is missing. A decision outside DECISIONS is a
  ValueError, an unregistered concept a KeyError or ValueError, and a builder output that breaks
  the contract (a spine row missing or added, a feature or reason column missing, a missing value
  without a reason, a reason on a present value, a reason the feature does not declare or that is
  no Reason) a ValueError, with no file written for that year. The same inputs write the same
  bytes.
- The manifest `<store dir>/<concept>/<decision>/manifest.json` (no wall time): `concept`,
  `decision`, the code version (`frame.build.code_version()`, top level or per year) and `years`,
  keyed by the year as a string, each year built kept: `rows` (the file's rows), `reasons`
  (feature -> reason value -> count of rows) and `inputs` (each input's build id: the sha256 its
  frame build record `_build/<block>-<YYYY>.json` gives, `test_feature_debut.py`).
- CLI: `horsetrack japan features build --concept <c> --decision T-3|T-10 [--year Y]` builds a
  concept of the default registry for `Y` (no `--year`: every year with a spine file); a bad
  decision or an unknown concept exits non-zero and writes nothing.
- `features.read.read_features(concept, decision, *, years=None, columns=None, registry=None)`:
  the store's rows of a registered concept (None years: every built year) with the keys and, for
  each feature asked (`columns` names features; None: all of the concept's), its value and its
  `__reason` column. It reads only the store (never the frame or a raw table), drops every
  holdout day (looked up at call time, `core.eval.holdout.is_holdout_day`), and refuses a name
  that is not a registered concept, a feature of another concept and a bad decision (KeyError or
  ValueError).
- `features.parity.parity(concept, day, inputs, *, decision, registry=None)` runs the concept's
  `live(inputs, decision)` and compares it with the history store's rows of `day` (the built
  file of that year and decision): `status` is "parity" when every row and every feature's value
  and reason agree (NaN equal to NaN), "mismatch" otherwise (a row on one side only included),
  and "no_live_builder" when the concept's live builder is None; `mismatches` maps each feature
  to the keys (race_id, horse_id) where its value or reason differs.

All data is synthetic, under tmp_path, with HORSETRACK_DATA_DIR pointing there; the holdout days
are a stand-in for `is_holdout_day`, and the holdout is never opened.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.frame.build import code_version

# isort: split
# (its own block: the package this ticket creates)
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.read import read_features
from horsetrack.countries.japan.features.registry import Reason, Registry
from horsetrack.countries.japan.features.store import (
    DECISIONS,
    build_concept,
    decision_utc,
    store_dir,
)

# isort: split
# (its own block: the sibling helper module)
import feature_store_synth as syn
from feature_store_synth import PROBE, PROBE_FLAG, PROBE_X, SAT, SUN

FEATURES = (PROBE_X, PROBE_FLAG)
BET = "BET"  # the betting-time decision (#1290; its name a ruling of the ticket)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.write_frame(root, syn.STARTERS, syn.OTHER_RUNS)
    return root


def probe_registry(**kwargs) -> Registry:
    reg = Registry()
    reg.register(syn.probe_concept(**kwargs))
    return reg


def assert_probe_rows(frame: pd.DataFrame, keys: list[tuple[str, str]], decision: str) -> None:
    """`frame` holds exactly `keys` with the probe's values and reasons at `decision`."""
    rows = syn.by_key(frame)
    assert set(rows) == set(keys)
    for key in keys:
        want = syn.probe_values(*key, decision)
        for name in FEATURES:
            got, reason = rows[key][name], rows[key][f"{name}__reason"]
            if syn.isnull(want[name]):
                assert syn.isnull(got), (key, name, got)
                assert reason == want[f"{name}__reason"], (key, name, reason)
            else:
                assert float(got) == pytest.approx(want[name]), (key, name, got)
                assert syn.isnull(reason), (key, name, reason)


def ordered_keys(frame: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(frame["race_id"].astype(str), frame["horse_id"].astype(str), strict=False))


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def test_decision_times_are_t3_t10_and_the_betting_time_decision() -> None:
    assert len(DECISIONS) == 3 and set(DECISIONS) == {"T-3", "T-10", BET}


def test_the_betting_offset_is_66_seconds_in_config() -> None:
    """#1290 (owner 2026-12-07): bets go in about post - 1.1 min; 即PAT closes at post - 1."""
    assert load_country_yaml("japan", "decision")["bet_offset_s"] == 66


def test_each_decision_time_is_post_utc_minus_its_offset() -> None:
    posts = pd.to_datetime(
        pd.Series(["2004-06-05 03:30:00+00:00", "2021-06-05 01:10:00+00:00", None]), utc=True
    )
    rows = pd.DataFrame({"race_id": ["a", "b", "c"], "post_utc": posts})
    for decision, offset in (
        ("T-3", pd.Timedelta(minutes=3)),
        ("T-10", pd.Timedelta(minutes=10)),
        (BET, pd.Timedelta(seconds=66)),
    ):
        got = decision_utc(rows, decision).reset_index(drop=True)
        assert got[0] == posts[0] - offset, decision
        assert got[1] == posts[1] - offset, decision
        assert pd.isna(got[2]), decision  # no post time, no decision time


def test_a_build_writes_values_and_reasons_per_concept_decision_and_year(data: Path) -> None:
    reg = probe_registry()
    for decision in DECISIONS:
        for year in (2003, 2004):
            build_concept(PROBE, decision, year, registry=reg)

    written = set(syn.files_under(data / syn.STORE / PROBE))
    assert {f"{d}/{y}.parquet" for d in DECISIONS for y in (2003, 2004)} <= written
    for decision in DECISIONS:
        for year in (2003, 2004):
            frame = syn.read_store(data, PROBE, decision, year)
            assert ordered_keys(frame) == syn.keys_of(year)  # the spine's rows, in its order
            assert_probe_rows(frame, syn.keys_of(year), decision)
            for name in FEATURES:  # NaN kept, never filled
                want = sum(
                    syn.isnull(syn.probe_values(*k, decision)[name]) for k in syn.keys_of(year)
                )
                assert int(frame[name].isna().sum()) == want, (decision, year, name)


def test_the_manifest_records_code_version_rows_and_reasons_by_year(data: Path) -> None:
    reg = probe_registry()
    build_concept(PROBE, "T-3", 2003, registry=reg)
    build_concept(PROBE, "T-3", 2004, registry=reg)

    manifest = json.loads(syn.manifest_path(data, PROBE, "T-3").read_text(encoding="utf-8"))
    assert manifest["concept"] == PROBE
    assert manifest["decision"] == "T-3"
    assert set(manifest["years"]) == {"2003", "2004"}
    expected_reason = {PROBE_X: Reason.NOT_YET_AVAILABLE, PROBE_FLAG: Reason.STRUCTURALLY_UNDEFINED}
    for year in (2003, 2004):
        entry = manifest["years"][str(year)]
        assert entry["rows"] == len(syn.keys_of(year))
        assert entry.get("code_version", manifest.get("code_version")) == code_version()
        for name in FEATURES:
            missing = sum(syn.isnull(syn.probe_values(*k, "T-3")[name]) for k in syn.keys_of(year))
            counts = {k: v for k, v in entry["reasons"].get(name, {}).items() if v}
            assert counts == ({expected_reason[name].value: missing} if missing else {}), (
                year,
                name,
            )


def test_a_rebuild_writes_the_same_bytes(data: Path) -> None:
    reg = probe_registry()
    build_concept(PROBE, "T-10", 2004, registry=reg)
    path, manifest = (
        syn.store_path(data, PROBE, "T-10", 2004),
        syn.manifest_path(data, PROBE, "T-10"),
    )
    first = (path.read_bytes(), manifest.read_bytes())
    build_concept(PROBE, "T-10", 2004, registry=reg)
    assert (path.read_bytes(), manifest.read_bytes()) == first


@pytest.mark.parametrize("decision", ["T-5", "T-30", "t-3", "T3", "", "T-3 ", "bet", "T-1"])
def test_a_decision_other_than_t3_or_t10_is_refused(data: Path, decision: str) -> None:
    with pytest.raises(ValueError):
        build_concept(PROBE, decision, 2004, registry=probe_registry())
    assert syn.files_under(data / syn.STORE) == []


def test_an_unregistered_concept_is_refused(data: Path) -> None:
    for name in ("runs", "spine", "debut_typo"):
        with pytest.raises((KeyError, ValueError)):
            build_concept(name, "T-3", 2004, registry=probe_registry())
    assert syn.files_under(data / syn.STORE) == []


def _breaks(change):
    def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
        out = syn.probe_rows(spine, decision)
        return change(out.copy())

    return history


def _set(frame: pd.DataFrame, horse_id: str, column: str, value) -> pd.DataFrame:
    """`column` of `horse_id`'s rows set to `value`; a value column stays float64, a reason
    column object."""
    frame = frame.copy()
    reason = column.endswith("__reason")
    values = frame[column].astype(object if reason else "float64").tolist()
    for i, horse in enumerate(frame["horse_id"].astype(str)):
        if horse == horse_id:
            values[i] = value if reason else (math.nan if value is None else float(value))
    frame[column] = pd.Series(values, index=frame.index, dtype=object if reason else "float64")
    return frame


def _extra_row(frame: pd.DataFrame) -> pd.DataFrame:
    row = frame.iloc[[0]].copy()
    row["horse_id"] = "2001199999"
    return pd.concat([frame, row], ignore_index=True)


BROKEN = {
    # A (01) has both values; C (03) misses probe_x at T-3; D (04) misses probe_flag.
    "a-spine-row-missing": lambda f: f.iloc[1:].reset_index(drop=True),
    "a-row-not-in-the-spine": _extra_row,
    "no-reason-column": lambda f: f.drop(columns=[f"{PROBE_X}__reason"]),
    "no-feature-column": lambda f: f.drop(columns=[PROBE_FLAG]),
    "missing-value-without-reason": lambda f: _set(f, syn.C, f"{PROBE_X}__reason", None),
    "reason-on-a-present-value": lambda f: _set(
        f, syn.A, f"{PROBE_X}__reason", Reason.BUILD_FAILURE.value
    ),
    "undeclared-reason": lambda f: _set(
        f, syn.D, f"{PROBE_FLAG}__reason", Reason.NOT_YET_AVAILABLE.value
    ),
    "not-a-reason": lambda f: _set(f, syn.C, f"{PROBE_X}__reason", "missing"),
}


@pytest.mark.parametrize("case", list(BROKEN))
def test_a_builder_output_that_breaks_the_contract_is_refused(data: Path, case: str) -> None:
    reg = probe_registry(history=_breaks(BROKEN[case]))
    with pytest.raises(ValueError):
        build_concept(PROBE, "T-3", 2004, registry=reg)
    assert not syn.store_path(data, PROBE, "T-3", 2004).exists()
    manifest = syn.manifest_path(data, PROBE, "T-3")
    if manifest.exists():
        assert "2004" not in json.loads(manifest.read_text(encoding="utf-8")).get("years", {})


def test_a_store_inside_the_repository_is_refused(
    tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    target = repo / "features"
    target.mkdir()
    (data / "features").symlink_to(target, target_is_directory=True)

    with pytest.raises(paths.DataDirInsideRepo):
        store_dir()
    with pytest.raises(paths.DataDirInsideRepo):
        build_concept(PROBE, "T-3", 2004, registry=probe_registry())
    assert not any(target.iterdir())

    (data / "features").unlink()
    assert store_dir() == (data / syn.STORE).resolve()
    build_concept(PROBE, "T-3", 2004, registry=probe_registry())
    assert syn.store_path(data, PROBE, "T-3", 2004).is_file()
    assert not any(target.iterdir())


def test_a_build_never_reads_a_holdout_day(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[pd.DataFrame] = []

    def history(year: int, decision: str, spine: pd.DataFrame) -> pd.DataFrame:
        seen.append(spine.copy())
        return syn.probe_rows(spine, decision)

    syn.stand_in(monkeypatch, {SUN})
    build_concept(PROBE, "T-3", 2004, registry=probe_registry(history=history))
    frame = syn.read_store(data, PROBE, "T-3", 2004)
    assert ordered_keys(frame) == syn.keys_of(2004, held={SUN})
    assert all(syn.day_of_key(k) != SUN for k in ordered_keys(frame))
    handed = [k for s in seen for k in ordered_keys(s)]
    assert handed and all(syn.day_of_key(k) != SUN for k in handed)


# ---------------------------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------------------------


def invoke(*args: str):
    return CliRunner().invoke(app, ["japan", "features", "build", *args])


def test_the_build_command_builds_a_concept_per_decision_and_year(data: Path) -> None:
    store = data / syn.STORE / "debut"
    result = invoke("--concept", "debut", "--decision", "T-10", "--year", "2004")
    assert result.exit_code == 0, (result.output, result.exception)
    parquet = {p for p in syn.files_under(store) if p.endswith(".parquet")}
    assert parquet == {"T-10/2004.parquet"}

    result = invoke("--concept", "debut", "--decision", "T-3")  # every year with a spine file
    assert result.exit_code == 0, (result.output, result.exception)
    parquet = {p for p in syn.files_under(store) if p.endswith(".parquet")}
    assert parquet == {"T-10/2004.parquet", "T-3/2003.parquet", "T-3/2004.parquet"}
    assert ordered_keys(syn.read_store(data, "debut", "T-3", 2003)) == syn.keys_of(2003)


def test_the_build_command_builds_at_the_betting_time_decision(data: Path) -> None:
    """#1290: `--decision BET` writes `<concept>/BET/<YYYY>.parquet`. `debut` reads only runs known
    from the day after their race, so its BET rows are its T-3 rows (a decision-identical
    concept's build, reused or rebuilt, holds the same values and reasons)."""
    result = invoke("--concept", "debut", "--decision", BET, "--year", "2004")
    assert result.exit_code == 0, (result.output, result.exception)
    store = data / syn.STORE / "debut"
    assert {p for p in syn.files_under(store) if p.endswith(".parquet")} == {f"{BET}/2004.parquet"}
    manifest = json.loads(syn.manifest_path(data, "debut", BET).read_text(encoding="utf-8"))
    assert manifest["decision"] == BET and set(manifest["years"]) == {"2004"}
    bet = syn.read_store(data, "debut", BET, 2004)
    assert ordered_keys(bet) == syn.keys_of(2004)

    result = invoke("--concept", "debut", "--decision", "T-3", "--year", "2004")
    assert result.exit_code == 0, (result.output, result.exception)
    t3 = syn.read_store(data, "debut", "T-3", 2004)
    pd.testing.assert_frame_equal(bet, t3)


@pytest.mark.parametrize(
    "args",
    [
        ("--concept", "debut", "--decision", "T-5", "--year", "2004"),
        ("--concept", "debut", "--decision", "bet", "--year", "2004"),
        ("--concept", "debut", "--decision", "T3", "--year", "2004"),
        ("--concept", "runs", "--decision", "T-3", "--year", "2004"),
        ("--concept", "no_such_concept", "--decision", "T-10", "--year", "2004"),
    ],
    ids=["T-5", "bet", "T3", "a-frame-block", "unknown"],
)
def test_the_build_command_refuses_a_bad_decision_or_concept(data: Path, args) -> None:
    result = invoke(*args)
    assert result.exit_code != 0, result.output
    assert syn.files_under(data / syn.STORE) == []


# ---------------------------------------------------------------------------------------------
# The read API
# ---------------------------------------------------------------------------------------------


def test_the_read_api_returns_a_concepts_columns_from_the_store_alone(data: Path) -> None:
    reg = probe_registry()
    for year in (2003, 2004):
        build_concept(PROBE, "T-3", year, registry=reg)
    build_concept(PROBE, "T-10", 2004, registry=reg)
    shutil.rmtree(data / "processed")  # the frame is gone: the read needs the store alone

    every = read_features(PROBE, "T-3", registry=reg)
    for name in (*syn.KEYS, *FEATURES, *(f"{n}__reason" for n in FEATURES)):
        assert name in every.columns, name
    assert_probe_rows(every, syn.keys_of(2003) + syn.keys_of(2004), "T-3")

    late = read_features(PROBE, "T-10", years=[2004], registry=reg)
    assert_probe_rows(late, syn.keys_of(2004), "T-10")

    early = read_features(PROBE, "T-3", years=[2003], registry=reg)
    assert set(syn.by_key(early)) == set(syn.keys_of(2003))

    narrow = read_features(PROBE, "T-3", years=[2004], columns=[PROBE_X], registry=reg)
    assert {*syn.KEYS, PROBE_X, f"{PROBE_X}__reason"} <= set(narrow.columns)
    assert PROBE_FLAG not in narrow.columns and f"{PROBE_FLAG}__reason" not in narrow.columns
    rows = syn.by_key(narrow)
    assert set(rows) == set(syn.keys_of(2004))
    for key, row in rows.items():
        want = syn.probe_values(*key, "T-3")[PROBE_X]
        assert syn.isnull(row[PROBE_X]) if syn.isnull(want) else float(row[PROBE_X]) == want


def test_the_read_api_refuses_anything_but_a_registered_concept(data: Path) -> None:
    reg = probe_registry()
    build_concept(PROBE, "T-3", 2004, registry=reg)
    rogue = syn.store_path(data, "rogue", "T-3", 2004)  # a file in the store, but no concept
    rogue.parent.mkdir(parents=True)
    rogue.write_bytes(syn.store_path(data, PROBE, "T-3", 2004).read_bytes())

    for name in ("runs", "spine", "jravan/runners", "processed/japan/frame/runners/spine", "rogue"):
        with pytest.raises((KeyError, ValueError)):
            read_features(name, "T-3", registry=reg)
    for columns in (["is_debut"], [PROBE_X, "runs"], ["race_date_raw"]):
        with pytest.raises((KeyError, ValueError)):
            read_features(PROBE, "T-3", columns=columns, registry=reg)
    with pytest.raises(ValueError):
        read_features(PROBE, "T-5", registry=reg)


def test_the_read_api_never_returns_a_holdout_day(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = probe_registry()
    build_concept(PROBE, "T-3", 2004, registry=reg)  # built while no day was held
    assert set(syn.by_key(read_features(PROBE, "T-3", registry=reg))) == set(syn.keys_of(2004))

    for held in ({SAT}, {SUN, syn.NEXT_SAT}):
        syn.stand_in(monkeypatch, held)
        frame = read_features(PROBE, "T-3", registry=reg)
        assert set(syn.by_key(frame)) == set(syn.keys_of(2004, held=held)), held
        assert all(syn.day_of_key(k) not in held for k in syn.by_key(frame))
        assert_probe_rows(frame, syn.keys_of(2004, held=held), "T-3")


# ---------------------------------------------------------------------------------------------
# The parity harness
# ---------------------------------------------------------------------------------------------


def spine_of(day) -> pd.DataFrame:
    keys = [k for k in syn.keys_of(day.year) if syn.day_of_key(k) == day]
    return pd.DataFrame(keys, columns=list(syn.KEYS))


def passthrough(inputs: dict, decision: str) -> pd.DataFrame:
    return inputs["rows"].copy()


def mismatched(report, name: str) -> set[tuple[str, str]]:
    return {tuple(k) for k in report.mismatches.get(name) or ()}


def test_parity_holds_when_live_and_history_agree(data: Path) -> None:
    reg = probe_registry(live=passthrough)
    build_concept(PROBE, "T-3", 2004, registry=reg)
    for day in (SAT, SUN):  # the store holds three days; only the day asked is compared
        report = parity(
            PROBE, day, {"rows": syn.probe_rows(spine_of(day), "T-3")}, decision="T-3", registry=reg
        )
        assert report.status == "parity", (day, report)
        assert all(not mismatched(report, n) for n in FEATURES), report


TAMPER = {
    # On SAT at T-3: A (01) has both values, C (03) misses probe_x, D (04) misses probe_flag.
    "a-value": (lambda f: _set(f, syn.A, PROBE_X, 4.0), PROBE_X, syn.A),  # history: 3.0
    "a-reason": (
        lambda f: _set(f, syn.C, f"{PROBE_X}__reason", Reason.BUILD_FAILURE.value),
        PROBE_X,
        syn.C,
    ),
    "a-value-for-a-missing-one": (
        lambda f: _set(_set(f, syn.D, PROBE_FLAG, 9.5), syn.D, f"{PROBE_FLAG}__reason", None),
        PROBE_FLAG,
        syn.D,
    ),
    "a-missing-value-for-a-present-one": (
        lambda f: _set(
            _set(f, syn.B, PROBE_FLAG, math.nan),
            syn.B,
            f"{PROBE_FLAG}__reason",
            Reason.STRUCTURALLY_UNDEFINED.value,
        ),
        PROBE_FLAG,
        syn.B,
    ),
}


@pytest.mark.parametrize("case", list(TAMPER))
def test_parity_reports_each_feature_that_differs(data: Path, case: str) -> None:
    change, name, horse = TAMPER[case]
    reg = probe_registry(live=passthrough)
    build_concept(PROBE, "T-3", 2004, registry=reg)
    rows = change(syn.probe_rows(spine_of(SAT), "T-3"))
    report = parity(PROBE, SAT, {"rows": rows}, decision="T-3", registry=reg)
    assert report.status == "mismatch"
    key = next(k for k in syn.keys_of(2004) if syn.day_of_key(k) == SAT and k[1] == horse)
    assert mismatched(report, name) == {key}
    other = next(n for n in FEATURES if n != name)
    assert not mismatched(report, other)


def test_parity_reports_a_row_on_one_side_only(data: Path) -> None:
    reg = probe_registry(live=passthrough)
    build_concept(PROBE, "T-3", 2004, registry=reg)
    rows = syn.probe_rows(spine_of(SAT), "T-3")
    dropped = rows.loc[rows["horse_id"] != syn.G].reset_index(drop=True)
    assert parity(PROBE, SAT, {"rows": dropped}, decision="T-3", registry=reg).status == "mismatch"
    added = _extra_row(rows)
    assert parity(PROBE, SAT, {"rows": added}, decision="T-3", registry=reg).status == "mismatch"


def test_a_concept_without_a_live_builder_is_reported_as_such(data: Path) -> None:
    reg = probe_registry(live=None)
    build_concept(PROBE, "T-3", 2004, registry=reg)
    report = parity(PROBE, SAT, {}, decision="T-3", registry=reg)
    assert report.status == "no_live_builder"
