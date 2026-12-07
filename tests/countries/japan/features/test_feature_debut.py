"""Ticket #1211: the reference concept `debut` (docs/feature-spec.md 1.5) built end to end.

Contract pinned here (the coder follows it):

- `default_registry().concept("debut")` builds, per spine row, `is_debut` and `first_jra_run`
  from the frame's long block `runs` (every run of a horse, JRA, NAR and overseas, from 1954):
  a run counts as prior only once known (`avail_utc`, 00:00 JST of the day after its race_date, at
  or before the decision time), so a run on the same race day never does.
  - `is_debut` = 1 when the horse has no prior run in any jurisdiction, else 0.
  - `first_jra_run` = 1 when the horse has a prior run (NAR or overseas) but no prior JRA run,
    0 when it has a prior JRA run. (Its value for a true debut is not pinned here.)
  Both values are present on every row of this frame, so both reason columns are null.
- Built through `features.store.build_concept("debut", decision, year)` at T-3 and T-10 alike.
  Holdout days are never read: a holdout day's spine rows are not in the store, and a holdout
  day's run (JRA or form) is never a prior run of a later development row.
- The manifest names each input's build id: the sha256 its frame build record
  (`<frame dir>/_build/<block>-<YYYY>.json`) gives, the input file's own sha256, under
  `years["<YYYY>"]` of the year it was read for: the spine file of that year and every runs
  file up to that year.
- Its live builder takes `{"card": <the day's runners in the spine's columns>}` and reads the
  runs known at the decision time from the frame; `features.parity.parity("debut", day,
  {"card": card}, decision=...)` agrees with the history build on a day whose inputs did not
  change, and names the row and feature that differ when the runs changed after the build.

All data is synthetic, under tmp_path, with HORSETRACK_DATA_DIR pointing there; holdout days are
a stand-in for `is_holdout_day`, and the holdout is never opened.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the package this ticket creates)
from horsetrack.countries.japan.features.parity import parity
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper module)
import feature_store_synth as syn
from feature_store_synth import SAT, SUN, A, B, C, D, E, F, G, H

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
DEBUT = "debut"
U = None  # first_jra_run of a true debut: not pinned
# (race_id, horse_id) -> (is_debut, first_jra_run), worked out by hand from STARTERS and OTHER_RUNS
EXPECTED = {
    (syn.R2003, D): (1, U),  # D's first run anywhere
    (syn.R2003, E): (0, 1),  # E ran at NAR in 2003-02, never at JRA before
    (syn.R_SAT_1, A): (1, U),  # A: no prior run (its 2005 run is later)
    (syn.R_SAT_1, B): (0, 1),  # B: a NAR run in 2003-08
    (syn.R_SAT_1, C): (0, 1),  # C: an overseas run in 1999
    (syn.R_SAT_1, D): (0, 0),  # D: a JRA run in 2003-11
    (syn.R_SAT_11, F): (1, U),  # F: its NAR run is on the same day, not yet known
    (syn.R_SAT_11, G): (1, U),  # G: no prior run
    (syn.R_SUN_3, E): (0, 0),  # E: NAR and JRA runs in 2003
    (syn.R_SUN_3, G): (0, 0),  # G: its JRA run the day before, known from 00:00 JST
    (syn.R_SUN_3, H): (0, 1),  # H: its NAR run the day before
    (syn.R_NEXT_2, F): (0, 0),  # F: NAR and JRA runs a week before
}
# With SAT held: SAT's rows are gone and none of SAT's runs is ever prior.
EXPECTED_SAT_HELD = {
    (syn.R_SUN_3, E): (0, 0),
    (syn.R_SUN_3, G): (1, U),
    (syn.R_SUN_3, H): (1, U),
    (syn.R_NEXT_2, F): (1, U),
}


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    syn.write_frame(root, syn.STARTERS, syn.OTHER_RUNS)
    return root


def assert_debut(frame: pd.DataFrame, expected: dict) -> None:
    rows = syn.by_key(frame)
    assert set(rows) == set(expected)
    for key, (debut, first_jra) in expected.items():
        row = rows[key]
        assert not syn.isnull(row["is_debut"]) and float(row["is_debut"]) == debut, (key, row)
        assert syn.isnull(row["is_debut__reason"]), (key, row)
        if first_jra is not U:
            assert not syn.isnull(row["first_jra_run"]), (key, row)
            assert float(row["first_jra_run"]) == first_jra, (key, row)
            assert syn.isnull(row["first_jra_run__reason"]), (key, row)


def ordered_keys(frame: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(frame["race_id"].astype(str), frame["horse_id"].astype(str), strict=False))


def test_debut_and_first_jra_run_follow_the_spec_at_both_decision_times(data: Path) -> None:
    for decision in DECISIONS:
        for year in (2003, 2004):
            build_concept(DEBUT, decision, year)
            frame = syn.read_store(data, DEBUT, decision, year)
            assert ordered_keys(frame) == syn.keys_of(year), (decision, year)
            assert_debut(frame, {k: v for k, v in EXPECTED.items() if k in set(syn.keys_of(year))})


def test_a_debut_build_never_reads_a_holdout_day(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn.stand_in(monkeypatch, {SAT})
    build_concept(DEBUT, "T-3", 2004)
    frame = syn.read_store(data, DEBUT, "T-3", 2004)
    assert ordered_keys(frame) == syn.keys_of(2004, held={SAT})
    assert_debut(frame, EXPECTED_SAT_HELD)


def test_a_debut_rebuild_writes_the_same_bytes(data: Path) -> None:
    build_concept(DEBUT, "T-10", 2004)
    path = syn.store_path(data, DEBUT, "T-10", 2004)
    first = path.read_bytes()
    build_concept(DEBUT, "T-10", 2004)
    assert path.read_bytes() == first


def test_the_manifest_names_each_inputs_build_id_by_year(data: Path) -> None:
    sha = {
        (block, year): syn.sha256_file(syn.frame_path(data, *where, f"{year}.parquet"))
        for block, where, years in (
            ("spine", ("runners", "spine"), (2003, 2004)),
            ("runs", ("long", "runs"), (1999, 2003, 2004, 2005)),
        )
        for year in years
    }
    build_concept(DEBUT, "T-3", 2003)
    build_concept(DEBUT, "T-3", 2004)
    manifest = json.loads(syn.manifest_path(data, DEBUT, "T-3").read_text(encoding="utf-8"))
    leaves = {
        year: set(map(str, syn.json_leaves(manifest["years"][str(year)]))) for year in (2003, 2004)
    }

    for needed in (("spine", 2003), ("runs", 1999), ("runs", 2003)):
        assert sha[needed] in leaves[2003], needed
    assert sha[("spine", 2004)] not in leaves[2003]  # the 2003 build never reads 2004's spine
    for needed in (("spine", 2004), ("runs", 1999), ("runs", 2003), ("runs", 2004)):
        assert sha[needed] in leaves[2004], needed
    for year in (2003, 2004):
        assert manifest["years"][str(year)]["rows"] == len(syn.keys_of(year))


def card_of(data: Path, day: date) -> pd.DataFrame:
    """The day's runners in the spine's columns (what the live card carries)."""
    table = pq.read_table(syn.frame_path(data, "runners", "spine", f"{day.year}.parquet"))
    return table.filter(pc.equal(table["race_date"], day)).to_pandas()


def test_the_debut_live_builder_agrees_with_history_on_logged_days(data: Path) -> None:
    build_concept(DEBUT, "T-3", 2004)
    for day in (SAT, SUN):
        report = parity(DEBUT, day, {"card": card_of(data, day)}, decision="T-3")
        assert report.status == "parity", (day, report)
        assert not any(report.mismatches.get(n) for n in ("is_debut", "first_jra_run")), report


def test_debut_parity_names_the_row_whose_runs_changed_after_the_build(data: Path) -> None:
    build_concept(DEBUT, "T-3", 2004)
    # A JRA run of B in 2003 arrives after the build: live, B is no longer on its first JRA run.
    late = syn.Run(B, date(2003, 12, 6), "jra", "NAK", 3)
    runs_2003 = [syn.own_run(s) for s in syn.STARTERS if s.day.year == 2003]
    runs_2003 += [r for r in syn.OTHER_RUNS if r.day.year == 2003] + [late]
    syn.write_runs(data, 2003, runs_2003)

    report = parity(DEBUT, SAT, {"card": card_of(data, SAT)}, decision="T-3")
    assert report.status == "mismatch"
    assert {tuple(k) for k in report.mismatches.get("first_jra_run") or ()} == {(syn.R_SAT_1, B)}
    assert not report.mismatches.get("is_debut")
    # the other day, untouched by B's run, still agrees
    assert parity(DEBUT, SUN, {"card": card_of(data, SUN)}, decision="T-3").status == "parity"
