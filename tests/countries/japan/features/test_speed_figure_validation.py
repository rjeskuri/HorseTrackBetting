"""Ticket #1214: the speed figure's validation, `features.speed_figure_validation.run_validation`.

Contract pinned here (the coder follows it):

`run_validation(*, ticket, years, decision="T-10", report_path, registry=None) -> dict`
- freezes `speed_figure.SPEC` under `speed_figure.FAMILY` in the registry
  (`core.eval.registry.default_registry("japan")` when None) before any scored read: a registry
  already frozen with another spec for the family raises `FamilyAlreadyFrozen`, before anything
  is read, and leaves no report and no record;
- scores each JRA race of `years` (development days only) by the Spearman correlation between its
  runners' pre-race figure summary (`figure_best3` of the form concept at `decision`) and their
  finish order, signed so that a higher figure finishing better is positive; a race without a
  figured runner has no correlation and is not scored;
- appends one RunRecord (its status and metrics per year) to the registry and writes the report
  through `core.eval.reports.write_report(..., sources=("jravan",))`, so a report path inside the
  repository raises `LicensedOutputInRepo` and leaves no report and no record;
- returns at least `mean_spearman`, `ci_low`, `ci_high` and `n_races`.

Data (synthetic, under tmp): five groups of five horses each ran one race on 2004-05-15 in a cell
with a daily background (so each has a figure, ordered by its time there). On SAT 2004-06-05
groups 0-2 finish in that order (Spearman +1), group 3 in the reverse order (-1), and a race of
debutants has no figure; on SUN group 4 finishes in the reverse order (-1). The form store is
built before the validation runs (the validation may also build or compute it itself).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from horsetrack.core import paths
from horsetrack.core.eval.registry import FamilyAlreadyFrozen, Registry
from horsetrack.core.eval.registry import default_registry as country_registry
from horsetrack.core.eval.reports import LicensedOutputInRepo

# isort: split
# (its own block: the modules this ticket creates)
from horsetrack.countries.japan.features import speed_figure as sf
from horsetrack.countries.japan.features import speed_figure_validation as validation
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from feature_store_synth import Starter
from form_synth import (
    Entry,
    Race,
    background,
    jst,
    mining_row,
    runner_extra_row,
    write_card,
    write_mining,
    write_runner_extra,
    write_runs,
    write_y_result,
)

TICKET = 1214
REPO = Path(__file__).resolve().parents[4]
SAT, SUN = date(2004, 6, 5), date(2004, 6, 6)
PAST_DAY = date(2004, 5, 15)
PAST_TIMES = (95.0, 95.2, 95.4, 95.6, 95.8)
BG = ("jra", "TOK", "turf", 1600, 95.0, 34.0)


def group(g: int) -> list[str]:
    return [f"200210{g:02d}{s:02d}" for s in range(5)]


DEBUTANTS = [f"20031000{s:02d}" for s in range(5)]
# race_id -> (horses in post order, finish position of each, post time)
RACES = {
    "jra:2004-06-05:TOK:01": (group(0), [1, 2, 3, 4, 5], "10:00"),
    "jra:2004-06-05:TOK:02": (group(1), [1, 2, 3, 4, 5], "10:30"),
    "jra:2004-06-05:TOK:03": (group(2), [1, 2, 3, 4, 5], "11:00"),
    "jra:2004-06-05:TOK:04": (group(3), [5, 4, 3, 2, 1], "11:30"),
    "jra:2004-06-05:TOK:05": (DEBUTANTS, [3, 1, 5, 2, 4], "12:00"),
    "jra:2004-06-06:TOK:01": (group(4), [5, 4, 3, 2, 1], "10:00"),
}


def past_races() -> list[Race]:
    """Each group's one earlier race, its horses finishing in post order 0.2 s apart."""
    out = []
    for g in range(5):
        entries = tuple(
            Entry(h, PAST_TIMES[s], 34.0 + 0.1 * s, s + 1, 0.5 * s, 2.0 + s, s + 1, wt=55.0)
            for s, h in enumerate(group(g))
        )
        out.append(Race(PAST_DAY, "jra", "TOK", 6 + g, "turf", 1600, "C1", entries))
    return out


def own_races() -> list[Race]:
    """The validation races' own runs rows, with their results."""
    out = []
    for race_id, (horses, finish, _) in RACES.items():
        _, day, venue, number = race_id.split(":")
        order = sorted(range(5), key=lambda s: finish[s])
        entries = tuple(
            Entry(horses[s], 95.0 + 0.2 * (finish[s] - 1), 34.0 + 0.1 * s, s + 1, 0.0, 3.0, s + 1)
            for s in order
        )
        out.append(
            Race(date.fromisoformat(day), "jra", venue, int(number), "turf", 1600, "C1", entries)
        )
    return out


def starters() -> list[Starter]:
    return [
        Starter(race_id, h, s + 1, post)
        for race_id, (horses, _, post) in RACES.items()
        for s, h in enumerate(horses)
    ]


def write_frame(data: Path) -> None:
    rows = starters()
    syn.write_spine(data, 2004, rows)
    races = [*background(BG, date(2004, 1, 1), date(2004, 6, 30), tag=1), *past_races()]
    write_runs(data, [*races, *own_races()])
    write_card(
        data,
        [
            {
                "race_id": s.race_id, "horse_id": s.horse_id, "race_class": "C1",
                "distance_m": 1600, "surface": "turf", "post_time_local": s.post,
                "field_size": 5, "jockey_code": f"05{s.horse_no:03d}",
                "trainer_code": f"01{s.horse_no:03d}", "actual_wt_kg": 55.0,
                "is_scratched": False, "card_avail_utc": jst(s.day), "has_card": 1,
            }
            for s in rows
        ],
    )  # fmt: skip
    write_runner_extra(data, [runner_extra_row(s.race_id, s.horse_id, "0", "0") for s in rows])
    for kind in ("dm", "tm"):
        write_mining(data, kind, [mining_row(kind, s.race_id, s.horse_id, None) for s in rows])
    finish = {
        (race_id, h): pos
        for race_id, (horses, order, _) in RACES.items()
        for h, pos in zip(horses, order, strict=True)
    }
    write_y_result(
        data,
        [
            {
                "race_id": s.race_id,
                "horse_id": s.horse_id,
                "y_finish_pos": finish[s.key],
                "y_finish_time_s": 95.0 + 0.2 * (finish[s.key] - 1),
                "y_result_published_utc": jst(s.day, "17:00"),
                "y_has_result": 1,
            }
            for s in rows
        ],
    )


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_frame(root)
    return root


def registry_at(folder: Path) -> Registry:
    return Registry(folder / "japan.jsonl", holdout_log=folder / "holdout_log.jsonl")


def test_the_validation_scores_development_races_and_records_the_run(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn.stand_in(monkeypatch, {SUN})  # SUN's reversed race is a holdout day: never scored
    build_concept("form", "T-10", 2004)
    reg = registry_at(tmp_path / "registry")
    report = tmp_path / "out" / "speed-figure-validation.md"

    result = validation.run_validation(
        ticket=TICKET, years=[2004], report_path=report, registry=reg
    )

    # SAT: three races in figure order (+1), one reversed (-1); the debutants' race unscored
    assert result["n_races"] == 4
    assert result["mean_spearman"] == pytest.approx(0.5, abs=1e-9)
    assert result["ci_low"] <= result["mean_spearman"] <= result["ci_high"]
    assert report.is_file() and report.read_text(encoding="utf-8").strip()
    assert reg.frozen_spec(sf.FAMILY) == sf.SPEC
    records = reg.records(sf.FAMILY)
    assert len(records) == 1
    record = records[0]
    assert record.ticket == TICKET and record.status.strip()
    assert record.metrics and any("2004" in m.fold for m in record.metrics), record.metrics


def test_the_validation_uses_the_country_registry_by_default(data: Path, tmp_path: Path) -> None:
    build_concept("form", "T-10", 2004)
    report = tmp_path / "out" / "speed-figure-validation.md"

    result = validation.run_validation(ticket=TICKET, years=[2004], report_path=report)

    # no day held: SUN's reversed race is scored too, (1 + 1 + 1 - 1 - 1) / 5
    assert result["n_races"] == 5
    assert result["mean_spearman"] == pytest.approx(0.2, abs=1e-9)
    reg = country_registry("japan")
    assert reg.path.is_relative_to(data)
    assert reg.frozen_spec(sf.FAMILY) == sf.SPEC
    assert len(reg.records(sf.FAMILY)) == 1


def test_a_family_frozen_with_another_spec_stops_the_validation_before_any_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = (tmp_path / "empty-data").resolve()  # no frame and no store: a read would fail
    empty.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(empty))
    reg = registry_at(tmp_path / "registry")
    reg.freeze_family(sf.FAMILY, {"method": "another spec", "half_life_days": 1})
    report = tmp_path / "out" / "speed-figure-validation.md"

    with pytest.raises(FamilyAlreadyFrozen):
        validation.run_validation(ticket=TICKET, years=[2004], report_path=report, registry=reg)

    assert not report.exists()
    assert reg.records(sf.FAMILY) == []


def test_a_report_inside_the_repository_is_refused_and_leaves_no_record(
    data: Path, tmp_path: Path
) -> None:
    build_concept("form", "T-10", 2004)
    reg = registry_at(tmp_path / "registry")
    inside = REPO / "docs" / f"speed-figure-validation-{TICKET}-must-not-exist.md"
    assert (REPO / "pyproject.toml").is_file() and not inside.exists()

    with pytest.raises(LicensedOutputInRepo):
        validation.run_validation(ticket=TICKET, years=[2004], report_path=inside, registry=reg)

    assert not inside.exists()
    assert reg.records(sf.FAMILY) == []
