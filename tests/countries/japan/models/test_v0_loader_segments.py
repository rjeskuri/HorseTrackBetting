"""Ticket #1033: the pointer's "ensemble_segments" entry, `models/v0/loader.py`.

Contract pinned here (`horsetrack.countries.japan.models.v0.loader.load_shadow_models`):

- An optional "ensemble_segments" entry in current.json, {<name>: {"segment": [[column, value],
  ...], "members": [...], "fit": file, "provisional": bool}} as `research.ensemble.fit_live`
  writes it for a segment stack (#1033: name "debut_maiden", segment [["debut_maiden", "yes"]]),
  loads into `ShadowModels.ensemble_segments`, a mapping name -> an entry with `.segment` (its
  (column, value) pairs), `.members`, `.provisional` and `.fit` (the fit file's JSON). A relative
  file name resolves against the pointer's own directory.
- No entry (absent, null or {}) gives an empty mapping. A named fit file that is missing leaves
  that segment out, with one warning. An entry of another shape raises ValueError (a broken
  deploy is not hidden).
- Either way the win, ordering and nowcast fits, `ids`, the member and the "ensemble" entry load
  as the pointer loads them without it: board-serve keeps working.

The fits are tiny, built here and written with each class's own `to_json`. All data is synthetic.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import DecisionGrid
from horsetrack.countries.japan.models.v0.calibration import WinCalibration
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels

GRID = DecisionGrid((60, 30, 16, 5, 2, 1), 2)
POOLS = ("WIN", "PLACE", "QUINELLA_PLACE")
NAMES = {"win": "win-s1033.json", "ordering": "ordering-s1033.json", "nowcast": "now-s1033.json"}
ALL_RACE = {
    "members": ["board_flow_v1", "form_ae_v1"],
    "fit": "ensemble-a11a11a11a11.json",
    "provisional": True,
}
ALL_RACE_FIT = {"model": "ensemble_c4", "fit_id": "a11a11a11a11", "checkpoints": {"11": {}}}
SEGMENT_ENTRY = {
    "segment": [["debut_maiden", "yes"]],
    "members": ["board_flow_v1", "form_ae_v1", "debut_v1"],
    "fit": "ensemble-5e95e95e95e9.json",
    "provisional": True,
}
SEGMENT_FIT = {
    "model": "ensemble_c4",
    "family_id": "japan-ensemble-c4-seg-debut-maiden-v1",
    "fit_id": "5e95e95e95e9",
    "absent": "zero",
    "checkpoints": {"11": {"n_races": 7}, "6": {"n_races": 9}},
}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


def fits() -> tuple[WinCalibration, OrderingFit, NowcastV0]:
    win = WinCalibration(
        knots=(-4.0, -0.5),
        coef=(1.1,),
        fit_id="win-s1033",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=133,
    )
    ordering = OrderingFit("discounted_harville", (0.91, 0.7), "ord-s1033", 99)
    nowcast = NowcastV0(
        bands=(2.0, 5.0, 10.0, 20.0, 50.0, 100.0),
        grid=GRID,
        prior_n=50.0,
        days=("2026-11-21", "2026-11-22"),
        sigma0={(pool, tau): 0.05 + 0.01 * tau / 60 for pool in POOLS for tau in GRID.minutes},
        cells={("WIN", 2, 1): DriftCell("WIN", 2, 1, 7, -0.011, 0.04)},
        fit_id="now-s1033",
    )
    return win, ordering, nowcast


def write_pointer(folder: Path, extra: dict) -> Path:
    """The three fits, both ensemble fit files and a pointer naming the fits plus `extra`."""
    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in zip(("win", "ordering", "nowcast"), fits(), strict=True):
        (folder / NAMES[key]).write_text(obj.to_json(), encoding="utf-8")
    (folder / ALL_RACE["fit"]).write_text(json.dumps(ALL_RACE_FIT), encoding="utf-8")
    (folder / SEGMENT_ENTRY["fit"]).write_text(json.dumps(SEGMENT_FIT), encoding="utf-8")
    pointer = folder / "current.json"
    pointer.write_text(json.dumps({**NAMES, **extra}), encoding="utf-8")
    return pointer


def load(pointer: Path):
    from horsetrack.countries.japan.models.v0.loader import load_shadow_models

    return load_shadow_models(pointer)


def pairs(value) -> list[tuple[str, str]]:
    if isinstance(value, dict):
        return sorted((str(k), str(v)) for k, v in value.items())
    return sorted((str(a), str(b)) for a, b in value)


LOADED = {
    "named, beside the all-race entry": (
        {"ensemble": ALL_RACE, "ensemble_segments": {"debut_maiden": SEGMENT_ENTRY}},
        True,
    ),
    "named, not provisional, no all-race entry": (
        {"ensemble_segments": {"debut_maiden": dict(SEGMENT_ENTRY, provisional=False)}},
        False,
    ),
}
HARMLESS = {
    "absent": ({"ensemble": ALL_RACE}, 0),
    "null": ({"ensemble": ALL_RACE, "ensemble_segments": None}, 0),
    "empty": ({"ensemble": ALL_RACE, "ensemble_segments": {}}, 0),
    "fit file missing": (
        {
            "ensemble": ALL_RACE,
            "ensemble_segments": {"debut_maiden": dict(SEGMENT_ENTRY, fit="ensemble-missing.json")},
        },
        1,
    ),
}
BROKEN = {
    "a list": [SEGMENT_ENTRY],
    "a segment without a fit": {
        "debut_maiden": {k: v for k, v in SEGMENT_ENTRY.items() if k != "fit"}
    },
    "members not a list": {"debut_maiden": dict(SEGMENT_ENTRY, members="debut_v1")},
    "provisional not a bool": {"debut_maiden": dict(SEGMENT_ENTRY, provisional="yes")},
}


def test_an_ensemble_segments_entry_loads_and_its_absence_is_harmless(tmp_path, caplog):
    win, ordering, nowcast = fits()
    baseline = load(write_pointer(tmp_path / "baseline", {"ensemble": ALL_RACE}))
    assert isinstance(baseline, ShadowModels) and baseline.ensemble is not None

    def same_as_baseline(got, label: str, *, all_race: bool) -> None:
        assert isinstance(got, ShadowModels), label
        assert got.win == win and got.ordering == ordering and got.nowcast == nowcast, label
        assert got.ids == baseline.ids, label
        assert dict(got.member) == dict(baseline.member) == {}, label
        if all_race:
            assert got.ensemble is not None, label
            assert list(got.ensemble.members) == list(baseline.ensemble.members), label
            assert got.ensemble.provisional is baseline.ensemble.provisional, label
            assert got.ensemble.fit == baseline.ensemble.fit == ALL_RACE_FIT, label
        else:
            assert got.ensemble is None, label

    for label, (extra, provisional) in LOADED.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            got = load(write_pointer(tmp_path / label.replace(",", "").replace(" ", "-"), extra))
        same_as_baseline(got, label, all_race="ensemble" in extra)
        segments = dict(got.ensemble_segments)
        assert list(segments) == ["debut_maiden"], label
        entry = segments["debut_maiden"]
        assert pairs(entry.segment) == [("debut_maiden", "yes")], label
        assert list(entry.members) == SEGMENT_ENTRY["members"], label
        assert entry.provisional is provisional, label
        assert entry.fit == SEGMENT_FIT, label
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == [], label

    for label, (extra, warnings) in HARMLESS.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            got = load(write_pointer(tmp_path / label.replace(" ", "-"), extra))
        same_as_baseline(got, label, all_race=True)
        assert dict(got.ensemble_segments) == {}, label
        said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(said) == warnings, (label, said)

    for label, value in BROKEN.items():
        pointer = write_pointer(
            tmp_path / label.replace(" ", "-"), {"ensemble": ALL_RACE, "ensemble_segments": value}
        )
        with pytest.raises(ValueError):
            load(pointer)
