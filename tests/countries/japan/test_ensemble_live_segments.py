"""Ticket #1033: a race in the debut and maiden segment uses the segment stack's live fit,
`board/ensemble_live.py`.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.board.ensemble_live``:

- ``entry_for(models, labels)``: the live ensemble entry for one race. ``models`` is a
  ``ShadowModels`` as ``models.v0.loader.load_shadow_models`` loads the pointer (or None);
  ``labels`` the race's labels at the checkpoint, the mapping
  ``research.race_types.segment_labels(card, board)`` returns (or None). It is the entry of a
  segment in ``models.ensemble_segments`` whose every (column, value) pair the labels match (the
  "debut_maiden" segment: labels["debut_maiden"] == "yes"), else ``models.ensemble``, the
  all-race entry (None when the pointer has none, and None for ``models`` None). The entry's
  ``.fit`` is the live fit's JSON that ``ensemble_p`` reads.

The pointer carries the all-race "ensemble" entry and an "ensemble_segments" entry in the shape
``research.ensemble.fit_live`` writes ({"debut_maiden": {"segment": [["debut_maiden", "yes"]],
"members", "fit", "provisional"}}). The fits are ``ensemble_live_fakes``' made-up live fits, and
the expected P(win) is ``ensemble_live_fakes.reference_p`` of the fit the race should use.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan.board.snapshot import DecisionGrid, RaceBoard
from horsetrack.countries.japan.models.v0.calibration import WinCalibration
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.ordering import OrderingFit
from horsetrack.countries.japan.research.race_types import segment_labels

# isort: split
import ensemble_live_fakes as elf

GRID = DecisionGrid((60, 30, 16, 5, 2, 1), 2)
POOLS = ("WIN", "PLACE", "QUINELLA_PLACE")
NAMES = {"win": "win-r1033.json", "ordering": "ordering-r1033.json", "nowcast": "now-r1033.json"}
ALL_FILE, SEG_FILE = "ensemble-a11000000001.json", "ensemble-5e9000000001.json"
ALL_FIT = elf.live_fit(seed=1, fit_id="a11000000001")
SEG_FIT = elf.live_fit(seed=7, quadratic=True, fit_id="5e9000000001")
ALL_ENTRY = {"members": list(elf.MEMBERS), "fit": ALL_FILE, "provisional": True}
SEG_ENTRY = {
    "segment": [["debut_maiden", "yes"]],
    "members": list(elf.MEMBERS),
    "fit": SEG_FILE,
    "provisional": True,
}
POST = datetime(2026, 12, 6, 4, 0, tzinfo=timezone.utc)

# race: (its card's race_class, checkpoint, runners, the fit it should use)
RACES = {
    "a maiden race at T-11": ("MAIDEN", 11, 9, "segment"),
    "a debut race at T-6": ("DEBUT", 6, 12, "segment"),
    "a maiden race at T-6": ("MAIDEN", 6, 14, "segment"),
    "a class 1 race at T-11": ("C1", 11, 10, "all"),
    "a graded race at T-6": ("G1", 6, 16, "all"),
    "an open race at T-11": ("OP", 11, 8, "all"),
    "a race whose class is not known at T-6": (None, 6, 11, "all"),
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
        coef=(1.2,),
        fit_id="win-r1033",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=144,
    )
    ordering = OrderingFit("discounted_harville", (0.9, 0.7), "ord-r1033", 99)
    nowcast = NowcastV0(
        bands=(2.0, 5.0, 10.0, 20.0, 50.0, 100.0),
        grid=GRID,
        prior_n=50.0,
        days=("2026-11-21", "2026-11-22"),
        sigma0={(pool, tau): 0.05 + 0.01 * tau / 60 for pool in POOLS for tau in GRID.minutes},
        cells={("WIN", 2, 1): DriftCell("WIN", 2, 1, 7, -0.012, 0.04)},
        fit_id="now-r1033",
    )
    return win, ordering, nowcast


def load_models(folder: Path, extra: dict):
    """The models a pointer naming the three fits plus `extra` loads."""
    from horsetrack.countries.japan.models.v0.loader import load_shadow_models

    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in zip(("win", "ordering", "nowcast"), fits(), strict=True):
        (folder / NAMES[key]).write_text(obj.to_json(), encoding="utf-8")
    (folder / ALL_FILE).write_text(json.dumps(ALL_FIT), encoding="utf-8")
    (folder / SEG_FILE).write_text(json.dumps(SEG_FIT), encoding="utf-8")
    pointer = folder / "current.json"
    pointer.write_text(json.dumps({**NAMES, **extra}), encoding="utf-8")
    return load_shadow_models(pointer)


def board_of(race_id: str, runners: int, k: int) -> RaceBoard:
    at = POST - timedelta(minutes=k)
    return RaceBoard(
        race_id=race_id,
        post_utc=POST,
        at_utc=at,
        capture_utc=at,
        final=False,
        win={h: round(1.6 + 1.7 * h, 1) for h in range(1, runners + 1)},
        place={},
        wide={},
        totals={},
        scratched=frozenset(),
    )


def q_of(horses: list[int], seed: int) -> dict[int, float]:
    rng = np.random.default_rng(seed)
    return {h: float(v) for h, v in zip(horses, rng.dirichlet(np.ones(len(horses))), strict=True)}


def p_with(entry, k: int, runners: int, seed: int) -> tuple[dict, dict]:
    """(ensemble_p on `entry`'s fit, the inputs and q it was given) for a made-up race."""
    from horsetrack.countries.japan.board.ensemble_live import ensemble_p

    horses = list(range(1, runners + 1))
    inputs = elf.synthetic_inputs(horses, k, seed)
    q = q_of(horses, seed + 1)
    return ensemble_p(inputs, entry.fit, q_proj=q), {"inputs": inputs, "q": q}


def test_a_race_in_the_segment_uses_its_fit_and_any_other_race_the_all_race_fit(tmp_path):
    from horsetrack.countries.japan.board import ensemble_live

    models = load_models(
        tmp_path / "both", {"ensemble": ALL_ENTRY, "ensemble_segments": {"debut_maiden": SEG_ENTRY}}
    )
    no_segments = load_models(tmp_path / "all-only", {"ensemble": ALL_ENTRY})
    segments_only = load_models(
        tmp_path / "seg-only", {"ensemble_segments": {"debut_maiden": SEG_ENTRY}}
    )
    assert models.ensemble is not None and segments_only.ensemble is None

    for n, (label, (race_class, k, runners, which)) in enumerate(RACES.items()):
        race_id = f"jra:2026-12-06:TOK:{n + 1:02d}"
        card = {"race_class": race_class, "surface": "turf", "distance_m": 1600, "venue": "TOK"}
        labels = segment_labels(card, board_of(race_id, runners, k))
        want = SEG_FIT if which == "segment" else ALL_FIT
        assert (labels["debut_maiden"] == "yes") is (which == "segment"), "premise: " + label

        chosen = ensemble_live.entry_for(models, labels)
        assert chosen is not None, label
        assert chosen.fit == want, f"{label}: the wrong live fit"
        p, given = p_with(chosen, k, runners, seed=1033 + n)
        ref = elf.reference_p(given["inputs"], want, given["q"])
        other = elf.reference_p(given["inputs"], ALL_FIT if want is SEG_FIT else SEG_FIT,
                                given["q"])  # fmt: skip
        assert sorted(p) == sorted(ref), label
        assert max(abs(ref[h] - other[h]) for h in ref) > 1e-3, f"premise: the fits differ, {label}"
        for h in ref:
            assert p[h] == pytest.approx(ref[h], rel=1e-9, abs=1e-12), (label, h)

        # without a segment entry every race takes the all-race fit
        fallback = ensemble_live.entry_for(no_segments, labels)
        assert fallback is not None and fallback.fit == ALL_FIT, label
        # without the all-race entry only the segment's races have a fit
        alone = ensemble_live.entry_for(segments_only, labels)
        if which == "segment":
            assert alone is not None and alone.fit == SEG_FIT, label
        else:
            assert alone is None, label

    # no labels (no card), labels without the column, no models: never the segment's fit
    for labels in (None, {}, {"debut_maiden": "unknown"}, {"debut_maiden": "no"}):
        chosen = ensemble_live.entry_for(models, labels)
        assert chosen is not None and chosen.fit == ALL_FIT, labels
        assert ensemble_live.entry_for(segments_only, labels) is None, labels
    assert ensemble_live.entry_for(None, {"debut_maiden": "yes"}) is None
