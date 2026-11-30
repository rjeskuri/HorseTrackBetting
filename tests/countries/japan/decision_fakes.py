"""decision.yaml with another `primary_min` (#819): the final rung of the board feed's references
and of the shadow ladder follows it.

`use_primary_min(request, tmp_path, minutes)` points `horsetrack.core.config` at a copy of the
shipped `countries/japan/config/` folder whose decision.yaml has `primary_min: minutes` (the grid
unchanged), clears the config caches, and restores both at teardown. Every reader of the config
(`config.load_country_yaml`, `snapshot.load_decision_grid`) then sees the new value.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from horsetrack.core import config as core_config

SHIPPED = Path(core_config._COUNTRIES)


def _clear() -> None:
    core_config.load_country_yaml.cache_clear()
    core_config.load_source.cache_clear()


def use_primary_min(
    request: pytest.FixtureRequest, tmp_path: Path, minutes: int, *, add_to_grid: bool = False
) -> Path:
    """A countries folder whose Japan decision.yaml names `minutes` as primary_min; returns it.
    `add_to_grid` (#818: the owner's T-3 choice) first puts `minutes` on grid_min when it is not
    there, as the owner's config change would."""
    countries = tmp_path / "countries-with-primary"
    shutil.copytree(SHIPPED / "japan" / "config", countries / "japan" / "config")
    path = countries / "japan" / "config" / "decision.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if add_to_grid and int(minutes) not in [int(m) for m in raw["grid_min"]]:
        raw["grid_min"] = sorted({*(int(m) for m in raw["grid_min"]), int(minutes)}, reverse=True)
    assert int(minutes) in [int(m) for m in raw["grid_min"]], (minutes, raw["grid_min"])
    raw["primary_min"] = int(minutes)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = core_config._COUNTRIES

    def restore() -> None:
        core_config._COUNTRIES = before
        _clear()

    request.addfinalizer(restore)
    core_config._COUNTRIES = countries
    _clear()
    return countries


def shipped_primary_min() -> int:
    """The shipped decision.yaml's primary_min, read from the file itself."""
    raw = yaml.safe_load((SHIPPED / "japan" / "config" / "decision.yaml").read_text("utf-8"))
    return int(raw["primary_min"])
