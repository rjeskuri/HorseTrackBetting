"""Ticket #1162: what the day-cap tests share.

The owner's amendment of D19 (2026-12-05): research scoring has no race-day cap.
`countries/japan/config/betting.yaml` holds `research_day_cap_yen: null`, and a family of
watch_confirm's protocol 1 (its placebo too), mining's confirmation, plans_run or hedge_run records
the cap in its frozen spec body under that key (null or whole yen). A frozen body without the key
was frozen before the amendment and scores as it did then. The protocol-2 studies are outside
this ticket (#1148 scores them): their bodies carry no such key.

- For watch_confirm's protocol-1 specs, mining's confirmation and plans_run, the pre-amendment
  body is a newly frozen body less the key (`legacy_body`; the hashes pinned from main prove it).
- hedge_run's body names the cap in its prose, so it is kept as built at main in `LEGACY_SPECS`
  (`legacy_fixture`): a new body's text is free.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path

import pytest

from horsetrack.core import config as core_config
from horsetrack.core.eval.registry import _spec_hash

KEY = "research_day_cap_yen"
LEGACY_SPECS = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "synthetic"
    / "day_cap_1162_legacy_specs.json"
)
ABSENT = object()  # research_config: no research_day_cap_yen line at all


def legacy_body(body: dict) -> dict:
    """The body as frozen before #1162: a newly frozen `body`, which records no research cap, less
    that record."""
    assert KEY in body, f"a family frozen from now on records {KEY}"
    assert body[KEY] is None, (KEY, body[KEY])
    return {k: v for k, v in body.items() if k != KEY}


def legacy_hash(body: dict) -> str:
    return _spec_hash(legacy_body(body))


def legacy_placebo_body(placebo: dict, parent: dict) -> dict:
    """watch_confirm's placebo body as frozen before #1162: it names its parent family's spec by
    hash, so both are the earlier ones."""
    out = legacy_body(placebo)
    out["of"] = out["of"] | {"spec_hash": legacy_hash(parent)}
    return out


def legacy_fixture(name: str) -> dict:
    """A body built at main before #1162: "hedge" (a fresh copy)."""
    return json.loads(LEGACY_SPECS.read_text(encoding="utf-8"))[name]


@contextlib.contextmanager
def research_config(root: Path, value, **limits: int):
    """Every country's config folder copied under `root` (a new folder), japan's betting.yaml with
    `research_day_cap_yen: <value>` (YAML text of `value`; `ABSENT`: no such line) and any of
    `day_cap_yen` / `flat_stake_yen` in `limits` replaced, read in place of the committed configs
    inside the block (the config caches cleared before and after)."""
    countries = Path(core_config._COUNTRIES)
    for folder in sorted(countries.glob("*/config")):
        shutil.copytree(folder, root / folder.parent.name / "config")
    path = root / "japan" / "config" / "betting.yaml"
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.split(":")[0] not in (KEY, *limits)
    ]
    lines += [f"{name}: {number}" for name, number in limits.items()]
    if value is not ABSENT:
        lines.append(f"{KEY}: {json.dumps(value)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(core_config, "_COUNTRIES", root)
            _clear()
            yield
    finally:
        _clear()


def _clear() -> None:
    core_config.load_country_yaml.cache_clear()
    core_config.load_source.cache_clear()
