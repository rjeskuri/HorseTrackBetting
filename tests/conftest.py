"""Shared pytest setup: the `local` marker's `real_fixtures` fixture, and the suite's plugin.

`horsetrack.pytest_plugin` (#858) gives the `needs_node` marker its run-time skip-or-fail, prints
the unexpected-skip summary and writes `--phase-timings` (tests/test_pytest_plugin.py).

This file is copied verbatim into the inner pytester projects of tests/test_local_marker.py and
tests/test_pytest_plugin.py, so it imports only the standard library, pytest and `horsetrack`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from horsetrack.core import paths

pytest_plugins = ["pytester", "horsetrack.pytest_plugin"]


@pytest.fixture
def real_fixtures() -> Path:
    try:
        path = paths.fixtures_dir()
    except paths.DataDirNotSet:
        pytest.skip(f"{paths.DATA_DIR_VAR} is not set: real-page fixtures unavailable")
    if not path.is_dir():
        pytest.skip(f"real-page fixtures directory missing: {path}")
    return path
