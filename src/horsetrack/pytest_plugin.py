"""The test suite's pytest plugin (#858), loaded by tests/conftest.py.

* `needs_node`: a marked test is skipped when `node` is not on the PATH, or fails instead when
  `HORSETRACK_REQUIRE_NODE=1` (CI sets it, so the page tests cannot silently stop running there).
  Decided when each test runs, never at import.
* The unexpected-skip summary: every run prints `unexpected-skips: N` and the node ids of the
  skipped tests and modules that are not `local`-marked private-data skips.
* `--phase-timings=PATH`: a JSON object of each test's setup, call and teardown seconds, keyed by
  node id; under xdist the controller, which receives every worker's reports, writes it once.

State lives on each config (a plugin instance registered on it), never in module globals, so
in-process pytester runs stay independent.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

REQUIRE_NODE_VAR = "HORSETRACK_REQUIRE_NODE"
PHASES = ("setup", "call", "teardown")
_LOCAL_ATTR = "horsetrack_local"


def _is_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workerinput")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--phase-timings",
        metavar="PATH",
        default=None,
        help="write each test's setup, call and teardown seconds as JSON to PATH",
    )


class _PhaseTimings:
    """Collects each report's phase duration on one config and writes them when it ends."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.timings: dict[str, dict[str, float]] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when in PHASES:
            phases = self.timings.setdefault(report.nodeid, dict.fromkeys(PHASES, 0.0))
            phases[report.when] += max(float(report.duration), 0.0)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(sorted(self.timings.items()))
        self.path.write_text(json.dumps(data, indent=2) + "\n")


def pytest_configure(config: pytest.Config) -> None:
    path = config.getoption("phase_timings")
    if path and not _is_worker(config):
        config.pluginmanager.register(_PhaseTimings(path), "horsetrack-phase-timings")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("needs_node") is None or shutil.which("node") is not None:
        return
    if os.environ.get(REQUIRE_NODE_VAR) == "1":
        pytest.fail(f"node is not installed and {REQUIRE_NODE_VAR}=1", pytrace=False)
    pytest.skip("node is not installed")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    report = yield
    # An attribute of the report itself, so it survives xdist's serialisation to the controller.
    setattr(report, _LOCAL_ATTR, item.get_closest_marker("local") is not None)
    return report


def _reason(report) -> str:
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2]).removeprefix("Skipped: ")
    return str(longrepr or "")


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    if _is_worker(config):
        return
    unexpected = [
        r for r in terminalreporter.stats.get("skipped", []) if not getattr(r, _LOCAL_ATTR, False)
    ]
    terminalreporter.write_line(f"unexpected-skips: {len(unexpected)}")
    for report in sorted(unexpected, key=lambda r: r.nodeid):
        terminalreporter.write_line(f"  {report.nodeid}: {_reason(report)}")
