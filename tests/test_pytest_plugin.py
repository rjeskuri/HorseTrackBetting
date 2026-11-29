"""The suite's pytest plugin, `horsetrack.pytest_plugin` (ticket #858), loaded by tests/conftest.py.

Contract pinned here:

* `needs_node` (a registered marker, `@pytest.mark.needs_node`): decided when each marked test
  runs, from `shutil.which("node")` called at that time (never cached at import). Node found: the
  test runs as usual. Node missing: the test is skipped, unless the environment variable
  `HORSETRACK_REQUIRE_NODE` is "1", when it fails (a failure or an error; never a skip) with a
  message naming node. Unset, "" and "0" mean skip. tests/countries/japan's five page test
  modules use the marker.
* The unexpected-skip summary: every run's terminal summary has a line starting
  `unexpected-skips: N`, N the number of skipped tests or modules that are not `local`-marked
  private-data skips (a `local` test skipped by `real_fixtures` is expected). The node id of each
  unexpected skip is printed after that line, before the next `=` separator line; no expected skip
  is. Under xdist (`-n`) as well.
* `--phase-timings=PATH` writes a JSON object to PATH when the session ends: keyed by each test's
  node id, each value `{"setup": s, "call": s, "teardown": s}` in seconds (numbers >= 0), every
  run test present, failing ones too; under xdist one complete file, written by the controller.

Each behaviour is run in an inner pytester project carrying the repo's pytest options and
tests/conftest.py, as tests/test_local_marker.py does; one test runs the real page tests in a
subprocess with node off the PATH.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from horsetrack.core import env

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
FLAG = "HORSETRACK_REQUIRE_NODE"
DATA_VAR = "HORSETRACK_DATA_DIR"
PAGE_TESTS = [
    ROOT / "tests" / "countries" / "japan" / name
    for name in (
        "test_board_page.py",
        "test_shadow_page.py",
        "test_shadow_page_member.py",
        "test_shadow_page_pools.py",
        "test_best_bets_page.py",
    )
]
SUMMARY = re.compile(r"^unexpected-skips: (\d+)\b")

NODE_TESTS = textwrap.dedent(
    """
    import pytest


    @pytest.mark.needs_node
    def test_uses_node():
        assert True


    @pytest.mark.needs_node
    def test_uses_node_and_fails():
        assert False, "the body ran"


    def test_plain():
        assert True
    """
)


def _inner_project(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    """An inner project with the repo's pytest options and conftest, isolated from the .env."""
    options = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    options = {k: v for k, v in options.items() if k not in ("testpaths", "pythonpath")}
    lines = ["[tool.pytest.ini_options]"]
    for key, value in options.items():
        if isinstance(value, list):
            items = ", ".join(json.dumps(v) for v in value)
            lines.append(f"{key} = [{items}]")
        else:
            lines.append(f"{key} = {json.dumps(value)}")
    pytester.makepyprojecttoml("\n".join(lines) + "\n")
    shutil.copy(ROOT / "tests" / "conftest.py", pytester.path / "conftest.py")
    fake_root = pytester.path.parent / "fake-repo-root"
    fake_root.mkdir(exist_ok=True)
    monkeypatch.setattr(env, "repo_root", lambda: fake_root)
    monkeypatch.delenv(DATA_VAR, raising=False)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest("-p", "no:cacheprovider", *args)


def _which(node: str | None):
    real = shutil.which

    def which(cmd, *args, **kwargs):
        if os.path.basename(str(cmd)) == "node":
            return node
        return real(cmd, *args, **kwargs)

    return which


def _set_flag(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)


# ---------- needs_node ----------


@pytest.mark.parametrize("flag", [None, "", "0"])
def test_needs_node_skips_when_node_is_missing_and_the_flag_is_off(pytester, monkeypatch, flag):
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(test_inner=NODE_TESTS)
    _set_flag(monkeypatch, flag)
    monkeypatch.setattr(shutil, "which", _which(None))
    result = _run(pytester)
    result.assert_outcomes(passed=1, skipped=2)
    assert result.ret == 0


def test_needs_node_fails_when_node_is_missing_and_the_flag_is_set(pytester, monkeypatch):
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(test_inner=NODE_TESTS)
    _set_flag(monkeypatch, "1")
    monkeypatch.setattr(shutil, "which", _which(None))
    result = _run(pytester)
    outcomes = result.parseoutcomes()
    assert outcomes.get("skipped", 0) == 0, result.stdout.str()
    assert outcomes.get("passed", 0) == 1, result.stdout.str()  # only the unmarked test
    assert outcomes.get("failed", 0) + outcomes.get("errors", outcomes.get("error", 0)) == 2
    assert result.ret != 0
    text = result.stdout.str()
    assert "the body ran" not in text, "a needs_node test body ran although node is missing"
    assert re.search(r"\bnode\b", text, re.IGNORECASE), "the failure does not name node"


@pytest.mark.parametrize("flag", [None, "1"])
def test_needs_node_runs_the_test_when_node_is_found(pytester, monkeypatch, flag):
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(test_inner=NODE_TESTS)
    _set_flag(monkeypatch, flag)
    monkeypatch.setattr(shutil, "which", _which(str(pytester.path / "bin" / "node")))
    result = _run(pytester)
    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(["*the body ran*"])


def test_needs_node_is_decided_per_run_not_at_import(pytester, monkeypatch):
    """Node found, then missing, then found again in one process: each run follows `which`."""
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(test_inner=NODE_TESTS)
    _set_flag(monkeypatch, None)
    for node, expected in (
        ("/opt/fake/node", {"passed": 2, "failed": 1}),
        (None, {"passed": 1, "skipped": 2}),
        ("/opt/fake/node", {"passed": 2, "failed": 1}),
    ):
        monkeypatch.setattr(shutil, "which", _which(node))
        _run(pytester).assert_outcomes(**expected)


def _page_run(tmp_path: Path, flag: str | None) -> subprocess.CompletedProcess:
    empty = tmp_path / "empty-bin"
    empty.mkdir(exist_ok=True)
    child = {k: v for k, v in os.environ.items() if k not in (FLAG, "PYTEST_ADDOPTS")}
    child["PATH"] = str(empty)
    if flag is not None:
        child[FLAG] = flag
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "-m", "needs_node"]
        + ["-rfEs", *map(str, PAGE_TESTS)],
        cwd=ROOT,
        env=child,
        capture_output=True,
        text=True,
        timeout=170,
    )


def test_page_tests_fail_without_node_under_the_flag_and_skip_without_it(tmp_path):
    """The real page tests, node off the PATH: the flag turns every skip into a failure."""
    strict = _page_run(tmp_path, "1")
    out = strict.stdout + strict.stderr
    assert strict.returncode == 1, out[-3000:]
    assert not re.search(r"\d+ skipped", out), out[-3000:]
    assert not re.search(r"\d+ passed", out), out[-3000:]
    failing = [line for line in out.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    for page in PAGE_TESTS:
        assert any(page.name in line for line in failing), f"no failing {page.name} test: {out}"

    loose = _page_run(tmp_path, None)
    out = loose.stdout + loose.stderr
    assert loose.returncode == 0, out[-3000:]
    assert re.search(r"\d+ skipped", out), out[-3000:]
    assert not re.search(r"\d+ (passed|failed|errors?)", out), out[-3000:]
    skipped = [line for line in out.splitlines() if "::" in line and " SKIPPED" in line]
    for page in PAGE_TESTS:
        assert any(page.name in line for line in skipped), f"no skipped {page.name} test: {out}"


# ---------- unexpected-skip summary ----------

LOCAL_SKIP = textwrap.dedent(
    """
    import pytest


    @pytest.mark.local
    def test_private_{i}(real_fixtures):
        assert real_fixtures
    """
)
PASSING = "def test_fine_{i}():\n    assert True\n"
RUNTIME_SKIP = "import pytest\n\n\ndef test_dropped_{i}():\n    pytest.skip('reason {i}')\n"
SKIPIF = (
    "import pytest\n\n\n"
    "@pytest.mark.skipif(True, reason='always {i}')\n"
    "def test_never_{i}():\n    pass\n"
)
MODULE_SKIP = (
    "import pytest\n\npytest.importorskip('no_such_module_858_{i}')\n\n\ndef test_x():\n    pass\n"
)


def _summary(result: pytest.RunResult) -> tuple[int, list[str]]:
    """The count on the `unexpected-skips: N` line and the lines up to the next `=` separator."""
    lines = result.stdout.lines
    hits = [i for i, line in enumerate(lines) if SUMMARY.match(line.strip())]
    assert len(hits) == 1, f"expected one 'unexpected-skips: N' line:\n{result.stdout.str()}"
    start = hits[0]
    section = []
    for line in lines[start + 1 :]:
        if line.startswith("="):
            break
        section.append(line)
    return int(SUMMARY.match(lines[start].strip()).group(1)), section


SKIP_CASES = {
    # name: (files {module: source}, unexpected module names)
    "only local skips": (
        {"test_loc_a": LOCAL_SKIP.format(i=1), "test_loc_b": LOCAL_SKIP.format(i=2)},
        [],
    ),
    "no skips at all": ({"test_ok": PASSING.format(i=1)}, []),
    "one runtime skip beside local ones": (
        {
            "test_loc_a": LOCAL_SKIP.format(i=1),
            "test_drop_a": RUNTIME_SKIP.format(i=1),
            "test_ok": PASSING.format(i=1),
        },
        ["test_drop_a"],
    ),
    "skipif, runtime and module skips": (
        {
            "test_loc_a": LOCAL_SKIP.format(i=1),
            "test_loc_b": LOCAL_SKIP.format(i=2),
            "test_drop_b": RUNTIME_SKIP.format(i=2),
            "test_never_c": SKIPIF.format(i=3),
            "test_mod_d": MODULE_SKIP.format(i=4),
            "test_ok": PASSING.format(i=1),
        },
        ["test_drop_b", "test_never_c", "test_mod_d"],
    ),
}


@pytest.mark.parametrize("case", list(SKIP_CASES))
def test_unexpected_skip_summary_counts_and_names_non_local_skips(pytester, monkeypatch, case):
    _inner_project(pytester, monkeypatch)
    files, unexpected = SKIP_CASES[case]
    pytester.makepyfile(**files)
    result = _run(pytester)
    count, section = _summary(result)
    assert count == len(unexpected), result.stdout.str()
    text = "\n".join(section)
    for module in unexpected:
        assert f"{module}.py" in text, f"{module} missing from the summary:\n{result.stdout.str()}"
    for module in files:
        if module not in unexpected:
            assert f"{module}.py" not in text, f"{module} wrongly listed:\n{result.stdout.str()}"


def test_unexpected_skip_summary_under_xdist(pytester, monkeypatch):
    _inner_project(pytester, monkeypatch)
    files, unexpected = SKIP_CASES["skipif, runtime and module skips"]
    pytester.makepyfile(**files)
    result = _run(pytester, "-n", "2")
    count, section = _summary(result)
    assert count == len(unexpected), result.stdout.str()
    text = "\n".join(section)
    assert all(f"{m}.py" in text for m in unexpected), result.stdout.str()
    assert "test_loc_a.py" not in text and "test_loc_b.py" not in text, result.stdout.str()


# ---------- --phase-timings ----------

PHASES = textwrap.dedent(
    """
    import time

    import pytest


    @pytest.fixture
    def slow_both_ends():
        time.sleep(0.3)
        yield
        time.sleep(0.15)


    def test_slow_setup(slow_both_ends):
        pass


    def test_slow_call():
        time.sleep(0.3)


    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_fast(n):
        assert n


    def test_broken():
        assert False
    """
)
PHASE_IDS = {
    "test_phases.py::test_slow_setup",
    "test_phases.py::test_slow_call",
    "test_phases.py::test_fast[1]",
    "test_phases.py::test_fast[2]",
    "test_phases.py::test_fast[3]",
    "test_phases.py::test_broken",
}


def _timings(path: Path) -> dict:
    assert path.is_file(), f"--phase-timings wrote no file at {path}"
    data = json.loads(path.read_text())
    assert isinstance(data, dict), f"phase timings must be a JSON object, got {type(data)}"
    for nodeid, phases in data.items():
        assert set(phases) >= {"setup", "call", "teardown"}, (nodeid, phases)
        for phase in ("setup", "call", "teardown"):
            value = phases[phase]
            assert isinstance(value, (int, float)) and not isinstance(value, bool), (nodeid, phases)
            assert value >= 0, (nodeid, phases)
    return data


def test_phase_timings_split_setup_call_and_teardown(pytester, monkeypatch, tmp_path):
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(test_phases=PHASES)
    out = tmp_path / "out" / "phases.json"
    out.parent.mkdir()
    result = _run(pytester, f"--phase-timings={out}")
    result.assert_outcomes(passed=5, failed=1)
    data = _timings(out)
    assert set(data) == PHASE_IDS
    setup, call = data["test_phases.py::test_slow_setup"], data["test_phases.py::test_slow_call"]
    assert setup["setup"] >= 0.3 and setup["teardown"] >= 0.15 and setup["call"] < 0.2, setup
    assert call["call"] >= 0.3 and call["setup"] < 0.2 and call["teardown"] < 0.2, call


def test_phase_timings_complete_under_xdist(pytester, monkeypatch, tmp_path):
    _inner_project(pytester, monkeypatch)
    pytester.makepyfile(
        test_phases=PHASES.replace("time.sleep(0.3)", "pass").replace("time.sleep(0.15)", "pass")
    )
    out = tmp_path / "phases.json"
    result = _run(pytester, "-n", "2", f"--phase-timings={out}")
    result.assert_outcomes(passed=5, failed=1)
    assert set(_timings(out)) == PHASE_IDS
