"""scripts/durations_manifest.py (ticket #858): per-test-file durations from a CI JUnit XML.

Contract pinned here:

* `main(argv: list[str]) -> int`, argv `JUNIT_XML --output PATH`: reads the JUnit XML pytest
  writes (`<testsuites><testsuite><testcase classname= name= time=>`, one or more testsuites) and
  writes PATH, a JSON object keyed by test file path (`tests/core/test_x.py`, `/`-separated,
  relative to the rootdir the run used) whose value is the sum of the `time` of every testcase of
  that file in seconds, passed, failed, errored or skipped alike (rounding to 3 decimals allowed).
  Returns 0.
* The file is derived from `classname` alone (no file needs to exist): its dotted path up to and
  including the last segment that names a test module (`test_*` or `*_test`); class segments after
  it (`TestThing`, nested classes) and the test name (parameters with `.` or `/` included) never
  count.
* Deterministic: the same testcases in any order give byte-identical output, keys sorted.
* The committed manifest `.test-durations.json` at the repo root (refreshed from a CI run's
  artifact; it sits outside tests/ so the coder may write it) has that shape and covers at least
  half of the repo's test modules.
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "durations_manifest.py"
MODULE = "durations_manifest"
MANIFEST = REPO / ".test-durations.json"


def _script():
    """The script loaded as a module (scripts/ is not a package)."""
    if not SCRIPT.is_file():
        pytest.fail(f"{SCRIPT.relative_to(REPO)} does not exist yet", pytrace=False)
    if MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(MODULE, SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = module
        spec.loader.exec_module(module)
    return sys.modules[MODULE]


def _junit(path: Path, suites: list[list[tuple[str, str, float, str]]]) -> Path:
    """A pytest-style JUnit XML: each suite a list of (classname, name, time, outcome)."""
    body = []
    for cases in suites:
        body.append(f'<testsuite name="pytest" tests="{len(cases)}">')
        for classname, name, time, outcome in cases:
            attrs = f'classname={quoteattr(classname)} name={quoteattr(name)} time="{time}"'
            inner = {
                "passed": "",
                "failed": '<failure message="assert False">trace</failure>',
                "error": '<error message="setup failed">trace</error>',
                "skipped": '<skipped type="pytest.skip" message="why">why</skipped>',
            }[outcome]
            body.append(
                f"<testcase {attrs}>{inner}</testcase>" if inner else f"<testcase {attrs}/>"
            )
        body.append("</testsuite>")
    xml = '<?xml version="1.0" encoding="utf-8"?><testsuites>' + "".join(body) + "</testsuites>"
    path.write_text(xml)
    return path


CASES = [
    # (classname, name, time, outcome, expected file)
    ("tests.test_smoke", "test_imports", 0.125, "passed", "tests/test_smoke.py"),
    ("tests.test_smoke", "test_cli[--help]", 0.5, "passed", "tests/test_smoke.py"),
    (
        "tests.core.test_pricing",
        "test_takeout[0.2-1.5]",
        1.25,
        "failed",
        "tests/core/test_pricing.py",
    ),
    ("tests.core.test_pricing.TestPools", "test_win", 2.0, "passed", "tests/core/test_pricing.py"),
    (
        "tests.core.test_pricing.TestPools.TestNested",
        "test_deep",
        0.25,
        "skipped",
        "tests/core/test_pricing.py",
    ),
    (
        "tests.countries.japan.test_board_page",
        "test_render[a/b.c]",
        3.5,
        "error",
        "tests/countries/japan/test_board_page.py",
    ),
    (
        "tests.countries.japan.test_board_page",
        "test_other",
        0.0,
        "passed",
        "tests/countries/japan/test_board_page.py",
    ),
    ("tests.test_helpers.test_inner", "test_x", 0.75, "passed", "tests/test_helpers/test_inner.py"),
    ("tests.scripts.ci_test", "test_y", 4.0, "passed", "tests/scripts/ci_test.py"),
    ("tests.scripts.ci_test.TestZ", "test_z", 1.0, "skipped", "tests/scripts/ci_test.py"),
]


def _expected(cases) -> dict[str, float]:
    totals: dict[str, float] = {}
    for *_, time, _outcome, file in cases:
        totals[file] = totals.get(file, 0.0) + time
    return totals


def _manifest(tmp_path: Path, suites, name: str = "out.json") -> tuple[dict, str]:
    junit = _junit(tmp_path / f"{name}.xml", suites)
    out = tmp_path / name
    assert _script().main([str(junit), "--output", str(out)]) == 0
    text = out.read_text()
    return json.loads(text), text


def _assert_totals(got: dict, expected: dict[str, float]) -> None:
    assert set(got) == set(expected), f"files {sorted(got)} != {sorted(expected)}"
    for file, total in expected.items():
        assert isinstance(got[file], (int, float)) and not isinstance(got[file], bool), got
        assert got[file] == pytest.approx(total, abs=1e-3), (file, got[file], total)


@pytest.mark.parametrize(
    "rows",
    [
        CASES,
        CASES[:2],  # one file
        [c for c in CASES if c[-1] != "tests/test_smoke.py"],
        [c[:2] + (c[2] * 3 + 0.001,) + c[3:] for c in CASES],  # other times, same files
    ],
    ids=["all", "one-file", "no-smoke", "scaled-times"],
)
def test_manifest_sums_testcase_times_per_file(tmp_path, monkeypatch, rows):
    monkeypatch.chdir(tmp_path)  # no test file of the classnames exists here
    got, _ = _manifest(tmp_path, [[c[:4] for c in rows]])
    _assert_totals(got, _expected(rows))


def test_manifest_adds_testcases_across_testsuites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    got, _ = _manifest(tmp_path, [[c[:4] for c in CASES[:5]], [c[:4] for c in CASES[3:]]])
    _assert_totals(got, _expected(CASES[:5] + CASES[3:]))


def test_manifest_is_deterministic_and_sorted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [c[:4] for c in CASES]
    _, first = _manifest(tmp_path, [rows], "a.json")
    texts = {first}
    for seed in range(3):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        texts.add(_manifest(tmp_path, [shuffled], f"s{seed}.json")[1])
    assert len(texts) == 1, "the same testcases in another order changed the manifest's bytes"
    keys = list(json.loads(first))
    assert keys == sorted(keys), f"manifest keys are not sorted: {keys}"


def test_manifest_from_a_real_pytest_junit(pytester, tmp_path):
    """pytest's own JUnit XML (classnames as pytest writes them) maps back to the module files."""
    pytester.makepyfile(
        test_alpha=(
            "def test_a():\n    pass\n\n\nclass TestB:\n    def test_b(self):\n        pass\n"
        )
    )
    sub = pytester.mkpydir("sub")
    (sub / "test_beta.py").write_text(
        "import pytest\n\n\n"
        "@pytest.mark.parametrize('x', ['1.5', 'a/b'])\ndef test_c(x):\n"
        "    assert False\n"
    )
    junit = tmp_path / "real.xml"
    pytester.runpytest("-p", "no:cacheprovider", f"--junitxml={junit}")
    out = tmp_path / "real.json"
    assert _script().main([str(junit), "--output", str(out)]) == 0
    got = json.loads(out.read_text())
    assert set(got) == {"test_alpha.py", "sub/test_beta.py"}, got
    assert all(v >= 0 for v in got.values()), got


def test_manifest_script_runs_as_a_command(tmp_path):
    junit = _junit(tmp_path / "ci.xml", [[c[:4] for c in CASES]])
    out = tmp_path / "manifest.json"
    run = subprocess.run(
        [sys.executable, str(SCRIPT), str(junit), "--output", str(out)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    _assert_totals(json.loads(out.read_text()), _expected(CASES))


def test_committed_manifest_is_well_formed():
    assert MANIFEST.is_file(), (
        f"{MANIFEST.name} is not committed: write it with scripts/durations_manifest.py from a"
        " CI run's junit artifact"
    )
    text = MANIFEST.read_text()
    data = json.loads(text)
    assert isinstance(data, dict) and data, "the manifest must be a non-empty JSON object"
    assert list(data) == sorted(data), "the manifest's keys are not sorted"
    for file, seconds in data.items():
        assert file.startswith("tests/") and file.endswith(".py"), f"not a test file path: {file}"
        assert isinstance(seconds, (int, float)) and not isinstance(seconds, bool), (file, seconds)
        assert seconds >= 0, (file, seconds)
    modules = {p.relative_to(REPO).as_posix() for p in (REPO / "tests").rglob("test_*.py")}
    covered = modules & set(data)
    assert len(covered) * 2 >= len(modules), (
        f"the manifest covers {len(covered)} of {len(modules)} test modules; refresh it from CI"
    )
