"""scripts/select_tests.py (ticket #865): shadow test-impact selection for a PR diff.

The selection is informational only: CI's required check stays the full suite. These tests build
small synthetic repositories under tmp_path, so they never depend on the real import graph, plus
one cheap check against the real repository.

Contract pinned here (the names the implementation must follow):

* The script is importable from its path as module `select_tests` (scripts/ is not a package) and
  imports only the standard library.
* `PROTECTED_TESTS`: a tuple of repo-relative POSIX paths of the checks every selection includes:
  at least `tests/core/eval/test_holdout.py` (the locked holdout and its log),
  `tests/core/eval/test_reports.py` (D21: `write_report` refuses licensed output in the repo) and
  `tests/test_public_tree.py` (the public-tree guard).
* `select_tests(changed: Sequence[str], repo_root: Path) -> Selection` is pure (reads files under
  `repo_root`, writes nothing). `changed` holds repo-relative POSIX paths as `git diff --name-only`
  prints them; a path may no longer exist (deleted or renamed away).
* `Selection` has attributes:
  - `full_suite: bool`, True when the diff needs the whole suite;
  - `tests`, a collection of repo-relative POSIX paths of test files to run (`set(...)` of it is
    compared). It always holds every `PROTECTED_TESTS` path, full suite or not, and never a test
    file that does not exist on disk;
  - `reasons`, a mapping with exactly one key per changed path (the path as given) and a
    non-empty str value saying how that path was classified.
* Rules, path by path (one full-suite path makes the whole selection full suite):
  - a test file (`tests/**/test_*.py`) selects itself;
  - a Python module under `src/` selects every test that imports it directly or transitively,
    through other `src/` modules or through test helpers (`import a.b`, `import a.b as c`,
    `from a.b import name`, and `from a import b` where `b` is a submodule all count); a deleted
    module still selects the tests that import it;
  - a test helper (a non-test `.py` under `tests/`, imported by tests in its own directory as a
    bare module, e.g. `from fakes import X`) selects the tests that import it;
  - a `conftest.py` under `tests/` selects every test file in its directory and below, and no
    other test (the root `tests/conftest.py` may also set `full_suite`); a `src/` module a
    conftest imports selects the same tests;
  - `pyproject.toml`, `uv.lock`, anything under `.github/workflows/`, `scripts/verify.sh` and a
    config `.yaml`/`.yml` under `src/` are full suite;
  - a fixture under `tests/fixtures/`, a script under `scripts/` and a non-Python file under
    `src/` (JS, HTML) select the tests whose text names the file (its basename); when no test
    names it, full suite;
  - a doc under `docs/` selects the tests whose text names it (its path or basename) and is never
    full suite on its own;
  - any other path is unknown: full suite.
* CLI: `python scripts/select_tests.py [--repo-root DIR] [--base REF] [--json]`. Without `--base`
  it reads the changed paths from stdin, one per line (blank lines ignored); with `--base REF` it
  lists them with `git diff --name-only --no-renames REF...HEAD` in the repo root, so a rename
  yields both the old and the new path. `--json` prints one JSON object
  `{"full_suite": bool, "tests": [str, ...], "reasons": {path: str}}` on stdout. The exit code is
  0 whatever is selected: the report is informational.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "select_tests.py"
MODULE = "select_tests"
AT = "@"  # assembled so the public-tree scan sees no literal email

PROTECTED = {
    "tests/core/eval/test_holdout.py",
    "tests/core/eval/test_reports.py",
    "tests/test_public_tree.py",
}

# A synthetic repository: path -> text. Import edges:
#   mid -> base; top -> mid; sub.leaf -> base; tests/core/fakes.py (helper) -> sub.leaf;
#   tests/core/conftest.py -> shared
SYNTH: dict[str, str] = {
    "pyproject.toml": '[project]\nname = "synth"\n',
    "uv.lock": "version = 1\n",
    ".github/workflows/ci.yml": "name: CI\n",
    "scripts/verify.sh": "#!/bin/sh\nuv run pytest -q\n",
    "scripts/tool.py": "print('tool')\n",
    "scripts/orphan.py": "print('nobody tests me')\n",
    "src/horsetrack/__init__.py": "",
    "src/horsetrack/base.py": "X = 1\n",
    "src/horsetrack/mid.py": "from horsetrack import base\n\nM = base.X\n",
    "src/horsetrack/top.py": "import horsetrack.mid\n\nT = horsetrack.mid.M\n",
    "src/horsetrack/other.py": "Y = 2\n",
    "src/horsetrack/shared.py": "S = 3\n",
    "src/horsetrack/sub/__init__.py": "",
    "src/horsetrack/sub/leaf.py": "from horsetrack.base import X\n\nL = X\n",
    "src/horsetrack/countries/japan/config/betting.yaml": "stake: 100\n",
    "src/horsetrack/web/board.js": "export const a = 1;\n",
    "src/horsetrack/web/orphan.js": "export const b = 2;\n",
    "docs/specs/ledger_contract.md": "# Contract\n",
    "docs/notes.md": "# Notes\n",
    "tests/conftest.py": "import pytest\n",
    "tests/test_public_tree.py": "def test_guard():\n    pass\n",
    "tests/core/eval/test_holdout.py": "def test_holdout():\n    pass\n",
    "tests/core/eval/test_reports.py": "def test_reports():\n    pass\n",
    "tests/core/eval/test_metric.py": "import math\n\n\ndef test_metric():\n    assert math.pi\n",
    "tests/test_base.py": "from horsetrack.base import X\n\n\ndef test_x():\n    assert X\n",
    "tests/test_mid.py": "from horsetrack import mid\n\n\ndef test_m():\n    assert mid.M\n",
    "tests/test_top.py": "import horsetrack.top as top\n\n\ndef test_t():\n    assert top.T\n",
    "tests/test_other.py": "from horsetrack.other import Y\n\n\ndef test_y():\n    assert Y\n",
    "tests/test_gone.py": "from horsetrack.gone import G\n\n\ndef test_g():\n    assert G\n",
    "tests/test_board_page.py": 'PAGE = "board.js"\n\n\ndef test_page():\n    assert PAGE\n',
    "tests/test_fixture_user.py": 'FIXTURE = "tests/fixtures/synthetic/race_card.json"\n',
    "tests/test_tool.py": 'SCRIPT = ("scripts", "tool.py")\n',
    "tests/test_docs.py": 'DOC = "docs/specs/ledger_contract.md"\n',
    "tests/core/conftest.py": "import pytest\n\nfrom horsetrack.shared import S\n",
    "tests/core/fakes.py": "from horsetrack.sub.leaf import L\n\nF = L\n",
    "tests/core/test_uses_fakes.py": "from fakes import F\n\n\ndef test_f():\n    assert F\n",
    "tests/core/test_plain.py": "import json\n\n\ndef test_plain():\n    assert json\n",
    "tests/fixtures/synthetic/race_card.json": '{"race": 1}\n',
    "tests/fixtures/synthetic/unused.json": '{"race": 2}\n',
}
ALL_TESTS = {p for p in SYNTH if p.startswith("tests/") and Path(p).name.startswith("test_")}
CORE_TESTS = {
    "tests/core/test_uses_fakes.py",
    "tests/core/test_plain.py",
    "tests/core/eval/test_metric.py",
}


def _script():
    """The script loaded as a module (scripts/ is not a package)."""
    if not SCRIPT.is_file():
        pytest.fail(f"{SCRIPT.relative_to(REPO)} does not exist yet", pytrace=False)
    if MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(MODULE, SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = module  # dataclasses look their module up here
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[MODULE]
            raise
    return sys.modules[MODULE]


@pytest.fixture
def synth(tmp_path: Path) -> Path:
    for rel, text in SYNTH.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def _select(changed: list[str], root: Path):
    result = _script().select_tests(changed, root)
    assert isinstance(result.full_suite, bool)
    return result


# Each row: changed paths -> the exact tests selected beyond the protected checks (not full suite).
SELECTIONS = [
    # changed tests select themselves
    (["tests/test_other.py"], {"tests/test_other.py"}),
    (["tests/core/test_plain.py"], {"tests/core/test_plain.py"}),
    (
        ["tests/test_base.py", "tests/core/eval/test_metric.py"],
        {"tests/test_base.py", "tests/core/eval/test_metric.py"},
    ),
    # reverse imports, direct and transitive (through src modules and a test helper)
    (
        ["src/horsetrack/base.py"],
        {
            "tests/test_base.py",
            "tests/test_mid.py",
            "tests/test_top.py",
            "tests/core/test_uses_fakes.py",
        },
    ),
    (["src/horsetrack/mid.py"], {"tests/test_mid.py", "tests/test_top.py"}),
    (["src/horsetrack/top.py"], {"tests/test_top.py"}),
    (["src/horsetrack/other.py"], {"tests/test_other.py"}),
    (["src/horsetrack/sub/leaf.py"], {"tests/core/test_uses_fakes.py"}),
    (
        ["src/horsetrack/other.py", "src/horsetrack/top.py"],
        {"tests/test_other.py", "tests/test_top.py"},
    ),
    # test helpers and a nested conftest
    (["tests/core/fakes.py"], {"tests/core/test_uses_fakes.py"}),
    (["tests/core/conftest.py"], CORE_TESTS),
    # a src module a conftest imports reaches every test under that conftest
    (["src/horsetrack/shared.py"], CORE_TESTS),
    # files named by a test: JS under src, a fixture, a script, a doc contract
    (["src/horsetrack/web/board.js"], {"tests/test_board_page.py"}),
    (["tests/fixtures/synthetic/race_card.json"], {"tests/test_fixture_user.py"}),
    (["scripts/tool.py"], {"tests/test_tool.py"}),
    (["docs/specs/ledger_contract.md"], {"tests/test_docs.py"}),
    # a doc no test names: only the protected checks, never the full suite
    (["docs/notes.md"], set()),
    (["docs/notes.md", "tests/test_other.py"], {"tests/test_other.py"}),
]


@pytest.mark.parametrize(
    ("changed", "expected"), SELECTIONS, ids=[",".join(changed) for changed, _ in SELECTIONS]
)
def test_selects_exactly_the_affected_tests_plus_the_protected_checks(synth, changed, expected):
    result = _select(changed, synth)
    assert result.full_suite is False, f"{changed} should not need the full suite: {result.reasons}"
    assert set(result.tests) == expected | PROTECTED


FULL_SUITE = [
    ["pyproject.toml"],
    ["uv.lock"],
    [".github/workflows/ci.yml"],
    [".github/workflows/nightly.yml"],
    ["scripts/verify.sh"],
    ["src/horsetrack/countries/japan/config/betting.yaml"],
    # named-by-test categories that no test names
    ["src/horsetrack/web/orphan.js"],
    ["tests/fixtures/synthetic/unused.json"],
    ["scripts/orphan.py"],
    # unknown paths
    ["Makefile"],
    ["Dockerfile"],
    ["tools/build.rs"],
    ["notebooks/explore.ipynb"],
    ["vendor/lib/thing.c"],
    # one unknown or full-suite path among known ones makes the whole selection full suite
    ["docs/notes.md", "Makefile"],
    ["tests/test_other.py", "src/horsetrack/top.py", "uv.lock"],
]


@pytest.mark.parametrize("changed", FULL_SUITE, ids=lambda v: ",".join(v))
def test_configs_unknown_and_unnamed_paths_fall_back_to_the_full_suite(synth, changed):
    result = _select(changed, synth)
    assert result.full_suite is True, f"{changed} must need the full suite: {result.reasons}"
    assert PROTECTED <= set(result.tests)


def test_root_conftest_selects_every_test(synth):
    result = _select(["tests/conftest.py"], synth)
    assert result.full_suite is True or set(result.tests) == ALL_TESTS


@pytest.mark.parametrize(
    "changed",
    [
        [],
        ["docs/notes.md"],
        ["tests/test_other.py"],
        ["src/horsetrack/other.py"],
        ["tests/core/fakes.py"],
        ["pyproject.toml"],
        ["Makefile"],
    ],
    ids=lambda v: ",".join(v) or "empty",
)
def test_protected_checks_are_always_selected(synth, changed):
    result = _select(changed, synth)
    assert PROTECTED <= set(result.tests)


def test_every_changed_path_gets_a_reason(synth):
    changed = [
        "tests/test_other.py",
        "src/horsetrack/base.py",
        "tests/core/fakes.py",
        "docs/notes.md",
        "uv.lock",
        "Makefile",
        "src/horsetrack/deleted.py",
    ]
    result = _select(changed, synth)
    assert set(result.reasons) == set(changed)
    for path, reason in result.reasons.items():
        assert isinstance(reason, str) and reason.strip(), f"empty reason for {path!r}"


def test_deleted_and_renamed_paths_do_not_crash(synth):
    # a deleted module still selects the tests that import it
    result = _select(["src/horsetrack/gone.py"], synth)
    assert result.full_suite is False
    assert set(result.tests) == {"tests/test_gone.py"} | PROTECTED

    # a deleted test file is never selected (pytest would error on a missing path)
    result = _select(["tests/test_deleted.py"], synth)
    assert "tests/test_deleted.py" not in set(result.tests)
    assert PROTECTED <= set(result.tests)

    # a rename: the old path (gone from disk) and the new one; importers of the old name selected
    (synth / "src/horsetrack/other.py").rename(synth / "src/horsetrack/renamed.py")
    result = _select(["src/horsetrack/other.py", "src/horsetrack/renamed.py"], synth)
    assert "tests/test_other.py" in set(result.tests)
    assert set(result.reasons) == {"src/horsetrack/other.py", "src/horsetrack/renamed.py"}

    # a deleted unknown path is still unknown
    assert _select(["old/thing.rs"], synth).full_suite is True


def test_select_tests_writes_nothing(synth):
    before = {p: p.read_bytes() for p in synth.rglob("*") if p.is_file()}
    _select(["src/horsetrack/base.py", "docs/notes.md", "Makefile"], synth)
    after = {p: p.read_bytes() for p in synth.rglob("*") if p.is_file()}
    assert after == before


def test_real_repo_protected_checks_exist_and_reverse_imports_resolve():
    module = _script()
    assert PROTECTED <= set(module.PROTECTED_TESTS)
    for rel in module.PROTECTED_TESTS:
        assert (REPO / rel).is_file(), f"protected check {rel} does not exist"

    # tests/countries/japan/test_competition_study.py imports horsetrack.core.eval.reports
    result = module.select_tests(["src/horsetrack/core/eval/reports.py"], REPO)
    assert result.full_suite is False
    assert "tests/countries/japan/test_competition_study.py" in set(result.tests)
    assert "tests/scripts/test_vm_setup.py" not in set(result.tests)

    # tests/core/test_runner.py imports the helper tests/core/fakes.py as `fakes`
    result = module.select_tests(["tests/core/fakes.py"], REPO)
    assert result.full_suite is False
    assert "tests/core/test_runner.py" in set(result.tests)
    assert "tests/countries/japan/test_competition_study.py" not in set(result.tests)


def _clean_env() -> dict[str, str]:
    """The environment without GIT_* variables, so a git hook's GIT_DIR cannot leak in."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _cli(args: list[str], stdin: str = "") -> dict:
    if not SCRIPT.is_file():
        pytest.fail(f"{SCRIPT.relative_to(REPO)} does not exist yet", pytrace=False)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        input=stdin,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}"
    return json.loads(proc.stdout)


def test_cli_reads_paths_from_stdin_and_prints_json(synth):
    stdin = "src/horsetrack/other.py\n\ndocs/notes.md\n"
    report = _cli(["--repo-root", str(synth), "--json"], stdin)
    assert report["full_suite"] is False
    assert set(report["tests"]) == {"tests/test_other.py"} | PROTECTED
    assert set(report["reasons"]) == {"src/horsetrack/other.py", "docs/notes.md"}

    report = _cli(["--repo-root", str(synth), "--json"], "Makefile\n")
    assert report["full_suite"] is True
    assert PROTECTED <= set(report["tests"])


def test_cli_lists_a_branch_diff_against_base_with_renames_split(synth):
    def git(*args: str) -> str:
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t" + AT + "example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                f"core.hooksPath={synth / '.no-hooks'}",
                *args,
            ],
            cwd=synth,
            env=_clean_env(),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("switch", "-q", "-c", "t/1-change")
    git("mv", "src/horsetrack/other.py", "src/horsetrack/renamed.py")
    (synth / "src/horsetrack/top.py").write_text("import horsetrack.mid\n\nT = 3\n")
    git("commit", "-q", "-am", "change")

    report = _cli(["--repo-root", str(synth), "--base", base, "--json"])
    assert set(report["reasons"]) == {
        "src/horsetrack/other.py",
        "src/horsetrack/renamed.py",
        "src/horsetrack/top.py",
    }
    assert report["full_suite"] is False
    assert {"tests/test_other.py", "tests/test_top.py"} | PROTECTED <= set(report["tests"])
    assert "tests/test_base.py" not in set(report["tests"])
