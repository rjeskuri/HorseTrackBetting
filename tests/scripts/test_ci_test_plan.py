"""scripts/ci_test_plan.py (ticket #859): CI's duration-balanced shard plan.

The required check runs the suite in SHARDS matrix jobs, and each job recomputes the plan for its
own index, so the plan must be a pure, deterministic function of the test files and the committed
manifest (`.test-durations.json`, written by scripts/durations_manifest.py). These tests use small
literal inputs and tmp_path trees; the real repository is read only for its file list and its
manifest, never collected.

Contract pinned here:

* Importable from its path as module `ci_test_plan` (scripts/ is not a package); standard library
  only, so it runs before any install (the command test runs it under `python -S`).
* `SHARDS == 4`, the shard count; ci.yml's shard matrix lists exactly the indices 0..SHARDS-1
  (tests/scripts/test_ci_parallel.py).
* `default_weight(manifest: Mapping[str, float]) -> float`: the weight of a test file the manifest
  does not list (a new file has no recorded cost). Conservative: for a non-empty manifest at least
  the median and at most the largest recorded value; for an empty manifest a positive number.
* `plan(files, manifest, shards=SHARDS, missing_weight=None) -> list[list[str]]`: exactly `shards`
  lists of repo-relative POSIX paths, list k being shard k. Every distinct path of `files` is in
  exactly one list and nothing else is (a manifest entry for a file not in `files`, e.g. a deleted
  test, is ignored). A file's weight is its manifest value, else `missing_weight` (when not None,
  0 included), else `default_weight(manifest)`. Greedy longest-processing-time: the files in
  descending weight, equal weights by path ascending; each goes to the shard with the least total
  weight so far, equal loads to the lowest index. Deterministic: the same files and manifest in any
  order, in any process, give identical lists. So the largest shard load is at most
  total/shards + the largest single weight, the largest and smallest loads differ by at most the
  largest weight, and with more shards than files the surplus shards are empty.
* `check_coverage(plan, inventory) -> list[str]`: the problems of a plan against the test files it
  must cover, empty when every inventory file is in exactly one shard and no shard holds anything
  else. Each problem names its file: missing from the plan, planned more than once (in two shards
  or twice in one), or planned but not in the inventory.
* `inventory(root: Path) -> list[str]`: the sorted, `root`-relative POSIX paths of the files under
  `root/tests`, at any depth, that pytest's default `python_files` matches (`test_*.py`,
  `*_test.py`).
* `parse_collection(text: str) -> dict[str, int]`: from `pytest --collect-only -q` output, the
  number of collected items per test file, a node id's file being the part before its first `::`.
  The node ids are the leading lines; parsing stops at the first blank line after them, so the
  warnings summary, errors and the `N tests collected` line never count.
* CLI `main(argv: list[str]) -> int`, also `python scripts/ci_test_plan.py ...`. `--root DIR`
  (default: the repository holding the script), `--manifest PATH` (default
  `<root>/.test-durations.json`) and `--shards N` (default SHARDS); the plan is
  `plan(inventory(root), manifest, N)`.
  - `--shard K` (0-based) prints shard K's files, one per line, and returns 0. K outside 0..N-1 or
    an empty shard returns non-zero and prints no file path: an empty list must never reach pytest,
    which would then run all of `testpaths`.
  - `--check PATH`, PATH holding `pytest --collect-only -q` output: returns 0 when the plan covers
    the collected files exactly, non-zero otherwise, naming each problem file in its output.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci_test_plan.py"
MODULE = "ci_test_plan"
MANIFEST = REPO / ".test-durations.json"


def _script():
    """The script loaded as a module (scripts/ is not a package)."""
    if not SCRIPT.is_file():
        pytest.fail(f"{SCRIPT.relative_to(REPO)} does not exist yet", pytrace=False)
    if MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(MODULE, SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[MODULE]
            raise
    return sys.modules[MODULE]


def _real_files() -> list[str]:
    """The repo's test files, globbed here independently of the script."""
    tests = REPO / "tests"
    found = {*tests.rglob("test_*.py"), *tests.rglob("*_test.py")}
    return sorted(p.relative_to(REPO).as_posix() for p in found if p.is_file())


def _real_manifest() -> dict[str, float]:
    return json.loads(MANIFEST.read_text())


def _lpt(weights: dict[str, float], shards: int) -> list[set[str]]:
    """The reference plan: longest first, ties by path; each to the lightest shard, ties lowest."""
    loads = [0.0] * shards
    out: list[set[str]] = [set() for _ in range(shards)]
    for path in sorted(weights, key=lambda p: (-weights[p], p)):
        k = min(range(shards), key=lambda i: (loads[i], i))
        out[k].add(path)
        loads[k] += weights[path]
    return out


def _sets(plan) -> list[set[str]]:
    return [set(shard) for shard in plan]


def _assert_exactly_once(plan, files) -> None:
    flat = [f for shard in plan for f in shard]
    twice = sorted(f for f, n in Counter(flat).items() if n > 1)
    assert not twice, f"planned more than once: {twice}"
    assert set(flat) == set(files), (
        f"missing {sorted(set(files) - set(flat))}, extra {sorted(set(flat) - set(files))}"
    )


def _loads(plan, weights: dict[str, float]) -> list[float]:
    return [sum(weights[f] for f in shard) for shard in plan]


def _random_case(seed: int):
    """Files with tied integer weights, some missing from the manifest, stale manifest entries."""
    rng = random.Random(seed)
    dirs = ["", "core/", "countries/japan/", "scripts/"]
    files = [f"tests/{rng.choice(dirs)}test_f{i:02d}.py" for i in range(rng.randint(1, 40))]
    manifest = {f: rng.randint(0, 30) for f in files if rng.random() < 0.8}
    manifest.update({f"tests/gone/test_old{i}.py": rng.randint(0, 30) for i in range(3)})
    return files, manifest, rng.randint(0, 30), rng.randint(1, 6)


A, B, C, D, M = (f"tests/test_{x}.py" for x in "abcdm")


# ---------- every file in exactly one shard ----------


@pytest.mark.parametrize(
    "files, manifest, shards, expected",
    [
        ([A, A, B], {A: 1, B: 1}, 2, [{A}, {B}]),  # a duplicated input path is planned once
        ([A], {A: 1, "tests/gone/test_old.py": 50}, 2, [{A}, set()]),  # stale entry ignored
        ([A, B, C], {A: 3, B: 2, C: 1}, 5, [{A}, {B}, {C}, set(), set()]),  # surplus shards
        ([C, A, B], {A: 3, B: 2, C: 1}, 1, [{A, B, C}]),
        ([], {A: 1}, 4, [set(), set(), set(), set()]),
    ],
    ids=["duplicate-input", "stale-manifest", "more-shards-than-files", "one-shard", "no-files"],
)
def test_plan_assigns_every_file_to_exactly_one_shard(files, manifest, shards, expected):
    got = _script().plan(files, manifest, shards=shards)
    assert len(got) == shards, f"{len(got)} shards for shards={shards}: {got}"
    _assert_exactly_once(got, set(files))
    assert _sets(got) == expected


# ---------- the greedy longest-first assignment ----------

E, F, N = "tests/test_e.py", "tests/test_f.py", "tests/test_n.py"
X, Y, Z = "tests/test_x.py", "tests/test_y.py", "tests/test_z.py"


@pytest.mark.parametrize(
    "weights, shards, expected",
    [
        # equal weights: path order, each to the lowest-index lightest shard
        ({D: 1, B: 1, A: 1, C: 1}, 2, [{A, C}, {B, D}]),
        ({A: 2, B: 2, C: 2, D: 1, E: 1, F: 1}, 3, [{A, D}, {B, E}, {C, F}]),
        # the heaviest file sorts last by path but is placed first
        ({Z: 10, Y: 1, X: 1}, 2, [{Z}, {X, Y}]),
        ({A: 30, B: 20, C: 10, D: 5}, 2, [{A, D}, {B, C}]),
        ({A: 1, B: 2, C: 3, D: 40}, 2, [{D}, {A, B, C}]),
        ({A: 7, B: 6, C: 5, D: 4, M: 3, N: 3}, 3, [{A, N}, {B, M}, {C, D}]),
    ],
    ids=["ties-by-path", "ties-three-shards", "heavy-last-path", "balanced", "one-heavy", "lpt"],
)
def test_plan_is_greedy_longest_first_with_stable_ties(weights, shards, expected):
    assert _lpt(weights, shards) == expected, "the reference disagrees with the hand-derived plan"
    got = _script().plan(list(weights), weights, shards=shards)
    _assert_exactly_once(got, weights)
    assert _sets(got) == expected


@pytest.mark.parametrize("seed", range(12))
def test_plan_matches_the_reference_assignment_on_random_inputs(seed):
    files, manifest, missing, shards = _random_case(seed)
    weights = {f: manifest.get(f, missing) for f in files}
    got = _script().plan(files, manifest, shards=shards, missing_weight=missing)
    assert len(got) == shards
    _assert_exactly_once(got, files)  # stale manifest entries never planned
    assert _sets(got) == _lpt(weights, shards)


# ---------- files missing from the manifest ----------


@pytest.mark.parametrize(
    "missing_weight, expected",
    [
        (0, [{A, M}, {B, C}]),  # 0 is a weight, not "no weight"
        (6, [{M, C}, {A, B}]),
        (100, [{M}, {A, B, C}]),
    ],
)
def test_missing_file_gets_the_given_weight(missing_weight, expected):
    manifest = {A: 5, B: 4, C: 3}
    got = _script().plan([A, B, C, M], manifest, shards=2, missing_weight=missing_weight)
    _assert_exactly_once(got, {A, B, C, M})
    assert _sets(got) == expected


@pytest.mark.parametrize("seed", range(6))
def test_missing_file_defaults_to_the_manifest_default_weight(seed):
    module = _script()
    files, manifest, _, shards = _random_case(seed)
    files.append("tests/test_brand_new.py")  # at least one file the manifest lacks
    default = module.default_weight(manifest)
    got = module.plan(files, manifest, shards=shards)
    _assert_exactly_once(got, files)
    assert got == module.plan(files, manifest, shards=shards, missing_weight=default)
    weights = {f: manifest.get(f, default) for f in files}
    assert _sets(got) == _lpt(weights, shards)


@pytest.mark.parametrize(
    "manifest",
    [
        {A: 1, B: 2, C: 3, D: 100},
        {A: 1000, B: 2000, C: 3000},
        {A: 0.25},
        {A: 0.049, B: 0.148, C: 2.141, D: 618.337, M: 411.899},
        "real",
    ],
    ids=["skewed", "large", "single", "mixed", "real-manifest"],
)
def test_default_weight_is_conservative(manifest):
    if manifest == "real":
        manifest = _real_manifest()
    got = _script().default_weight(manifest)
    values = list(manifest.values())
    assert isinstance(got, (int, float)) and not isinstance(got, bool), got
    assert statistics.median(values) <= got <= max(values), (
        f"default weight {got} is outside [median {statistics.median(values)}, max {max(values)}]"
    )


def test_default_weight_of_an_empty_manifest_is_positive():
    got = _script().default_weight({})
    assert isinstance(got, (int, float)) and not isinstance(got, bool), got
    assert 0 < got < float("inf"), got


# ---------- deterministic ----------


@pytest.mark.parametrize("seed", range(4))
def test_plan_is_deterministic_for_any_input_order(seed):
    module = _script()
    if seed == 0:
        files, manifest, shards = _real_files(), _real_manifest(), module.SHARDS
    else:
        files, manifest, _, shards = _random_case(seed)
    first = [list(s) for s in module.plan(files, manifest, shards=shards)]
    rng = random.Random(seed)
    for _ in range(3):
        shuffled = files[:]
        rng.shuffle(shuffled)
        keys = list(manifest)
        rng.shuffle(keys)
        again = module.plan(shuffled, {k: manifest[k] for k in keys}, shards=shards)
        assert [list(s) for s in again] == first, "another input order changed the plan"


# ---------- shard loads within the greedy bound ----------


@pytest.mark.parametrize("seed", range(10))
def test_shard_loads_stay_within_the_greedy_bound(seed):
    module = _script()
    rng = random.Random(1000 + seed)
    if seed == 0:
        files, manifest, shards = _real_files(), _real_manifest(), module.SHARDS
        missing = module.default_weight(manifest)
    else:
        files = [f"tests/test_w{i:03d}.py" for i in range(rng.randint(2, 300))]
        manifest = {f: round(rng.expovariate(1 / 20), 3) for f in files if rng.random() < 0.9}
        shards = rng.randint(2, 8)
        missing = round(rng.uniform(0.5, 60), 3)
    weights = {f: manifest.get(f, missing) for f in files}
    got = module.plan(files, manifest, shards=shards, missing_weight=missing)
    _assert_exactly_once(got, files)
    loads = _loads(got, weights)
    total, heaviest = sum(weights.values()), max(weights.values())
    assert max(loads) <= total / shards + heaviest + 1e-6, (loads, total, heaviest)
    assert max(loads) - min(loads) <= heaviest + 1e-6, (loads, heaviest)


# ---------- coverage check ----------

ALPHA, BETA, GAMMA, DELTA = (
    "tests/test_alpha.py",
    "tests/test_beta.py",
    "tests/sub/test_gamma.py",
    "tests/test_delta.py",
)


@pytest.mark.parametrize(
    "plan, inventory, bad",
    [
        ([[ALPHA, GAMMA], [BETA]], [ALPHA, BETA, GAMMA], set()),
        ([[ALPHA], [BETA]], [ALPHA, BETA, GAMMA], {GAMMA}),  # missing
        ([[ALPHA, BETA], [BETA, GAMMA]], [ALPHA, BETA, GAMMA], {BETA}),  # in two shards
        ([[ALPHA, ALPHA], [BETA, GAMMA]], [ALPHA, BETA, GAMMA], {ALPHA}),  # twice in one
        ([[ALPHA, DELTA], [BETA, GAMMA]], [ALPHA, BETA, GAMMA], {DELTA}),  # extra
        ([[ALPHA, ALPHA, DELTA], [BETA]], [ALPHA, BETA, GAMMA], {ALPHA, DELTA, GAMMA}),
        ([[], []], [], set()),
    ],
    ids=["exact", "missing", "two-shards", "twice-in-one", "extra", "all-three", "empty"],
)
def test_check_coverage_names_missing_duplicate_and_extra_files(plan, inventory, bad):
    problems = _script().check_coverage(plan, inventory)
    assert isinstance(problems, list) and all(isinstance(p, str) for p in problems), problems
    if not bad:
        assert problems == []
        return
    named = {f for f in (ALPHA, BETA, GAMMA, DELTA) if any(f in p for p in problems)}
    assert named == bad, f"problems {problems} name {sorted(named)}, expected {sorted(bad)}"


# ---------- inventory and collection ----------


def test_inventory_lists_pytest_default_test_files_under_tests(tmp_path):
    wanted = [
        "tests/test_a.py",
        "tests/sub/test_b.py",
        "tests/sub/deep/c_test.py",
        "tests/fixtures/synthetic/test_like_fixture.py",
    ]
    others = [
        "tests/conftest.py",
        "tests/sub/conftest.py",
        "tests/sub/helpers.py",
        "tests/sub/__init__.py",
        "tests/testing_utils.py",
        "tests/test_notes.txt",
        "tests/sub/test_data.json",
        "tests/fixtures/synthetic/exacta_spec.py",
        "src/pkg/test_in_src.py",
        "scripts/test_script.py",
        "test_top_level.py",
    ]
    for rel in wanted + others:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("def test_x():\n    pass\n")
    assert _script().inventory(tmp_path) == sorted(wanted)


COLLECT_WITH_WARNINGS = """\
tests/test_one.py::test_a
tests/test_one.py::test_p[a::b]
tests/test_one.py::test_p[1 2]
tests/test_one.py::TestK::test_m
tests/sub/test_two.py::test_b
tests/sub/test_two.py::TestOuter::TestInner::test_deep[x-1]

=============================== warnings summary ===============================
tests/sub/test_two.py:3
  /work/repo/tests/sub/test_two.py:3: UserWarning: collect-time warning
    warnings.warn("collect-time warning")

tests/test_one.py::test_a
  /work/repo/tests/test_one.py:9: DeprecationWarning: old

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
6 tests collected in 0.02s
"""

COLLECT_PLAIN = """\
tests/core/test_pricing.py::test_takeout[0.2-1.5]
tests/core/test_pricing.py::test_takeout[0.25-2.0]
tests/test_smoke.py::test_imports
tests/countries/japan/test_board.py::test_render[a/b.c]

4 tests collected in 0.50s
"""


@pytest.mark.parametrize(
    "text, expected",
    [
        (COLLECT_WITH_WARNINGS, {"tests/test_one.py": 4, "tests/sub/test_two.py": 2}),
        (
            COLLECT_PLAIN,
            {
                "tests/core/test_pricing.py": 2,
                "tests/test_smoke.py": 1,
                "tests/countries/japan/test_board.py": 1,
            },
        ),
        (
            "\n".join(f"tests/test_big.py::test_{i}" for i in range(7)) + "\n\n7 tests in 0.1s\n",
            {"tests/test_big.py": 7},
        ),
        ("no tests collected in 0.01s\n", {}),
    ],
    ids=["warnings", "plain", "one-file", "none"],
)
def test_parse_collection_counts_items_per_file(text, expected):
    assert _script().parse_collection(text) == expected


def test_real_inventory_plans_into_four_non_empty_covering_shards():
    module = _script()
    assert module.SHARDS == 4
    files = _real_files()
    assert module.inventory(REPO) == files
    manifest = _real_manifest()
    got = module.plan(files, manifest)
    assert len(got) == 4
    assert all(got), f"an empty shard would make pytest run all of testpaths: {got}"
    _assert_exactly_once(got, files)
    assert module.check_coverage(got, files) == []
    default = module.default_weight(manifest)
    weights = {f: manifest.get(f, default) for f in files}
    loads = _loads(got, weights)
    assert max(loads) <= sum(weights.values()) / 4 + max(weights.values()) + 1e-6, loads


# ---------- CLI ----------

TREE = ["tests/test_a.py", "tests/test_b.py", "tests/sub/test_c.py", "tests/sub/d_test.py"]
TREE_MANIFEST = {
    "tests/test_a.py": 30,
    "tests/test_b.py": 20,
    "tests/sub/test_c.py": 10,
    "tests/sub/d_test.py": 5,
    "tests/gone/test_old.py": 99,
}
ALT_MANIFEST = {
    "tests/test_a.py": 1,
    "tests/test_b.py": 2,
    "tests/sub/test_c.py": 3,
    "tests/sub/d_test.py": 40,
}
TA, TB, TC, TD = TREE


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for rel in [*TREE, "tests/conftest.py", "tests/sub/helpers.py", "tests/sub/__init__.py"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("def test_x():\n    pass\n")
    (tmp_path / ".test-durations.json").write_text(json.dumps(TREE_MANIFEST))
    (tmp_path / "alt.json").write_text(json.dumps(ALT_MANIFEST))
    return tmp_path


def _main(capsys, argv: list[str]) -> tuple[int, list[str], str]:
    code = _script().main(argv)
    out, err = capsys.readouterr()
    return code, [line.strip() for line in out.splitlines() if line.strip()], out + err


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--shards", "2", "--shard", "0"], [TA, TD]),
        (["--shards", "2", "--shard", "1"], [TB, TC]),
        (["--shards", "3", "--shard", "2"], [TC, TD]),
        (["--shard", "0"], [TA]),  # default SHARDS = 4: one file each
        (["--shard", "3"], [TD]),
        (["--manifest", "{root}/alt.json", "--shards", "2", "--shard", "0"], [TD]),
        (["--manifest", "{root}/alt.json", "--shards", "2", "--shard", "1"], [TA, TB, TC]),
    ],
    ids=["2-0", "2-1", "3-2", "4-0", "4-3", "alt-2-0", "alt-2-1"],
)
def test_cli_prints_one_shards_files(tree, capsys, args, expected):
    argv = ["--root", str(tree), *[a.replace("{root}", str(tree)) for a in args]]
    code, lines, output = _main(capsys, argv)
    assert code == 0, output
    assert sorted(lines) == sorted(expected), output


@pytest.mark.parametrize(
    "args",
    [["--shards", "2", "--shard", "2"], ["--shards", "5", "--shard", "4"], ["--shard", "4"]],
    ids=["out-of-range", "empty-shard", "out-of-default-range"],
)
def test_cli_refuses_an_empty_or_unknown_shard(tree, capsys, args):
    code, lines, output = _main(capsys, ["--root", str(tree), *args])
    assert code != 0, f"shard {args} was accepted: {output!r}"
    printed = [line for line in lines if line.startswith("tests/")]
    assert not printed, f"a refused shard printed file paths pytest would run: {printed}"


@pytest.mark.parametrize(
    "collected, bad",
    [
        ([TA, TB, TC, TD], None),
        ([TA, TB, TC, TD, "tests/sub/test_e.py"], "tests/sub/test_e.py"),  # collected, unplanned
        ([TA, TB, TC], TD),  # planned, not collected
    ],
    ids=["exact", "unplanned-collected-file", "planned-uncollected-file"],
)
def test_cli_check_compares_the_plan_with_a_collection(tree, capsys, collected, bad):
    lines = [f"{f}::test_{i}" for f in collected for i in range(2)]
    text = "\n".join(lines) + f"\n\n{len(lines)} tests collected in 0.10s\n"
    (tree / "collection.txt").write_text(text)
    code, _lines, output = _main(
        capsys, ["--root", str(tree), "--check", str(tree / "collection.txt")]
    )
    if bad is None:
        assert code == 0, output
    else:
        assert code != 0, f"--check passed although {bad} is not covered exactly once"
        assert bad in output, f"--check did not name {bad}: {output!r}"


def test_cli_runs_as_a_command_and_plans_alike_in_every_process(tree):
    def run(args: list[str], seed: str = "0") -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-S", str(SCRIPT), *args],
            cwd=tree,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )

    done = run(["--root", str(tree), "--shards", "2", "--shard", "0"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(done.stdout.split()) == sorted([TA, TD]), done.stdout

    outputs = set()
    for seed in ("0", "1", "4242"):
        done = run(["--shard", "1"], seed)  # the real repository and its manifest
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stdout.split(), "shard 1 of the real repository is empty"
        outputs.add(done.stdout)
    assert len(outputs) == 1, "the plan changed with the process's hash seed"
