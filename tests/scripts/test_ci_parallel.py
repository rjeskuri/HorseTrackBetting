"""CI parallelism (tickets #600, #860, #858, #865, #859): the required check stays fast and whole.

The suite runs in parallel with pytest-xdist, the dependency is declared and locked, and every CI
job's timeout is at most 30 minutes (#600 set 20; the owner raised it to 30 in #697 while many PRs
are in flight). #860 measured the schedule on the 4-vCPU runner: `-n 4 --dist load` with
OMP/OpenBLAS/MKL threads at 1 ran in about 612 s against 1348 s unlimited, since 4 workers each
starting 4 OpenBLAS threads oversubscribe 4 vCPUs. The worker count stays a literal because GNU
`nproc` prints 1 once OMP_NUM_THREADS=1 is set. These tests read the config files and call the CI
scripts on small literal inputs; they never run the suite.

scripts/verify.sh stays the whole local suite plus lint: its pytest line keeps `-n 4 --dist load`,
BLAS threads at 1, the JUnit XML and the phase timings.

Ticket #859 runs CI's suite in duration-balanced shards behind one aggregate check. In
.github/workflows/ci.yml:

* jobs `lint` (`ruff check` and `ruff format --check`), `plan`, `shards` and `verify`, each with an
  integer `timeout-minutes` of at most 30 (as every other job);
* `plan` lists the suite with `pytest --collect-only -q`, checks that the shard plan covers it
  exactly with `scripts/ci_test_plan.py --check`, and exposes the collected total as a job output;
* `shards` is a matrix over exactly the indices 0..ci_test_plan.SHARDS-1 (one list-valued matrix
  key). Its run blocks (not a script behind them, so these checks can read them) run
  `scripts/ci_test_plan.py --shard <its matrix index>` and pytest on those files, never
  scripts/verify.sh. What #858 and #860 pinned for the job that ran verify.sh holds for this
  pytest process: Python and Node pinned before its step, HORSETRACK_REQUIRE_NODE=1 and
  OMP/OPENBLAS/MKL threads at 1 in its environment, `-n 4 --dist load`, a JUnit XML and the phase
  timings written and uploaded by a later `actions/upload-artifact` step with `if: always()`,
  whose artifact name carries the matrix index and ends in `shard-<index>`;
* `verify` is the aggregate: the job id branch protection and `harness-pr land` require, with no
  other `name:` and no matrix; `if: always()`; `needs` lint, plan and shards, never the
  informational `select`; it downloads the shards' artifacts (`actions/download-artifact`) and
  runs `scripts/ci_aggregate.py --needs <toJSON(needs)> --shards <SHARDS> --total <the plan job's
  collected-total output> --results <the artifacts>`;
* none of lint, plan, shards and verify has an `if:` on the event, so the whole suite still runs on
  push to main and nightly; nothing in them deselects `slow`.

`scripts/ci_aggregate.py`, importable from its path as module `ci_aggregate`, standard library only:

* `junit_counts(path) -> dict[str, int]`: from one shard's JUnit XML (one or more testsuites),
  `collected` (testcase elements), `failed` (with a `<failure>`), `errors` (with an `<error>`),
  `skipped` (with a `<skipped>`, xfail included) and `passed` (none of those children).
* `decide(needs, counts, shards, total) -> list[str]`: why the aggregate is red, empty when green.
  `needs` is shaped like GitHub's `toJSON(needs)` (`{"lint": {"result": "success", "outputs":
  {...}}, ...}`); `counts` maps shard index to its `junit_counts`. Green only when `lint`, `plan`
  and `shards` are all in `needs` and every entry of `needs` has result `success` (`failure`,
  `cancelled`, `skipped` or no result are red); every shard 0..shards-1 has counts; no shard
  failed or errored; and the shards' `collected` sum to `total`, which is positive. A reason about
  a job names it.
* `main(argv) -> int`: `--needs JSON --shards N --total N --results DIR`, DIR holding one
  subdirectory per shard artifact, named ending in `shard-<index>`, each with its `junit.xml`; 0
  when `decide` is empty, non-zero otherwise. A missing artifact is a missing shard.

GitHub expressions `${{ ... }}` are read as one shell word (spaces dropped) wherever these tests
parse a run block or an env value.
"""

import fnmatch
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
MAX_TIMEOUT_MINUTES = 30
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.DOTALL)
_GH_EXPR = re.compile(r"\$\{\{\s*(.*?)\s*\}\}", re.DOTALL)

WORKFLOWS = ROOT / ".github" / "workflows"
CI = WORKFLOWS / "ci.yml"
VERIFY_SCRIPT = "scripts/verify.sh"
PLANNER = ROOT / "scripts" / "ci_test_plan.py"
AGGREGATE = ROOT / "scripts" / "ci_aggregate.py"
SHARD_JOB = "shards"
REQUIRED_JOBS = ("lint", "plan", SHARD_JOB, "verify")
SOURCES = ("verify.sh", SHARD_JOB)  # where the suite's pytest runs: locally, and in CI's shards
COLLECT_FLAGS = {"--collect-only", "--co"}


def _load(path: Path, module: str):
    """A script loaded as a module (scripts/ is not a package)."""
    if not path.is_file():
        pytest.fail(f"{path.relative_to(ROOT)} does not exist yet", pytrace=False)
    if module not in sys.modules:
        spec = importlib.util.spec_from_file_location(module, path)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[module] = loaded
        try:
            spec.loader.exec_module(loaded)
        except BaseException:
            del sys.modules[module]
            raise
    return sys.modules[module]


def _planner():
    return _load(PLANNER, "ci_test_plan")


def _aggregate():
    return _load(AGGREGATE, "ci_aggregate")


def _pytest_commands() -> list[list[str]]:
    """Each non-comment line of verify.sh that runs pytest, as shell tokens."""
    commands = []
    for line in (ROOT / VERIFY_SCRIPT).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = shlex.split(stripped, comments=True)
        if "pytest" in tokens:
            commands.append(tokens)
    return commands


def _worker_count(tokens: list[str]) -> str | None:
    """The value given to -n / --numprocesses in `tokens`, or None when absent."""
    for i, token in enumerate(tokens):
        if token in ("-n", "--numprocesses"):
            return tokens[i + 1] if i + 1 < len(tokens) else ""
        if token.startswith("--numprocesses="):
            return token.split("=", 1)[1]
        if re.fullmatch(r"-n.+", token):
            return token[2:]
    return None


def _dist_mode(tokens: list[str]) -> str | None:
    """The value given to --dist in `tokens`, or None when absent."""
    for i, token in enumerate(tokens):
        if token == "--dist":
            return tokens[i + 1] if i + 1 < len(tokens) else ""
        if token.startswith("--dist="):
            return token.split("=", 1)[1]
    return None


def _gh(text: str) -> str:
    """`${{ matrix.shard }}` -> `GH{matrix.shard}`: one shell word, as the runner substitutes it."""
    return _GH_EXPR.sub(lambda m: "GH{" + re.sub(r"\s+", "", m[1]) + "}", text)


def _simple_commands(line: str) -> list[list[str]]:
    """The simple commands of one shell line, split at ; && || | and with comments dropped."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    commands: list[list[str]] = [[]]
    for token in lexer:
        if token and set(token) <= set(";&|"):
            commands.append([])
        else:
            commands[-1].append(token)
    return [c for c in commands if c]


def _pytest_environments(
    script: str, inherited: dict[str, str] | None = None
) -> list[tuple[list[str], dict[str, str]]]:
    """For each pytest command in `script`: its tokens and the variables its process gets.

    Walks the script top to bottom, so a variable exported only after the pytest line does not
    count. `inherited` is the environment the script starts with (a workflow step's env).
    `export NAME=value`, `NAME=value` then `export NAME`, `unset NAME`, inline prefixes
    (`NAME=value uv run pytest`) and `env NAME=value ...` are understood; a bare assignment that is
    never exported does not reach the child.
    """
    shell: dict[str, str] = dict(inherited or {})
    exported: dict[str, str] = dict(inherited or {})
    found = []
    for line in script.splitlines():
        for tokens in _simple_commands(line):
            if tokens[0] == "export":
                for arg in tokens[1:]:
                    match = _ASSIGNMENT.fullmatch(arg)
                    if match:
                        shell[match[1]] = exported[match[1]] = match[2]
                    elif arg in shell:
                        exported[arg] = shell[arg]
                continue
            if tokens[0] == "unset":
                for arg in tokens[1:]:
                    shell.pop(arg, None)
                    exported.pop(arg, None)
                continue
            prefix: dict[str, str] = {}
            rest = tokens
            while rest and (match := _ASSIGNMENT.fullmatch(rest[0])):
                prefix[match[1]] = match[2]
                rest = rest[1:]
            if not rest:
                for name, value in prefix.items():
                    shell[name] = value
                    if name in exported:
                        exported[name] = value
                continue
            if "pytest" not in rest:
                continue
            env = {**exported, **prefix}
            if "env" in rest:
                for arg in rest[rest.index("env") + 1 :]:
                    match = _ASSIGNMENT.fullmatch(arg)
                    if not match:
                        break
                    env[match[1]] = match[2]
            found.append((tokens, env))
    return found


def _name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _workflow() -> dict:
    return yaml.safe_load(CI.read_text())


def _job(name: str) -> dict:
    jobs = _workflow().get("jobs") or {}
    assert name in jobs, f"ci.yml has no `{name}` job (jobs: {sorted(jobs)})"
    return jobs[name]


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs or [])


def _uses(step: dict, action: str) -> bool:
    return str(step.get("uses", "")).split("@", 1)[0] == action


def _run_text(job: dict) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []) or [])


def _step_script(step: dict) -> str:
    """A step's run block, expressions as single words and backslash continuations joined."""
    return _gh(str(step.get("run") or "")).replace("\\\n", " ")


def _commands(step: dict) -> list[list[str]]:
    return [c for line in _step_script(step).splitlines() for c in _simple_commands(line)]


def _env(*scopes) -> dict[str, str]:
    env: dict[str, str] = {}
    for scope in scopes:
        if isinstance(scope, dict):
            env.update({str(k): _gh(str(v)) for k, v in scope.items()})
    return env


def _step_env(job: dict, step: dict) -> dict[str, str]:
    return _env(_workflow().get("env"), job.get("env"), step.get("env"))


def _resolve(value: str, env: dict[str, str]) -> str:
    """`$NAME` / `${NAME}` in `value` replaced by the step env's value."""
    return re.sub(r"\$\{?([A-Za-z_]\w*)\}?", lambda m: env.get(m[1], m[0]), value)


def _option_values(tokens: list[str], names: tuple[str, ...]) -> list[str]:
    values = []
    for i, token in enumerate(tokens):
        for name in names:
            if token == name and i + 1 < len(tokens):
                values.append(tokens[i + 1])
            elif token.startswith(name + "="):
                values.append(token.split("=", 1)[1])
    return values


def _calls(tokens: list[str], script: str) -> bool:
    return any(t == script or t.endswith("/" + script) for t in tokens)


def _shard_runs() -> list[tuple[int, list[str], dict[str, str]]]:
    """(step index, tokens, process env) of each pytest run of the shard job that runs tests."""
    job = _job(SHARD_JOB)
    runs = []
    for index, step in enumerate(job.get("steps") or []):
        for tokens, env in _pytest_environments(_step_script(step), _step_env(job, step)):
            if not COLLECT_FLAGS & set(tokens):
                runs.append((index, tokens, env))
    assert runs, f"no run block of the `{SHARD_JOB}` job runs pytest"
    return runs


def _suite_runs(source: str) -> list[tuple[list[str], dict[str, str]]]:
    """The suite's pytest runs and their env: verify.sh's lines, or the shard job's run blocks."""
    if source == "verify.sh":
        runs = _pytest_environments((ROOT / VERIFY_SCRIPT).read_text())
        assert runs, f"{VERIFY_SCRIPT} has no line that runs pytest"
        return runs
    return [(tokens, env) for _, tokens, env in _shard_runs()]


def _with_addopts(tokens: list[str], env: dict[str, str]) -> list[str]:
    return tokens + shlex.split(env.get("PYTEST_ADDOPTS", ""))


def _shard_suite_index() -> int:
    return min(index for index, _, _ in _shard_runs())


def _matrix(job: dict) -> tuple[str, list]:
    """The shard matrix's one list-valued key and its values."""
    matrix = (job.get("strategy") or {}).get("matrix")
    assert isinstance(matrix, dict), f"the `{SHARD_JOB}` job has no strategy.matrix: {matrix!r}"
    keys = [k for k, v in matrix.items() if k not in ("include", "exclude") and isinstance(v, list)]
    assert len(keys) == 1, f"the shard matrix must have one list of shard indices, got {matrix}"
    return keys[0], matrix[keys[0]]


# ---------- #600 / #860: xdist, its lock entry, the worker count and threads ----------


def test_verify_sh_runs_pytest_with_xdist_workers():
    commands = _pytest_commands()
    assert commands, "scripts/verify.sh has no line that runs pytest"
    for tokens in commands:
        workers = _worker_count(tokens)
        line = " ".join(tokens)
        assert workers is not None, f"pytest line has no xdist worker count (-n N): {line!r}"
        assert workers in ("auto", "logical") or (workers.isdigit() and int(workers) >= 1), (
            f"xdist worker count must be a positive integer, 'auto' or 'logical', got {workers!r}"
            f" in {line!r}"
        )


def test_dev_dependency_group_lists_pytest_xdist():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = data["dependency-groups"]["dev"]
    names = [_name(r) for r in dev if isinstance(r, str)]
    assert "pytest-xdist" in names, f"pytest-xdist is missing from [dependency-groups] dev: {dev}"


def test_every_ci_job_timeout_is_at_most_30_minutes():
    jobs = _workflow().get("jobs") or {}
    missing = [name for name in REQUIRED_JOBS if name not in jobs]
    assert not missing, f"ci.yml lacks the jobs {missing} (jobs: {sorted(jobs)})"
    for name, job in jobs.items():
        assert "timeout-minutes" in job, f"the {name} job has no timeout-minutes"
        timeout = job["timeout-minutes"]
        assert isinstance(timeout, int) and not isinstance(timeout, bool), (
            f"{name}: timeout-minutes must be a plain number, got {timeout!r}"
        )
        assert 0 < timeout <= MAX_TIMEOUT_MINUTES, (
            f"{name} job timeout-minutes is {timeout}, must be at most {MAX_TIMEOUT_MINUTES}"
        )


def test_uv_lock_has_a_pytest_xdist_package_entry():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    names = [p.get("name", "").lower().replace("_", "-") for p in lock.get("package", [])]
    assert "pytest-xdist" in names, (
        "uv.lock has no pytest-xdist package entry, so `uv sync --locked` would not install it"
    )
    project_name = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    project = next(
        p
        for p in lock["package"]
        if p["name"].lower().replace("_", "-") == project_name.lower().replace("_", "-")
    )
    locked_dev = [d["name"].lower().replace("_", "-") for d in project["dev-dependencies"]["dev"]]
    assert "pytest-xdist" in locked_dev, (
        f"uv.lock's dev group for the project does not list pytest-xdist: {locked_dev}"
    )


@pytest.mark.parametrize("source", SOURCES)
def test_suite_pytest_runs_on_exactly_four_workers_with_load_distribution(source):
    for tokens, env in _suite_runs(source):
        tokens = _with_addopts(tokens, env)
        line = " ".join(tokens)
        workers = _worker_count(tokens)
        assert workers == "4", (
            "#860 measured -n 4 on the 4-vCPU runner; the worker count must be the literal 4"
            " (not auto, logical or $(nproc), which prints 1 under OMP_NUM_THREADS=1),"
            f" got {workers!r} in {line!r} ({source})"
        )
        dist = _dist_mode(tokens)
        assert dist == "load", (
            "#860 chose --dist load; it must be explicit on the pytest line, got"
            f" {'no --dist' if dist is None else repr(dist)} in {line!r} ({source})"
        )


@pytest.mark.parametrize("source", SOURCES)
def test_suite_pytest_limits_blas_and_openmp_threads_to_one(source):
    for tokens, env in _suite_runs(source):
        for name in THREAD_VARS:
            assert env.get(name) == "1", (
                f"{name} must be 1 for the pytest run (exported before it, set inline or in the"
                f" step's env), got {'unset' if name not in env else repr(env[name])} for"
                f" {' '.join(tokens)!r} ({source})"
            )


# ---------- #858: pinned toolchain, require-node flag, timing artifact (now per shard) ----------

FLAG = "HORSETRACK_REQUIRE_NODE"
PYTHON_VERSION = re.compile(r"3\.(\d+)(\.\d+)?")
NODE_VERSION = re.compile(r"(\d+)(\.(x|\d+)){0,2}")


def _scope_values(name: str, job: dict, step: dict) -> list[str]:
    """`name` as set in the workflow env, the job env and the step's env."""
    scopes = [_workflow().get("env"), job.get("env"), step.get("env")]
    return [str(scope[name]) for scope in scopes if isinstance(scope, dict) and name in scope]


def _covers(entry: str, path: str) -> bool:
    """Whether an upload-artifact `path` line `entry` (file, directory or glob) uploads `path`."""
    entry = entry.strip()
    if not entry or entry.startswith("!"):
        return False
    entry = entry.removeprefix("./").rstrip("/")
    path = path.removeprefix("./")
    return path == entry or path.startswith(entry + "/") or fnmatch.fnmatch(path, entry)


def _output_paths(source: str) -> dict[str, str]:
    found: dict[str, list[str]] = {"junit": [], "phase timings": []}
    for tokens, env in _suite_runs(source):
        tokens = _with_addopts(tokens, env)
        found["junit"] += _option_values(tokens, ("--junitxml", "--junit-xml"))
        found["phase timings"] += _option_values(tokens, ("--phase-timings",))
    for what, values in found.items():
        assert values, (
            f"the suite's pytest run ({source}) writes no {what} file: no such option on its"
            " pytest line or in PYTEST_ADDOPTS"
        )
        assert len(values) == 1, f"more than one {what} path given ({source}): {values}"
        assert "$" not in values[0], f"{what} path must not need the shell, got {values[0]!r}"
    return {what: values[0] for what, values in found.items()}


def test_shard_job_pins_an_explicit_python_version_before_pytest():
    job = _job(SHARD_JOB)
    steps = job["steps"]
    suite = _shard_suite_index()
    pins = _scope_values("UV_PYTHON", job, steps[suite])
    for step in steps[:suite]:
        if _uses(step, "astral-sh/setup-uv") or _uses(step, "actions/setup-python"):
            version = (step.get("with") or {}).get("python-version")
            if version is not None:
                pins.append(str(version))
        for tokens in _commands(step):
            if "uv" in tokens and "sync" in tokens:
                pins += _option_values(tokens, ("--python",))
    assert pins, (
        "the shard job does not pin Python: give setup-uv or setup-python a python-version,"
        " set UV_PYTHON, or pass --python to uv sync, before the pytest step"
    )
    for pin in pins:
        match = PYTHON_VERSION.fullmatch(pin.strip())
        assert match, f"Python pin {pin!r} is not an explicit 3.x version"
        assert int(match.group(1)) >= 10, f"Python pin {pin!r} is below requires-python 3.10"


def test_shard_job_pins_an_explicit_node_major_before_pytest():
    steps = _job(SHARD_JOB)["steps"]
    suite = _shard_suite_index()
    nodes = [(i, s) for i, s in enumerate(steps) if _uses(s, "actions/setup-node")]
    assert nodes, "the shard job has no actions/setup-node step"
    for index, step in nodes:
        assert index < suite, "actions/setup-node must run before the shard's pytest step"
        version = (step.get("with") or {}).get("node-version")
        assert version is not None, "actions/setup-node has no node-version"
        match = NODE_VERSION.fullmatch(str(version).strip())
        assert match, f"node-version {version!r} is not an explicit major (e.g. 22 or 22.x)"
        assert int(match.group(1)) >= 18, f"node-version {version!r} is older than Node 18"


def test_shard_pytest_runs_with_the_require_node_flag():
    for _, tokens, env in _shard_runs():
        assert env.get(FLAG) == "1", (
            f"{FLAG} must be '1' for the shard's pytest run, got {env.get(FLAG)!r} for"
            f" {' '.join(tokens)!r}"
        )


@pytest.mark.parametrize("source", SOURCES)
def test_suite_run_writes_junit_and_phase_timings(source):
    paths = _output_paths(source)
    assert paths["junit"] != paths["phase timings"], f"one path for both outputs: {paths}"
    assert paths["junit"].endswith(".xml"), f"junit path should be an .xml file: {paths}"


def test_each_shard_uploads_its_timing_files_under_its_own_name_even_when_it_fails():
    job = _job(SHARD_JOB)
    key, _values = _matrix(job)
    index_ref = f"GH{{matrix.{key}}}"
    steps = job["steps"]
    suite = _shard_suite_index()
    paths = _output_paths(SHARD_JOB)
    uploads = [(i, s) for i, s in enumerate(steps) if _uses(s, "actions/upload-artifact")]
    assert uploads, "the shard job has no actions/upload-artifact step"
    good = []
    for index, step in uploads:
        given = step.get("with") or {}
        lines = _gh(str(given.get("path", ""))).splitlines()
        if (
            index > suite
            and "always()" in str(step.get("if", ""))
            and all(any(_covers(line, p) for line in lines) for p in paths.values())
        ):
            good.append(_gh(str(given.get("name", ""))))
    assert good, (
        "no actions/upload-artifact step after the shard's pytest step has `if: always()` and a"
        f" path covering {sorted(paths.values())}: {[s for _, s in uploads]}"
    )
    for name in good:
        assert index_ref in name, (
            f"artifact name {name!r} is the same for every shard; it must carry"
            f" ${{{{ matrix.{key} }}}}"
        )
        assert name.replace(index_ref, "2").endswith("shard-2"), (
            f"artifact name {name!r} must end in shard-<index>, the layout ci_aggregate.py reads"
        )


# ---------- #859: lint, plan, shards and the aggregate `verify` ----------


def test_lint_job_runs_ruff_check_and_format_check():
    commands = [c for step in _job("lint").get("steps") or [] for c in _commands(step)]
    words = [" ".join(c) for c in commands]
    assert any(re.search(r"\bruff check\b", w) for w in words), f"lint runs no ruff check: {words}"
    assert any(re.search(r"\bruff format\b.*--check", w) for w in words), (
        f"lint runs no ruff format --check: {words}"
    )


def test_shard_matrix_lists_one_job_per_planner_shard():
    key, values = _matrix(_job(SHARD_JOB))
    shards = _planner().SHARDS
    try:
        indices = [int(str(v)) for v in values]
    except ValueError:
        pytest.fail(f"matrix.{key} must list integer shard indices, got {values}")
    assert len(indices) == len(set(indices)), f"matrix.{key} repeats an index: {values}"
    assert sorted(indices) == list(range(shards)), (
        f"matrix.{key} is {values}; it must list exactly the planner's indices 0..{shards - 1}"
    )


def test_shard_job_runs_the_planner_for_its_own_matrix_index():
    job = _job(SHARD_JOB)
    key, _values = _matrix(job)
    index_ref = f"GH{{matrix.{key}}}"
    assert VERIFY_SCRIPT not in _run_text(job), (
        "a shard runs its own files; scripts/verify.sh would run lint and the whole suite"
    )
    shards = str(_planner().SHARDS)
    planned = []
    for step in job.get("steps") or []:
        env = _step_env(job, step)
        for tokens in _commands(step):
            if not _calls(tokens, "scripts/ci_test_plan.py"):
                continue
            for value in _option_values(tokens, ("--shards",)):
                assert _resolve(value, env) == shards, f"--shards {value} != SHARDS {shards}"
            if any(index_ref in _resolve(v, env) for v in _option_values(tokens, ("--shard",))):
                planned.append(tokens)
    assert planned, (
        f"no shard step runs scripts/ci_test_plan.py --shard ${{{{ matrix.{key} }}}}"
        " (directly or through the step's env)"
    )


def test_verify_is_the_always_run_aggregate_of_lint_plan_and_every_shard():
    verify = _job("verify")
    assert verify.get("name", "verify") == "verify", (
        f"the job's name {verify.get('name')!r} would rename the required `verify` check"
    )
    assert "strategy" not in verify, "a matrix would split the one required `verify` check"
    assert "always()" in str(verify.get("if", "")), (
        f"verify must run `if: always()` so a failed or cancelled shard fails it instead of"
        f" skipping it, got {verify.get('if')!r}"
    )
    needs = _needs(verify)
    for name in ("lint", "plan", SHARD_JOB):
        assert name in needs, f"verify does not need {name}: {needs}"
    steps = verify.get("steps") or []
    aggregate = [i for i, s in enumerate(steps) if "scripts/ci_aggregate.py" in str(s.get("run"))]
    assert aggregate, "no verify step runs scripts/ci_aggregate.py"
    downloads = [i for i, s in enumerate(steps) if _uses(s, "actions/download-artifact")]
    assert downloads and min(downloads) < aggregate[0], (
        "verify must download the shards' artifacts (actions/download-artifact) before the"
        " aggregate step"
    )


def test_verify_reconciles_the_shards_with_the_plan_jobs_collection():
    plan, verify = _job("plan"), _job("verify")
    commands = [c for step in plan.get("steps") or [] for c in _commands(step)]
    collect = [c for c in commands if "pytest" in c and COLLECT_FLAGS & set(c)]
    assert collect, "the plan job does not list the suite with pytest --collect-only"
    for tokens in collect:
        assert {"-q", "--quiet"} & set(tokens), (
            f"the collection must be -q, the format ci_test_plan.parse_collection reads: {tokens}"
        )
    checks = [
        c
        for c in commands
        if _calls(c, "scripts/ci_test_plan.py") and any(t.split("=")[0] == "--check" for t in c)
    ]
    assert checks, "the plan job does not check the plan's coverage (ci_test_plan.py --check)"

    outputs = set((plan.get("outputs") or {}).keys())
    assert outputs, "the plan job exposes no outputs (the collected total verify reconciles to)"
    shards = str(_planner().SHARDS)
    calls = []
    for step in verify.get("steps") or []:
        env = _step_env(verify, step)
        for tokens in _commands(step):
            if _calls(tokens, "scripts/ci_aggregate.py"):
                calls.append((tokens, env))
    assert calls, "no verify step runs scripts/ci_aggregate.py"
    for tokens, env in calls:
        values = {
            opt: [_resolve(v, env) for v in _option_values(tokens, (opt,))]
            for opt in ("--needs", "--shards", "--total", "--results")
        }
        assert any("GH{toJSON(needs)}" in v for v in values["--needs"]), (
            f"the aggregate's --needs is not toJSON(needs): {values['--needs']}"
        )
        assert values["--shards"] == [shards], f"--shards {values['--shards']} != {shards}"
        used = {
            m
            for v in values["--total"]
            for m in re.findall(r"GH\{needs\.plan\.outputs\.([A-Za-z_][\w-]*)\}", v)
        }
        assert used and used <= outputs, (
            f"--total {values['--total']} must be the plan job's collected output ({outputs}),"
            " not a number the shards report themselves"
        )
        assert values["--results"], "the aggregate is not given the downloaded artifacts"


# ---------- #865 (retargeted by #859): full runs on main and nightly, `slow`, selection ----------


def _triggers(workflow: dict) -> dict:
    """The `on:` block as a dict (YAML 1.1 reads the bare key `on` as True)."""
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {name: None for name in on}
    return on or {}


def _branches(trigger) -> list[str]:
    if not isinstance(trigger, dict):
        return []
    branches = trigger.get("branches", [])
    return [branches] if isinstance(branches, str) else list(branches or [])


def _assert_whole_suite_runs_on_every_event() -> None:
    for name in REQUIRED_JOBS:
        condition = str(_job(name).get("if", ""))
        assert "github.event" not in condition, (
            f"the {name} job is limited to some events ({condition!r}); the whole suite must run"
            " on pull requests, on push to main and nightly"
        )
    assert _shard_runs()
    assert "scripts/ci_aggregate.py" in _run_text(_job("verify"))


def test_full_suite_runs_on_push_to_main():
    assert "main" in _branches(_triggers(_workflow()).get("push")), "ci.yml has no push to main"
    _assert_whole_suite_runs_on_every_event()


def test_full_suite_runs_nightly_on_a_schedule():
    schedule = _triggers(_workflow()).get("schedule") or []
    crons = [entry.get("cron", "") for entry in schedule if isinstance(entry, dict)]
    assert [c for c in crons if isinstance(c, str) and len(c.split()) == 5], (
        f"ci.yml has no schedule cron: {schedule}"
    )
    _assert_whole_suite_runs_on_every_event()


def test_slow_marker_is_registered_and_never_deselects_the_required_check():
    pytest_opts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"][
        "ini_options"
    ]
    markers = {
        m.split(":", 1)[0].strip(): (m.split(":", 1)[1].strip() if ":" in m else "")
        for m in pytest_opts.get("markers", [])
    }
    assert "slow" in markers, f"the `slow` marker is not registered in pyproject.toml: {markers}"
    assert markers["slow"], "the `slow` marker has no description"

    addopts = pytest_opts.get("addopts", "")
    addopts = " ".join(addopts) if isinstance(addopts, list) else addopts
    assert "not slow" not in addopts, f"pytest addopts deselect slow tests: {addopts!r}"
    for tokens in _pytest_commands():
        line = " ".join(tokens)
        assert "not slow" not in line, f"verify.sh deselects slow tests: {line!r}"
    for name in REQUIRED_JOBS:
        assert "not slow" not in _run_text(_job(name)), f"the {name} job deselects slow tests"
    for _, tokens, env in _shard_runs():
        line = " ".join(_with_addopts(tokens, env))
        assert "not slow" not in line, f"a shard deselects slow tests: {line!r}"


def test_selection_report_runs_on_pull_requests_and_never_gates_verify():
    ci = _workflow()
    assert "pull_request" in _triggers(ci), "ci.yml no longer runs on pull_request"
    verify = _job("verify")
    assert "scripts/ci_aggregate.py" in _run_text(verify), "verify is not the aggregate"
    assert "always()" in str(verify.get("if", "")), f"verify's condition: {verify.get('if')!r}"
    for name in (SHARD_JOB, "verify"):
        assert "select_tests.py" not in _run_text(_job(name)), (
            f"the selection must not run inside the required {name} job"
        )

    reporters = [
        (fname.name, name)
        for fname in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
        for workflow in [yaml.safe_load(fname.read_text())]
        if "pull_request" in _triggers(workflow)
        for name, job in (workflow.get("jobs") or {}).items()
        if name not in REQUIRED_JOBS and "scripts/select_tests.py" in _run_text(job)
    ]
    assert reporters, "no job runs scripts/select_tests.py on pull requests"
    for fname, name in reporters:
        for gated in (SHARD_JOB, "verify"):
            assert name not in _needs(_job(gated)), (
                f"{gated} must not wait on the informational {fname}:{name} job"
            )


# ---------- #859: the aggregate's decision (scripts/ci_aggregate.py) ----------

_OUTCOME_XML = {
    "passed": "",
    "logged": "<system-out>a log line</system-out>",  # passed, with captured output
    "failed": '<failure message="assert 0">trace</failure>',
    "error": '<error message="failed on setup with RuntimeError">trace</error>',
    "skipped": '<skipped type="pytest.skip" message="why">why</skipped>',
    "xfail": '<skipped type="pytest.xfail" message="known"/>',
}


def _junit_xml(path: Path, suites: list[list[str]]) -> Path:
    """A pytest-style JUnit XML: one testsuite per list of outcomes."""
    body = []
    for s, outcomes in enumerate(suites):
        body.append(f'<testsuite name="pytest" tests="{len(outcomes)}">')
        for i, outcome in enumerate(outcomes):
            attrs = f'classname="tests.test_s{s}" name="test_{i}" time="0.01"'
            inner = _OUTCOME_XML[outcome]
            body.append(
                f"<testcase {attrs}>{inner}</testcase>" if inner else f"<testcase {attrs}/>"
            )
        body.append("</testsuite>")
    xml = '<?xml version="1.0" encoding="utf-8"?><testsuites>' + "".join(body) + "</testsuites>"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml)
    return path


@pytest.mark.parametrize(
    "suites, expected",
    [
        (
            [["passed", "logged", "failed", "skipped"], ["error", "xfail", "passed"]],
            {"collected": 7, "passed": 3, "failed": 1, "errors": 1, "skipped": 2},
        ),
        ([["passed"] * 5], {"collected": 5, "passed": 5, "failed": 0, "errors": 0, "skipped": 0}),
        (
            [["skipped", "xfail", "logged", "passed", "passed"], ["failed", "failed"]],
            {"collected": 7, "passed": 3, "failed": 2, "errors": 0, "skipped": 2},
        ),
        ([[]], {"collected": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}),
    ],
    ids=["mixed", "all-passed", "two-failed", "empty"],
)
def test_junit_counts_read_a_shards_junit_xml(tmp_path, suites, expected):
    got = _aggregate().junit_counts(_junit_xml(tmp_path / "junit.xml", suites))
    assert {k: got.get(k) for k in expected} == expected, got


COLLECTED = [120, 95, 130, 101]
TOTAL = sum(COLLECTED)


def _needs_json(**results) -> dict:
    """toJSON(needs) with lint, plan and shards succeeded unless overridden; None drops a job."""
    jobs = {"lint": "success", "plan": "success", SHARD_JOB: "success", **results}
    return {
        name: {"outputs": {}} if result == "no-result" else {"result": result, "outputs": {}}
        for name, result in jobs.items()
        if result is not None
    }


def _counts(collected=COLLECTED, failed=None, errors=None, drop=()) -> dict[int, dict[str, int]]:
    failed, errors = failed or {}, errors or {}
    counts = {}
    for k, n in enumerate(collected):
        if k in drop:
            continue
        f, e = failed.get(k, 0), errors.get(k, 0)
        skipped = min(k, max(n - f - e, 0))
        counts[k] = {
            "collected": n,
            "passed": n - f - e - skipped,
            "failed": f,
            "errors": e,
            "skipped": skipped,
        }
    return counts


@pytest.mark.parametrize(
    "needs, counts, shards, total",
    [
        (_needs_json(), _counts(), 4, TOTAL),
        (_needs_json(), _counts([7, 9]), 2, 16),
        (_needs_json(docs="success"), _counts([3, 1, 4, 1]), 4, 9),
    ],
    ids=["four-shards", "two-shards", "another-needed-job"],
)
def test_aggregate_is_green_only_when_everything_passed_and_reconciles(
    needs, counts, shards, total
):
    assert _aggregate().decide(needs, counts, shards, total) == []


@pytest.mark.parametrize(
    "needs, counts, shards, total, names",
    [
        (_needs_json(lint="failure"), _counts(), 4, TOTAL, "lint"),
        (_needs_json(lint="cancelled"), _counts(), 4, TOTAL, "lint"),
        (_needs_json(lint="skipped"), _counts(), 4, TOTAL, "lint"),
        (_needs_json(lint=None), _counts(), 4, TOTAL, "lint"),
        (_needs_json(lint="no-result"), _counts(), 4, TOTAL, "lint"),
        (_needs_json(plan="failure"), _counts(), 4, TOTAL, "plan"),
        (_needs_json(plan="skipped"), _counts(), 4, TOTAL, "plan"),
        (_needs_json(plan=None), _counts(), 4, TOTAL, "plan"),
        (_needs_json(shards="failure"), _counts(), 4, TOTAL, SHARD_JOB),
        (_needs_json(shards="cancelled"), _counts(), 4, TOTAL, SHARD_JOB),
        (_needs_json(shards="skipped"), _counts(), 4, TOTAL, SHARD_JOB),
        (_needs_json(shards=None), _counts(), 4, TOTAL, SHARD_JOB),
        (_needs_json(docs="failure"), _counts(), 4, TOTAL, "docs"),
        # a shard's counts are missing although the rest reconcile among themselves
        (_needs_json(), _counts(drop=(2,)), 4, TOTAL - COLLECTED[2], None),
        (_needs_json(), _counts([7]), 2, 7, None),
        (_needs_json(), {}, 4, TOTAL, None),
        # the shards' collections do not add up to the plan's
        (_needs_json(), _counts(), 4, TOTAL + 1, None),
        (_needs_json(), _counts(), 4, TOTAL - 1, None),
        (_needs_json(), _counts([TOTAL] * 4), 4, TOTAL, None),  # an empty file list ran it all
        # a shard reports failures or errors even though its job succeeded
        (_needs_json(), _counts(failed={1: 1}), 4, TOTAL, None),
        (_needs_json(), _counts(errors={3: 2}), 4, TOTAL, None),
        # nothing ran at all
        (_needs_json(), _counts([0, 0, 0, 0]), 4, 0, None),
    ],
    ids=[
        "lint-failure",
        "lint-cancelled",
        "lint-skipped",
        "lint-missing",
        "lint-no-result",
        "plan-failure",
        "plan-skipped",
        "plan-missing",
        "shards-failure",
        "shards-cancelled",
        "shards-skipped",
        "shards-missing",
        "other-needed-job-failed",
        "shard-counts-missing",
        "one-of-two-shards",
        "no-counts",
        "sum-short",
        "sum-over",
        "every-shard-ran-everything",
        "shard-test-failed",
        "shard-errors",
        "nothing-ran",
    ],
)
def test_aggregate_is_red_on_any_failure_missing_shard_or_unreconciled_count(
    needs, counts, shards, total, names
):
    reasons = _aggregate().decide(needs, counts, shards, total)
    assert isinstance(reasons, list) and reasons, "the aggregate was green"
    assert all(isinstance(r, str) and r for r in reasons), reasons
    if names:
        assert names in " ".join(reasons), f"no reason names the {names} job: {reasons}"


SHARD_OUTCOMES = [
    ["passed", "passed", "skipped", "logged"],
    ["passed"] * 6,
    ["xfail", "passed", "passed", "passed", "passed"],
    ["passed", "logged", "passed"],
]


def _results(root: Path, outcomes=SHARD_OUTCOMES) -> Path:
    for k, cases in enumerate(outcomes):
        artifact = root / f"test-timings-shard-{k}"
        _junit_xml(artifact / "junit.xml", [cases])
        (artifact / "phase-timings.json").write_text("{}")
    return root


def _cli(results: Path, needs: dict, total: int, shards: int = 4) -> list[str]:
    return [
        "--needs",
        json.dumps(needs),
        "--shards",
        str(shards),
        "--total",
        str(total),
        "--results",
        str(results),
    ]


def test_aggregate_cli_exit_status_follows_the_decision(tmp_path, capsys):
    main = _aggregate().main
    results = _results(tmp_path / "results")
    total = sum(len(c) for c in SHARD_OUTCOMES)  # 18, counted from the JUnit files
    assert main(_cli(results, _needs_json(), total)) == 0, capsys.readouterr()
    assert main(_cli(results, _needs_json(), total + 1)) != 0
    assert main(_cli(results, _needs_json(), total - 1)) != 0
    assert main(_cli(results, _needs_json(lint="failure"), total)) != 0
    assert main(_cli(results, _needs_json(shards="cancelled"), total)) != 0

    failing = [list(c) for c in SHARD_OUTCOMES]
    failing[2][1] = "failed"
    assert main(_cli(_results(tmp_path / "failing", failing), _needs_json(), total)) != 0

    shutil.rmtree(results / "test-timings-shard-3")  # the shard's artifact never arrived
    remaining = total - len(SHARD_OUTCOMES[3])
    assert main(_cli(results, _needs_json(), remaining)) != 0
    (tmp_path / "nothing-downloaded").mkdir()
    assert main(_cli(tmp_path / "nothing-downloaded", _needs_json(), total)) != 0


def test_aggregate_runs_as_a_command_without_installed_packages(tmp_path):
    results = _results(tmp_path / "results")
    total = sum(len(c) for c in SHARD_OUTCOMES)

    def run(needs: dict) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-S", str(AGGREGATE), *_cli(results, needs, total)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )

    if not AGGREGATE.is_file():
        pytest.fail(f"{AGGREGATE.relative_to(ROOT)} does not exist yet", pytrace=False)
    green = run(_needs_json())
    assert green.returncode == 0, green.stdout + green.stderr
    red = run(_needs_json(plan="failure"))
    assert red.returncode != 0, red.stdout + red.stderr
