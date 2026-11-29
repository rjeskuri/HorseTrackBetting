"""CI parallelism (tickets #600, #860): the verify job stays well under its timeout.

The suite runs in parallel with pytest-xdist from scripts/verify.sh, the dependency is declared and
locked, and the verify job's timeout is at most 30 minutes (#600 set 20; the owner raised it to 30
in #697 while many PRs are in flight). #860 measured the schedule on the 4-vCPU runner: `-n 4
--dist load` with OMP/OpenBLAS/MKL threads at 1 ran in about 612 s against 1348 s unlimited, since
4 workers each starting 4 OpenBLAS threads oversubscribe 4 vCPUs. The worker count stays a literal
because GNU `nproc` prints 1 once OMP_NUM_THREADS=1 is set. These tests read the config files; they
never run the suite.

Ticket #858 (CI cost visible, toolchain explicit) adds, all read from .github/workflows/ci.yml and
scripts/verify.sh:

* the verify job pins Python (setup-uv's or setup-python's `python-version`, `UV_PYTHON`, or
  `uv sync --python`) to an explicit 3.x version, and Node with an `actions/setup-node` step whose
  `node-version` is an explicit major (e.g. `22` or `22.x`, never `lts/*` or `latest`), both before
  the step that runs scripts/verify.sh;
* `HORSETRACK_REQUIRE_NODE` is "1" in the workflow, job or verify-step env, so a `needs_node` page
  test fails in CI when node is missing (tests/test_pytest_plugin.py pins that behaviour);
* the suite's pytest run (verify.sh's pytest line, plus `PYTEST_ADDOPTS` from the workflow env)
  writes a JUnit XML (`--junitxml=PATH`) and the per-test phase timings
  (`--phase-timings=PATH`, horsetrack.pytest_plugin), and an `actions/upload-artifact` step after
  the verify step, with `if: always()`, uploads a `path` that covers both files, so the timings
  survive a failing suite.
"""

import fnmatch
import re
import shlex
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
MAX_TIMEOUT_MINUTES = 30
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.DOTALL)


def _pytest_commands() -> list[list[str]]:
    """Each non-comment line of verify.sh that runs pytest, as shell tokens."""
    commands = []
    for line in (ROOT / "scripts" / "verify.sh").read_text().splitlines():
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


def _pytest_environments(script: str) -> list[tuple[str, dict[str, str]]]:
    """For each pytest command in `script`: the command and the variables its process gets.

    Walks the script top to bottom, so a variable exported only after the pytest line does not
    count. `export NAME=value`, `NAME=value` then `export NAME`, `unset NAME`, inline prefixes
    (`NAME=value uv run pytest`) and `env NAME=value ...` are understood; a bare assignment that is
    never exported does not reach the child.
    """
    shell: dict[str, str] = {}
    exported: dict[str, str] = {}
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
            found.append((" ".join(tokens), env))
    return found


def _name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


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


def test_ci_verify_job_timeout_is_at_most_30_minutes():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    job = workflow["jobs"]["verify"]
    assert "timeout-minutes" in job, "the verify job has no timeout-minutes"
    timeout = job["timeout-minutes"]
    assert isinstance(timeout, int) and not isinstance(timeout, bool), (
        f"timeout-minutes must be a plain number, got {timeout!r}"
    )
    assert 0 < timeout <= MAX_TIMEOUT_MINUTES, (
        f"verify job timeout-minutes is {timeout}, must be at most {MAX_TIMEOUT_MINUTES}"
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


# ---------- #858: pinned toolchain, require-node flag, timing artifact ----------

VERIFY_SCRIPT = "scripts/verify.sh"
FLAG = "HORSETRACK_REQUIRE_NODE"
PYTHON_VERSION = re.compile(r"3\.(\d+)(\.\d+)?")
NODE_VERSION = re.compile(r"(\d+)(\.(x|\d+)){0,2}")


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def _job() -> dict:
    return _workflow()["jobs"]["verify"]


def _steps() -> list[dict]:
    return _job()["steps"]


def _verify_index(steps: list[dict]) -> int:
    """The index of the step that runs scripts/verify.sh."""
    hits = [i for i, step in enumerate(steps) if VERIFY_SCRIPT in str(step.get("run", ""))]
    assert hits, f"no step of the verify job runs {VERIFY_SCRIPT}"
    return hits[0]


def _uses(step: dict, action: str) -> bool:
    return str(step.get("uses", "")).split("@", 1)[0] == action


def _env_values(name: str) -> list[str]:
    """`name` as set in the workflow env, the verify job env and the verify step's env."""
    steps = _steps()
    scopes = [_workflow().get("env"), _job().get("env"), steps[_verify_index(steps)].get("env")]
    return [str(scope[name]) for scope in scopes if isinstance(scope, dict) and name in scope]


def _pytest_tokens() -> list[str]:
    """Every token the suite's pytest run receives: verify.sh's pytest lines and PYTEST_ADDOPTS."""
    tokens = [t for command in _pytest_commands() for t in command]
    for value in _env_values("PYTEST_ADDOPTS"):
        tokens += shlex.split(value)
    return tokens


def _option_values(tokens: list[str], names: tuple[str, ...]) -> list[str]:
    values = []
    for i, token in enumerate(tokens):
        for name in names:
            if token == name and i + 1 < len(tokens):
                values.append(tokens[i + 1])
            elif token.startswith(name + "="):
                values.append(token.split("=", 1)[1])
    return values


def _covers(entry: str, path: str) -> bool:
    """Whether an upload-artifact `path` line `entry` (file, directory or glob) uploads `path`."""
    entry = entry.strip()
    if not entry or entry.startswith("!"):
        return False
    entry = entry.removeprefix("./").rstrip("/")
    path = path.removeprefix("./")
    return path == entry or path.startswith(entry + "/") or fnmatch.fnmatch(path, entry)


def _output_paths() -> dict[str, str]:
    tokens = _pytest_tokens()
    found = {
        "junit": _option_values(tokens, ("--junitxml", "--junit-xml")),
        "phase timings": _option_values(tokens, ("--phase-timings",)),
    }
    for what, values in found.items():
        assert values, (
            f"the suite's pytest run writes no {what} file: no such option on verify.sh's pytest"
            f" line or in PYTEST_ADDOPTS ({tokens})"
        )
        assert len(values) == 1, f"more than one {what} path given: {values}"
        assert "$" not in values[0], f"{what} path must be literal, got {values[0]!r}"
    return {what: values[0] for what, values in found.items()}


def test_ci_pins_an_explicit_python_version_before_verify():
    steps = _steps()
    verify = _verify_index(steps)
    pins = list(_env_values("UV_PYTHON"))
    for step in steps[:verify]:
        if _uses(step, "astral-sh/setup-uv") or _uses(step, "actions/setup-python"):
            version = (step.get("with") or {}).get("python-version")
            if version is not None:
                pins.append(str(version))
        run = str(step.get("run", ""))
        if "uv sync" in run:
            pins += _option_values(shlex.split(run, comments=True), ("--python",))
    assert pins, (
        "the verify job does not pin Python: give setup-uv or setup-python a python-version,"
        " set UV_PYTHON, or pass --python to uv sync, before the verify step"
    )
    for pin in pins:
        match = PYTHON_VERSION.fullmatch(pin.strip())
        assert match, f"Python pin {pin!r} is not an explicit 3.x version"
        assert int(match.group(1)) >= 10, f"Python pin {pin!r} is below requires-python 3.10"


def test_ci_pins_an_explicit_node_major_before_verify():
    steps = _steps()
    verify = _verify_index(steps)
    nodes = [(i, s) for i, s in enumerate(steps) if _uses(s, "actions/setup-node")]
    assert nodes, "the verify job has no actions/setup-node step"
    for index, step in nodes:
        assert index < verify, "actions/setup-node must run before the verify step"
        version = (step.get("with") or {}).get("node-version")
        assert version is not None, "actions/setup-node has no node-version"
        match = NODE_VERSION.fullmatch(str(version).strip())
        assert match, f"node-version {version!r} is not an explicit major (e.g. 22 or 22.x)"
        assert int(match.group(1)) >= 18, f"node-version {version!r} is older than Node 18"


def test_ci_sets_the_require_node_flag_for_verify():
    values = _env_values(FLAG)
    assert values, f"{FLAG} is not set in the workflow, verify job or verify step env"
    assert all(v == "1" for v in values), f"{FLAG} must be '1', got {values}"


def test_suite_run_writes_junit_and_phase_timings():
    paths = _output_paths()
    assert paths["junit"] != paths["phase timings"], f"one path for both outputs: {paths}"
    assert paths["junit"].endswith(".xml"), f"junit path should be an .xml file: {paths}"


def test_ci_uploads_the_timing_files_even_when_verify_fails():
    steps = _steps()
    verify = _verify_index(steps)
    uploads = [(i, s) for i, s in enumerate(steps) if _uses(s, "actions/upload-artifact")]
    assert uploads, "the verify job has no actions/upload-artifact step"
    paths = _output_paths()
    good = []
    for index, step in uploads:
        lines = str((step.get("with") or {}).get("path", "")).splitlines()
        if (
            index > verify
            and "always()" in str(step.get("if", ""))
            and all(any(_covers(line, p) for line in lines) for p in paths.values())
        ):
            good.append(step)
    assert good, (
        "no actions/upload-artifact step after the verify step has `if: always()` and a path"
        f" covering {sorted(paths.values())}: {[s for _, s in uploads]}"
    )


def test_verify_sh_runs_pytest_on_exactly_four_workers_with_load_distribution():
    commands = _pytest_commands()
    assert commands, "scripts/verify.sh has no line that runs pytest"
    for tokens in commands:
        line = " ".join(tokens)
        workers = _worker_count(tokens)
        assert workers == "4", (
            "#860 measured -n 4 on the 4-vCPU runner; the worker count must be the literal 4"
            " (not auto, logical or $(nproc), which prints 1 under OMP_NUM_THREADS=1),"
            f" got {workers!r} in {line!r}"
        )
        dist = _dist_mode(tokens)
        assert dist == "load", (
            "#860 chose --dist load; it must be explicit on the pytest line, got"
            f" {'no --dist' if dist is None else repr(dist)} in {line!r}"
        )


def test_verify_sh_limits_blas_and_openmp_threads_to_one_for_pytest():
    found = _pytest_environments((ROOT / "scripts" / "verify.sh").read_text())
    assert found, "scripts/verify.sh has no line that runs pytest"
    for line, env in found:
        for name in THREAD_VARS:
            assert env.get(name) == "1", (
                f"{name} must be 1 for the pytest run (exported before it or set inline), got"
                f" {'unset' if name not in env else repr(env[name])} for {line!r}"
            )


# Ticket #865: full-suite runs on main and nightly, the `slow` marker, the shadow selection report.
# Every workflow under .github/workflows counts, so the runs may live in ci.yml or their own file,
# and sibling tickets may add jobs or steps.

WORKFLOWS = ROOT / ".github" / "workflows"


def _workflows() -> dict[str, dict]:
    files = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    return {f.name: yaml.safe_load(f.read_text()) for f in files}


def _triggers(workflow: dict) -> dict:
    """The `on:` block as a dict (YAML 1.1 reads the bare key `on` as True)."""
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {name: None for name in on}
    return on or {}


def _run_text(job: dict) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []) or [])


def _full_suite_jobs(workflow: dict, event: str) -> list[str]:
    """Jobs that run scripts/verify.sh and are not limited to some other event by an `if:`."""
    names = []
    for name, job in (workflow.get("jobs") or {}).items():
        if "scripts/verify.sh" not in _run_text(job):
            continue
        condition = str(job.get("if", ""))
        if not condition or event in condition:
            names.append(name)
    return names


def _branches(trigger) -> list[str]:
    if not isinstance(trigger, dict):
        return []
    branches = trigger.get("branches", [])
    return [branches] if isinstance(branches, str) else list(branches or [])


def test_full_suite_runs_on_push_to_main():
    found = [
        (fname, job)
        for fname, workflow in _workflows().items()
        if "main" in _branches(_triggers(workflow).get("push"))
        for job in _full_suite_jobs(workflow, "push")
    ]
    assert found, "no workflow runs scripts/verify.sh (the full suite) on push to main"


def test_full_suite_runs_nightly_on_a_schedule():
    found = []
    for fname, workflow in _workflows().items():
        schedule = _triggers(workflow).get("schedule") or []
        crons = [entry.get("cron", "") for entry in schedule if isinstance(entry, dict)]
        valid = [c for c in crons if isinstance(c, str) and len(c.split()) == 5]
        if valid:
            found += [(fname, job, valid) for job in _full_suite_jobs(workflow, "schedule")]
    assert found, "no workflow runs scripts/verify.sh (the full suite) on a schedule cron"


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
    verify = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["verify"]
    assert "not slow" not in _run_text(verify), "the required verify job deselects slow tests"


def test_selection_report_runs_on_pull_requests_beside_the_unchanged_verify_job():
    ci = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    assert "pull_request" in _triggers(ci), "ci.yml no longer runs on pull_request"
    verify = ci["jobs"]["verify"]
    assert "scripts/verify.sh" in _run_text(verify), "the verify job no longer runs verify.sh"
    assert "select_tests.py" not in _run_text(verify), (
        "the selection must not run inside the required verify job"
    )
    assert "if" not in verify, f"the required verify job gained a condition: {verify['if']!r}"

    reporters = [
        (fname, name, job)
        for fname, workflow in _workflows().items()
        if "pull_request" in _triggers(workflow)
        for name, job in (workflow.get("jobs") or {}).items()
        if name != "verify" and "scripts/select_tests.py" in _run_text(job)
    ]
    assert reporters, "no job runs scripts/select_tests.py on pull requests"
    for fname, name, _job in reporters:
        needs = verify.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        assert name not in needs, f"verify must not wait on the informational {fname}:{name} job"
