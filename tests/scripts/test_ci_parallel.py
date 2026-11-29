"""CI parallelism (tickets #600, #860): the verify job stays well under its timeout.

The suite runs in parallel with pytest-xdist from scripts/verify.sh, the dependency is declared and
locked, and the verify job's timeout is at most 30 minutes (#600 set 20; the owner raised it to 30
in #697 while many PRs are in flight). #860 measured the schedule on the 4-vCPU runner: `-n 4
--dist load` with OMP/OpenBLAS/MKL threads at 1 ran in about 612 s against 1348 s unlimited, since
4 workers each starting 4 OpenBLAS threads oversubscribe 4 vCPUs. The worker count stays a literal
because GNU `nproc` prints 1 once OMP_NUM_THREADS=1 is set. These tests read the config files; they
never run the suite.
"""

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
