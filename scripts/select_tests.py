#!/usr/bin/env python3
"""Shadow test-impact selection: the tests a diff affects, reported beside the full run (#865).

    python3 scripts/select_tests.py [--repo-root DIR] [--base REF] [--json]

Informational only: CI's required check stays the full suite (`scripts/verify.sh`). Without
`--base` the changed paths come from stdin, one per line; with `--base REF` they come from
`git diff --name-only --no-renames REF...HEAD`, so a rename lists both the old and the new path.
Prints a Markdown report (for `$GITHUB_STEP_SUMMARY`), or with `--json` one object
`{"full_suite": bool, "tests": [...], "reasons": {path: reason}}`. Always exits 0.

Rules, path by path (one full-suite path makes the whole selection full suite; the policy and its
reasons are in docs/specs/ci-test-selection.md):
  test file      tests/**/test_*.py selects itself (a deleted one selects nothing)
  conftest       tests/**/conftest.py selects every test in its directory and below; the root
                 tests/conftest.py is full suite
  src module     a .py under src/ selects every test that imports it, directly or through other
                 src modules, test helpers and conftests (a deleted module too)
  test helper    any other .py under tests/ selects the tests that import it
  config         pyproject.toml, uv.lock, .github/workflows/*, scripts/verify.sh and a
                 .yaml/.yml under src/ are full suite
  named          a file under tests/fixtures/ or scripts/, or a non-Python file under src/,
                 selects the tests whose text names its basename; full suite when none does
  doc            a path under docs/ selects the tests whose text names its path or basename,
                 never full suite on its own
  unknown        anything else is full suite
The holdout, D21 licensed-output and public-tree checks (PROTECTED_TESTS) are always selected.
Stdlib only, Python 3.10 and later.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PROTECTED_TESTS: tuple[str, ...] = (
    "tests/core/eval/test_holdout.py",
    "tests/core/eval/test_reports.py",
    "tests/test_public_tree.py",
)

FULL_SUITE_FILES = frozenset({"pyproject.toml", "uv.lock", "scripts/verify.sh"})
FULL_SUITE_PREFIXES = (".github/workflows/",)
ROOT_CONFTEST = "tests/conftest.py"


@dataclass(frozen=True)
class Selection:
    """The tests to run for a diff, whether it needs the full suite, and why, path by path."""

    full_suite: bool
    tests: tuple[str, ...]
    reasons: Mapping[str, str]


def _is_test_file(rel: str) -> bool:
    path = PurePosixPath(rel)
    return rel.startswith("tests/") and path.suffix == ".py" and path.name.startswith("test_")


def _python_files(repo_root: Path, top: str) -> list[str]:
    base = repo_root / top
    if not base.is_dir():
        return []
    return sorted(p.relative_to(repo_root).as_posix() for p in base.rglob("*.py") if p.is_file())


def _module_name(rel: str) -> str:
    """The dotted module a src/ path defines: src/a/b.py -> a.b, src/a/__init__.py -> a."""
    parts = list(PurePosixPath(rel).relative_to("src").with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


_IMPORT = re.compile(r"^[ \t]*import[ \t]+([^\n#;]+)", re.M)
_FROM = re.compile(r"^[ \t]*from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n#;]*)", re.M)


def _imports(text: str) -> Iterator[tuple[int, str, list[str]]]:
    """(level, module, imported names) for each import statement that starts a line.

    A line scan rather than a parse, so the whole tree reads in well under a second; it may also
    count an import written inside a string, which only widens the selection.
    """
    for match in _IMPORT.finditer(text):
        for alias in match.group(1).split(","):
            name = alias.split(" as ")[0].strip()
            if name:
                yield 0, name, []
    for match in _FROM.finditer(text):
        body = re.sub(r"#[^\n]*", "", match.group(3)).strip("() \t\n\\")
        names = [alias.split(" as ")[0].strip() for alias in body.split(",")]
        yield len(match.group(1)), match.group(2), [n for n in names if n and n != "*"]


def _prefixes(dotted: str) -> list[str]:
    parts = dotted.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


class _Graph:
    """Import edges between src modules (keyed `mod:a.b`) and files under tests/ (`path:rel`)."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.src_files = _python_files(repo_root, "src")
        self.test_tree = _python_files(repo_root, "tests")
        self.test_files = [rel for rel in self.test_tree if _is_test_file(rel)]
        self.texts: dict[str, str] = {}
        self.importers: dict[str, set[str]] = {}
        for rel in self.src_files:
            self._add_file(rel, f"mod:{_module_name(rel)}")
        for rel in self.test_tree:
            self._add_file(rel, f"path:{rel}")

    def _add_file(self, rel: str, key: str) -> None:
        try:
            text = (self.repo_root / rel).read_text(errors="replace")
        except OSError:
            return
        if key.startswith("path:"):
            self.texts[rel] = text
        for target in self._targets(rel, key, text):
            if target != key:
                self.importers.setdefault(target, set()).add(key)

    def _targets(self, rel: str, key: str, text: str) -> Iterable[str]:
        in_src = key.startswith("mod:")
        module = key[4:] if in_src else ""
        package = module if rel.endswith("/__init__.py") else module.rpartition(".")[0]
        here = PurePosixPath(rel).parent
        for level, base, names in _imports(text):
            if level == 0:
                yield from self._resolve(base, in_src, here)
                for name in names:
                    yield from self._resolve(f"{base}.{name}", in_src, here)
            elif in_src:
                parts = package.split(".") if package else []
                keep = len(parts) - (level - 1)
                if keep <= 0:
                    continue
                base = ".".join(parts[:keep] + ([base] if base else []))
                yield from self._resolve(base, True, here)
                for name in names:
                    yield from self._resolve(f"{base}.{name}", True, here)
            else:
                folder = here
                for _ in range(level - 1):
                    folder = folder.parent
                stem = base.split(".") if base else []
                for name in names or [""]:
                    yield from self._local(folder, [*stem, name] if name else stem)

    def _resolve(self, dotted: str, in_src: bool, here: PurePosixPath) -> Iterable[str]:
        """The keys an absolute import of `dotted` reaches: its packages and the module itself."""
        if not dotted:
            return
        for prefix in _prefixes(dotted):
            yield f"mod:{prefix}"
        if in_src:
            return
        parts = dotted.split(".")
        yield from self._local(here, parts)
        if parts[0] == "tests":
            yield from self._local(PurePosixPath("."), parts)

    @staticmethod
    def _local(folder: PurePosixPath, parts: Sequence[str]) -> Iterable[str]:
        """Files under tests/ that a bare or relative import of `parts` from `folder` loads."""
        for i in range(1, len(parts) + 1):
            stem = folder.joinpath(*parts[:i]).as_posix()
            yield f"path:{stem}.py"
            yield f"path:{stem}/__init__.py"

    def tests_reached(self, start: str) -> set[str]:
        """Every test file that imports `start`, directly or transitively."""
        seen = {start}
        queue = [start]
        while queue:
            for importer in self.importers.get(queue.pop(), ()):
                if importer not in seen:
                    seen.add(importer)
                    queue.append(importer)
        tests: set[str] = set()
        for key in seen:
            if not key.startswith("path:"):
                continue
            rel = key[5:]
            name = PurePosixPath(rel).name
            if _is_test_file(rel):
                tests.add(rel)
            elif name in ("conftest.py", "__init__.py"):
                tests |= self.tests_under(PurePosixPath(rel).parent.as_posix())
        return tests

    def tests_under(self, folder: str) -> set[str]:
        prefix = folder.rstrip("/") + "/"
        return {rel for rel in self.test_files if rel.startswith(prefix)}


class _Texts:
    """The text of every .py file under tests/, read once, for the rules that match by name."""

    def __init__(self, graph: _Graph) -> None:
        self.graph = graph
        self.texts = graph.texts

    def naming(self, needles: Iterable[str]) -> set[str]:
        """The tests whose text, or a helper or conftest they load, names any of `needles`."""
        patterns = [re.compile(rf"(?<![\w.-]){re.escape(n)}(?![\w-])") for n in needles if n]
        tests: set[str] = set()
        for rel, text in self.texts.items():
            if any(p.search(text) for p in patterns):
                tests |= self.graph.tests_reached(f"path:{rel}")
        return tests


def _classify(rel: str, graph: _Graph, texts: _Texts) -> tuple[bool, set[str], str]:
    """(full suite, tests selected, reason) for one changed path."""
    path = PurePosixPath(rel)
    exists = (graph.repo_root / rel).is_file()

    if rel in FULL_SUITE_FILES or rel.startswith(FULL_SUITE_PREFIXES):
        return True, set(), "config: full suite"
    if rel.startswith("src/") and path.suffix in (".yaml", ".yml"):
        return True, set(), "config under src/: full suite"

    if rel.startswith("tests/fixtures/") or rel.startswith("scripts/"):
        kind = "fixture" if rel.startswith("tests/") else "script"
        return _named(kind, rel, [path.name], texts)

    if rel.startswith("tests/"):
        if _is_test_file(rel):
            if not exists:
                return False, set(), "test file, deleted: nothing to run"
            return False, graph.tests_reached(f"path:{rel}"), "test file: selects itself"
        if rel == ROOT_CONFTEST:
            return True, set(), "root conftest: full suite"
        if path.name == "conftest.py":
            return False, graph.tests_under(path.parent.as_posix()), "conftest: tests below it"
        if path.suffix == ".py":
            tests = graph.tests_reached(f"path:{rel}")
            return False, tests, f"test helper: {len(tests)} importing test(s)"
        return True, set(), "unknown file under tests/: full suite"

    if rel.startswith("src/"):
        if path.suffix == ".py":
            tests = graph.tests_reached(f"mod:{_module_name(rel)}")
            state = "" if exists else ", deleted"
            return False, tests, f"src module{state}: {len(tests)} importing test(s)"
        return _named("non-Python file under src/", rel, [path.name], texts)

    if rel.startswith("docs/"):
        tests = texts.naming([rel, path.name])
        return False, tests, f"doc: named by {len(tests)} test(s)"

    return True, set(), "unknown path: full suite"


def _named(kind: str, rel: str, needles: list[str], texts: _Texts) -> tuple[bool, set[str], str]:
    tests = texts.naming(needles)
    if not tests:
        return True, set(), f"{kind} no test names: full suite"
    return False, tests, f"{kind}: named by {len(tests)} test(s)"


def select_tests(changed: Sequence[str], repo_root: Path) -> Selection:
    """The tests a diff of `changed` repo-relative paths affects, plus the protected checks."""
    repo_root = Path(repo_root)
    graph = _Graph(repo_root)
    texts = _Texts(graph)
    full_suite = False
    tests: set[str] = set(PROTECTED_TESTS)
    reasons: dict[str, str] = {}
    for rel in changed:
        full, selected, reason = _classify(rel, graph, texts)
        full_suite = full_suite or full
        tests |= selected
        reasons[rel] = reason
    if full_suite:
        tests |= set(graph.test_files)
    on_disk = sorted(rel for rel in tests if (repo_root / rel).is_file())
    return Selection(full_suite=full_suite, tests=tuple(on_disk), reasons=reasons)


def _git_changed(repo_root: Path, base: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def _markdown(selection: Selection, total: int) -> str:
    lines = ["## Test selection (shadow, informational)", ""]
    if selection.full_suite:
        lines.append(f"Full suite: this diff needs all {total} test files.")
    else:
        lines.append(f"Selected {len(selection.tests)} of {total} test files.")
    lines += [
        "The required check still runs the full suite (`scripts/verify.sh`).",
        "",
        "| Changed path | Rule |",
        "| --- | --- |",
    ]
    lines += [f"| `{path}` | {reason} |" for path, reason in selection.reasons.items()]
    if not selection.reasons:
        lines.append("| (none) | no changed paths |")
    lines += ["", "<details><summary>Selected test files</summary>", ""]
    lines += [f"- `{rel}`" for rel in selection.tests]
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base", help="diff REF...HEAD instead of reading paths from stdin")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    error = None
    if args.base:
        try:
            changed = _git_changed(repo_root, args.base)
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            error = f"git diff against {args.base} failed: {detail.strip()}"
            changed = []
    else:
        changed = [line.strip() for line in sys.stdin if line.strip()]

    selection = select_tests(changed, repo_root)
    if error:
        print(error, file=sys.stderr)
        graph_tests = _python_files(repo_root, "tests")
        everything = set(selection.tests) | {r for r in graph_tests if _is_test_file(r)}
        selection = Selection(True, tuple(sorted(everything)), {"(git diff)": error})

    if args.json:
        payload = {
            "full_suite": selection.full_suite,
            "tests": list(selection.tests),
            "reasons": dict(selection.reasons),
        }
        print(json.dumps(payload, indent=2))
    else:
        total = sum(1 for r in _python_files(repo_root, "tests") if _is_test_file(r))
        print(_markdown(selection, total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
