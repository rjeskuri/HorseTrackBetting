"""Ticket #1227: tier 1 of the test triage (the owner, 2026-12-05) archives the shelved research
modules together with the tests that cover only them. Git history keeps both; no result, report or
registry record is touched.

Contract pinned here:

- None of the 81 modules in `ARCHIVED` (dotted names under `horsetrack.countries.japan`) is left
  under `src/`: neither `<module>.py` nor a `<module>/` package.
- No module left under `src/horsetrack` refers to one: an `import` or `from ... import` (absolute
  or relative, at module level or inside a function), or a string that is exactly a dotted
  `horsetrack.countries.japan.<archived>[.<attr>]` name (an importlib or monkeypatch target).
  `_references` is the scan; `test_the_scan_finds_every_form_of_reference` pins it on snippets so
  an empty answer means no reference, not a blind scan.
- No file under `tests/` (this one aside) refers to one either.
- Every module left under `src/horsetrack` imports, in a fresh interpreter, without loading an
  archived one.
- The CLI: `horsetrack --help` and every command path's `--help` exit 0; every path of
  `KEPT_COMMANDS` is still registered; none of the 40 `ARCHIVED_COMMANDS` (and nothing under
  them) is, and invoking one fails.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
JAPAN = SRC / "horsetrack" / "countries" / "japan"
TESTS = ROOT / "tests"
PREFIX = "horsetrack.countries.japan."

# The 81 modules archived by #1227, under horsetrack.countries.japan.
ARCHIVED = (
    "betting.hedge",
    "handicap.track_bias",
    "handicap.track_bias_null",
    "handicap.track_bias_report",
    "models.competition",
    "models.decision",
    "models.exotic",
    "models.interactions",
    "models.lineage",
    "models.meld",
    "models.meta_adapter",
    "models.shadow",
    "models.speed_horse",
    "models.speed_prior",
    "models.speed_runs",
    "models.v0.nowcast_t6",
    "models.v0.nowcast_t6_v2",
    "models.v0.nowcast_tn",
    "research.absorption_interactions",
    "research.absorption_mining",
    "research.bet_ledger",
    "research.board_shape",
    "research.coplacer_refine",
    "research.cross_pool_lead",
    "research.cross_pool_mining",
    "research.debut_mining",
    "research.draw_mining",
    "research.ensemble",
    "research.ensemble_gbm",
    "research.exacta_ceiling",
    "research.exacta_loss_avoidance",
    "research.flag_timing",
    "research.flag_timing_v2",
    "research.hedge_day",
    "research.hedge_run",
    "research.joined_coverage",
    "research.jrdb_mining",
    "research.late_confirm",
    "research.late_innovation",
    "research.late_panel",
    "research.late_window",
    "research.layoff_mining",
    "research.member_exports",
    "research.member_filter",
    "research.move_interaction",
    "research.plans_run",
    "research.race_type_search",
    "research.rule_features",
    "research.same_day_mining",
    "research.stack_v3",
    "research.tyb_lag",
    "research.watch_confirm",
    "research.win5_study",
    "studies.avoidance",
    "studies.avoidance_price",
    "studies.beta_clustered",
    "studies.board_quality",
    "studies.board_vs_final",
    "studies.calibrated_market",
    "studies.competition",
    "studies.coplacer",
    "studies.debut_prior",
    "studies.entropy_tail",
    "studies.exotic_c5",
    "studies.form_bands",
    "studies.form_bands_net",
    "studies.handicap_speed",
    "studies.interactions",
    "studies.jrdb_board",
    "studies.late_path",
    "studies.late_path_study",
    "studies.lineage",
    "studies.meld",
    "studies.p_speed",
    "studies.same_day_bias",
    "studies.selection",
    "studies.selection_run",
    "studies.shadow_run",
    "studies.speed_prior_run",
    "studies.tail_beta",
    "studies.tail_hinge",
)
ARCHIVED_FULL = frozenset(PREFIX + name for name in ARCHIVED)

# The command paths whose modules are archived (registered in cli.py from them).
ARCHIVED_COMMANDS = tuple(
    [
        f"japan {name}"
        for name in (
            "win5-study",
            "exacta-ceiling",
            "late-path-study",
            "nowcast-t6",
            "nowcast-t6-v2",
            "nowcast-tn",
            "selection-run",
            "competition-study",
            "debut-prior",
            "exotic-c5",
            "interaction-study",
            "lineage-study",
            "joined-coverage",
            "member-filter",
            "ensemble-gbm",
            "ensemble",
            "stack-v3",
            "plans-run",
            "watch-confirm",
            "move-interaction",
            "absorption-interactions",
            "board-shape",
            "coplacer-refine",
            "cross-pool-lead",
            "race-types",
            "hedge",
            "hedge-day",
            "late-window",
            "late-panel",
            "late-confirm",
            "late-innovation",
            "flag-timing",
            "tyb-lag",
        )
    ]
    + [
        f"japan mining {name}"
        for name in ("same-day", "layoff", "absorption", "cross-pool", "draw", "debut", "jrdb")
    ]
)

# Every command path left once the archived ones go (the tree on main at a593b4c, less those).
KEPT_COMMANDS = (
    "japan",
    "japan ability-study",
    "japan bets",
    "japan bets check",
    "japan bets pat",
    "japan bets pat arm",
    "japan bets pat check",
    "japan bets pat run",
    "japan bets pat timing",
    "japan bets record",
    "japan bets settle",
    "japan bets shortlist",
    "japan board-lag",
    "japan board-lag freeze",
    "japan board-lag run",
    "japan board-serve",
    "japan compact",
    "japan compare-logs",
    "japan coverage",
    "japan data-audit",
    "japan debut-members",
    "japan exacta-impact",
    "japan exacta-rules",
    "japan features",
    "japan features build",
    "japan fetch-going",
    "japan fetch-win-sales",
    "japan frame",
    "japan frame build",
    "japan frame check",
    "japan frame ck-backfill-check",
    "japan frame dictionary",
    "japan jravan",
    "japan jravan bloodlines",
    "japan jravan card-versions",
    "japan jravan career-counts",
    "japan jravan check",
    "japan jravan dividends",
    "japan jravan dump",
    "japan jravan exclusions",
    "japan jravan final-odds",
    "japan jravan horse-runs",
    "japan jravan masters",
    "japan jravan mining",
    "japan jravan notices",
    "japan jravan people",
    "japan jravan race-extras",
    "japan jravan races",
    "japan jravan reconcile",
    "japan jravan runner-extras",
    "japan jravan runners",
    "japan jravan sales",
    "japan jravan timeseries",
    "japan jravan votes",
    "japan jravan workouts",
    "japan jrdb",
    "japan jrdb backfill",
    "japan jrdb build",
    "japan jrdb catalogue",
    "japan jrdb fetch",
    "japan launchd",
    "japan leaderboard",
    "japan log-day",
    "japan market-form",
    "japan market-form run",
    "japan mining",
    "japan mining money-flow",
    "japan mining money-flow confirm",
    "japan mining money-flow discover",
    "japan mining money-flow freeze",
    "japan nowcast-fit",
    "japan nowcast-study",
    "japan ordering-fit",
    "japan payout-rates",
    "japan payout-rates build",
    "japan pool-depth",
    "japan pool-depth freeze",
    "japan pool-depth run",
    "japan predicted-final",
    "japan predicted-final freeze",
    "japan predicted-final run",
    "japan pull-vm",
    "japan shadow-day",
    "japan spread-scan",
    "japan spread-scan freeze",
    "japan spread-scan run",
    "japan systemd",
    "japan teamnave",
    "japan teamnave build",
    "japan teamnave coverage",
    "japan teamnave fetch",
    "japan teamnave install-agent",
    "japan teamnave parity",
    "japan teamnave status",
    "japan weather",
    "japan weather build",
    "japan weather fetch",
    "japan win5-history",
    "scrape",
    "scrape expand",
    "scrape plan",
    "scrape retry-failed",
    "scrape run",
    "scrape status",
    "store",
    "store build",
    "store check",
    "store info",
)

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _plain(text: str) -> str:
    """Output without ANSI escapes: typer colours help under CI (GITHUB_ACTIONS, FORCE_COLOR)."""
    return _ANSI.sub("", text)


# --------------------------------------------------------------------------- the import scan


def _archived_in(name: str) -> set[str]:
    """The archived modules `name` is or lies under (a module, or an attribute of one)."""
    return {a for a in ARCHIVED_FULL if name == a or name.startswith(a + ".")}


def _module_name(path: Path, base: Path) -> str:
    parts = list(path.relative_to(base).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _references(source: str, module: str, *, is_package: bool = False) -> set[str]:
    """The archived modules `source` (the text of module `module`) refers to: its imports, every
    one at any depth, relative ones resolved against its package, and each string constant that is
    exactly a dotted name under an archived module."""
    package = module if is_package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found |= _archived_in(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package.split(".")
                anchor = anchor[: len(anchor) - (node.level - 1)] if node.level > 1 else anchor
                base = ".".join([*anchor, node.module] if node.module else anchor)
            else:
                base = node.module or ""
            found |= _archived_in(base)
            for alias in node.names:
                found |= _archived_in(f"{base}.{alias.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _DOTTED.fullmatch(node.value):
                found |= _archived_in(node.value)
    return found


def _scan(base: Path, files) -> dict[str, list[str]]:
    out = {}
    for path in files:
        module = _module_name(path, base)
        refs = _references(
            path.read_text(encoding="utf-8"), module, is_package=path.name == "__init__.py"
        )
        if refs:
            out[str(path.relative_to(ROOT))] = sorted(r.removeprefix(PREFIX) for r in refs)
    return out


def _archived_paths() -> list[Path]:
    return [JAPAN.joinpath(*name.split(".")) for name in ARCHIVED]


def _kept_src_files() -> list[Path]:
    archived = {p.with_suffix(".py") for p in _archived_paths()}
    folders = [p for p in _archived_paths() if p.is_dir()]
    return [
        p
        for p in sorted((SRC / "horsetrack").rglob("*.py"))
        if p not in archived and not any(f in p.parents for f in folders)
    ]


SCAN_CASES = {
    # (module the snippet is, the snippet, what the scan must find)
    "absolute import": (
        "horsetrack.cli",
        "import horsetrack.countries.japan.research.watch_confirm as wc\n",
        {"research.watch_confirm"},
    ),
    "from a package import the module": (
        "horsetrack.cli",
        "from horsetrack.countries.japan.studies import interactions\n",
        {"studies.interactions"},
    ),
    "from the module import a name": (
        "horsetrack.cli",
        "from horsetrack.countries.japan.research.plans_run import plans_run_app\n",
        {"research.plans_run"},
    ),
    "relative import of a sibling": (
        "horsetrack.countries.japan.research.nulls",
        "from . import watch_confirm\n",
        {"research.watch_confirm"},
    ),
    "relative import from a parent's module": (
        "horsetrack.countries.japan.research.nulls",
        "from ..models.speed_horse import HorseSpeed\n",
        {"models.speed_horse"},
    ),
    "relative import inside a package's __init__": (
        "horsetrack.countries.japan.models.v0",
        "from .nowcast_tn import nowcast_tn_app\n",
        {"models.v0.nowcast_tn"},
    ),
    "lazy import inside a function": (
        "horsetrack.countries.japan.research.nulls",
        "def f():\n    from horsetrack.countries.japan.research import watch_confirm as wc\n"
        "    return wc\n",
        {"research.watch_confirm"},
    ),
    "importlib target": (
        "horsetrack.cli",
        "import importlib\n"
        "m = importlib.import_module('horsetrack.countries.japan.models.exotic')\n",
        {"models.exotic"},
    ),
    "monkeypatch target of an attribute": (
        "tests.x",
        "T = 'horsetrack.countries.japan.research.ensemble.fit_live'\n",
        {"research.ensemble"},
    ),
    # what the scan must leave alone: kept modules whose names an archived one extends, prose
    "kept win5 beside the archived win5_study": (
        "horsetrack.cli",
        "from horsetrack.countries.japan.research import win5\n"
        "from horsetrack.countries.japan.research.win5_backfill import win5_history_command\n",
        set(),
    ),
    "kept speed beside the archived speed_horse": (
        "horsetrack.cli",
        "from horsetrack.countries.japan.models.speed import SpeedModel\n"
        "from horsetrack.countries.japan.studies import speed_run\n"
        "from horsetrack.countries.japan.board import ensemble_live\n",
        set(),
    ),
    "a docstring naming a module in prose": (
        "horsetrack.countries.japan.research.nulls",
        '"""Moved out of horsetrack.countries.japan.research.watch_confirm (#1227)."""\n',
        set(),
    ),
}


@pytest.mark.parametrize("case", sorted(SCAN_CASES))
def test_the_scan_finds_every_form_of_reference(case):
    module, source, want = SCAN_CASES[case]
    is_package = module == "horsetrack.countries.japan.models.v0"
    got = _references(source, module, is_package=is_package)
    assert {g.removeprefix(PREFIX) for g in got} == want


def test_the_archived_list_is_81_distinct_modules():
    assert len(ARCHIVED) == len(set(ARCHIVED)) == 81
    assert len(ARCHIVED_COMMANDS) == len(set(ARCHIVED_COMMANDS)) == 40
    assert not set(ARCHIVED_COMMANDS) & set(KEPT_COMMANDS)


# --------------------------------------------------------------------------- src/ and tests/


def test_no_archived_module_is_left_under_src():
    left = sorted(
        name
        for name, path in zip(ARCHIVED, _archived_paths(), strict=True)
        if path.with_suffix(".py").exists() or path.is_dir()
    )
    assert left == [], f"{len(left)} archived modules still under src/: {left}"


def test_no_kept_module_refers_to_an_archived_one():
    files = _kept_src_files()
    assert len(files) > 200, "premise: the scan reads the whole package"
    assert (SRC / "horsetrack" / "cli.py") in files
    assert (JAPAN / "research" / "nulls.py") in files
    found = _scan(SRC, files)
    assert found == {}, "kept modules referring to archived ones:\n" + json.dumps(found, indent=1)


# A test file that names an archived module only to make it unimportable (proving the kept code
# never loads it) is the one allowed reference, and only to the module it blocks.
BLOCKERS = {"tests/test_protocol_2_nulls.py": ["research.watch_confirm"]}


def test_no_test_file_refers_to_an_archived_one():
    files = [p for p in sorted(TESTS.rglob("*.py")) if p != Path(__file__).resolve()]
    assert len(files) > 100, "premise: the scan reads the whole suite"
    found = _scan(TESTS, files)
    left = {path: names for path, names in found.items() if names != BLOCKERS.get(path)}
    assert left == {}, "test files referring to archived modules:\n" + json.dumps(left, indent=1)


_SWEEP = """
import importlib, json, sys
names, archived = json.loads(sys.argv[1]), set(json.loads(sys.argv[2]))
failed = {}
for name in names:
    try:
        importlib.import_module(name)
    except Exception as exc:
        failed[name] = f"{type(exc).__name__}: {exc}"
print(json.dumps({"failed": failed, "loaded": sorted(archived & set(sys.modules))}))
"""


def test_every_kept_module_imports_without_loading_an_archived_one():
    names = [_module_name(p, SRC) for p in _kept_src_files()]
    assert "horsetrack.cli" in names and "horsetrack.countries.japan.research.nulls" in names
    proc = subprocess.run(
        [sys.executable, "-c", _SWEEP, json.dumps(names), json.dumps(sorted(ARCHIVED_FULL))],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        timeout=170,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["failed"] == {}, result["failed"]
    loaded = [n.removeprefix(PREFIX) for n in result["loaded"]]
    assert loaded == [], f"importing the kept modules loads {len(loaded)} archived ones: {loaded}"


# --------------------------------------------------------------------------- the CLI


def _app():
    from horsetrack.cli import app

    return app


def _command_paths(app) -> list[str]:
    """Every command path of the CLI tree ('japan', 'japan bets', 'japan bets check', ...)."""
    paths: list[str] = []

    def walk(command, prefix: tuple[str, ...]) -> None:
        for name, sub in sorted((getattr(command, "commands", None) or {}).items()):
            path = (*prefix, name)
            paths.append(" ".join(path))
            walk(sub, path)

    walk(typer.main.get_command(app), ())
    return paths


def test_root_help_and_every_command_help_exit_zero():
    app = _app()
    runner = CliRunner()
    root = runner.invoke(app, ["--help"])
    assert root.exit_code == 0, root.output
    assert "japan" in _plain(root.output)
    paths = _command_paths(app)
    assert len(paths) >= len(KEPT_COMMANDS), "premise: the walk reads the whole tree"
    failed = {}
    for path in paths:
        result = runner.invoke(app, [*path.split(), "--help"])
        if result.exit_code != 0 or "Usage" not in _plain(result.output):
            failed[path] = (result.exit_code, _plain(result.output)[-300:], repr(result.exception))
    assert failed == {}, failed


def test_every_kept_command_is_still_registered():
    paths = set(_command_paths(_app()))
    missing = [p for p in KEPT_COMMANDS if p not in paths]
    assert missing == [], f"kept commands no longer registered: {missing}"


def test_no_archived_command_is_registered_or_runs():
    app = _app()
    paths = _command_paths(app)
    left = sorted(
        p for p in paths if any(p == a or p.startswith(a + " ") for a in ARCHIVED_COMMANDS)
    )
    assert left == [], f"{len(left)} archived command paths still registered: {left}"
    runner = CliRunner()
    ran = {}
    for path in ARCHIVED_COMMANDS:
        result = runner.invoke(app, [*path.split(), "--help"])
        if result.exit_code == 0:
            ran[path] = _plain(result.output)[:120]
    assert ran == {}, f"archived commands still answer --help: {sorted(ran)}"
    mining = runner.invoke(app, ["japan", "mining", "--help"])
    assert mining.exit_code == 0 and "money-flow" in _plain(mining.output), mining.output
