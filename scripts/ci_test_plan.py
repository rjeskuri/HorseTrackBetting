#!/usr/bin/env python3
"""CI's duration-balanced shard plan: which test files each of the SHARDS jobs runs (#859).

    python3 scripts/ci_test_plan.py --shard K              # shard K's files, one per line
    python3 scripts/ci_test_plan.py --check COLLECTION     # the plan against a collection

Every shard job recomputes the plan for its own index, so the plan is a pure function of the test
files under `tests/` and the committed manifest `.test-durations.json` (seconds per test file,
written by scripts/durations_manifest.py). Greedy longest-processing-time: the files in descending
recorded cost, equal costs by path, each to the shard with the least total so far, equal loads to
the lowest index. A file the manifest does not list (a new test) weighs `default_weight`, the
manifest's mean floored at its median, and is never left out.

`--shard K` refuses (non-zero, no path printed) an unknown or empty shard: pytest given no file
would run all of `testpaths`. `--check COLLECTION` reads `pytest --collect-only -q` output and
exits non-zero, naming each file, unless every collected file is planned exactly once and nothing
else is; on success it prints `collected=<items>` on stdout (the plan job appends it to
`$GITHUB_OUTPUT`, the total the `verify` aggregate reconciles the shards to) and the shard loads on
stderr. Stdlib only, Python 3.10 and later.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

SHARDS = 4
REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ".test-durations.json"
EMPTY_MANIFEST_WEIGHT = 1.0


def default_weight(manifest: Mapping[str, float]) -> float:
    """The weight of a file the manifest lacks: the mean recorded cost, at least the median.

    The mean is a new file's expected cost; flooring it at the median keeps it conservative when
    a few cheap outliers pull the mean down. An empty manifest gives every file the same weight.
    """
    values = list(manifest.values())
    if not values:
        return EMPTY_MANIFEST_WEIGHT
    return max(statistics.fmean(values), statistics.median(values))


def plan(
    files: Iterable[str],
    manifest: Mapping[str, float],
    shards: int = SHARDS,
    missing_weight: float | None = None,
) -> list[list[str]]:
    """`shards` lists of files, list k being shard k, each file in exactly one list.

    A file weighs its manifest value, else `missing_weight` when given (0 included), else
    `default_weight(manifest)`. Manifest entries for files not in `files` are ignored. Each list
    keeps the order its files were placed in, heaviest first.
    """
    if shards < 1:
        raise ValueError(f"shards must be at least 1, got {shards}")
    if missing_weight is None:
        missing_weight = default_weight(manifest)
    weights = {f: manifest[f] if f in manifest else missing_weight for f in set(files)}
    loads = [0.0] * shards
    out: list[list[str]] = [[] for _ in range(shards)]
    for path in sorted(weights, key=lambda p: (-weights[p], p)):
        k = min(range(shards), key=lambda i: (loads[i], i))
        out[k].append(path)
        loads[k] += weights[path]
    return out


def check_coverage(plan: Sequence[Sequence[str]], inventory: Iterable[str]) -> list[str]:
    """The plan's problems against the files it must cover; empty when each is planned once."""
    wanted = set(inventory)
    shards_of: dict[str, list[int]] = {}
    for k, shard in enumerate(plan):
        for path in shard:
            shards_of.setdefault(path, []).append(k)
    problems = []
    for path in sorted(wanted | set(shards_of)):
        where = shards_of.get(path, [])
        if path not in wanted:
            problems.append(f"{path}: planned (shards {where}) but not in the inventory")
        elif not where:
            problems.append(f"{path}: missing from the plan")
        elif len(where) > 1:
            problems.append(f"{path}: planned {len(where)} times (shards {where})")
    return problems


def inventory(root: Path) -> list[str]:
    """The sorted, root-relative paths of the files under root/tests pytest's defaults collect."""
    tests = root / "tests"
    found = {*tests.rglob("test_*.py"), *tests.rglob("*_test.py")}
    return sorted(p.relative_to(root).as_posix() for p in found if p.is_file())


def parse_collection(text: str) -> dict[str, int]:
    """Collected items per file from `pytest --collect-only -q`: the leading node-id lines."""
    counts: Counter[str] = Counter()
    for line in text.splitlines():
        node = line.strip()
        if not node:
            if counts:
                break
            continue
        if "::" not in node:
            break
        counts[node.split("::", 1)[0]] += 1
    return dict(counts)


def _manifest(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object of test file -> seconds")
    for name, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: {name} has a non-numeric cost {value!r}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{path}: {name} has an invalid cost {value!r}")
    return data


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="the repository to plan")
    parser.add_argument("--manifest", type=Path, help=f"default: <root>/{MANIFEST}")
    parser.add_argument("--shards", type=int, default=SHARDS, help=f"default: {SHARDS}")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--shard", type=int, metavar="K", help="print shard K's files (0-based)")
    action.add_argument("--check", type=Path, metavar="COLLECTION", help="collect-only -q output")
    args = parser.parse_args(argv)
    if args.shards < 1:
        parser.error(f"--shards must be at least 1, got {args.shards}")
    manifest_path = args.manifest or args.root / MANIFEST
    try:
        manifest = _manifest(manifest_path)
    except (OSError, ValueError) as exc:
        print(f"ci_test_plan: cannot read the manifest: {exc}", file=sys.stderr)
        return 2
    shards = plan(inventory(args.root), manifest, args.shards)

    if args.shard is not None:
        if not 0 <= args.shard < args.shards:
            print(f"ci_test_plan: no shard {args.shard} of {args.shards}", file=sys.stderr)
            return 2
        if not shards[args.shard]:
            print(f"ci_test_plan: shard {args.shard} of {args.shards} is empty", file=sys.stderr)
            return 1
        print("\n".join(shards[args.shard]))
        return 0

    try:
        collected = parse_collection(args.check.read_text())
    except OSError as exc:
        print(f"ci_test_plan: cannot read the collection: {exc}", file=sys.stderr)
        return 2
    problems = check_coverage(shards, collected)
    if not collected:
        problems.insert(0, f"{args.check}: no collected test node ids")
    if problems:
        print("ci_test_plan: the plan does not cover the collected files exactly:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    weight = default_weight(manifest)
    for k, shard in enumerate(shards):
        load = math.fsum(manifest.get(f, weight) for f in shard)
        items = sum(collected[f] for f in shard)
        print(f"shard {k}: {len(shard)} files, {items} tests, {load:.0f}s", file=sys.stderr)
    print(f"collected={sum(collected.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
