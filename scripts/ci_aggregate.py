#!/usr/bin/env python3
"""The `verify` aggregate: green only when lint, plan and every shard passed and reconcile (#859).

    python3 scripts/ci_aggregate.py --needs '<toJSON(needs)>' --shards N --total N --results DIR

The required check `verify` runs `if: always()` after the lint, plan and shard jobs. It is red
unless every job it needs succeeded (a failure, cancellation, skip or missing result is red), each
shard 0..N-1 left its JUnit XML (DIR holds one downloaded artifact per shard, its directory name
ending in `shard-<index>`), no shard recorded a failure or an error, and the shards' testcases add
up to `--total`, the plan job's `pytest --collect-only -q` count, so no file ran twice or not at
all. Prints the shard counts and every reason it is red. Stdlib only, Python 3.10 and later.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

REQUIRED_JOBS = ("lint", "plan", "shards")
OUTCOMES = {"failure": "failed", "error": "errors", "skipped": "skipped"}
SHARD_DIR = re.compile(r"shard-(\d+)$")


def junit_counts(path: Path) -> dict[str, int]:
    """Testcase counts of one JUnit XML: collected, passed, failed, errors, skipped."""
    counts = dict.fromkeys(("collected", "passed", *OUTCOMES.values()), 0)
    for case in ET.parse(path).getroot().iter("testcase"):
        counts["collected"] += 1
        tags = {child.tag for child in case}
        outcomes = [key for tag, key in OUTCOMES.items() if tag in tags]
        for key in outcomes:
            counts[key] += 1
        if not outcomes:
            counts["passed"] += 1
    return counts


def decide(
    needs: Mapping[str, object],
    counts: Mapping[int, Mapping[str, int]],
    shards: int,
    total: int | None,
) -> list[str]:
    """Why the aggregate is red; empty when every job passed and the shards reconcile."""
    reasons = [f"{job}: not a job verify needs" for job in REQUIRED_JOBS if job not in needs]
    for job, info in needs.items():
        result = info.get("result") if isinstance(info, Mapping) else None
        if result != "success":
            reasons.append(f"{job}: {result or 'no result'}")
    for k in range(shards):
        if k not in counts:
            reasons.append(f"shard {k}: no results (its artifact or JUnit XML is missing)")
            continue
        for key in ("failed", "errors"):
            if counts[k].get(key, 0):
                reasons.append(f"shard {k}: {counts[k][key]} {key}")
    for k in sorted(set(counts) - set(range(shards))):
        reasons.append(f"shard {k}: results from a shard outside 0..{shards - 1}")
    if total is None:
        reasons.append("plan: gave no collected total")
    elif total <= 0:
        reasons.append(f"plan: the collected total is {total}, not a positive count")
    else:
        collected = sum(c.get("collected", 0) for c in counts.values())
        if collected != total:
            reasons.append(
                f"the shards ran {collected} tests, the plan job collected {total}: a file ran"
                " in more than one shard, in none, or collected differently"
            )
    return reasons


def _results(directory: Path) -> tuple[dict[int, dict[str, int]], list[str]]:
    """Counts per shard index from DIR's `*shard-<k>/junit.xml`, and what could not be read."""
    counts: dict[int, dict[str, int]] = {}
    problems: list[str] = []
    found = sorted(directory.iterdir()) if directory.is_dir() else []
    for artifact in found:
        match = SHARD_DIR.search(artifact.name)
        if not artifact.is_dir() or not match:
            continue
        k = int(match[1])
        if k in counts:
            problems.append(f"shard {k}: more than one artifact ({artifact.name})")
            continue
        junit = artifact / "junit.xml"
        if not junit.is_file():
            continue  # decide() reports the shard as missing
        try:
            counts[k] = junit_counts(junit)
        except ET.ParseError as exc:
            problems.append(f"shard {k}: unreadable JUnit XML {junit.name}: {exc}")
    return counts, problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--needs", required=True, help="toJSON(needs) of the verify job")
    parser.add_argument("--shards", type=int, required=True, help="the shard count")
    parser.add_argument("--total", required=True, help="the plan job's collected test count")
    parser.add_argument("--results", type=Path, required=True, help="the downloaded artifacts")
    args = parser.parse_args(argv)

    problems: list[str] = []
    try:
        needs = json.loads(args.needs)
    except json.JSONDecodeError as exc:
        needs, problems = {}, [f"--needs is not JSON: {exc}"]
    if not isinstance(needs, dict):
        needs, problems = {}, [f"--needs is not a JSON object: {args.needs!r}"]
    total = int(args.total) if args.total.strip().isdigit() else None
    counts, unreadable = _results(args.results)
    reasons = problems + unreadable + decide(needs, counts, args.shards, total)

    for k in sorted(counts):
        line = ", ".join(f"{n} {key}" for key, n in counts[k].items())
        print(f"shard {k}: {line}")
    if reasons:
        print("verify is red:")
        for reason in reasons:
            print(f"  {reason}")
        return 1
    print(f"verify: every job passed; the {args.shards} shards ran the {total} collected tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
