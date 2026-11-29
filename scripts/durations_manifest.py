"""Write the per-test-file durations manifest from a pytest JUnit XML (#858).

    uv run python scripts/durations_manifest.py test-results/junit.xml --output .test-durations.json

Sums every testcase's `time` (passed, failed, errored or skipped) per test file, the file derived
from the testcase's `classname`: its dotted path up to the last segment naming a test module
(`test_*` or `*_test`). The output is a JSON object with sorted keys, so the same run always gives
the same bytes. CI uploads the JUnit XML as an artifact; the committed `.test-durations.json` is
what the shard planner reads.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _is_module(segment: str) -> bool:
    return segment.startswith("test_") or segment.endswith("_test")


def module_path(classname: str) -> str | None:
    """`tests.core.test_x.TestY` -> `tests/core/test_x.py`; None when no segment is a module."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        if _is_module(parts[end - 1]):
            return "/".join(parts[:end]) + ".py"
    return None


def durations(junit: Path) -> dict[str, float]:
    times: dict[str, list[float]] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        # A module that failed to collect has an empty classname and its dotted path as the name.
        file = module_path(case.get("classname") or case.get("name") or "")
        if file is not None:
            times.setdefault(file, []).append(float(case.get("time") or 0.0))
    return {file: round(math.fsum(values), 3) for file, values in sorted(times.items())}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit", type=Path, help="the JUnit XML pytest wrote (--junitxml)")
    parser.add_argument("--output", type=Path, required=True, help="the manifest to write")
    args = parser.parse_args(argv)
    manifest = durations(args.junit)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"{args.output}: {len(manifest)} test files, {math.fsum(manifest.values()):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
