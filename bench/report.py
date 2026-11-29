"""Print the job's results and one machine-readable BENCH line."""

import collections
import json
import os
import pathlib
import re
import subprocess
import sys

out = pathlib.Path(sys.argv[1])
log = (out / "pytest.log").read_text().splitlines()
summary = next(
    (ln.strip("= ") for ln in reversed(log) if re.search(r"\d+ (passed|failed)", ln)), "?"
)
fails = sorted(
    {ln.split(" - ")[0].split(" ", 1)[1] for ln in log if ln.startswith(("FAILED ", "ERROR "))}
)
builds = collections.Counter()
if (out / "fixtures.csv").exists():
    for row in (out / "fixtures.csv").read_text().splitlines():
        w, fx, mod, *_ = row.split(",")
        builds[f"{mod}.{fx}"] += 1
mem = json.loads((out / "mem.json").read_text())
blas = subprocess.run(
    [
        sys.executable,
        "-c",
        "import numpy; b = numpy.show_config(mode='dicts')['Build Dependencies']['blas']; "
        "print(b['name'], b.get('version'))",
    ],
    capture_output=True,
    text=True,
).stdout.strip()
rec = {
    "variant": os.environ["VARIANT"],
    "repeat": int(os.environ["REPEAT"]),
    "elapsed_s": float((out / "elapsed").read_text()),
    "rc": int((out / "rc").read_text()),
    "summary": summary,
    "failed": fails,
    "builds": dict(sorted(builds.items())),
    "nproc": os.cpu_count(),
    "blas": blas,
    **mem,
}
print("Fixture builds:", json.dumps(rec["builds"], indent=1))
print("Memory:", json.dumps(mem))
print("BENCH " + json.dumps(rec, separators=(",", ":")))
