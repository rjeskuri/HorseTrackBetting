"""Sample the summed RSS of a process tree every ~1 s; stop it on memory trouble."""

import json
import os
import signal
import subprocess
import sys
import time

root, out = int(sys.argv[1]), sys.argv[2]


def meminfo():
    """(available %, swap used MB) on Linux; (-1, 0) elsewhere."""
    try:
        d = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0])
        return 100 * d["MemAvailable"] / d["MemTotal"], (d["SwapTotal"] - d["SwapFree"]) / 1024
    except OSError:
        return -1, 0.0


def tree():
    rows = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True
    ).stdout.splitlines()
    kids, rss = {}, {}
    for r in rows:
        p = r.split()
        if len(p) != 3:
            continue
        pid, ppid, kb = map(int, p)
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = kb
    seen, stack = [], [root]
    while stack:
        p = stack.pop()
        if p in rss:
            seen.append(p)
        stack.extend(kids.get(p, []))
    return {p: rss[p] for p in seen}


_, base_swap = meminfo()
st = {
    "peak_tree_mb": 0,
    "peak_proc_mb": 0,
    "max_procs": 0,
    "base_swap_mb": round(base_swap),
    "max_swap_mb": round(base_swap),
    "min_avail_pct": 100.0,
    "memory_failure": None,
    "samples": 0,
}
load = []
while True:
    t = tree()
    if not t:
        break
    st["peak_tree_mb"] = max(st["peak_tree_mb"], round(sum(t.values()) / 1024))
    st["peak_proc_mb"] = max(st["peak_proc_mb"], round(max(t.values()) / 1024))
    st["max_procs"] = max(st["max_procs"], len(t))
    st["samples"] += 1
    avail, sw = meminfo()
    load.append(os.getloadavg()[0])
    st["max_swap_mb"] = max(st["max_swap_mb"], round(sw))
    if avail >= 0:
        st["min_avail_pct"] = round(min(st["min_avail_pct"], avail), 1)
        if avail < 4:
            st["memory_failure"] = f"available {avail:.1f}% swap {sw:.0f}MB"
            for p in t:
                try:
                    os.kill(p, signal.SIGTERM)
                except OSError:
                    pass
            break
    time.sleep(1)
st["mean_load1"] = round(sum(load) / len(load), 1) if load else None
st["max_load1"] = round(max(load), 1) if load else None
json.dump(st, open(out, "w"), indent=1)
