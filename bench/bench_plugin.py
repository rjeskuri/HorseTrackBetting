"""Log builds of the heavy module-scoped fixtures (benchmark for #860)."""

import os
import time

import pytest

MODULES = {"test_v0_calibration", "test_v0_residual", "test_tier2_log_readers", "test_interactions"}
LOG = os.environ.get("BENCH_FIXLOG")


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    t0 = time.perf_counter()
    yield
    if not LOG or fixturedef.scope != "module":
        return
    mod = getattr(request, "module", None)
    name = getattr(mod, "__name__", "").rsplit(".", 1)[-1]
    if name not in MODULES:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(LOG, "a") as fh:
        fh.write(
            f"{worker},{fixturedef.argname},{name},{fixturedef.scope},"
            f"{time.perf_counter() - t0:.2f}\n"
        )
