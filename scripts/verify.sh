#!/bin/sh
# The whole suite plus lint for HorseTrackBetting: CLAUDE_VERIFY_CMD, the stop hook and CI run this.
# Each check on its own line, so `set -e` stops at the first failure.
set -eu
cd "$(dirname "$0")/.."

uv run ruff check .
uv run ruff format --check .
# #860: BLAS threads at 1, or 4 workers x 4 OpenBLAS threads oversubscribe the 4-vCPU runner.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run pytest -q -n 4 --dist load --junitxml=test-results/junit.xml --phase-timings=test-results/phase-timings.json

echo VERIFY OK
