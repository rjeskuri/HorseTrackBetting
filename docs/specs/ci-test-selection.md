# CI runs, the `slow` marker and shadow test selection

Ticket #865, epic #857 (CI under 15 minutes). The required check is the whole suite plus lint on
every pull request: the `verify` job in `.github/workflows/ci.yml`, since #859 the aggregate of the
lint, plan and four test-shard jobs (`docs/architecture.md`, view 5a); `scripts/verify.sh` runs the
same in one local run. Everything below is scheduling and reporting around it.

## Full-suite runs

`ci.yml` runs the same jobs behind `verify` on three events:

| Event | When | Purpose |
| --- | --- | --- |
| `pull_request` | every PR push | the required check |
| `push` to `main` | after each land | main stays green with every PR merged together |
| `schedule` | nightly, 17:37 UTC | catches drift no diff causes (dates, dependencies, runner images) |

The concurrency group is per ref; only pull-request runs cancel an older run in progress. On `main`
a run in progress always finishes, and GitHub keeps one pending run per group, so a burst of lands
tests the latest `main`.

## The `slow` marker

`slow` is registered in `pyproject.toml` (`--strict-markers` refuses an unregistered one). It marks
a test whose measured cost is high, so CI can schedule it (for example first, or on its own worker)
and report its time. It never deselects: no required run uses `-m "not slow"`, in `addopts`,
`scripts/verify.sh` or the CI jobs behind `verify`, and `tests/scripts/test_ci_parallel.py` checks
that.

A test gets the marker only from a measurement (the per-test timings of #858), and each marked test
is listed here with:

| Test | Owner | Reason | Cost budget | Measured |
| --- | --- | --- | --- | --- |
| (none yet: marking waits for #858's timings) | | | | |

- Owner: the ticket or module that owns the test and answers for its cost.
- Reason: why the test is expensive and why it cannot be cheaper (a real fit, a large synthetic
  store, a subprocess).
- Cost budget: the wall time it may take on the CI runner. A marked test over its budget is a
  follow-up ticket to make it cheaper or to raise the budget with a reason; it is never skipped.

## Shadow test selection

`scripts/select_tests.py` maps a diff to the tests it affects. On every pull request the
non-required `select` job runs it against `origin/<base branch>` and writes the report to the job
summary, beside the full `verify` run. The job has `continue-on-error: true` and `verify` does not
wait on it, so it never gates. The required gate stays the full suite until the owner changes that
policy on a later ticket; the reports are the evidence for that decision.

```
python3 scripts/select_tests.py [--repo-root DIR] [--base REF] [--json]
```

Without `--base` it reads the changed paths from stdin; with `--base REF` it runs
`git diff --name-only --no-renames REF...HEAD`, so a rename lists the old and the new path. It is
stdlib only and always exits 0.

Rules, path by path; one full-suite path makes the whole selection full suite:

| Changed path | Selects |
| --- | --- |
| `tests/**/test_*.py` | itself (a deleted test selects nothing) |
| `tests/**/conftest.py` | every test in its directory and below; the root `tests/conftest.py` is full suite |
| a `.py` under `src/` | every test that imports it, directly or through `src/` modules, test helpers and conftests; a deleted module too |
| any other `.py` under `tests/` (a helper) | the tests that import it |
| `pyproject.toml`, `uv.lock`, `.github/workflows/*`, `scripts/verify.sh`, a `.yaml`/`.yml` under `src/` | full suite |
| a file under `tests/fixtures/` or `scripts/`, a non-Python file under `src/` (JS, HTML) | the tests whose text names its basename; full suite when none does |
| a path under `docs/` | the tests whose text names its path or basename; never full suite on its own |
| anything else | full suite (unknown) |

Every selection also includes the protected checks: `tests/core/eval/test_holdout.py` (the locked
holdout and its log), `tests/core/eval/test_reports.py` (D21: no licensed-source output in the
repository) and `tests/test_public_tree.py` (the public-tree guard).

Imports are read with a line scan, not a parse, so the whole tree reads in about a second. Its
errors widen the selection (an import inside a string counts) rather than narrow it; an import the
scan cannot see (a module loaded by a string name, an import after `;`) is the selection's known
blind spot, which the full run beside it shows.
