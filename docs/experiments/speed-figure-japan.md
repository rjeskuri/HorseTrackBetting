# Experiment report: the in-house speed figure (Japan, #1214, P1214)

Ticket #1214, epic #1185, wave 1 of the feature spec (`docs/feature-spec.md` 2.2). Does the in-house
speed figure, summarised as `figure_best3` of the form concept, order a JRA race's runners the way
they finish, out of sample? The figure is a feature, not a betting option: this report measures it
and adopts nothing, and no betting or staking rule follows from it.

The figure is computed from the frame's `runs` block (JRA-VAN form). Under D21 every result of this
study (correlations, intervals, counts and their sign) stays in the private report and the private
registry; this report names them only.

- Registry family `japan-speed-figure-v1`, spec sha256
  `2d599dfc3310640e3437c27266cb2ded3732b6ffb691f947395b7f164a6cd9fd`, frozen by
  `speed_figure_validation.run_validation` before any scored read. The spec is
  `speed_figure.SPEC` in `src/horsetrack/countries/japan/features/speed_figure.py`, as committed;
  the method is written out in `docs/specs/features.md` (the in-house speed figure).
- Scored once on 2026-12-05 with code at `3deb91d`: run id
  `6ef69e89191fd6fa6bda95a74e8c04e310171d809764425e65288341b7ad2c30`, hypothesis `P1214`, variant
  `v1`, listed (values withheld) in `docs/experiments/registry/japan/japan-speed-figure-v1.md`.
  Private report `reports/japan/speed-figure-validation-1214.md` under the data directory, written
  through `core.eval.reports.write_report(..., sources=("jravan",))`.
- Inputs: the form store at T-10 for 2005-2026 (built 2003-2026 at T-3 and T-10 by this ticket),
  and the finish positions of the same races from `runs`; development days only (the holdout was
  not opened).

## Hypothesis

Written into the frozen spec before the read. The null is the starting point: the per-race
Spearman correlation between `figure_best3` and finish order (a higher figure finishing better
counts as positive) averages zero over the development years 2005-2026. The figure is shown
useless as a ranking signal if the 95% interval of the mean, clustered by race day, includes zero
or lies below it.

## Variants tried

One variant, one run: `v1`, the frozen spec, summary `figure_best3` at T-10 (family size 1). The
correlations per year and overall, with their intervals, are in the private report and the
registry record (D21). No variant was scored before it or after it, and the spec was not changed
after the read.

## Alternatives rejected and why

- **A same-day track variant** (a par shifted by the day's own races): it uses the race's own
  day, which is published at the same time as the run's result, but it couples a run's figure to
  the other races of its card and would need a model of within-day drift. Left for a v2 family.
- **Beaten lengths instead of times**: a length's worth in seconds depends on pace and distance;
  times per km are on one scale and need no conversion table.
- **Per-cell going offsets**: too few races per (cell, going); one offset per (jurisdiction,
  surface, going) with a small ridge is identifiable from the start of the block.
- **A hard rolling window for the pars**: exponential decay (half-life 365 days) keeps every earlier
  race and moves smoothly when a course changes; a window drops a cell to nothing between seasons.
- **Weight-carried and class adjustments in the figure**: carried weight and class are separate
  form features (`carried_weight_change_kg`, `class_change`), so the model step can weigh them;
  folding them in would fix their price a priori.
- **Choosing the half-life on early folds** (spec 1.5): the 180-day form half-life and the 365-day
  par half-life are fixed a priori in this first family; a search over them would be a new family
  with its variants counted.

## What this rules out

Measured, not adopted: the mean per-race Spearman of `figure_best3` against finish order, with its
day-clustered 95% interval, overall and per year, is in the private report and registry record
named above. Whether that interval excludes zero is stated there and not here (D21). The figure is
a feature: it has no return per ¥100 of its own, and its worth to a priced option is measured when
a model that uses it is scored against the final price.

## Leaderboard rows

None. The figure and the form concept are features; no option id is added, and none is ranked.

## Follow-ups filed

None filed by this pull request. Proposed (for the owner to file or decline):

- A v2 figure family with a same-day track variant, scored against this one on the same years.
- The form half-life chosen on early folds (spec 1.5) as a counted variant search.
- Jockey and trainer changes to a better or worse one by A/E, with wave 2's connections concept.
