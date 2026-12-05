# Experiment report: the connections concept's half-life and prior strength (Japan, #1236, P1236)

Ticket #1236, epic #1185, wave 2 of the feature spec (`docs/feature-spec.md` 2.3). The concept
`connections` stores the jockey's and the trainer's decayed, shrunk rates and A/E; spec 1.5 asks for
one half-life and one prior strength per concept, chosen on early folds and then frozen. This
report covers that choice. The concept is a set of features, not a betting option: nothing is
adopted, and no betting or staking rule follows from it.

The tuning reads the frame's `runs` block (JRA-VAN form). Under D21 every result (losses, their
differences, counts) stays in the private reports and the private registry; this report names
them only.

- Registry family `japan-connections-v1`. The spec is `connections.SPEC` in
  `src/horsetrack/countries/japan/features/connections.py`, as committed, frozen by
  `connections.freeze_spec()` with sha256
  `5834c5a66c024e757968e0f0827730fc71d8c49dad14329b32fd8a4e0bcf5610` after the tuning and before the
  build: it records the chosen values with the grid searched, the cutoff, the rides counted, the
  price bands and the objective. The method is written out in `docs/specs/features.md` (the
  connections concept).
- Tuned on 2026-12-06 by `connections.run_tuning`: 56 variants with code at `c88c6c9` (the first
  grid), then 16 with code at `78bdf94` (the prior grid's extension), hypothesis `P1236`, variants
  `h<half-life>-k<prior>`, listed (values withheld) in
  `docs/experiments/registry/japan/japan-connections-v1.md`. The chosen point is variant
  `h730-k100`, run id `7f530c6c8267236c291eec5c402110cc2b3692c2f90b9d3914809d7d3f4af99f`.
- Private reports under the data directory, written through
  `core.eval.reports.write_report(..., sources=("jravan",))`:
  `reports/japan/connections-tuning-1236.md` (the first grid, losses pooled and per fold),
  `reports/japan/connections-tuning-1236-prior-extension.md` (the extension) and
  `reports/japan/connections-coverage-1236.md` (the built store's rows, coverage and reasons by
  year at T-3 and T-10).
- Inputs: the JRA rides of `runs` before 2013-01-01 (development days; the holdout was not opened).
  After the freeze the concept was built 2003-2026 at T-3 and T-10 with
  `horsetrack japan features build --concept connections` (code at `fd8fe66`), and the live
  builder matched the history build (`parity`) on four development days of 2010 and 2026 at both
  decision times.

## Hypothesis

The decayed, shrunk rates forecast a person's next ride better at some half-life and prior strength
than at others; the grid's best point by the objective below is the one frozen. The null, the
starting point: the half-life and the prior do not matter (every grid point forecasts equally well),
in which case the frozen point is an immaterial but fixed choice.

**Objective** (in the frozen spec): chronological CV over calendar-year folds of the rides before
`tuned_until` (the first year history only), each ride forecast from the rides of earlier days only;
the pooled mean Bernoulli log loss of four forecasts of the ride's win: the jockey's and the
trainer's shrunk win rate, and q (the ride's normalised final price) times their shrunk A/E, clipped
to [1e-6, 1 - 1e-6]. Lowest wins; the first in grid order on a tie.

**Cutoff** `tuned_until` 2013-01-01: every tuning row precedes every quarter a wave-1 study scores
on: the training-span test's (#1216, from 2016-Q1), the country fold scheme's (from 2020-Q1) and the
missing-value study's (#1215, to be pre-registered around the 2014-06-07 reform, the Team-Nave start
and recent years: a quarter spanning the reform starts in 2014, and a pre-reform comparison quarter
in 2013 still follows the cutoff).

**Rides**: JRA only (`SPEC["jurisdictions"]`). NAR and overseas rows in `runs` carry other bodies'
codes for the people (almost none match a JRA licensee's), the block holds only part of their fields
(the horses JRA-VAN keeps form for, so their win rates are biased) and no price (so no A/E). They
still count as the horse's history: debut, layoff, transfer, class drop and the run and campaign
indices read every jurisdiction.

## Variants tried

72 variants, none failed, all on the same folds (calendar years of the JRA rides before 2013-01-01,
pooled by ride, so the sparse years before 1986 weigh by their few rides):

- Run 1 (`c88c6c9`): half-lives 30, 60, 120, 180, 365, 730, 1460, 2920 days x priors 1, 2, 5, 10, 20,
  50, 100 decayed starts (56). Its best prior sat on the grid's edge (100) for the longer
  half-lives, so the grid did not bracket the optimum.
- Run 2 (`78bdf94`): the same half-lives x priors 200 and 500 (16). Over the union (8 x 9) the best
  point, half-life 730 days and prior 100 starts, is interior on both axes.

Each record holds the pooled loss and the loss per yearly fold, without an interval: the tuning
selects a hyperparameter, it ranks no option. The per-fold differences of every variant to the
chosen point, which show how consistently it wins across the dense years from 1986, are in the private
reports. A record's `best_in_run` (`chosen` in run 1) note names the best point within its own run's
grid.

## Alternatives rejected and why

- **Scoring top 3 too**: top-3 finishes are steadier than wins, so they pull toward a long memory
  whatever the win signal says; the spec's primary metric scores the winner, and top 3 shares the
  chosen h and k.
- **A within-race conditional logit as the objective**: it needs fitted coefficients inside each
  fold and scores the rates only through a model; the per-ride forecasts score each rate directly
  as an estimate of the person's next ride, and q x A/E scores the A/E against the market.
- **A half-life and prior per cell or per stat**: spec 1.5 and the ticket's ruling give one per
  concept; small cells (the pair, the situations) take the overall cells' choice.
- **Counting NAR rides**: see Rides above; A/E would be JRA-only anyway.
- **A later cutoff** (2016): it would overlap the reform quarters the missing-value study is to
  score. **An earlier one** (2010): three fewer years of the modern era for no gain in safety.
- **Undecayed population means**: the shrinkage target would lag the drift in field sizes; the
  population is decayed with the same weights as the person.
- **Hard windows**: spec 1.5 allows none here.

## What this rules out

Measured, not adopted: the pooled and per-fold losses of the 72 variants are in the private reports
and the records named above, the choice (730 days, 100 starts) in the committed spec. Whether the
loss surface is flat enough to leave the null standing is stated there and not here (D21). The
tuning says nothing about whether the concept adds to the market: that is measured when a model that
uses it is scored against the final price (the wave-2 missing-value study, #1240).

## Leaderboard rows

None. The concept is a set of features; no option id is added, and none is ranked.

## Follow-ups filed

Each follow-up is on a ticket; the proposed ones wait for the owner to promote them.

- #1240 (wave 2 of the missing-value study; #1215 is wave 1), posted as a constraint on the existing
  ticket: the study pre-registers no scored quarter before 2013-Q1, so the connections tuning rows
  stay out of every scored quarter.
- #1252 (proposed, under epic #1185): fold-clustered intervals on the tuning variants' loss
  differences to the chosen point, from the records' per-fold metrics.
- #1234 (proposed): the jockey and trainer change by A/E can now read `jockey_ae` and `trainer_ae`.
