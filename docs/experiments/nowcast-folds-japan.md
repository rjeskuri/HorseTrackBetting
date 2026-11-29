# Experiment report: the drift nowcast refitted per walk-forward fold at the boards' real ages (Japan, #794)

Ticket #794 (epic #790). #116's drift nowcast (`NowcastV0`, D8's "fitted average drift by odds band and horizon")
is refitted once per D9 quarter on the JRA-VAN days before that quarter's embargo, with its cells at the ages the
history boards really have (T-11 and T-6, #792), so that #798 and #799 can read a nowcast that never saw the day
it is used on. The fits are a model component, not a betting option: **nothing is adopted** (D16), no holdout is
opened, and the fold fits do not replace the shipped `current.json` (the live-fit task moves it).

**Every figure is withheld (D21).** The fits, the era offsets, the diagnostics and the per-day statistics are built
on JRA-VAN prices. This report says what was run, where its outputs live and which registry family holds each
result; it gives no value, interval, count of pairs or sign from them.

## Owner decisions used

- Decision 3b (#794's request): refit the nowcast walk-forward per quarterly fold (`core.eval.folds.walk_forward`
  under `countries/japan/config/folds.yaml`), on the boards' real ages.
- Decision 3a (#792): a JRA-VAN row reaches a board `lag_s` after its stamp, and a row stamped inside
  `post_close_min` of the post is on no board (the private lag file `reports/jravan-board-lag.json`, #791).
- The owner's answer on #794 (2026-11-29): the scored walk-forward quarters stay from 2020-Q1; pre-2014 races add
  training only, with the era term.
- D9 (quarterly, expanding, one-week embargo), D10 as amended (the price era from 2014-06-07), D14 (holdout days
  are dropped by file name and never opened), D21.

## Method

- **Pairs.** Per race and pool (WIN, PLACE) of a day file, the board named T-age is
  `board.snapshot.history_checkpoint` (ages 11 and 6, the minutes from the board's stamp to the post) and the final
  board is each combination's latest row. A pair is a runner priced on both; its move is y = ln O_final − ln O_age
  on the low figure, in the cell (pool, age, band) with nowcast_v0.yaml's bands. `max_board_age_s` is not applied
  (the boards are read at their real ages, not at a D2 label), and each manifest says so.
- **Sufficient statistics.** Each day keeps (n, Σy, Σy²) per cell and per (pool, age); a fold fit adds the days on
  or before its train end and applies `NowcastV0.fit`'s shrinkage from the sums (the tests pin the fold fits to the
  one-shot `NowcastV0.fit` on the same days). The day statistics are cached under
  `$HORSETRACK_DATA_DIR/features/japan/nowcast_stats/`, keyed by the file's sha256, the lag, the pools, the ages
  and the bands.
- **Folds.** `walk_forward` over the development days from 2014-06-07, so both variants score the quarters from
  2020-Q1; each fold fits at its embargoed `train_end`.
- **Era term (full-era only).** Per (pool, age), one additive offset δ for the pre-2014 days, fitted by least
  squares jointly with the band means (exact from the sums); each pre-2014 move is shifted by −δ before the cells
  and σ0. The offsets of every fold are in its manifest entry and registry record.
- **Wide.** The JRA-VAN series has no Wide pool. A fold fit's Wide cell at age a is the logged-days fit's cell
  (the fit `current.json` names) at `bucket_for(a, its grid)`, relabelled to a; σ0 likewise.
- **Diagnostics (D8).** Per fold, on its test-window days: the mean log predictive density of the fit and of the
  random walk (the same cells with μ = 0), their gain with a 95% interval clustered by race day, and PIT coverage
  of the central 50% and 90% intervals for both; per pool × age and over all pairs.

## Hypothesis

The fitted drift, refitted on earlier days only, predicts each test quarter's final prices from the T-11 and T-6
boards better than the random walk: the lpd gain is above zero, with its day-clustered interval excluding zero, and
the PIT coverage of the 50% and 90% intervals is near nominal. The null (the starting point) is a gain whose
interval covers zero. A gain interval below zero, or coverage far from nominal, would show the drift miscalibrated
out of sample. The full-era variant adds the pre-2014 days through the era term; whether that changes a fold's
test-window score against reform is read from the paired records of the same fold.

## Variants tried

Both variants share the scored folds (one per quarter with development days, 2020-Q1 to 2026-Q4) and the
evaluation (each fold's own test-window days). Each fold is one registry record of family
`japan-v0-nowcast-folds-v1`, a fold without a fit a failed one; the intervals are in the private records.

- `reform`: training from 2014-06-07, no era term.
- `full-era`: training from the first JRA-VAN day file, pre-2014 moves through the era term.

## Run

- Commands: `uv run horsetrack japan nowcast-fit --folds --variant reform`, then `--variant full-era`, at git
  `e241510` (2026-11-29), on the development day files only (no holdout day file was opened).
- The family's spec (`nowcast_folds.family_spec`) was frozen by the first run before any day file was read: spec
  sha256 `97a7082d3d601846d898f61f56182f2841c4c17e613d2ae603fa25f5f37af2af`.
- 56 records, all scored: 28 folds per variant, one per quarter from 2020Q1 to 2026Q4, variants `reform:<quarter>`
  and `full-era:<quarter>`, sources jravan, ticket 794.
- Private outputs, written through `write_report` with the source jravan:
  `$HORSETRACK_DATA_DIR/models/japan/v0/folds/<variant>/nowcast-<fit_id>.json` (one per fitted fold) and
  `$HORSETRACK_DATA_DIR/models/japan/v0/folds/<variant>/manifest.json` (per fold: train end, the days read, the test
  days, the fit id, the run id, the era offsets for full-era). The committed summary
  `docs/experiments/registry/japan/japan-v0-nowcast-folds-v1.md` lists the records with every value withheld.
- `current.json` and every file beside it are not written.

## Alternatives rejected and why

- **The in-sample one-shot fit** (`nowcast-fit --from-store`, which `research/predicted_final.py` scores as
  `in-sample:development-days`): every scored day is in its training, so its scores look ahead.
- **Cells at the D2 labels T-10 and T-5:** the history boards are stamped 11 and 6 minutes out (#792); keying them
  at 10 and 5 misstates each board's age.
- **A pooled full-era fit without the era term:** the pre-2014 prices moved under another regime (D10); pooling
  would shift every cell by the era's common drift. The tests' fixture gives the pre-2014 days a drift of their own
  and the pooled fit differs from the era-shifted one.
- **An era offset per (pool, age, band):** it would reproduce the reform cell means exactly, so the pre-2014 days
  would add nothing to them; one offset per (pool, age) removes the era's level and keeps their band shape.
- **The Wide cells copied unchanged:** the logged fit's grid is D2's, with no tau 11 or 6, so a fold fit's Wide
  draws at its ages would have no cell of their own.

## What this rules out

The per-fold records hold, for each pool × age and over all pairs, whether the fitted drift's lpd gain over the
random walk has an interval excluding zero, and how far the PIT coverage is from nominal; figures withheld. This
is a measurement, not a verdict: no fold fit is adopted, and the shipped nowcast is unchanged.

Limits, stated so the fold fits are not over-read:

- The Wide cells are not walk-forward: they come from the logged days of the fit `current.json` names, which lie
  after every scored quarter. Wide scores on these folds are in-sample for Wide.
- The final board is each combination's latest row in the JRA-VAN series, as the store marks `is_final_capture`.
- The run's lag is the measured lag file of #791 at the time of the run; its values are in the private records.

## Leaderboard rows

None. The fold fits are a component of the predicted-final rules (#798, #799), not an option with a return per
¥100; the rows those tickets add carry the return.

## Follow-ups filed

None yet. Candidates for the orchestrator: a walk-forward Wide fit once the logged history spans scored quarters;
#798 and #799 reading `FoldNowcasts.nowcast_for` for their `predicted_final@T-11` and `@T-6` rows.
