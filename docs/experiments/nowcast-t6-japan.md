# Experiment report: the final Win price predicted at T-6 from the board, the T-11 move and the race type, flat races (Japan, #1050)

Ticket #1050 (epic #1022). The owner asked on 2026-12-01 for a prediction of the final odds from the T-6 board
that also reads the move from T-11 and the race's class, surface and field size, with jump races out of the
ensemble. Today's `ln_q_proj` at T-6 comes from #794's drift nowcast refitted per fold
(`models/v0/nowcast_folds.py`): one cell mean per (pool, age, odds band), with no runner path and no race type.
This study fits six variants of a T-6 Win nowcast per walk-forward fold on flat races, scores each against #794's
fold nowcast and the random walk, and exports every variant's out-of-fold `ln_q_proj_t6v1` for #1025, #1027 and
#1045's v2. The nowcast is a model component, not a betting option: **nothing is adopted** (D16, D19), no holdout
is opened, and nothing the live shadow reads is changed.

**Every figure is withheld (D21).** The boards, the targets, the cards and the winners are JRA-VAN data. This
report says what was run, where its outputs live and which registry family holds each result; it gives no value,
interval, count of rows or races, or sign from them. The figures are in the private report named under Run.

## Owner decisions used

- The owner's request on #1050 (2026-12-01): the T-6 prediction reads the T-11 move, the race class, the surface
  and the field size; "Get jumps out of the ensemble", so the model is flat only.
- Decision 3a (#792): a JRA-VAN row reaches a board `lag_s` after its stamp, and a row stamped inside
  `post_close_min` of the post is on no board (the private lag file `reports/jravan-board-lag.json`, #791).
- The owner's answer on #794 (2026-11-29): scored quarters from 2020-Q1; pre-2014 races train only, through the
  era term (D10 as amended).
- D7 (meeting bootstrap, 95%, one-sided), D9 (quarterly, expanding, one-week embargo), D14 (holdout days dropped
  by file name, never opened), D16 and D19 (rank, not adopt), D21.

## Method

- **Rows.** Per JRA-VAN development day file (WIN and PLACE rows, column-scoped), the boards T-11 and T-6 are
  `board.snapshot.history_checkpoint` at their real ages under the lag file, read exactly as #794's `day_stats`
  reads them, and the final is each combination's latest row. One row per flat runner priced on the T-6 Win
  board. The target is y = ln O_final − ln O_T6; a runner without a final price keeps its row (it is predicted
  and stays in its race's q_proj) but is never trained or scored on y. Left out and counted: jump races (card
  surface `jump`), races without a card row, races without one post time and races without a T-6 Win board.
- **Features.** ln O_T6 and its band (`nowcast_v0.yaml`'s cut points); the move m = ln q(T-6) − ln q(T-11), each
  q = 1/O normalised over its own board's priced Win runners (a runner scratched between the boards stays in
  T-11's sum), NaN without a T-11 price; m's rank in the race; the card's race_class grouped by
  `config/race_types.yaml` ({DEBUT}, {MAIDEN}, {C1}, {C2}, {C3}, {OP, L}, {G1, G2, G3}); the card's surface; the
  field band of the runners priced at T-6 (≤ 10, 11–14, 15–18); the pre-2014 indicator (the era term). No
  feature reads a row stamped after T-6 or the final; the tests pin it with late rows made wild and with the late
  rows and the final replaced.
- **Folds.** `walk_forward` under `config/folds.yaml` over every development day file's day from 2014-06-07 (the
  folds of #794's full-era `FoldNowcasts`); each fold fits on the rows with a y of the days on or before its
  embargoed train end, pre-2014 days included, and predicts its test quarter.
- **Projection.** ln Ô = ln O_T6 + ŷ; q_proj = 1/Ô normalised over the race's runners priced at T-6
  (decision-time information only).
- **Scoring.** Per fold on its test days, every variant against #794's full-era fold nowcast of the same quarter
  (its WIN T-6 cell mean by band, projected the same way) and the random walk (q_T6): the RMSE of y; per race
  KL(q_final ‖ q_proj) over the runners with a final price; per race the log loss of q_proj at the winner
  (`runners.parquet` finish_pos 1). The gains (comparator less variant, per race) carry one-sided bounds from
  D7's meeting bootstrap (`config/scoring.yaml`'s replicates and level, seed 1050). The private report adds the
  gains pooled over the scored folds and a descriptive table by class group, surface, field band and the sign of
  m.

## Hypothesis

The variants that read the T-11 move and the race type predict the final Win price at T-6 better than #794's band
cells: their per-race KL and log-loss gains over v0 have one-sided lower bounds above zero, pooled and in most
folds. The null, the starting point, is a gain whose lower bound is at or below zero: the band cells already hold
what the T-6 board says about the final, and the move and the race type add nothing measurable. A gain below zero
would show the learned variants overfitting the training quarters. The band-cells baseline refitted on flat races
against v0 (fitted with the jump races in) measures what leaving the jumps out does to the cells alone.

## Variants tried

All six variants share the scored folds (one per test quarter from 2020-Q1) and the evaluation. Each variant ×
fold is one registry record of family `japan-nowcast-t6-v1`, a fold that cannot be fitted or scored a failed one;
the values and intervals are in the private records and report.

- `band-cells`: #794's band cells refitted on flat races (`nowcast_folds.fit_fold`'s WIN T-6 cell mean with
  `prior_n` shrinkage and the era term). The tests pin it to `fit_fold` on flat-only copies of the day files.
- `ridge`: least squares with an unpenalised intercept and penalty 1 on one-hot band, m (0 when missing) and its
  missing flag, m × band, one-hot class group, surface and field band, m × class group and the pre-2014 indicator.
- `hgb-d3-lr0.05`, `hgb-d3-lr0.1`, `hgb-d5-lr0.05`, `hgb-d5-lr0.1`: scikit-learn's
  HistGradientBoostingRegressor (squared error, at most 200 iterations) on ln O_T6, m, m's rank, the class group,
  surface and field band (categorical) and the pre-2014 indicator, early-stopped (patience 10) on the latest tenth
  of the fold's training race days, the early-stopped model predicting without a refit.

## Run

- Commands: `uv run horsetrack japan nowcast-t6 freeze`, then `OMP_NUM_THREADS=4 uv run horsetrack japan
  nowcast-t6 run` (four boosting threads on a shared machine), at git `0c2de30` (2026-12-01), on the development
  day files only (holdout days are dropped by file name; no holdout day file was opened).
- The family's spec (`nowcast_t6.family_spec`) was frozen before any day file was read: spec sha256
  `7f7233e4fbc50deb94d189497f9a7ef9a14f7d8669c88d918f19ba364c7cd7f7`. `run` refuses unless the family is frozen
  with exactly that spec.
- 168 records, all scored: 28 folds (one per quarter, 2020Q1 to 2026Q4) for each of the six variants, variants
  `<variant>:<quarter>`, source jravan, ticket 1050. Builds `processed/jravan/odds_timeseries@d20085a1d4b3a9fa`
  and `processed/jravan/races+runners@0de337ef58b6e0f5`. Each record holds the fold's train end, the v0 fit id it
  was scored against, the jump races left out, and the variant's fit details (the era term, the ridge width, the
  boosting's iterations).
- Private outputs, written outside the repository with the source jravan:
  - the report `$HORSETRACK_DATA_DIR/reports/nowcast-t6/japan-nowcast-t6-v1-7f7233e4fbc5-20261201T054857Z.md`
    (counts, the pooled gains with their bounds, the per-fold gains, the descriptive split table);
  - the exports `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6/<variant>.parquet` (race_id, horse_id, horse_no,
    fold, train_end, y_hat, ln_q_proj_t6v1) and their `manifest.json` (spec hash, git sha, rows and sha256 per
    file, rows per fold);
  - the day rows' cache `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_pairs/`.
- The committed summary `docs/experiments/registry/japan/japan-nowcast-t6-v1.md` lists the records with every
  value withheld.

## Alternatives rejected and why

- **q_proj normalised over the runners priced at the final:** dropping a runner scratched after T-6 uses
  information from after the decision time. Every runner priced at T-6 stays in the normalisation; only the
  target side (y, q_final, the winner) reads the final.
- **#1023's field bands (≤ 8, 9–12, 13+):** the owner's request and the ticket name ≤ 10, 11–14, 15–18.
- **Jump races with a surface indicator:** the owner asked for jumps out of the ensemble; they are excluded and
  counted instead.
- **A random validation split for early stopping:** runners of one race day share the day's money and news, so a
  random split leaks within-day correlation into the stopping rule; the latest training days validate instead.
- **LightGBM:** not a dependency; scikit-learn's histogram boosting is (as #813 uses it).
- **Scoring y alone:** the consumers read q_proj, the normalised projection, so KL and the log loss at the winner
  measure what they use; the RMSE of y is reported beside them.
- **Comparing against a v0 refitted here:** the comparator is #794's persisted full-era fold fit of the same
  quarter (its fit id is in each record), the nowcast the downstream studies read today.

## What this rules out

The records and the private report hold, for each variant, whether its KL, log-loss and squared-error gains over
#794's fold nowcast and over the random walk have one-sided lower bounds above zero, per fold and pooled, and how
the errors split by class group, surface, field band and the sign of m; figures and signs withheld (D21). This is
a measurement, not a verdict: no variant is adopted, and the nowcast the shadow reads is unchanged.

Limits, stated so the result is not over-read:

- The v0 comparator is #794's persisted full-era fit, which was fitted on every race (jumps included). The
  `band-cells` variant is the same maths on flat races only, so `band-cells` against v0 isolates the jumps' effect
  on the cells, and each learned variant against `band-cells` isolates what the move and the race type add.
- Six variants were searched (the band cells, ridge and four boosting grid points). A consumer that picks the best
  of them carries that count. The ridge penalty and the boosting's iteration cap are fixed, not tuned.
- A runner priced at T-6 without a final price is predicted and exported, and its q_proj mass counts against
  every predictor alike in KL; it is never scored on y.
- The lag is the measured lag file of #791 at the time of the run; its values are in the private records.
- `nowcast_t6_live` returns the features from the day's logged boards only; no live fit of any variant exists, so
  nothing live shows a T-6 projection from this family yet.

## Leaderboard rows

None. The T-6 nowcast is a component of the stack and of the predicted-final rules, not an option with a return
per ¥100. The rows come when #1025, #1027 and #1045's v2 read `ln_q_proj_t6v1` as an alternative `ln_q_proj` at
T-6 and score their bets at the final dividends.

## Follow-ups filed

None filed by this change. Candidates for the orchestrator:

- #1025, #1027 and #1045's v2 reading `features/japan/nowcast_t6/<variant>.parquet` as an alternative `ln_q_proj`
  at T-6 (each of those tickets owns its read).
- A live fit of a chosen variant behind `nowcast_t6_live`, so the shadow page can display a T-6 projection
  (display-only, as the owner asked).
- A rerun on a refreshed store (a new family id if the spec changes).
