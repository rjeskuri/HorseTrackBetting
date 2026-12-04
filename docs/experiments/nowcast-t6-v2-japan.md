# Experiment report: the final Win price predicted at T-6 from #1050's inputs plus the price path, the cross-pool boards, pool volume, our model's view, recency and race type, flat races (Japan, #1091)

Ticket #1091 (epic #1022). The owner wrote on 2026-12-01: "with late money being better we need a couple things.
1. figure out any way to predict final price from t-6 better." #1050's T-6 Win nowcast (`models/v0/nowcast_t6.py`,
family `japan-nowcast-t6-v1`) reads the T-6 board, the T-11 move and three race-type labels. This study adds six
input packs to #1050's best variant (`hgb-d5-lr0.1`), one at a time and all together, fits each per walk-forward
fold on flat races, scores each against #1050's variant refitted on the same rows and folds ("v1"), #794's
full-era fold nowcast ("v0") and the random walk, by fold and by year, and exports every variant's out-of-fold
`ln_q_proj_t6v2` for #1070, #1025 and #1027. The nowcast is a model component, not a betting option: **nothing is
adopted** (D16, D19), no holdout is opened, and nothing the live shadow reads is changed.

**Every figure is withheld (D21).** The boards, the pool totals, the targets, the cards, the winners and the stack
export's inputs are JRA-VAN data. This report says what was run, where its outputs live and which registry family
holds each result; it gives no value, interval, count of rows or races, coverage share or sign from them. The
figures are in the private report named under Run.

## Owner decisions used

- The owner's request on #1091 (2026-12-01, above) and on #1050 ("Get jumps out of the ensemble": flat only).
- Decision 3a (#792): a JRA-VAN row reaches a board `lag_s` after its stamp, and a row stamped inside
  `post_close_min` of the post is on no board (the private lag file `reports/jravan-board-lag.json`, #791).
- The owner's answer on #794 (2026-11-29): scored quarters from 2020-Q1; pre-2014 races train only, through the
  era term (D10 as amended).
- D7 (meeting bootstrap, 95%, one-sided), D9 (quarterly, expanding, one-week embargo), D14 (holdout days dropped
  by file name, never opened), D16 and D19 (rank, not adopt), D21.

## Method

- **Rows.** #1050's `nowcast_t6.day_rows` rows of every development JRA-VAN day file, unchanged: one row per flat
  runner priced on the T-6 Win board, y = ln O_final − ln O_T6, #1050's features, and the races #1050 leaves out
  (jump races, races without a card row, one post time or a T-6 Win board) left out and counted. Each pack's
  columns sit beside them.
- **Availability.** Every board column reads only the rows the T-6 history board could read: a row without a
  fetch time at its stamp + `lag_s`, never when stamped inside `post_close_min`, a row with a fetch time at that
  time; the T-6 board is read at post − 6 min + `lag_s`. A capture stamped before T-6 but fetched after it is as
  if absent. Quinella and bracket rows are read within 60 minutes of the post. The tests pin this with every row
  stamped after T-6 made wild, a T-7 capture fetched after T-6, and the T-14 capture moved.
- **Packs** (`nowcast_t6_v2.PACK_COLUMNS`):
  - *path*: the Win path from the T-20 board through every Win capture available after it and by T-6, each point
    the board as of the capture's availability at its real age; per runner the points, the early move (T-20 to
    T-11), the least-squares slope, the volatility per minute, the last move per minute, the acceleration, the
    range, the minutes since its price last changed and the age of the newest capture;
  - *cross-pool*: `research.cross_pool_mining.cross_pool_features` (#821) at checkpoint 6 on the T-11 and T-6
    history boards (Place, Quinella and bracket shares implied against the Win share, their pool-weighted
    consensus, the T-11 Quinella lead), and the age of the Place, Quinella and bracket boards at T-6;
  - *volume*: the pool totals on the T-20, T-11 and T-6 boards: the Win total at T-6, each pool's growth from
    T-20 (Win also from T-11), and the runner's share of the Win money staked since T-20 and since T-11; a
    missing total stays missing, never filled;
  - *model view*: ln(p / q_k) at k = 11 and 6, p the out-of-fold `stack_c4_v2` export (#835, after #1067's
    decision-time rows), q_k the T-k history board's normalised share; an export row in-sample for its race or
    without a `member_train_end` is refused (`stacking.InvalidProvenance`);
  - *recency*: the race day as a year trend and training rows weighted 0.5 ^ (years to the fold's train end /
    half-life), the half-life chosen walk-forward from {1, 2, 4, 8} years;
  - *race type*: the raw race class, `race_types.yaml`'s distance band, the venue, the race's position on the
    card and the post hour.
- **Folds.** #1050's: `walk_forward` under `config/folds.yaml` over every development day file's day from
  2014-06-07; each fold fits on the rows with a y of the days on or before its embargoed train end, pre-2014 days
  included, and predicts its test quarter.
- **Projection.** ln Ô = ln O_T6 + ŷ; q_proj = 1/Ô normalised over the race's runners priced at T-6.
- **Scoring.** Per fold on its test days, every variant against "v1" (`hgb-d5-lr0.1` refitted on the same rows
  and folds, exactly #1050's fit), "v0" (#794's full-era fold nowcast, as #1050 scores it) and the random walk:
  #1050's RMSE of y, per-race KL(q_final ‖ q_proj) and per-race log loss at the winner, their per-race gains
  (comparator less variant) with D7's one-sided meeting bootstrap, the RMSE gain, and the favourite's direction
  (below). The gains are pooled by year over each year's scored folds (`RunResult.by_year`).
- **The favourite's direction** (the ticket's second target): per race, the T-6 favourite among the runners with
  a final price is 1 when its final price is shorter than at T-6 and 0 when longer; a variant predicts it from the
  sign of its ŷ for that runner and is scored by its hit rate against v1, v0, the random walk (no direction) and
  the training days' majority direction.

## Hypothesis

At least one pack, and the combined variant, predicts the final Win price at T-6 better than #1050's variant on
its own inputs: its per-race KL and log-loss gains over v1 have one-sided lower bounds above zero, pooled and in
the recent years where the late money has grown. The null, the starting point, is a gain over v1 whose lower bound
is at or below zero: the T-6 board, the T-11 move and #1050's race-type labels already hold what these packs say
about the final. A gain below zero would show a pack overfitting the training quarters. The model view and the
recency weights are expected to matter most in the latest years, the model view because its export covers only
the stack's out-of-fold quarters.

As run, the model view never reached a fit row (Variants tried), so its part of the hypothesis, whether the late
money follows the model, was not tested: it is open, not a null.

## Variants tried

Seven variants share the scored folds and the evaluation; each variant × fold is one registry record of family
`japan-nowcast-t6-v2` (a fold that cannot be fitted or scored a failed one), and the values and intervals are in
the private records and report.

- `path`, `cross-pool`, `volume`, `model-view`, `race-type`: #1050's `hgb-d5-lr0.1` (HistGradientBoostingRegressor,
  max depth 5, learning rate 0.1, at most 200 iterations, early-stopped with patience 10 on the latest tenth of the
  fold's training race days) on #1050's inputs plus that pack's columns.
- `recency`: the same on #1050's inputs plus the year trend, with the recency weights; four half-lives fitted per
  fold, one chosen walk-forward (the first fold on its own early-stopping validation days).
- `all`: every pack's columns, the year trend and the recency weights, the half-life chosen the same way.

**The model view never reached a fit row** (a design fact, found after the run). The `stack_c4_v2` export's
out-of-fold quarters begin in 2025-Q2, and #1050's early stopping holds out the latest tenth of each fold's
training race days as validation days. In every fold whose train end passes 2025-Q2 those validation days cover
the whole export span before the train end, and the earlier folds have no export day among their training days at
all, so every row the boosting fits on has both model-view columns missing. The `model-view` variant's fit is
therefore #1050's `hgb-d5-lr0.1` fit: its out-of-fold y_hat equals #1050's `hgb-d5-lr0.1` export on every row. The
`all` variant gets nothing from those two columns either. The `model-view` records score #1050's variant again, not
the model view.

## Run

- Commands: `uv run horsetrack japan nowcast-t6-v2 freeze`, then `OMP_NUM_THREADS=6 uv run horsetrack japan
  nowcast-t6-v2 run` (six boosting threads on a shared machine), at git `f0b0fdb` (2026-12-04, after a first run
  at the same commit on 2026-12-01, below), on the development day files only (holdout days are dropped by file
  name; no holdout day file was opened).
- The family's spec (`nowcast_t6_v2.family_spec`) was frozen before any day file was read: spec sha256
  `307bc514c26d0da934e17d986eece2c68016b6dada1906cb153e1e0ee7776c63`. `run` refuses unless the family is frozen
  with exactly that spec.
- 196 records, all scored: 28 folds (one per quarter, 2020Q1 to 2026Q4) for each of the seven variants, variants
  `<variant>:<quarter>`, source jravan, ticket 1091, hypothesis E19. Builds (the latest record's)
  `processed/jravan/odds_timeseries@d20085a1d4b3a9fa`, `processed/jravan/races+runners@0de337ef58b6e0f5`,
  `features/japan/members/stack_c4_v2-t11.parquet@4454f75d742e55a3` and
  `features/japan/members/stack_c4_v2-t6.parquet@9ab0efe13296711b`. Each record holds the fold's train end and test
  span, the v0 fit id it was scored against, the races left out by reason, the lag and `post_close_min` it read
  the boards under, the boosting's iterations and v1's, the early-stopping validation days, the stack export's
  presence and mark at T-11 and T-6, the training days' favourite-direction base rate, and for `recency` and `all`
  the half-lives tried, their walk-forward errors and the one chosen.
- The first run, on 2026-12-01 at the same commit, stopped when its session ended, after 183 records (all scored;
  the `all` variant had reached 2023Q3) and before the exports and the report. The re-run on 2026-12-04 reproduced
  those 183 records identically (the registry keeps one copy of an identical record, `nowcast_folds._append`),
  then wrote the remaining 13, the exports and the report.
- Private outputs, written outside the repository with the source jravan:
  - the report `$HORSETRACK_DATA_DIR/reports/nowcast-t6-v2/japan-nowcast-t6-v2-307bc514c26d-20261204T025055Z.md`
    (counts, the pooled and by-year gains with their bounds, the half-lives chosen per fold, which pools and years
    carry the pool totals and the model view);
  - the exports `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_v2/<variant>.parquet` (race_id, horse_id,
    horse_no, fold, train_end, y_hat, ln_q_proj_t6v2, and half_life for `recency` and `all`) and their
    `manifest.json` (spec hash, git sha, rows and sha256 per file, rows per fold);
  - the board columns' cache `$HORSETRACK_DATA_DIR/features/japan/nowcast_t6_v2_packs/`.
- The committed summary `docs/experiments/registry/japan/japan-nowcast-t6-v2.md` lists the records with every
  value withheld.

## Alternatives rejected and why

- **A fixed grid of path boards (T-20, T-15, T-11, T-6):** a capture between grid points would be invisible, and
  the JRA-VAN capture times vary by year; every capture available by T-6 is a point instead.
- **Paths by stamp rather than availability:** a capture stamped before T-6 but fetched after it would leak; the
  board rule (availability) decides.
- **Filling a missing pool total** (from another pool or the odds): the volume pack would then measure the fill;
  a missing total stays missing and the boosting's missing-value branch takes it.
- **Refusing a stack export without #1065's flat-only mark:** the current export carries no mark and covers jump
  races too; its rows for flat races are out of fold all the same, and the run records the export's mark and
  sha256, so the model view reads it rather than leaving the pack empty.
- **Refitting the stack inside each fold:** the export is already out of fold with its own train ends, checked
  per row against the race day; a second stack per fold would multiply the cost for the same provenance.
- **A log-loss score for the favourite's direction:** the variants predict y, not a probability of its sign; a
  probability would need a calibration step of its own, so the direction is scored by its hit rate against v1, v0
  and the base rate.
- **A random validation split, LightGBM, a v0 refitted here:** as #1050 (within-day leakage, not a dependency,
  the persisted fold fit is what the downstream studies read).

## What this rules out

The records and the private report hold, for each variant, whether its KL, log-loss, squared-error and
favourite-direction gains over v1, v0 and the random walk have one-sided lower bounds above zero, per fold, per
year and pooled, which half-life each fold chose, and which pools and years carry the totals the volume pack
reads; figures and signs withheld (D21). This is a measurement, not a verdict: no variant is adopted, and the
nowcast the shadow reads is unchanged.

Limits, stated so the result is not over-read:

- Seven variants were searched, and the recency variants chose among four half-lives per fold (walk-forward, so
  each fold's choice is out of sample, but a consumer that picks the best variant carries the count).
- The model view was not tested. The stack export's out-of-fold quarters (from 2025-Q2) fall, in every fold,
  inside #1050's early-stopping validation days or after the train end, so no fit row carries the view; the `model-view` variant is
  #1050's `hgb-d5-lr0.1` fit (its out-of-fold y_hat equals #1050's export on every row), and the `all` variant
  learns nothing from those columns. Whether the late money follows the model is untested, not a null; #1114
  measures it where the export reaches the fit rows.
- The pool totals and the pair boards exist only where the JRA-VAN time series carries them (recorded privately
  by year and pool); the cross-pool pack reads pair rows within 60 minutes of the post only.
- The v0 comparator was fitted with the jump races in (as for #1050); v1 is the like-for-like comparator.
- `nowcast_t6_live` (in `nowcast_t6_v2`) returns #1050's live features and the path, cross-pool, volume and
  race-type columns from the day's logged rows by the page's clock; the model view (`NOT_LIVE`) has no live
  out-of-fold value, and no live fit of any variant exists.

## Leaderboard rows

None. The T-6 nowcast is a component of the stack and of the predicted-final rules, not an option with a return
per ¥100. The rows come when #1070, #1025 and #1027 read `ln_q_proj_t6v2` as an alternative `ln_q_proj` at T-6
and score their bets at the final dividends.

## Follow-ups filed

Filed as proposed tickets under epic #1022:

- #1114: measure the model view on the T-6 nowcast where the stack export reaches the fit rows (the question this
  study left untested).
- #1115: a live fit of the v2 nowcast behind `nowcast_t6_v2.nowcast_t6_live` (display-only).
- #1116: build #1050's `nowcast_t6._codes` Categorical without out-of-category values, which pandas 4 will refuse
  (a warning under pandas 3 today).

#1070, #1025 and #1027 read `features/japan/nowcast_t6_v2/<variant>.parquet` themselves (each of those tickets
owns its read).
