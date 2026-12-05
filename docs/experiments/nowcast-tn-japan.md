# Experiment report: the final Win price from the latest usable Team-Nave board, one pooled model over T-6 to T-1, the increment over #1091's T-6 forecast (Japan, #1135)

Ticket #1135 (epic #1136). #1091's nowcast (`models/v0/nowcast_t6_v2.py`, family `japan-nowcast-t6-v2`) predicts
the final Win price from the JRA-VAN board at T-6. Team-Nave's odds history (#1129) carries the late boards the
JRA-VAN history lacks, and #1147 put them in the master frame as the rule-2 blocks `tn_late_t15` … `tn_late_t1`.
This study fits one pooled forecast over the decision times T-6 to T-1 from the latest board a bettor could have
seen at each, conditioned on that board's actual stamp offset and age, learning only what the late board adds to
#1091's T-6 forecast. Its value is scored the way the owner asked on 2026-12-05: the Win policy's settled return
with the forecast swapped in, against the incumbent forecast, beside forecast loss. **Nothing is adopted** (D16,
D19), no holdout is opened, and nothing the live shadow reads is changed.

**Every figure is withheld (D21).** Team-Nave's prices are JRA-VAN-derived (`teamnave` is in
`WITHHELD_SOURCES`), and the cards, final prices, winners and dividends are JRA-VAN data. This report says what was
run, where its outputs live and which registry family holds each result; it gives no value, interval, count of
rows, races or bets, coverage share or sign from them. The figures are in the private report named under Run.

## Owner decisions used

- The ticket's "Timed policy" section and the owner's comments of 2026-12-04 (one pooled model over the decision
  times, not a model per k; the offset is the JRA-VAN T-6 forecast and Team-Nave learns only the increment; post -
  1 is descriptive only; the projected payable dividend, not 1/q, is what the policy prices; `select` chooses its
  features, penalty and recency by inner chronological CV by winner log-likelihood) and 2026-12-05 (score the
  value as the policy's settled return with the forecast swapped in, against the incumbent, plus forecast loss;
  the target edge 5%).
- #1147's rule 2: each Team-Nave block's board is the one `board.availability.board_available` names at the
  decision post - k + Team-Nave's calibrated lag (`reports/teamnave-board-lag.json`, `horsetrack japan teamnave
  parity`), cutoff post - k.
- D9 as amended (#1142): the late layer's warm-up `late_min_train` in `config/folds.yaml`.
- D19 as amended (#1162): flat ¥1,000 a bet, no race-day cap in research scoring (`config/betting.yaml`).
- #1148's protocol 2: both nulls (the residual permutation over the frozen seeds and the odds-matched draw) beside
  every policy figure.
- D7 (meeting bootstrap, 95%, one-sided), D14 (holdout days never read), D16 and D19 (rank, not adopt), D21.

## Method

- **Rows** (`nowcast_tn.features`, pure). Every development race day of Team-Nave's span (from 2020-09-26) read
  through `frame.load.load_frame` a year at a time: the spine, the card's race class and surface, the final Win
  odds and dividend, the finishing position and the rule-2 blocks t1 to t7 and t11. At decision time k in
  {6, 5, 4, 3, 2, 1} the board is block `tn_late_t<k>`; block t<k+1> gives the older velocity and blocks t11 and
  t6 the frozen moves; nothing of a block t<j> with j < k is read at k. One row per runner priced on the Win board
  at k, pooled over k. Races are dropped at each k and counted in the order holdout (asked at the call; nothing
  else of a held race is looked at), vendor gap (`config/teamnave.yaml`, never filled), jump, no Win board at k,
  and a runner priced at k without an offset row. An offset row of a kept race trained through its race day
  refuses the run (`stacking.InvalidProvenance`).
- **Executable.** A row is executable when k > 1 and its Win board's availability (stamp + lag) is at or before
  post - `placer_close_s` - `placer_margin_s` (60 + 20 s today), and (from v2, after the review) it is a new
  decision: at k = 6 always, at k < 6 only when the runner's Win board stamp is newer than its Win board on block
  t<k+1> (no board there counts as new). A row out by the cutoff that repeats block t<k+1>'s board is a `repeat`:
  predicted, exported, counted per k, never trained on or bet. Fits train only on executable rows; the others are
  predicted out of fold, exported with `executable` False and reported as descriptive.
- **Features.** ln O and ln q at the board (q = 1/O normalised over the race's runners priced at k), the actual
  stamp offset (post - stamp) and age, the moves from the T-11 and T-6 Team-Nave boards (each normalised over its
  own block's priced runners), the gap to the block's previous board in minutes, the velocity per elapsed minute
  between distinct stamps, the acceleration only with three distinct boards, the boards in the last ten minutes,
  explicit missing flags for every NaN-able input (no interpolation), and race type (class group, surface, field
  band). Team-Nave has no pool totals (#1091's volume pack recorded missing); the model view is left out (owner,
  2026-12-04).
- **Target and offset.** y = ln O_final - ln O_k. The offset is #1091's out-of-fold `cross-pool` export
  (`ln_q_proj_t6v2`); d6 = ln q_k - ln q_proj_t6v2 is the carried T-6 forecast's remaining move from the board at
  k. Every fitted variant fits y - d6, and ŷ = d6 + f(x). ln Ô = ln O_k + ŷ is the projected payable dividend
  (`ln_o_proj_tn`); `ln_q_proj_tn` is 1/Ô normalised within race x k.
- **Folds.** The japan scheme (quarterly test windows, expanding, a seven-day embargo) with min_train =
  `late_min_train`, walk-forward over the span's development race days; each fold fits on the executable rows with
  a y of the days on or before its embargoed train end and predicts every row of its test quarter.
- **Scoring.** Per variant x k, per fold and pooled over the scored folds: the RMSE of y, per-race KL(q_final ‖
  q_proj), the winner's log loss and the k favourite's direction hit, each beside rw's and t6v2's on the same rows,
  with the paired gains (one-sided meeting bootstrap, pooled).
- **The policy.** Per variant x executable k (6 to 2): a Win bet on each out-of-fold executable row where p x Ô >=
  1.05, p the incumbent stack's out-of-fold T-6 export (`features/japan/members/stack_c4_v2-t6.parquet`, a row
  only where its `member_train_end` is before the race day), at ¥1,000 with no day cap, settled at the final Win
  dividend (a runner without a final price refunded). Its return per ¥100 with the meeting-bootstrap interval and
  the meeting-clustered SE, the p against cash, the return without the top 1 and top 5 payouts, the paired
  difference against t6v2 on the same rows, and both nulls: the residual ln p - ln q_k permuted within each race
  over the twenty frozen seeds (one permutation per seed and k, shared by every variant), and #1148's odds-matched
  draw banded on O_k.
- **Remaining-move share.** Per whole minute of post - stamp: Σ (ln O_final - ln O_k)² / Σ (ln O_final -
  ln O_T6)² over every kept development row with a final price and a T-6 Team-Nave Win price.

## Hypothesis

A late Team-Nave board predicts the final Win price better than #1091's T-6 forecast carried forward: at each
executable k, the fitted variants' winner log-loss and KL gains over t6v2 have one-sided lower bounds above zero,
and the gains grow as the stamp offset shrinks. Its value: the policy with the forecast swapped in returns more per
¥100 than with t6v2's on the same rows, and more than both nulls. The null, the starting point, is a gain over
t6v2 whose lower bound is at or below zero (the T-6 forecast already holds what the late board says about the
final), and a policy return inside its nulls' range.

## Variants tried

Six variants at six decision times, one forecast record per variant x k and one policy record per variant x
executable k, family `japan-nowcast-tn-v2` (and the superseded first run `japan-nowcast-tn-v1`, kept; see Run);
the values and intervals are in the private records and report.

- `rw`: the random walk, ŷ = 0 (comparator).
- `t6v2`: #1091's `cross-pool` forecast carried forward, ŷ = d6 (comparator, the incumbent).
- `ridge`: ridge on y - d6, every feature standardised on the training rows (0 when missing, with its flag),
  one-hot race type, alpha 1 as #1050's.
- `hgb-d3-lr0.1`, `hgb-d5-lr0.1`: HistGradientBoostingRegressor on y - d6 (#1050's grid, a frozen subset),
  at most 200 iterations, early-stopped with patience 10 on the latest tenth of the fold's training race days.
- `select`: per fold, the feature set (board; board and moves; board and path; all), the ridge penalty (1, 100,
  10,000) and the recency half-life (none, 1, 2 years), plus the offset-only candidate f = 0, chosen by the mean
  winner log-likelihood over the latest four training quarters, each validated by a fit on the days up to its
  embargo, then refitted on the fold's training rows.

In v2 every forecast record is scored. A policy record at a decision time with no out-of-fold executable row is a
failed record naming the reason, no bet: at Team-Nave's calibrated lag no board after T-4 is a new decision out by
the placer's cutoff, so the policy records at k = 3 and k = 2 failed (twelve, six variants x two k) and the policy
is measured at k = 6, 5 and 4 only. In v1 every record was scored, under the rule without the new-decision test.

## Run (v2, the measurement)

- Why v2: the review of PR #1181 found that a row at k could repeat block t<k+1>'s board when no newer board was
  out by the placer's cutoff, and v1 counted such a row as executable, so its pooled fit trained on one board more
  than once and its policy re-scored the same bet at a later k. The fix (`cad4d4c`) makes a row executable only as
  a new decision (Method, Executable) and keeps a repeat as a predicted, exported, never-trained, never-bet row.
  The rule changes `family_spec`, and `japan-nowcast-tn-v1` was frozen and already run, so the study moved to
  `japan-nowcast-tn-v2` rather than refreezing v1. v1 is superseded, not deleted: its 66 records stay in the
  registry, its summary file stays committed and its private report stays on disk (Run, v1).
- Data: as v1's, unchanged (the twelve rule-2 `tn_late_t<k>` blocks for 2020 to 2026 under
  `reports/teamnave-board-lag.json`, not rebuilt), with the same builds `processed/japan/frame@4efd8e4d8e4211ae`,
  `features/japan/nowcast_t6_v2/cross-pool.parquet@d2762dd6d4d6a5bd`,
  `features/japan/members/stack_c4_v2-t6.parquet@9ab0efe13296711b` and
  `reports/teamnave-board-lag.json@96943a7d7f7c2dc8`.
- Commands: `uv run horsetrack japan nowcast-tn freeze`, then `OMP_NUM_THREADS=6 uv run horsetrack japan nowcast-tn
  run`, at git `3febcca` (2026-12-05), on the development frame only (no holdout day read).
- Frozen before any data file was read: spec sha256
  `1dc88ab595a2886c7c47e026f9bcd4af47b53e9501ba0bb6b5eae9d197ae8eaa`.
- 66 records: 36 forecast records (six variants x six decision times, `<variant>:t<k>`, 17 folds from 2022Q4 to
  2026Q4 and pooled), all scored, each counting its k's repeated rows (`rows_repeat`); 30 policy records (six
  variants x five executable decision times, `<variant>:t<k>:policy`), 18 scored (k = 6, 5, 4) and 12 failed
  (k = 3, 2: no executable row, the reason in each record). Sources teamnave and jravan, ticket 1135, hypothesis
  E19.
- Private outputs, written outside the repository with the sources teamnave and jravan:
  - the report `$HORSETRACK_DATA_DIR/reports/nowcast-tn/japan-nowcast-tn-v2-1dc88ab595a2-20261205T022712Z.md`:
    v1's sections plus the executable and repeated rows by k (the rows the new-decision rule took out of the fit
    and the policy) and whether any board stamped after post - 4 min is executable;
  - the exports `$HORSETRACK_DATA_DIR/features/japan/nowcast_tn/<variant>.parquet`, rewritten by v2 (v1's exports
    are replaced; v1's records keep their figures), and their `manifest.json`, naming `japan-nowcast-tn-v2` and its
    spec hash.
- The committed summary `docs/experiments/registry/japan/japan-nowcast-tn-v2.md` lists the records with every
  value withheld.

## Run (v1, superseded, kept)

- Data: the twelve rule-2 `tn_late_t<k>` blocks for 2020 to 2026, each year's build record naming
  `reports/teamnave-board-lag.json` among its inputs (checked before the run), the frame's spine, card, `y_price`
  and `y_result` blocks, #1091's `cross-pool` export and the `stack_c4_v2-t6` export.
- Commands: `uv run horsetrack japan nowcast-tn freeze`, then `OMP_NUM_THREADS=6 uv run horsetrack japan nowcast-tn
  run` (about 20 minutes), at git `eb861ff` (2026-12-05), on the development frame only (holdout days are not in
  the frame and are asked again at the call; none was read).
- The family's spec (`nowcast_tn.family_spec`) was frozen before any data file was read: spec sha256
  `ba560af98bcc7027df788ff2d7ce540d9ce2303ed054523cd368c80c06425877`. `run` refuses unless the family is frozen
  with exactly that spec.
- 66 records, all scored: 36 forecast records (six variants x six decision times, variants `<variant>:t<k>`, each
  with its metrics for 17 folds, one per quarter from 2022Q4 to 2026Q4, and pooled) and 30 policy records (six
  variants x five executable decision times, `<variant>:t<k>:policy`), sources teamnave and jravan, ticket 1135,
  hypothesis E19. Builds `processed/japan/frame@4efd8e4d8e4211ae`,
  `features/japan/nowcast_t6_v2/cross-pool.parquet@d2762dd6d4d6a5bd`,
  `features/japan/members/stack_c4_v2-t6.parquet@9ab0efe13296711b` and
  `reports/teamnave-board-lag.json@96943a7d7f7c2dc8`. Each forecast record holds the races dropped by reason, the
  lag it read the blocks under, each fold's train end, training and test rows, the boosting's iterations and
  validation days, and `select`'s chosen set, penalty and half-life with its inner log-likelihoods; each policy
  record holds its eligible rows, bets, return, interval, SE, p against cash, the return without the top payouts,
  the difference against t6v2 and both nulls by seed.
- Private outputs, written outside the repository with the sources teamnave and jravan:
  - the report `$HORSETRACK_DATA_DIR/reports/nowcast-tn/japan-nowcast-tn-v1-ba560af98bcc-20261205T010052Z.md`
    (counts and drops by k, the remaining-move share by actual stamp offset and by nominal k, the pooled accuracy
    and gains per k, the per-fold gains over t6v2, accuracy by stamp offset, board age and path coverage, the
    policy tables with both nulls, the fits by fold);
  - the exports, since replaced by v2's at the same paths,
    `$HORSETRACK_DATA_DIR/features/japan/nowcast_tn/<variant>.parquet` (race_id, horse_id, horse_no,
    k, fold, train_end, stamp_utc, stamp_offset_s, age_s, executable, y_hat, ln_q_proj_tn, ln_o_proj_tn) and their
    `manifest.json` (spec hash, git sha, rows and sha256 per file, rows per fold).
- The committed summary `docs/experiments/registry/japan/japan-nowcast-tn-v1.md` lists the records with every
  value withheld.

## Alternatives rejected and why

- **A model per decision time:** the owner dropped it (2026-12-04); one pooled model sees every board's stamp
  offset and age and shares strength across k.
- **The JRA-VAN T-6 board as the offset:** the owner's offset is the JRA-VAN T-6 forecast, so Team-Nave learns
  only the increment; the random walk is kept as a comparator.
- **1/q̂ as the policy's price:** not the payable dividend; the policy prices exp(ln O_k + ŷ).
- **Training on post - 1 rows or boards out after the placer's cutoff:** no bettor could act on them; they are
  predicted and reported, never trained on or bet.
- **Interpolating a missing velocity, move or gap:** the fit would measure the fill; the missing flags carry it.
- **A race-day cap in the policy:** D19 as amended (#1162) keeps research scoring uncapped.
- **The whole #1050 boosting grid:** two settings (depth 3 and 5 at rate 0.1) bound the search; the count enters
  the leaderboard's variants searched.

## What this rules out

The records and the private report hold, for each variant x k, whether its KL, log-loss, squared-error and
favourite-direction gains over rw and t6v2 have one-sided lower bounds above zero, per fold and pooled; the
accuracy by actual stamp offset, board age and path coverage; the remaining-move share by actual stamp offset; and
for each variant x executable k the policy's return per ¥100, its interval, its difference against t6v2 and its
place among both nulls. Figures and signs withheld (D21). This is a measurement, not a verdict: no variant is
adopted.

Limits, stated so the result is not over-read:

- Six variants at five executable decision times were searched (in v2 three of them, k = 6, 5 and 4, have an
  executable row; v1 searched the same grid before the new-decision rule), and `select` chose among 37 candidates
  per fold (inner, walk-forward); a consumer that picks the best variant x k carries the count, v1's included.
- The policy's p is the stack's out-of-fold T-6 export, which covers only the quarters it was fitted out of fold
  for (from 2025-Q2); the policy is measured on those races only, recorded privately as eligible rows per record.
- Team-Nave's span starts 2020-09-26 and the scored quarters follow `late_min_train`; no pre-2020 era is in the
  fit.
- `nowcast_tn_live` returns the features of one race from its live `teamnave_odds` rows through the blocks' own
  selector; no live fit of any variant exists (display-only, as #1091's).

## Leaderboard rows

The policy records follow the leaderboard's convention (`params['leaderboard']`, kind `rule` for the fitted
variants and `comparator` for rw and t6v2, pool WIN, selection `decision_time`, n_unit bets, and the development
`return_per_100`, `se_per_100` and `n_meetings` metrics), so `core.eval.leaderboard.rows_from_registry` reads them
without an adapter: one option per variant x scored executable k, `japan-nowcast-tn-v2/<variant>:t<k>:policy` for
k = 6, 5 and 4 (the failed k = 3 and 2 records give no measured row), each licensed (Team-Nave and JRA-VAN) and so
listed here by option id only, with no rank or figure (D21). The forecast records (kind `model`, no return per
¥100) give unmeasured rows, `japan-nowcast-tn-v2/<variant>:t<k>`. v1's rows, `japan-nowcast-tn-v1/...`, stay on
the record as the superseded first run (trained and bet on repeated boards); a consumer reads v2's.

## Follow-ups filed

None filed by this run. Candidates, for the owner to promote or drop:

- a live fit of the pooled forecast behind `nowcast_tn_live` (display-only), as #1115 is for #1091's;
- the Quinella and Wide path from Team-Nave's pair boards as an input pack (recorded missing in the spec);
- the policy on a p from the decision time's own stack export rather than T-6's, where one exists.
