# Experiment report: the final-odds forecast against the random walk (Japan, #1293)

Ticket #1293 (epic #1185), D1 (A)'s price half: a final-odds forecast built on the whole feature store, as a
separate model whose forecast feeds the betting model at the last moment (the return study, #1294). Hypothesis
`E1293`, one family per decision: `japan-final-odds-forecast-bet-v1` (BET, the benchmark),
`japan-final-odds-forecast-t3-v1` and `japan-final-odds-forecast-t10-v1`. Modules `models/final_odds.py` (the
forecast), `studies/final_odds.py` (folds, scoring, records, export) and `studies/final_odds_run.py` (the run on
the store). **Nothing is adopted as a bet or a model** (D16, D17, D19): every variant is a registry record, no
holdout is opened and no stake follows. The one output used downstream is the per-fold forecast export for #1294.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave) and
the frame's runs and final prices (JRA-VAN), so the gains over the random walk, their intervals, the grid picks,
the sigmas, the weights and the counts derived from that data live in the private report and the registry records
named below. This page says what was run, how it was frozen and scored, and what failed to run; it gives no
figure, sign, interval, count of a result or ordering of the variants.

## Owner decisions used

- The owner's request on #1293 and the binding comment: a residual on the random walk (target ln final share
  minus ln share at d); a ridge-linear residual model on the full store (declared fills plus the late tier,
  recent-only coefficients shrunk) and a GBM residual model on the same features (unscaled, native NaN, monotone
  constraints only where justified), both with chronological inner CV; the same two for the
  conditional-on-winning target, trained on winners only; success is beating the random walk out of sample per
  quarter with meeting-clustered intervals, as a forecast, then adding return in #1294; the benchmark decision is
  BET (post - 66 s), T-10 and T-3 stay.
- #1135: the random walk (the decision board itself) beat every learned forecast used as the betting price; it is
  the null here.
- Feature spec 1.2 (the declared fills, `Concept.fill_at`), 1.3 (standardisation per training fold for linear
  models, the GBM on unscaled features, codes one-hot or native categorical), 2.1 and #1291 (the late tier from
  2020-09-26, never synthesised before it), 3 (models read only the store); #1292's race eligibility.
- D7 (meeting-clustered bootstrap, 95% one-sided, `config/scoring.yaml`), D9's 7-day embargo
  (`config/folds.yaml`), D14 (holdout days dropped in the scan, `LockedHoldout` never opened), D16 and D17 (rank,
  not adopt), D21.

## Hypothesis

A model of the residual y = ln q_final - ln q_d on everything the store knows at d (the market at every
checkpoint up to d, its late tier, the cross-pool gaps, the runner, connections, course and going features)
forecasts the final Win share better than the board at d. The null, the starting point: the random walk (the
final share is the share at d, #1135's winner). **What would show the hypothesis wrong** (the owner's success
criterion on #1293, with the metric frozen in the spec): no variant beating the random walk out of sample per
quarter, its gain's one-sided 95% lower bound (meeting bootstrap) not clearing 0. Each variant is a measurement
against the null; none is picked or adopted.

## Method

- **Pre-registration.** `final_odds_run.study_spec(decision)` (the features, late features and declared fills,
  the quarters, the embargo, the ridge grid, the late factor, the rounds grid, the LightGBM parameters, the inner
  splits, D7's bootstrap with seed 1293, the model and metric texts, the sources and the data rules) is frozen on
  the decision's family with `freeze_family` before the run opens a store file; `score_study` refuses
  (`SpecNotFrozen`) unless the registry holds exactly that spec.
- **The random walk's level (ln q_d).** At T-10 and T-3 the market concept's Win ln share at the grid point d. At
  BET (post - 66 s; t1 comes after d) the late tier's t5 level plus the phase t5-d where both exist (exactly the
  board out by d), else the t2 level (before 2020-09-26, JRA-VAN's carried last board), else no level. Not
  renormalised over the runners with a final price: a scratch after d is information after d.
- **The target.** ln q_final, q_final = (1/O) / sum (1/O) over the race's runners priced at the close (frame
  `y_price`'s final Win odds). Share variants model y = ln q_final - ln q_d per runner; the _win variants model the
  winner's y (E[ln q_final | the runner wins, info at d]), fitted on the winners only (each co-winner of a dead
  heat) and predicting every runner. A forecast is ln q_d plus the predicted residual, so predicting 0 is the
  board.
- **Features.** Every feature of the feature registry (all thirteen concepts) whose name needs no board after d
  (`after_d`: a `t<k>` grid point less than d before post): at BET 612 features, every market level, rank, move
  and phase up to t2, the late tier and the cross-pool features among them. The late features are the market
  features declared `source_not_yet_existing` before 2020-09-26 (57 at BET); before that date the store holds no
  value for them and none is synthesised.
- **Ridge.** A linear ridge with an unpenalised intercept. Each numeric feature takes its concept's declared fill
  at the decision (`fold_mean` or `race_mean`) and a missing flag; a value column is centred and scaled by its
  present training values (a missing value sits at the fill), so a column held by few rows, the late tier in the
  early folds, is learned from those rows alone and shrinks in proportion to them; flags and the one-hot levels of
  JRDB's code fields are centred, not scaled, so a rare one shrinks with its rarity. The late features and every
  column built from them take the penalty times the frozen late factor (10, untuned: no inner split of the early
  folds holds the late tier). Penalty grid 1 to 1e6 by decades.
- **GBM.** LightGBM L2 regression on the raw features (native NaN, the code fields as native categoricals), no
  monotone constraint (no feature has an established monotone relation to the residual on the random walk),
  learning rate 0.1, 31 leaves, at least 200 rows a leaf, half the features per tree, L2 10, 63 bins, seed 1293;
  rounds grid 25, 50, 100, 200.
- **Folds.** The return study's (#1294) quarters: every complete development quarter from 2021-Q1 (the late tier
  defined) to 2026-Q3, each scored on its runners and trained on every row from 2003 on or before its first day
  minus 7 days (expanding). The grid value per variant x quarter is the one with the lowest pooled squared error
  over two chronological inner splits of the fold's fitting rows (every transform refitted inside each inner
  split), then refitted on all of them. Each _win variant's sigma is the root mean squared training error of its
  refit; the random walk's winner sigma is the root mean square of y over the fold's training winners.
- **Data.** The feature store at the decision (`<store>/<concept>/<decision>/<YYYY>.parquet`), 2003 to the last
  quarter's end, column-scoped, holdout days dropped in the scan (`store.development_days`); the outcome
  (`finish_pos == 1`, dead heats co-win) and the venue from the frame's `long/runs` (through
  `holdout.development_filter`); the final odds from `y_price` for those rows' races. Rows are the runners holding
  a share at d of races with at least two such runners and a winner among them (#1292's rule); the meeting is the
  venue on the day.
- **Scoring.** Share variants, per runner with a final price: (y - ln q_d)^2 - (y - forecast)^2. _win variants,
  per winner: the Gaussian log score of the winner's ln final share under the variant's forecast and sigma, minus
  under ln q_d and the random walk's sigma. Positive beats the random walk. The mean gain overall and per quarter
  with D7's meeting-clustered one-sided bounds.
- **Records.** One registry record per variant (the random walk included) x quarter, every one marked with the
  licensed sources: a scored variant carries its quarter's gain with its bounds (`gain_vs_random_walk`), the grid
  pick, inner-CV losses, sigma and largest weights in its notes; the random walk carries its own squared error and
  winner log score. A quarter where a variant cannot be fitted is recorded failed for every variant; a crash after
  the freeze is a failed record per variant.
- **Export.** Each scored quarter's forecasts (race, horse, day, quarter, train_end, ln q_d, the four forecasts,
  the _win sigmas and the random walk's sigma; no outcome) at
  `$HORSETRACK_DATA_DIR/features/japan/models/final_odds/<decision>/<quarter>.parquet`, #1294's betting price.

## Variants tried

One run on the local store, 2026-12-07 to 2026-12-08, `final_odds_run.run_study` (module entry point,
`--decision BET`) with `HORSETRACK_DATA_DIR` set, development days only (the holdout days dropped in every scan;
`LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB, Team-Nave):

- **`japan-final-odds-forecast-bet-v1`** (spec sha256 `3c62978d69c1...`, frozen before the run opened a store
  file): 115 records (23 quarters x the random walk and four variants), none failed; the records carry git
  `fd3ddf6` (this branch, the study code committed before the run). Store builds at BET 2003-2026 of all
  thirteen concepts (market `market/BET/2003-2026@3993f081eaca31d9`, jrdb
  `jrdb/BET/2003-2026@fe9931ee6013bb11`, form `form/BET/2003-2026@154f5bbd88a8b02e` and the others named in the
  records), `long/runs/2003-2026@a55b9d275df96369` and `runners/y_price/2003-2026@c33695c46a0a025f`. Private
  report `$HORSETRACK_DATA_DIR/reports/final-odds/japan-final-odds-forecast-bet-v1-3c62978d69c13a22.md`.
  Registry summary `docs/experiments/registry/japan/japan-final-odds-forecast-bet-v1.md` (values withheld).
  Export: `$HORSETRACK_DATA_DIR/features/japan/models/final_odds/BET/<quarter>.parquet`, one file per scored
  quarter, 2021Q1 to 2026Q3.
- **T-3 and T-10: not run.** Their families (`japan-final-odds-forecast-t3-v1`, `-t10-v1`; `study_spec("T-3")`,
  `study_spec("T-10")`) are defined in code but not frozen. One decision's run took about thirteen hours on the
  4-core machine it shared with two other studies (the GBM on the share target, about a million training rows
  and 612 features, refitted on every quarter), so the two decisions were left for a follow-up rather than cut
  to fewer quarters.

The variants (every one on every quarter): the random walk (the null), `ridge` and `gbm` on the share target,
`ridge_win` and `gbm_win` on the conditional-on-winning target. Their gains over the random walk, overall and
by quarter, with their one-sided intervals, the grid picks, the inner-CV losses, the sigmas and the largest
weights per fit are in the private report and the records' notes (D21).

## Alternatives rejected and why

- **The forecast as the betting price, scored by return.** #1294's question; here the forecast is scored as a
  forecast only, as the owner's comment orders.
- **Renormalising the share at d over the runners with a final price.** A scratch after d is information after d.
- **A zero ("no move") fill for the late tier before 2020-09-26.** It would turn the late features into an era
  indicator and bend their slopes; the late tier is learned from the rows that hold it.
- **Tuning the late factor by inner CV.** The early folds' inner splits hold no late-tier row, so no split could
  choose it; it is frozen at 10.
- **Monotone constraints on the GBM.** None is established for a residual on the board; the owner allows them
  only where justified.
- **A model-based sigma (the inner-CV error) for the _win variants.** The random walk's sigma is the root mean
  square of y over the fold's training winners; the variants' sigma is computed on the same rows, the training
  RMS of the refit, so both predictives are sized alike.
- **Dropping the JRDB code fields.** Feature spec 1.3 reads them one-hot (ridge) or as native categoricals (GBM).

## What this rules out

Withheld (D21): the gains, intervals and picks live in the private report and the registry records. Read against
the owner's criterion, the private table says, per variant, whether the whole store's residual model forecasts the
final Win share (or the winner's final share) better than the board at BET, quarter by quarter from 2021-Q1 to
2026-Q3. It does not speak for the betting price (#1294's return study, on the exported forecast), for T-3 or
T-10, for a decision before 2021 (the late tier's era), or for model forms outside the frozen grids.

## Leaderboard rows

None. The study scores a forecast against the random walk by squared error and log score, not options with a
return per ¥100 for play; the rows come when #1294 bets on the exported forecast at the final price.

## Follow-ups filed

Proposed, to be filed `status:proposed` under epic #1185 (none blocks #1294):

- The same study at T-3 and T-10 under their own families (`study_spec("T-3")`, `study_spec("T-10")`), on a
  machine with room for three thirteen-hour runs.
- A wider rounds and learning-rate grid for the GBM residuals, a new family version (the private report lists
  each quarter's pick against the frozen grid).
- The _win variants' sigma: the training RMS of a refit is optimistic by construction for a boosted model; a new
  family version comparing it with the inner-CV error as the predictive sd.
- #1294 (existing): the return study, betting on this study's exported forecast at the final price.
