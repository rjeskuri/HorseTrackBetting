# Experiment report: the LightGBM challenger to #1294's ridge anchor (Japan, #1306)

Ticket #1306 (epic #1185). Family `japan-gbm-challenger-v1` (hypothesis `E1306`), modules
`studies/gbm_challenger.py` (the machinery) and `studies/gbm_challenger_run.py` (the run on the feature store),
command `horsetrack japan gbm-challenger`. The model is #1305's `models/gbm_softmax.py`; the anchor is #1294's
frozen ridge conditional logit, family `japan-win-return-v3` (#1328). **Nothing is adopted** (D16, D17, D19): every
member is a registry record and a leaderboard row, no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave), the
frame's runs and price labels (JRA-VAN) and the anchor's exported predictions (built on the same), so the paired
log-loss gains, their intervals, the calibration tables, the rounds picked, the chosen member, whether it beat the
anchor, the money row and its nulls live in the private report and the registry records named below. This page
says what was run, how it was frozen and scored, and where each result is; it gives no figure, sign, count of a
result or ordering.

## Owner decisions used

- Ticket #1306 (epic #1185): one LightGBM challenger to #1294's ridge conditional logit on the full store, the same
  frozen folds, decisions and eligibility, compared paired against the ridge anchor on per-race winner log loss;
  if it wins, one extra row of #1294's money protocol with the board as the price.
- #1294's frozen protocol and the owner's decisions it used: #1292's eligibility (2026-12-07), the betting-time
  decision BET (#1290) with T-3 as the challenger decision, the export of each outer fold's p, f and u (the
  owner's amendment of 2026-12-08 on #1294), D7 (meeting-clustered bootstrap, 95% one-sided, `config/scoring.yaml`),
  D9's 7-day embargo, D14 (holdout days dropped in the scan, `LockedHoldout` never opened), D16 and D17 (rank, not
  adopt), D19 as amended 2026-12-05 (research scoring uncapped, flat ¥100), D21.

## Hypothesis

A gradient-boosted within-race softmax over the market offset (#1305), on the same wave 1+2 families, declared
fills and late tier as #1294's ridge, predicts the winner better than the ridge at the betting-time decision. The
null, the starting point: it does not; the ridge's linear margin already holds what these features carry beyond
the board at d. **What would show it wrong** (frozen with the spec): the chosen member's paired per-race winner
log-loss gain over the ridge anchor at BET, over all scored quarters, with its one-sided 95% meeting-bootstrap
lower bound above 0. Only then does the chosen member become one more row of #1294's money protocol at the board.

## Method

- **Pre-registration.** `gbm_challenger_run.study_spec()` is `gbm_challenger.build_spec` on #1294's anchor spec as
  `win_return_run.study_spec()` builds it: the anchor's family, the hash the registry froze it under and its model
  (`condlogit_from_2003`); the LightGBM configs and their native-NaN twin; the rounds grid; and, copied unchanged
  from the anchor, its decisions, quarters, embargo, inner splits, families, declared fills, late tier,
  eligibility, policy, settlement, stake, payout rate, bootstrap, odds edges and null seeds; plus the frozen
  comparison, selection, win, money and export rules, the data rules and sources. It was frozen as
  `japan-gbm-challenger-v1`, spec sha256 `e8f8dcafb0e1...`, with `freeze_family` before any store file was opened;
  `score_study` refuses (`SpecNotFrozen`) unless the registry holds exactly that spec and the anchor's family frozen
  under the spec's anchor hash (`7943ca0d4de2...`).
- **Data.** #1294's store read unchanged (`win_return_run.load_frames`): per decision the feature store at BET and
  at T-3, 2003 to 2026, column-scoped, holdout days dropped in the scan, the board's displayed odds at d rebuilt on
  the 0.1 grid, the runs and the price labels for the development races only; #1292's eligibility per decision.
- **The anchor.** Read only from #1294's export of the frozen anchor: per decision and scored quarter,
  `features/japan/models/condlogit/<decision>/japan-win-return-v3-7943ca0d4de27be5/<quarter>/condlogit_from_2003-predictions.parquet`
  (race_id, horse_id, p). The ridge is never loaded or refitted; a scored runner without an anchor p is an error,
  never a silent gap.
- **The model (#1305).** Margin m = b ln q_d + F(x): b the in-fold conditional logit on ln q_d alone (the
  init score), ln q_d also a feature, P(win) = softmax(m) within the race, dead heats 1/k, a hessian floor. x is
  the families' columns with each concept's declared fill at the decision and its missing flags, fitted once on
  the fold's training rows; #1291's late tier is included as plain features. **The native-NaN twin** leaves every
  column NaN for LightGBM (no fill, no flag): one counted variant.
- **Configs (frozen, simplest first)**, each at learning rate 0.1, min_data_in_leaf 200, min_sum_hessian_in_leaf
  2, feature_fraction 0.6, bagging_fraction 0.8 (every round), lambda_l2 30, one thread, seed 1306:
  `depth3` (max_depth 3, 8 leaves), `depth5_leaves15` (max_depth 5, 15 leaves), `depth5_leaves31` (max_depth 5, 31
  leaves), and `depth3_native_nan` (the twin of `depth3`). Members x decisions: 4 x 2 = 8 frozen variants.
- **Rounds.** From the grid 0, 25, 50, 100, 200, 400 by the pooled winner log loss over #1294's two inner
  chronological splits of the fold's training rows (D9's embargo; `gbm_softmax.fit_rounds`), ties to fewer rounds,
  then refitted on all the training rows at that count; never early-stopped on a scored quarter. 0 rounds is the
  in-fold calibrated market. Unlike the ridge, the fills are fitted once on the fold's training rows, not refitted
  inside each inner split (frozen in the spec's model text).
- **Folds.** #1294's: every complete development quarter 2021-Q1 to 2026-Q3 at BET and T-3, each trained on the
  kept rows from 2003 (the anchor's main model's start) to 7 days before the quarter's first day.
- **Comparison.** Per member and decision, the paired per-race winner log loss against the anchor on the same kept
  races (gain: the anchor's -(1/k) sum ln p over a race's k winners minus the member's), per quarter and overall,
  with D7's one-sided bounds over whole meetings resampled; calibration by odds band (#1294's edges) for each
  member and the anchor, reported only.
- **Selection (frozen).** Read off BET's overall rows only: among the members with a finite gain the best is the
  highest gain; the chosen member is the first in the frozen order (simplest first) whose gain is at least the
  best's lower bound. It **wins** when its own lower bound is above 0 (D7's one-sided bar).
- **The money row.** Only when the chosen member wins: #1294's protocol unchanged, called through
  `studies/win_return.py` at run time (`place_bets` at the board, `receipts`, `summarise`, `matched_stakes`):
  flat ¥100 Win when p x O_d >= 1 at BET, settled at the actual dividend (refunds, dead heats), with the matched
  market-only bettor per null seed and cash beside it; one record in this family with #1294's leaderboard block
  (pool WIN, selection `decision_time`).
- **Artifacts.** The chosen member's fold models (one JSON per decision and quarter: fills, booster, offset,
  rounds, cutoff, source versions) and its out-of-fold p, f and u, in #1294's layout under
  `$HORSETRACK_DATA_DIR/features/japan/models/gbm_softmax/<decision>/japan-gbm-challenger-v1-e8f8dcafb0e1be66/<quarter>/`,
  whether or not it wins.
- **Records.** One registry record per member x decision whatever its status (its development `ll_gain_vs_anchor`
  and per-quarter gains when scored), every one marked with the licensed sources; the money row's record when it
  runs. A crash after the freeze is a failed record per member x decision with the same identity.
- **Compute.** Fold fits run two at a time in threads, LightGBM single-threaded in each (the ticket's start), on
  the 8-core, 31 GB VM; the measured peak memory and the time are under Variants tried.

## Variants tried

The frozen 8 variants (4 members x 2 decisions), frozen as `japan-gbm-challenger-v1`, spec sha256
`e8f8dcafb0e1be662e789ccaf3094cc661ef6cdb2e503b62e5f24760d1dc42b2`, on 2026-12-08 before any store file was opened.

**Run 1 (git `4cda74d`, 2026-12-08, about 20:50Z to 23:05Z): scored.** The store read completed for both
decisions at the builds #1328's v3 run read (`runs/2003-2026@a55b9d275df96369`,
`y_price/2003-2026@c33695c46a0a025f`, `market/BET@1d7ff00fb1f609ed`, `market/T-3@0d95ffe47a2636a8`, the other
concepts as v2's). Every member fitted every quarter at both decisions (no failed
fold), the anchor's export held every scored runner, and each of the 8 member x decision records is scored, none
failed. The chosen member's 46 fold models (23 quarters x 2 decisions) and their per-runner p, f and u were
exported. Wall time 2 h 15 min with two fold workers (threads, LightGBM single-threaded in each); measured peak
resident memory 14.6 GB (`/usr/bin/time -v`) on the 8-core, 31 GB VM, which another study's run shared. On the
2021-Q1 fold's training rows (store years to 2020, timing only, before the freeze) a round took about 0.08 s
single-threaded, and two and four concurrent fits ran 1.55 and 2.3 times faster than one at a time.

Each member x decision's paired log-loss gain against the anchor, with its one-sided 95% interval, per quarter
and overall, its calibration by odds band and its rounds per fold are in the private report
`$HORSETRACK_DATA_DIR/reports/gbm-challenger/japan-gbm-challenger-v1-e8f8dcafb0e1be66.md` and its tables beside
it; the development gain and its bounds are on each member's registry record. Which member the frozen rule chose,
whether it won and, if it did, the money row's return per ¥100 with its interval against the matched bettor and
cash are there too, withheld here (D21).

## Alternatives rejected and why

- **More than four configs, or a hyperparameter search.** The ticket caps the family at four configs; a search
  would multiply the variants searched for a choice the comparison does not need. The rounds are the one tuned
  setting, picked inside each fold on the training rows only.
- **Early stopping on a validation set.** A scored quarter is never a stopping set; the rounds come from the inner
  chronological folds and the model is refitted at that count (#1305).
- **Refitting the fills inside each inner split (the ridge's way).** `gbm_softmax.fit_rounds` takes a filled
  design, so the fold-mean and median fills are fitted once on the whole training span: their statistics include
  the inner validation rows' own values (a mild optimism shared by every grid count, inside the training span),
  never the outer test rows. Frozen in the spec's model text.
- **An era interaction (the ridge's c era ln q_d).** ln q_d is a feature, so the trees can bend the offset by
  level; the scored quarters are all after the 2014-06-07 reform. The race date is not a feature.
- **A separate shrinkage for the late tier (the ridge's late ridge).** The trees' leaf-size floor and L2 penalty
  apply to every column; a per-column penalty has no LightGBM equivalent short of feature weights, which would be
  another tuned setting.
- **Exporting every member's folds.** The frozen rule exports the chosen member's only (whether or not it wins);
  the other members' out-of-fold p, f and u are in the private report's tables.
- **Fold workers as processes.** The fits share the read-only frames without copies in threads; LightGBM releases
  the interpreter during boosting, and the run is deterministic whatever the number of workers (one thread per
  fit, fixed seeds).

## What this rules out

Withheld (D21): the paired log-loss gains, their intervals, the calibration, the selection's outcome and the money
row (if it ran) are in the private report and the family's registry records; this public report gives none, nor
which way any comparison fell. Read against the frozen rule, the chosen member's BET interval decides whether
these LightGBM configs on the wave 1+2 families beat #1294's ridge at the winner on the development quarters
2021-Q1 to 2026-Q3 (its lower bound above 0), and, only then, whether its p bets the board at a better return than
the matched market-only bettor. None of it speaks for other configs, features (wave 3, #1293's forecast), pools or
decisions, the quarters before 2021-Q1 or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per member x decision, unmeasured on the return (the comparison is a log-loss gain, recorded as a
development metric; D16 lists it unranked), plus the money row when the chosen member wins. Every row is built on
licensed sources, so it is listed here by option id only, with no rank or figure (D21); the ranks are in the
private `reports/leaderboard-japan.md` after `uv run horsetrack japan leaderboard`. The public
`docs/leaderboard/japan.md` is not regenerated by this PR (a rebuild would also carry every other family's newer
runs).

- `japan-gbm-challenger-v1/depth3:BET`
- `japan-gbm-challenger-v1/depth3:T-3`
- `japan-gbm-challenger-v1/depth5_leaves15:BET`
- `japan-gbm-challenger-v1/depth5_leaves15:T-3`
- `japan-gbm-challenger-v1/depth5_leaves31:BET`
- `japan-gbm-challenger-v1/depth5_leaves31:T-3`
- `japan-gbm-challenger-v1/depth3_native_nan:BET`
- `japan-gbm-challenger-v1/depth3_native_nan:T-3`
- The money row, when it runs: `japan-gbm-challenger-v1/<chosen member>:BET:board_at_d:p_x_odds_ge_1` (pool WIN,
  `decision_time`); whether it exists is part of the withheld outcome.

The family's committed registry summary (`docs/experiments/registry/japan/`) is not written by
`horsetrack japan gbm-challenger` and is not committed: it would list the money row's record or its absence, which
is the selection's outcome (D21). The records themselves are in the registry under the data directory. #1336
(proposed) carries the owner's D21 reading and a durable withholding of such outcome-conditional records across
the other committed-summary writers and the public leaderboard.

## Follow-ups filed

All `status:proposed` under epic #1185 (the owner promotes):

- #1307 (filed before this run): the ridge+GBM one-weight margin blend from the two exports (f and u of each),
  debut interactions and a rank-ordered likelihood, as variants of the one model.
- #1336: outcome-conditional registry records (this family's money row) kept out of the committed registry
  summary and the public leaderboard, with the owner's D21 reading.
- #1337: the challenger's v2, with `gbm_softmax.fit_rounds` taking a design builder so the fills are refitted
  inside each inner split, as the ridge's are, and fold workers as processes (threads scaled 1.55 times at two
  workers and 2.3 times at four, as the objective's numpy work holds the interpreter).
- #1338: this challenger rerun with wave 3's concepts against #1321's rerun of the anchor.
