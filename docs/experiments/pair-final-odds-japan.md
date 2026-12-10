# Experiment report: Pair-pool Bracket Quinella and Quinella closing-share drift nowcast and per-race takeout boosts (Japan, #1369)

Ticket #1369 (epic #1185). Family `japan-pair-final-odds-v1` (hypothesis `E1369`). Modules `studies/pair_final_odds.py` and `studies/pair_final_odds_run.py`, command `horsetrack japan pair-final-odds`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, `betting.yaml` is untouched, no holdout is opened and no bet is placed by code.

**Every figure is withheld (D21).** The study reads Team-Nave `WAKU` (`枠連`) and `UMAFUKU` (`馬連`) pre-off and closing boards (`T-10`, `T-3`, `BET`, `LAST-ODDS`), JRA-VAN card/runs metadata and realized dividends, and the `market` feature concept's decision-time runner shares, so every paired closing-share MSE gain, bootstrap interval, predictive interval coverage rate, per-quarter convex blend weight, chosen model identity and exported out-of-fold table lives in the private report (`$HORSETRACK_DATA_DIR/reports/pair-final-odds/japan-pair-final-odds-v1-2d9ea555eb3bcf14.md`), the private parquets under `$HORSETRACK_DATA_DIR/reports/pair-final-odds/`, the private causal out-of-fold exports (`$HORSETRACK_DATA_DIR/features/japan/models/pair_final_odds/{T-3,BET}/`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D1(A), D5, D7, D8, D9, D14, D16, D17, D19 & D21:** models the price half for the two pair pools in the locked 4-pool playbook universe (`BRACKET_QUINELLA` and `QUINELLA`; `WIDE`, `TRIO` and `FORECAST` excluded) as expanding quarterly out-of-fold log closing-share residuals `y = ln q_final - ln q_d` against the `random_walk` decision-board baseline (`q_final = q_d`), with 7-day D9-embargoed inner chronological hyperparameter selection, D7 one-sided 95% meeting-clustered bootstrap intervals, predictive interval coverage diagnostics (`50%`, `80%`, `95%`), and exact per-race JRA payout-rate resolution via `takeout.race_takeout`. Holdout days are skipped unread via Parquet row-group `race_date` footer statistics and `development_filter`; all outputs and exports stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

1. **Cross-pool implied-share arbitrage & trajectory drift (`build_pair_drift_features`):** predicting `y = ln q_final - ln q_d` for `BRACKET_QUINELLA` (`枠連`) and `QUINELLA` (`馬連`) at `T-3` and `BET` from causal decision-time share levels, `T-10 -> T-3` (and `T-3 -> BET` at `BET` only, excluded at `T-3`) trajectory velocities, cross-pool arbitrage gaps (`arb_vs_harville_win = ln q_d - ln q_harville_win_d` and `arb_waku_vs_quin = ln q_waku_d - ln q_quin_agg_d`), race-card structure (`race_no`, `field_size`, `is_handicap`, `is_filly_only`, `is_r12`, `is_major4`, `is_local5`) and race-specific payout rates reduces out-of-fold closing-share squared error relative to `random_walk` after exact within-race simplex renormalization (`sum_c q_hat_final,c = 1`).
2. **Exact per-race JRA payout-rate boosts & prior-quarter (`< q`) drift uncertainty (`resolve_race_payout_rate`, `plugged_pair_odds`, `attach_oof_drift_uncertainty_and_kappa`):** resolving designated JRA race/day return-rate boosts (`takeout.race_takeout` across base `0.775` vs Super Premium / Premium / Ultra Premium schedules) into tenth-floored plug-in closing odds `o_plug_pair` alongside strictly `< q` Empirical-Bayes odds-band residual dispersion `sigma_drift` and conditional hit-drift `kappa_pair_oof` supplies leak-free pair price-half inputs for downstream 2D meta-calibration (#1370). The null: no residual forecaster improves paired closing-share MSE over `random_walk`.

## Method (frozen in the spec before any scored read)

- **Causal pair-board frame & per-race takeout lookup (`load_pair_drift_frames`, `resolve_race_payout_rate`):**
  - Reads Team-Nave `WAKU` and `UMAFUKU` snapshots under `#1141` minute-floored board availability and `#1300` banded lags (`T-10`, `T-3`, `BET`), left-joining `LAST-ODDS` onto the decision-time board as the training/evaluation target only (preserving live-at-`d` combinations on races with post-`d` scratches for causal renormalization and export), and skipping vendor gaps (`teamnave.gaps.vendor_gap`), jump races, floor-bound boards (`any(odds_d <= 1.1)`), and locked holdout row groups unread.
  - Computes decision-time Harville implied pair/bracket shares strictly from decision-time priced runners in the `market` store (without post-race `is_scratched` filtering) and aggregates `UMAFUKU` bracket-pair implied shares into `ln_q_quin_agg_d` for `BRACKET_QUINELLA` cross-pool arbitrage.
  - Resolves each race's exact JRA payout rate `payout_rate_race` and `boost_kind` via `takeout.race_takeout`.
- **Expanding quarterly models & strictly `< q` convex blend (`fit_pair_fold_models`, `score_study`):**
  - Across `2021Q3-2026Q3` (`2021Q2` burn-in) at `T-3` and `BET` for `BRACKET_QUINELLA` and `QUINELLA`, fits `ridge` (`ridge_grid = (1, 10, 100, 1000, 10000)`) and `gbm` (`rounds_grid = (15, 30, 60, 120, 200)`) with 7-day embargoed inner chronological CV (`inner_splits = 2`), renormalizing predicted shares `exp(ln_q_d + mu_hat)` within each `(race_id, pool)` so shares sum to `1`.
  - Fits convex blend weight `w_ridge in [0, 1]` for `blend_ridge_gbm` strictly on prior out-of-fold quarters (`< q`), evaluates `random_walk`, `ridge`, `gbm`, and `blend_ridge_gbm` (`2 x 2 x 4 = 16` frozen `decision x pool x variant` configurations) on paired per-race closing-share MSE gain vs `random_walk`, and attaches `< q` Empirical-Bayes (`prior_weight = 40.0`) odds-band `sigma_drift` and `kappa_pair_oof`.
  - Exports strictly causal `EXPORT_COLUMNS` (`race_id`, `race_date`, `quarter`, `pool`, `ticket_key`, `odds_d`, `ln_q_d`, `mu_drift`, `ln_q_hat_final`, `payout_rate_race`, `boost_kind`, `o_plug_pair`, `sigma_drift`, `kappa_pair_oof` — zero outcome or dividend columns) to `$HORSETRACK_DATA_DIR/features/japan/models/pair_final_odds/{T-3,BET}/<quarter>.parquet`.

## Execution

Frozen as `japan-pair-final-odds-v1`, spec sha256 `2d9ea555eb3bcf148997631925bb8cc4bbaea16b1f503c56c772cf790006f572` (scored run at git `d02a5b3`, 2026-12-10, exit 0; append-only registry retains earlier pre-fix run records). Scored on development days only across `2021Q3-2026Q3` with zero holdout row groups opened.

## Results

Withheld (D21). All paired closing-share MSE gains vs `random_walk`, meeting-clustered bootstrap intervals, `50% / 80% / 95%` predictive interval coverage tables, and per-quarter `ridge` vs `gbm` blend weights live in `$HORSETRACK_DATA_DIR/reports/pair-final-odds/japan-pair-final-odds-v1-2d9ea555eb3bcf14.md`, `$HORSETRACK_DATA_DIR/reports/pair-final-odds/japan-pair-final-odds-v1-2d9ea555eb3bcf14-{comparison,coverage,blends}.parquet`, and the family's registry records.

## Alternatives rejected and why

- **Including `delta_ln_q_t3_bet` in the `T-3` feature set:** rejected as causal look-ahead because `BET` (`post - 66 s`) has not occurred at `T-3`; `build_pair_drift_features` excludes `delta_ln_q_t3_bet` whenever `decision == "T-3"`.
- **Unnormalized independent log-share predictions (`ln_q_d + mu_hat` without race-level simplex renormalization):** rejected because independent combination residuals allow predicted final implied shares in a race to drift away from `1.0`, biasing `plugged_pair_odds`.
- **Constant `0.775` payout rate across all races:** rejected because designated JRA Super/Ultra/Premium races shift actual tote return rates materially (`takeout.race_takeout`), directly altering decision-time and closing fair odds.

## What this rules out

Withheld (D21): every MSE gain, interval, coverage rate and blend weight lives in the private report and registry records. Read against the frozen protocol, the run evaluates `BRACKET_QUINELLA` and `QUINELLA` closing-share residual forecasting over development quarters `2021Q3-2026Q3` at `T-3` and `BET` only. None of it evaluates money returns directly before downstream outcome/price integration (#1370) or touches the locked holdout, and it is a single run (ledger).

## Leaderboard rows

Price-half forecast family (`2 x 2 x 4 = 16` frozen `pool x decision x variant` configurations; price forecasts add no money row directly to `docs/leaderboard/japan.md` until paired with an outcome rule, D8/D16). Built on licensed sources, so only option patterns are listed here, with no figure (D21), and no committed registry summary is written (#1336).

- `japan-pair-final-odds-v1/{BRACKET_QUINELLA,QUINELLA}:{T-3,BET}:{random_walk,ridge,gbm,blend_ridge_gbm}`

## Follow-ups

Integrate `#1369`'s exported causal `(o_plug_pair, payout_rate_race, sigma_drift, kappa_pair_oof)` parquets with `#1368`'s dual-stage pair probabilities inside `#1370`'s continuous 2D odds-band and fine-regime Empirical-Bayes EV meta-calibrator without opening the holdout.
