# Experiment report: Dual-stage full-store ordering ensemble with intraday track bias and pairwise pace synergy (Japan, #1368)

Ticket #1368 (epic #1185). Family `japan-dual-stage-order-v1` (hypothesis `E1368`). Modules `studies/dual_stage_order.py` and `studies/dual_stage_order_run.py`, command `horsetrack japan dual-stage-order`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, `betting.yaml` is untouched, no holdout is opened and no bet is placed by code.

**Every figure is withheld (D21).** The study reads all 13 registered feature-store concepts (`jravan`, `jrdb` and `teamnave`) across `2003–2026Q3` plus JRA-VAN card/runs metadata and realized dividends, so every paired winner and top-2 pair log-loss gain, bootstrap interval, simplex blend weight, Stage-2 combiner weight, pairwise synergy coefficient, fold timing, chosen member/ordering identity and exported out-of-fold table lives in the private report (`$HORSETRACK_DATA_DIR/reports/dual-stage-order/japan-dual-stage-order-v1-ed09be2e8d7e1a79.md`), the private parquets under `$HORSETRACK_DATA_DIR/reports/dual-stage-order/`, the private out-of-fold exports (`$HORSETRACK_DATA_DIR/features/japan/models/dual_stage_order/{BET,T-3}/japan-dual-stage-order-v1-ed09be2e8d7e1a79/`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D7, D9, D10, D14, D16, D17, D19 & D21:** trains expanding quarterly folds from `2003-01-01` (`D10`) across `2021Q1–2026Q3` (`2021Q1` OOF burn-in, `2021Q2–2026Q3` scored) at `BET` and `T-3` with 7-day D9-embargoed inner chronological CV (`inner_splits = 2`), evaluating Stage-1 Win models on paired per-race winner log loss (`win_ll`) and Stage-2/3 finishing-order models on paired per-race unordered top-2 pair log loss (`top2_pair_ll`) against the decision-time market board with D7 one-sided 95% meeting-clustered bootstrap intervals. Holdout days are skipped unread via `development_days` and `development_filter`; all outputs and exports stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

1. **Causal intraday `(venue, surface)` track bias & explicit race-regime context (`compute_intraday_track_bias`, `build_regime_context_features`):** attaching causal same-day `(venue, surface)` inside-rail and front-runner actual-vs-expected (`A - E`) bias strictly from earlier races settled at least `30 minutes` before the target race's decision clock (`post_earlier + 30 min <= decision_min(r)`, zero look-ahead) alongside explicit race-regime indicators and interactions (`race_class`, `weight_type`, `is_filly_only`, `rno_norm`, `field_size_norm`) lets a 3-family Stage-1 Win OOF simplex stack (`elastic_condlogit` + `gbm_depth4_et` Extra-Trees + `gbm_pl_depth3` top-3 Plackett-Luce GBM -> `< q` simplex `blend_3fam`) reduce out-of-fold winner log loss relative to the decision-time market board.
2. **Decoupled Stage-2/3 Co-Finisher head & 6-term pairwise synergy kernel (`gbm_cofinish_depth4`, `_pair_feature_tensor`, `dual_stage_race_probabilities`):** decoupling runner-up/show propensity (`gbm_cofinish_depth4` trained on top-3 co-finishing over the full store) from Stage-1 win utility and adding an L2-regularized (`< q`) 6-term pairwise interaction kernel `psi_{ij}` (`both_early_duel`, `lone_speed_x_stalker`, `draw_proximity`, `inside_pair_x_rail_bias`, `same_bracket`, `same_connections`) inside exact `O(N^2)` sequential top-3 probability summation reduces out-of-fold top-2 pair log loss relative to single-stage discounted Harville ordering. The null: neither the 3-family Stage-1 blend nor the decoupled co-finisher + pairwise synergy ordering improves paired log loss over the market board or single-stage discounted ordering.

## Method (frozen in the spec before any scored read)

- **Full-store causal feature matrix & intraday track bias (`load_frames`, `compute_intraday_track_bias`, `build_regime_context_features`):**
  - Reads all registered causal features across the 13 feature-store concepts (`612` store features at `BET`, `606` at `T-3`) from `2003` through `2026Q3` on development days only, dropping ineligible races (`< 2` priced runners at `d` or no priced winner, `#1292`).
  - Computes shrunk (`prior_races = 3.0`) same-day `(venue, surface)` inside-draw and early-speed `A - E` residuals using only prior same-day races meeting the `30-minute` post-time settlement buffer before the decision clock (`post_earlier + 30 min <= post_target - lag_d`), plus `build_regime_context_features` race-regime indicators and `regime x ln_q` interactions.
- **Stage-1 3-family Win ensemble & `< q` simplex stack (`fit_job`, `fit_simplex_blend_oof`):**
  - Per `(decision, quarter)` fold across the `23` active quarters `2021Q1–2026Q3` (`23 x 4 jobs x 2 decisions = 184` fold fits; `2021Q1` OOF burn-in, `22` quarters `2021Q2–2026Q3` scored and exported):
    - `elastic_condlogit`: within-race conditional logit on all standardized store + context columns + missingness flags + `debut_x` crossings (`DEFAULT_RIDGE_GRID = (50.0, 500.0, 5000.0)`, `DEFAULT_LATE_MULTIPLIER = 10.0` via 7-day embargoed inner chronological CV).
    - `gbm_depth4_et`: native-NaN within-race softmax LightGBM with randomized Extra-Trees splits (`max_depth = 4`, `num_leaves = 15`, `extra_trees = True`, `feature_fraction = 0.35`, `DEFAULT_ROUNDS_GRID = (0, 25, 50, 100, 200, 400, 600)`).
    - `gbm_pl_depth3`: native-NaN top-3 down-weighted Plackett-Luce LightGBM (`max_depth = 3`, `num_leaves = 8`, `pl_stage_weights = (0.5, 0.25)`).
  - `blend_3fam`: fits simplex weights `w in Delta^3` (`w >= 0`, `sum w = 1`) and market scale `b` strictly on prior out-of-fold quarters (`< q`) maximizing conditional-logit winner log-likelihood.
- **Stage-2/3 Co-Finisher head, pairwise synergy & exact `O(N^2)` top-3 evaluation (`fit_stage23_combiner_oof`, `fit_synergy_theta_oof`, `_batch_dual_probabilities`):**
  - `gbm_cofinish_depth4` fits a dedicated native-NaN co-finishing booster (`max_depth = 4`, `num_leaves = 15`) on top-3 placement relevance over `ln q_d`.
  - Strictly on prior out-of-fold quarters (`< q`), compares 3 finishing-order variants (`order_blend_3fam_discounted`, `order_dual_stage_plain`, and `order_dual_stage_synergy` with L2-penalized 6-term `psi_{ij}`), exporting `#1307`-compatible + enriched per-quarter OOF predictions (`<member>-predictions.parquet`), runner top-3 probabilities (`<ordering>-top3.parquet`), unordered pair probabilities (`<ordering>-pairs.parquet`), and stage JSON manifests (`<ordering>-stages.json`) outside git.

## Execution

Frozen as `japan-dual-stage-order-v1`, spec sha256 `ed09be2e8d7e1a7944425aab2372258c62489bcf867debb587fa169223fbc565` (scored run at git `cfebc93`, 2026-12-10, `184 / 184` fold fits across `2021Q1–2026Q3` ok, exit 0; append-only registry retains earlier pre-fix run records; post-run review tightened `G2` class ordering and missing-sentinel pair masking without altering `study_spec()`). Scored on development days only across `2021Q2–2026Q3` (`2021Q1` burn-in, `22` scored quarters) with zero holdout days read.

## Results

Withheld (D21). All paired winner and top-2 pair log-loss gains, meeting-clustered bootstrap intervals, per-quarter Stage-1 simplex weights, Stage-2 combiner and 6-term pairwise synergy parameters, and fold timings live in `$HORSETRACK_DATA_DIR/reports/dual-stage-order/japan-dual-stage-order-v1-ed09be2e8d7e1a79.md`, `$HORSETRACK_DATA_DIR/reports/dual-stage-order/japan-dual-stage-order-v1-ed09be2e8d7e1a79-{comparison,blends,stages,fits}.parquet`, and the family's registry records.

## Alternatives rejected and why

- **Single-utility Harville reuse (`u_2 = gamma_2 u_1` without a co-finisher head):** included as the `order_blend_3fam_discounted` ablation baseline rather than assumed sufficient, because runners that grind into 2nd/3rd differ structurally from high-variance win-or-fade types and violate independence from the winner's pace/draw profile.
- **Same-day track bias without a 30-minute post-time settlement buffer:** rejected as causal look-ahead because an earlier race whose post time is `< 30 minutes` before the target race may not have official finalized finishing positions and dividends settled when `T-3` or `BET` runs.
- **Unregularized `N x N` pair-table tree model:** rejected to prevent combinatorial overfitting across $\binom{N}{2}$ pairs; using a compact 6-feature domain-structured L2-penalized pairwise kernel `psi_{ij}` on top of full-store runner utilities `(u_1, u_2, u_3)` keeps `O(N^2)` normalization exact and stable out of fold.

## What this rules out

Withheld (D21): every log-loss gain, interval, blend weight, synergy parameter and selection outcome lives in the private report and registry records. Read against the frozen protocol, the run evaluates Stage-1 winner and Stage-2/3 top-2 pair probabilistic accuracy across `2021Q2–2026Q3` at `BET` and `T-3` only. None of it evaluates money returns or dynamic staking directly before downstream 2D meta-calibration (#1370) and dynamic staking v2 (#1371) or opens the locked holdout, and it is a single run (ledger).

## Leaderboard rows

Outcome & finishing-order probability forecast family (`2 x (4 + 3) = 14` scored `decision x variant` records; probability-only backbone families add no money row directly to `docs/leaderboard/japan.md` until paired with a pricing and staking rule, D8/D16). Built on licensed sources, so only option patterns are listed here, with no figure (D21), and no committed registry summary is written (#1336).

- `japan-dual-stage-order-v1/{elastic_condlogit,gbm_depth4_et,gbm_pl_depth3,blend_3fam}:{BET,T-3}`
- `japan-dual-stage-order-v1/{order_blend_3fam_discounted,order_dual_stage_plain,order_dual_stage_synergy}:{BET,T-3}`

## Follow-ups

Consume `#1368`'s exported dual-stage runner (`p`, `p_top2`, `p_top3`, 3-family agreement) and pair (`p_top2`, `p_top3`, `psi_pair`) probabilities alongside `#1369`'s pair closing-drift & per-race takeout-boost forecasts inside `#1370`'s continuous 2D odds-band and fine-regime Empirical-Bayes EV meta-calibrator.
