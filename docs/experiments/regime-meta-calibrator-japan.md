# Experiment report: Continuous 2D odds-band and fine-regime Empirical-Bayes EV meta-calibrator (Japan, #1370)

Ticket #1370 (epic #1185). Family `japan-regime-meta-calibrator-v1` (hypothesis `E1370`). Modules `studies/regime_meta_calibrator.py` and `studies/regime_meta_calibrator_run.py`, command `horsetrack japan regime-meta-calibrator`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, `betting.yaml` is untouched, no holdout is opened and no bet is placed by code.

**Every figure is withheld (D21).** The study reads JRA-VAN card/runs metadata and realized dividends, JRDB/feature-store signals via `#1359` (`ev_calibration_dml`) and `0a` (`dual_stage_order` / `#1307` `gbm_blend_pl`), and Team-Nave pair closing-share drift exports via `0b` (`pair_final_odds`), so every return per ¥100, bootstrap interval, WIN odds-band rescue table, bleed-reduction table, SPA/StepM test statistic, chosen variant identity and exported out-of-fold table lives in the private report under `$HORSETRACK_DATA_DIR/reports/regime-meta-calibrator/`, the private causal out-of-fold exports (`$HORSETRACK_DATA_DIR/features/japan/models/regime_meta_calibrator/{T-3,BET}/`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D7, D8, D9, D14, D16, D17, D19 & D21:** operates strictly on the locked 4-pool playbook universe (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`; `WIDE`, `TRIO` and `FORECAST` fail closed) with `¥1,000` own-stake capacity dilution on `BRACKET_QUINELLA`, expanding quarterly strictly prior-quarter (`< q`) out-of-fold fitting, D7 meeting-clustered bootstrap intervals, and joint Hansen SPA + Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`) across all 12 pre-registered variants (`4 architectures x 3 kappa_lcb`). Holdout days are skipped unread via `development_filter`; all outputs and exports stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

1. **Continuous 2D `(EV_raw, odds_band)` monotone calibration (`cont_2d_odds`):** replacing 1D all-odds pooled step-PAV (`step_pav_1d_baseline`) with an inverse-variance-weighted, L2-regularized smooth monotone hinged basis over `EV_raw` interacted with `odds_band` (`lt6x`, `6_15x`, `15_30x`, `ge30x`) isolates low-variance short- and mid-odds `WIN` overlays from `>= 30x` longshot winner's-curse attenuation while preserving strictly positive upper-tail slope within each odds band.
2. **Fine-regime Empirical-Bayes shrinkage & `0a`/`0b` epistemic uncertainty (`cont_2d_fine_regime`, `cont_2d_full_0ab`):** adding L2-shrunk Empirical-Bayes fixed effects across audited fine-regime dimensions (`sub_regime`, `fine_class`, `weight_type`, `is_filly_only`, `rno_band`, `venue_tier`, `field_band`, `flow_align`, `agree_score`, and exact `takeout.race_takeout` payout-rate boost lift) plus `0a`/`0b` signals (`intraday_draw_ae`, `intraday_front_ae`, `kappa_pair_oof`) and analytical ridge posterior SE `se_meta_est = sqrt(sigma_resid^2 * x^T (X^T W X + Lambda)^{-1} x + sigma_drift^2)` under unified `R_lcb = ev_meta_post - kappa_lcb * se_meta_est > 1.0` and `conf_dml > 0` gating cuts negative-alpha regime bleed while improving net risk-adjusted return over the 1D baseline. The null: no architecture beats break-even under joint SPA/StepM control.

## Method (frozen in the spec before any scored read)

- **Causal inputs & regime decomposition (`load_meta_calibrator_candidates`, `classify_*`):**
  - Integrates `#1359` causal OOF candidates across the locked 4 pools, `0a` (`dual_stage_order` when exported, falling back to `#1307` `gbm_blend_pl` for `u` and Ridge-vs-GBM `agree_score`), `0b` (`pair_final_odds` causal `o_plug_pair`, `payout_rate_race`, `sigma_drift`, `kappa_pair_oof`), exact per-race JRA payout-rate boosts (`takeout.race_takeout`), and development-day JRA-VAN card/runs metadata (`development_filter`, zero holdout days opened).
  - Classifies every candidate causally into `odds_band` (`lt6x`, `6_15x`, `15_30x`, `ge30x`), `sub_regime`, `fine_class` (`DEBUT`, `MAIDEN`, `C1`, `C2`, `C3`, `OP_L`, `G2`, `G1_G3`), `weight_type` (`handicap`, `set`, `allowance`), `is_filly_only`, `rno_band` (`R01_R04`, `R05_R08`, `R09_R11`, `R12`), `venue_tier` (`major4`, `chukyo`, `local5`), and `field_band` (`small_le11`, `mid_12_14`, `large_15_18`).
- **Four frozen calibration architectures (`fit_regime_meta_calibrator_oof`):**
  - Fitted strictly on prior quarters (`< q`) per `(decision, pool)` on eligible non-jump, non-floor, started, non-refunded rows against realized gross return per ¥1 staked (`dividend / 100.0` on hits, else `0.0`), with first quarter held as burn-in:
    - `step_pav_1d_baseline`: 1D all-odds pooled Empirical-Bayes shrunk monotone PAV with conjugate posterior bin SE.
    - `cont_2d_odds`: heteroscedastic inverse-variance-weighted (`w_i = 1 / max(odds_eff_d - 1, 0.5)`), L2-regularized smooth softplus-hinged monotone 2D basis over `(EV_raw, odds_band)`.
    - `cont_2d_fine_regime`: `cont_2d_odds` plus L2-shrunk fine-regime fixed effects and continuous flow/agreement/takeout-boost covariates.
    - `cont_2d_full_0ab`: `cont_2d_fine_regime` plus `0a`/`0b` signals (`intraday_draw_ae`, `intraday_front_ae`, `kappa_pair_oof`) and `sigma_drift^2` in `se_meta_est`.
- **Unified LCB gating, multiple-testing control & causal export (`score_study`, `export_enriched_oof`):**
  - Evaluates all `4 x 3 = 12` counted variants (`architectures x kappa_lcb in {0.0, 0.5, 1.0}`) under the unified gate `ev_meta_post - kappa_lcb * se_meta_est > 1.0` and `conf_dml > 0.0` on natural horizons (`T-3` for `WIN` and `BRACKET_QUINELLA`; `BET` for `PLACE` and `QUINELLA`), settling `BRACKET_QUINELLA` with `¥1,000` capacity dilution and running D7 meeting-clustered bootstrap, Hansen's SPA, and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`).
  - Exports strictly causal `EXPORT_COLUMNS` (zero outcome, dividend, finish-position, or pool-total columns; passing `multipool_router.verify_causal_inputs`) to `$HORSETRACK_DATA_DIR/features/japan/models/regime_meta_calibrator/{T-3,BET}/<quarter>.parquet`, refusing any path inside git.

## Execution

Frozen as `japan-regime-meta-calibrator-v1`, spec sha256 `19e5dfdbc3ec90d729ad7a97a29e944212b83dbf0cafbd079e14e8a16871ffbd` (scored run at git `d177591`, 2026-12-10, 12 frozen variants across `2022Q1–2026Q3` with `2021Q4` burn-in, exit 0). Scored on development days only with zero holdout days opened; private scored run outputs, causal OOF parquets and registry entries remain under `$HORSETRACK_DATA_DIR` (D21).

## Results

Withheld (D21). All per-variant returns, D7 bootstrap bounds, WIN odds-band rescue diagnostics (`lt6x`, `6_15x`, `15_30x`, `ge30x`), bleed-reduction diagnostics (`ge30x`, `handicap`, `G1_G3`, `filly_only`, `OP_L`, `R12`), SPA/StepM p-values and superior-model sets live in `$HORSETRACK_DATA_DIR/reports/regime-meta-calibrator/` and the family's registry records.

## Alternatives rejected and why

- **1D all-odds pooled step-PAV (`step_pav_1d_baseline`) as the sole calibrator:** retained as the in-family baseline only because pooling `>= 30x` longshots with short-priced `< 6x` `WIN` overlays attenuates short-odds expected returns and flattens upper-tail slope.
- **Hard binary `(pool, coarse_regime)` cell cutoffs:** replaced by continuous L2-shrunk Empirical-Bayes fixed effects and analytical ridge posterior SE `se_meta_est` so sparse regime cells widen `se_meta_est` continuously instead of creating discrete threshold cliffs.
- **Unweighted OLS on raw gross returns:** rejected because high-odds longshots carry variance scaling roughly as `odds - 1`, which destabilizes ridge estimates unless inverse-variance weighted.

## What this rules out

Withheld (D21): every return, interval, diagnostic count and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the family evaluates flat-stake unified LCB gating across the locked 4-pool universe on development quarters only, without opening the locked holdout or modifying live staking/placement configuration (D14, D19).

## Leaderboard rows

Built on licensed sources (`jravan`, `jrdb`, `teamnave`), so only option patterns are listed here, with no figure (D21), and no committed registry summary is written (#1336).

- `japan-regime-meta-calibrator-v1/{step_pav_1d_baseline,cont_2d_odds,cont_2d_fine_regime,cont_2d_full_0ab}:k{0.0,0.5,1.0}`

## Follow-ups

Feed `#1370`'s exported causal `(ev_meta_post, se_meta_est)` parquets into `#1371` (`dynamic_staking_v2`) for concave-impact covariance staking with `2x BRACKET_QUINELLA` wheeling and `¥10,000` vs `¥20,000` caps without opening the holdout.
