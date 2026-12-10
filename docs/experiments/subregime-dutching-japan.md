# Experiment report: Conviction tiers, Newcomer vs Maiden sub-regime gating and within-pool Sigma_race dutching (Japan, #1364)

Ticket #1364 (epic #1185). Family `japan-subregime-dutching-v1` (hypothesis `E1364`). Modules `studies/subregime_dutching.py` and `studies/subregime_dutching_run.py`, command `horsetrack japan subregime-dutching`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads JRA-VAN runs and payout/pool-size labels, `debut` and `market` feature-store tables (JRA-VAN, JRDB and Team-Nave), `#1359`'s post-calibrated `(EV_cal, SD_ticket, conf_dml)` exports, and `#1307`'s Plackett-Luce ordering and `ridge13` / `depth3_native_nan` margin exports, so every conviction-tier return and posterior multiplier, fine sub-regime return and shrunk OOF cell statistic, within-pool dutching pattern share, overall return, bootstrap interval, SPA p-value, StepM superior set, recommended router identity and resolved upstream ordering identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/subregime-dutching/japan-subregime-dutching-v1-af2f54fe62c5f350.md`), the private SPA/StepM JSON (`$HORSETRACK_DATA_DIR/reports/subregime-dutching/japan-subregime-dutching-v1-af2f54fe62c5f350-spa-stepm.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **Locked candidate pool set & follow-up scope (owner, 2026-12-10):** restricts the candidate pool universe strictly to `WIN`, `PLACE`, `BRACKET_QUINELLA` (`枠連`), and `QUINELLA` (`馬連`), excluding `WIDE`, `TRIO`, and `FORECAST`, and evaluates continuous model conviction grading, fine `Newcomer` vs `Maiden` sub-regime conditions before exclusion, and within-pool multi-betting ("dutching" up to 3 tickets per pool) ahead of `#1365`'s dynamic `¥100-¥10,000` stake-sizing study.
- **D7, D9, D14, D16, D17, D19 & D21:** strictly prior-quarter (`< k`) Empirical-Bayes conviction and sub-regime cell estimation, causal `T-3 -> BET` routing, flat-stake evaluation with `¥1,000` capacity dilution on `BRACKET_QUINELLA`, D7 one-sided 95% meeting-cluster bootstrap, and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`). Holdout days are skipped unread via `development_filter`; all empirical outputs stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

1. **Conviction grading:** combining `#1359`'s 13-concept Neyman-orthogonal DML consensus `conf_dml`, `#1307`'s linear-vs-tree margin agreement `min(f_ridge, f_gbm)`, and `#1358`'s horizon-matched flow alignment (`-delta_ln_q` pre-`T-3` contrarian fade at `T-3`; `+delta_ln_q` confirmation at `BET`) separates genuine fundamental overlays from noisy winner's-curse tail tickets inside mid-range `EV_cal` cohorts.
2. **Granular `Newcomer` vs `Maiden` sub-regime gating:** `#1331`'s coarse `newcomer_maiden` tier merges pure 0-start `DEBUT` (`新馬`) races, mixed-debut `MAIDEN` (`未勝利` with `debut_share > 0`) races, and all-raced experienced `MAIDEN` (`debut_share == 0`) races across `turf` and `dirt`. Decomposing into 10 fine class-experience-surface sub-regimes and gating on strictly prior-quarter (`< k`) Empirical-Bayes shrunk OOF cell returns (`cell_shrunk_ret_oof > 100.0`) isolates structurally unpriceable pair-pool cells without blanket-excluding profitable sub-regimes.
3. **Within-pool `Sigma_race` dutching:** lifting `#1360`'s 1-ticket-per-pool constraint inside the exact top-3 ordered state-space covariance router allows mutually exclusive `WIN` overlays ($\text{Cov}_{ab} < 0$) and covariance-penalized multi-ticket overlays in the same race when marginal portfolio utility clears the threshold. The null: no sub-regime-gated or dutched rule beats break-even after own-stake capacity dilution and family-wide multiple-testing adjustment.

## Method (frozen in the spec before any scored read)

- **Strictly prior-quarter (`< k`) conviction tiers, 4-pool p25 `V_hat`, and Empirical-Bayes `(ev_post, se_est)`:**
  - Fits strictly `< k` flat-race 25th-percentile pool depth `V_hat(quarter, pool, class_tier)` across all 4 locked pools (`y_pool_yen_{win,place,bracket_quinella,quinella}`).
  - Standardizes `conf_dml`, `agree_score`, and `flow_align` per `(decision, pool)` strictly on `< k` to form `conviction_score = 0.50 * z_dml + 0.30 * z_agree + 0.20 * z_flow`, partitioning `conf_dml <= 0` into `neg_dml` and `conf_dml > 0` into `< k` tertiles `low`, `medium`, and `high`.
  - Fits single-ticket prior-quarter (`< k`, `single_ticket_prior = True`) Empirical-Bayes posterior multiplier `eta` and finite-sample estimation SE `se_est` (`post_prior_weight = 60.0`) per `(pool, conviction_tier)` and Empirical-Bayes shrunk cell return `cell_shrunk_ret_oof` (`cell_prior_weight = 50.0`, neutral cold-start prior `cell_prior_mean = 100.5`) per `(pool, sub_regime)` on DML-positive overlays.
- **Fine sub-regime decomposition:** classifies each `(decision, race_id)` from decision-time `race_class`, `surface`, and priced-runner `is_debut` share into `newcomer_0start:{turf,dirt}`, `maiden_high_debut:{turf,dirt}`, `maiden_experienced:{turf,dirt}`, `allowance_conditions:{turf,dirt}`, and `open_graded:{turf,dirt}`.
- **Generalized within-pool `Sigma_race` dutching and 12-variant family (`2021Q4-2026Q3`):**
  - Crosses `2 cell gates` (`all_flat`, `oof_proven_cells` requiring `cell_shrunk_ret_oof > 100.0`) x `3 within-pool modes` (`max1_per_pool` up to 3 total tickets, `dutch_win3_other1` allowing up to 3 `WIN` tickets and 1 per other pool up to 4 total tickets, and `dutch_all_up_to3` allowing up to 3 tickets in any pool up to 4 total tickets) x `2 margins m in {0.03, 0.06}` (`12` counted variants) on the causal `T-3 -> BET` clock under greedy covariance-penalized marginal utility `(ev_post - 1) - 0.0004 * delta_var >= 0.75 * m`.
- **Causal enriched candidate export:** exports per-quarter parquets (`2021Q4-2026Q3`) under `$HORSETRACK_DATA_DIR/features/japan/models/subregime_dutching/{BET,T-3}/` carrying `EXPORT_COLUMNS` (`ev_cal`, `ev_post`, `se_est`, `conviction_score`, `conviction_tier`, `sub_regime`, `cell_shrunk_ret_oof`, `v_hat_pool`, `odds_eff_d`, `sd_ticket`, `horse_ids`; zero outcome/dividend columns) for `#1365`.

## Execution

Frozen and scored as `japan-subregime-dutching-v1`, spec sha256 `af2f54fe62c5f350b23cc98df2fe00d0e265bff8f2d15d87e6dd805a1b3eaefb` (git `a8d4a2e`, 2026-12-10, exit 0). All 12 counted variants scored across `2021Q4-2026Q3` on development days only with zero failed records and zero holdout days opened.

## Results

Withheld (D21). All router return tables, conviction-tier tables, fine `Newcomer`/`Maiden`/class-surface sub-regime diagnostics, within-pool dutching pattern tables, and joint Hansen SPA / Romano-Wolf StepM test statistics live in `$HORSETRACK_DATA_DIR/reports/subregime-dutching/japan-subregime-dutching-v1-af2f54fe62c5f350.md`, `$HORSETRACK_DATA_DIR/reports/subregime-dutching/japan-subregime-dutching-v1-af2f54fe62c5f350-spa-stepm.json`, and the family's registry records.

## Alternatives rejected and why

- **Evaluating single-ticket prior calibration targets (`_gross_1`) with full-race candidate combination counts `n_c`:** rejected because passing unpicked candidate pairs into multi-combination dilution inflates `n_combinations` to `14-153` and distorts single-ticket `BRACKET_QUINELLA` `¥1,000` dilution; `single_ticket_prior = True` pins `n_combinations = 1`.
- **Asymmetric `n_c >= 2` single-winner dilution on already-`¥10`-floored `WIN`, `PLACE`, and `QUINELLA` dividends:** rejected because re-flooring an already `¥10`-floored dividend after a `< 0.03%` deep-pool adjustment imposes an artifactual `-¥10` step penalty on dutched `WIN` bets and misapplies single-winner math to co-placer `PLACE`.

## What this rules out

Withheld (D21): every return, interval, conviction-tier statistic, sub-regime cell figure, dutching pattern share and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the run evaluates conviction grading, fine sub-regime OOF gating, and within-pool `Sigma_race` dutching at flat stakes across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` over development quarters `2021Q4-2026Q3` only. None of it evaluates variable Yen stake sizing (`#1365`) or opens the locked holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `cell_gate x pool_mode x margin` (`2 x 3 x 2 = 12` rows). Built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-subregime-dutching-v1/{all_flat,oof_proven_cells}:{max1_per_pool,dutch_win3_other1,dutch_all_up_to3}:m{0.03,0.06}`

## Follow-ups

Consume the exported enriched candidate parquets (`v_hat_pool`, `odds_eff_d`, `ev_cal`, `ev_post`, `se_est`, `conviction_tier`, `sub_regime`, `sd_ticket`) in `#1365` (`dynamic_staking`) to optimize real-time `¥100-¥10,000` variable ticket stakes under concave 4-pool price impact and exact `Sigma_race` covariance, and refresh the Saturday playbook bundle without opening the holdout.
