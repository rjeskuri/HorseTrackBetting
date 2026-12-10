# Experiment report: Per-pool OOF EV post-calibration and cross-fitted DML confidence attribution (Japan, #1359)

Ticket #1359 (epic #1185). Family `japan-ev-calibration-dml-v1` (hypothesis `E1359`). Modules `studies/ev_calibration_dml.py` and `studies/ev_calibration_dml_run.py`, command `horsetrack japan ev-calibration-dml`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads JRA-VAN runs and payout/pool-size labels, all 13 feature-store concepts (JRA-VAN, JRDB and Team-Nave), and out-of-fold candidate exports from #1307, #1331, #1342, #1343, #1344 and #1358, so every calibration error metric, overlay reliability table, cross-fitted DML concept attribution `theta` / `t_stat` / `partial_r2`, return, bootstrap interval, SPA p-value, StepM superior set and resolved upstream identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/ev-calibration-dml/japan-ev-calibration-dml-v1-6ffe09fd635e9c39.md`), the private SPA/StepM JSON (`$HORSETRACK_DATA_DIR/reports/ev-calibration-dml/japan-ev-calibration-dml-v1-6ffe09fd635e9c39-spa-stepm.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **Locked candidate pool set (owner, 2026-12-10):** restricts the candidate pool universe strictly to `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA`, excluding `WIDE` (`QUINELLA_PLACE`), `TRIO`, and `FORECAST` (Exacta).
- **D7, D9, D14, D16, D17, D19 & D21:** strictly prior-quarter (`< k`) calibration and 7-day D9-embargoed 2-way chronologically cross-fitted DML fits, flat-stake decision-time rules scored with D7 one-sided 95% meeting-cluster bootstrap and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`). Holdout days are skipped unread via `development_days` and `development_filter`; all empirical outputs stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

Raw predicted expected value `EV_raw` across heterogeneous pari-mutuel pools exhibits pool-specific calibration distortion (particularly multi-combination winner's-curse over-optimism when selecting maximum-EV tickets across $\binom{N}{2}$ pairs vs single-runner and 8-bracket pools). Fitting per-pool out-of-fold Empirical-Bayes shrunk Monotone PAV (Pool-Adjacent-Violators isotonic) post-calibration curves strictly on prior quarters (`< k`) places `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` onto a common realized gross-return currency `EV_cal`, while 2-way chronologically cross-fitted Neyman-orthogonal Double/Debiased Machine Learning (DML) across the 13 feature concepts net of nonlinear market `ln q_d` isolates true non-market signal agreement (`conf_dml > 0`). The null: no raw, PAV-calibrated, or DML-gated rule beats break-even after own-stake capacity dilution and family-wide multiple-testing adjustment.

## Method (frozen in the spec before any scored read)

- **Per-pool strictly prior-quarter (`< k`) Empirical-Bayes Monotone PAV EV post-calibrator:** at both `T-3` and `BET` across `2021Q4-2026Q3` (`2021Q3` calibration burn-in), bins prior-quarter (`< k`) structurally eligible active tickets by `EV_raw` (combining empirical quantiles and fixed selection-region knots), shrinks each bin's realized gross return per ¥1 staked (including `¥1,000` capacity dilution on `BRACKET_QUINELLA`) toward the pool's prior-quarter base return with pseudocount `prior_weight = 50`, and solves sample-weighted monotone non-decreasing Pool-Adjacent-Violators isotonic regression bounded in `[0.05, 1.75]`. Evaluates test-quarter `EV_cal` via monotone piecewise-linear interpolation and measures out-of-fold Expected Calibration Error (`ECE`) and squared error before and after post-calibration.
- **Chronological 2-way cross-fitted Neyman-orthogonal DML across the 13 feature concepts:** on the 13-concept feature store (`2021-2026` development days, strictly `< quarter_k` with a 7-day calendar embargo before quarter `k`'s start), splits training history chronologically at its midpoint date into two halves and cross-fits:
  1. Nonlinear market nuisance basis `W(ln_q)` (`ln_q`, `ln_q^2`, `ln_q^3`, `q_d`, within-race centered `ln_q` and `ln_q^2`, inverse field size, and race Shannon entropy) against top-3 finishing relevance `Y`, yielding within-race centered outcome residuals `Y_tilde`.
  2. Per-concept orthogonalized group index `D_tilde_g` (fitting ridge concept direction `w_dir` on `W`-orthogonalized standardized concept features + uncentered missingness flags in half `a`, evaluating on complement half `b` and partialing out `W` via half-`a` nuisance projection `gamma_w`), estimating Neyman-orthogonal `theta_g`, meeting-clustered influence-function standard errors, `t_stat`, and `partial_r2`.
  3. Causal test-quarter runner confidence `conf_dml` (scored strictly on decision-time priced runners `np.isfinite(ln_q)` so pre-decision scratches never perturb race nuisance statistics or within-race centering), aggregated onto single-runner (`WIN`, `PLACE`), pair (`QUINELLA`), and softmax-`u`-weighted active bracket (`BRACKET_QUINELLA`) tickets.
- **Causal post-calibrated candidate export:** exports per-quarter parquets (`2021Q4-2026Q3`) under `$HORSETRACK_DATA_DIR/features/japan/models/ev_calibration_dml/{BET,T-3}/` carrying `train_end_quarter < quarter`, `ev_raw`, `ev_cal`, `sd_ticket`, `conf_dml`, `delta_ln_q`, and `horse_ids` (zero outcome/dividend columns) for #1360's combination router.
- **Frozen 45-variant family across `m in {0.04, 0.08, 0.12}`:** evaluates 5 targets (`WIN` and `BRACKET_QUINELLA` at `T-3`, `PLACE` and `QUINELLA` at `BET`, plus causal two-pass `MULTIPOOL` `T-3 -> BET`) across 3 modes (`raw_ev`, `cal_ev`, and `cal_ev_dml` requiring `conf_dml > 0`), tested jointly via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `stepm_fwer = 0.05`, penalizing for the full 45-rule family size even when post-calibration shuts down over-optimistic rules to zero bets).

## Execution

Frozen and scored as `japan-ev-calibration-dml-v1`, spec sha256 `6ffe09fd635e9c39a7e501417816c1349c0a1d51a10a8c12e1fb13f90d67677a` (git `877e005`, 2026-12-10, exit 0). All 45 counted variants scored across `2021Q4-2026Q3` (`2021Q3` EV burn-in; `2021Q1+` DML history) on development days only with zero failed records and zero holdout days opened.

## Results

Withheld (D21). All raw vs PAV post-calibrated ECE/MSE and overlay reliability tables, cross-fitted 13-concept DML attribution tables, return tables, bootstrap intervals, and joint Hansen SPA / Romano-Wolf StepM test statistics live in `$HORSETRACK_DATA_DIR/reports/ev-calibration-dml/japan-ev-calibration-dml-v1-6ffe09fd635e9c39.md`, `$HORSETRACK_DATA_DIR/reports/ev-calibration-dml/japan-ev-calibration-dml-v1-6ffe09fd635e9c39-spa-stepm.json`, and the family's registry records.

## Alternatives rejected and why

- **Unshrunk isotonic regression on raw `EV`:** rejected because thin extreme right-tail bins can contain single longshot hits that would extrapolate unboundedly without empirical-Bayes shrinkage toward the pool's prior-quarter base return and sample-size PAV weights.
- **In-sample nuisance partialling without inner chronological cross-fitting:** rejected because in-sample ridge residuals overfit nuisance correlations and violate Neyman orthogonality on high-dimensional concept groups.
- **Scoring `conf_dml` across unpriced/pre-scratched spine rows (`ln_q = NaN`):** rejected because imputing share values or missingness indicators on pre-decision scratches shifts race-level entropy and within-race zero-centering for live priced runners.

## What this rules out

Withheld (D21): every calibration error, DML concept t-statistic, return, interval and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the run evaluates per-pool monotone EV post-calibration and cross-fitted DML confidence gating across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` over development quarters `2021Q4-2026Q3` only. None of it speaks for exact intra-race top-3 outcome covariance across stacked multi-pool combinations (#1360) or the locked holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `target x mode x margin` (`5 x 3 x 3 = 45` rows). Built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-ev-calibration-dml-v1/{WIN,PLACE,BRACKET_QUINELLA,QUINELLA,MULTIPOOL}:{raw_ev,cal_ev,cal_ev_dml}:m{0.04,0.08,0.12}`

## Follow-ups

Consume the exported post-calibrated `(EV_cal, SD_ticket, conf_dml)` candidate tables in `#1360` (`combination_playbook`) under exact intra-race top-3 outcome covariance `Sigma_race` to evaluate `either/or` pool routing vs confidence-based multi-pool stacking on the `T-3 -> BET` clock and refresh the live Saturday playbook bundle, without opening the holdout.
