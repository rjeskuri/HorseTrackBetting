# Experiment report: Win money study with calibrated final-odds forecast (Japan, #1330)

Ticket #1330 (epic #1185). Family `japan-win-forecast-price-v1` (hypothesis `E1330`). Modules
`studies/win_forecast_price.py` and `studies/win_forecast_price_run.py`, command
`horsetrack japan win-forecast-price`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no
holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads the 13-concept feature store (built on JRA-VAN, JRDB and
Team-Nave), the frame's runs and price labels (JRA-VAN), and #1307's out-of-fold Win predictions, so every coverage
reading, RMSE, PIT statistic, calibration multiplier, bet count, return and interval lives in the private report
(`$HORSETRACK_DATA_DIR/reports/win-forecast-price/japan-win-forecast-price-v1-ea3f84cdb51bde2e.md`) and the registry
records; this page gives no figure, sign or outcome count.

## Hypothesis

Pairing #1307's exported out-of-fold Win probabilities (`japan-gbm-blend-pl-v1`) with an out-of-fold residual drift
forecast (`y = ln q_final - ln q_d`) and an empirical prior-fold conditional payout multiplier `kappa_b` improves Win
expected-value pricing over betting at the raw decision-time board `O_d` at BET (primary) and T-3. The null: it does
not.

## Method (frozen in the spec before any scored read)

- **Folds:** #1294's expanding quarterly folds from 2003 with a 7-day embargo; scored over the post-burn-in quarters
  2021Q2-2026Q3 where #1307's blend predictions are defined (`2021Q1` burn-in).
- **Drift models:** `ridge` and `gbm` fitted per decision (`BET`, `T-3`) and quarter on `ln q_final - ln q_d` over the
  13-concept store up to `d`, using inner chronological splits to pick regularization / boosting rounds.
- **Forecast interval coverage & PIT:** residual spread coverage (50%, 80%, 95%), PIT mean/SD and RMSE reported per
  quarter and overall before any money row.
- **Calibrated expected odds & EV:** `O_plug = O_d * exp(-mu_hat)` multiplied by an empirical conditional calibration
  factor `kappa_b = E[O_final / O_plug | won, odds band b]` fitted strictly on earlier quarters (`< k`) with empirical
  Bayes shrinkage toward the global prior-fold mean; `EV = p * kappa_b * O_plug`, alongside per-ticket `SD_ticket`.
  Plug-in (`kappa = 1`), closed-form lognormal (`exp(-mu + sigma^2 / 2)`), raw `board_at_d` and `final_odds_ceiling`
  (unplayable look-ahead diagnostic) are reported alongside.
- **Money protocol:** #1294's flat-stake settlement (real Win dividends, non-starter refunds, matched market-only null
  bettor across 5 seeds, D7 one-sided 95% meeting-cluster bootstrap).

## Execution

Frozen and scored as `japan-win-forecast-price-v1`, spec sha256
`ea3f84cdb51bde2e90fe644ac466b95cefbcc1ad08b24020191c63c03aeb2961` (git `dcfdaff`, 2026-12-09, exit 0), with 6 forked
worker processes (`HORSETRACK_MP_FORK=1`, `maxtasksperchild=1`) on the 32-core / 128 GB Azure VM. Zero failed folds.
Per-quarter calibrated Win price forecasts, EV and `SD_ticket` exported under
`$HORSETRACK_DATA_DIR/features/japan/models/win_forecast_price/{BET,T-3}/japan-win-forecast-price-v1-ea3f84cdb51bde2e/`
for downstream studies #1331 and #1346.

## Results

Withheld (D21). All coverage, PIT, RMSE, quarter-by-quarter and overall money rows and matched market-only null
comparisons live in `$HORSETRACK_DATA_DIR/reports/win-forecast-price/japan-win-forecast-price-v1-ea3f84cdb51bde2e.md`
and the family's registry records.
