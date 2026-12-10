# Experiment report: Win money study with calibrated final-odds forecast (Japan, #1330)

Ticket #1330 (epic #1185). Family `japan-win-forecast-price-v2` (hypothesis `E1330`; prior `japan-win-forecast-price-v1` kept in registry). Modules
`studies/win_forecast_price.py` and `studies/win_forecast_price_run.py`, command
`horsetrack japan win-forecast-price`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no
holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads the 13-concept feature store (built on JRA-VAN, JRDB and
Team-Nave), the frame's runs and price labels (JRA-VAN), and #1307's exported out-of-fold Win predictions, so every
coverage reading, RMSE, PIT statistic, calibration multiplier, bet count, return, interval and chosen upstream member
lives in the private report
(`$HORSETRACK_DATA_DIR/reports/win-forecast-price/japan-win-forecast-price-v2-47cd22825a169b28.md`) and the registry
records; this page gives no figure, sign, outcome count or selection identity.

## Hypothesis

Pairing #1307's exported out-of-fold Win probabilities (`japan-gbm-blend-pl-v1`, resolved dynamically by its frozen
selection rule) with an out-of-fold residual drift forecast (`y = ln q_final - ln q_d`) and an empirical prior-fold
conditional payout multiplier `kappa_b` improves Win expected-value pricing over betting at the raw decision-time board
`O_d` at BET (primary) and T-3. The null: it does not.

## Method (frozen in the spec before any scored read)

- **Folds:** #1294's expanding quarterly folds from 2003 with a 7-day embargo; scored over the post-burn-in quarters
  2021Q2-2026Q3, using `2021Q1` as #1330's prior-quarter `(sigma_b, kappa_b)` burn-in (matching #1307's frozen
  comparison window).
- **Drift models:** `ridge` and `gbm` fitted per decision (`BET`, `T-3`) and quarter on `ln q_final - ln q_d` over the
  13-concept store up to `d` with per-decision declared fills, using inner chronological splits to pick regularization
  / boosting rounds.
- **Forecast interval coverage & PIT:** residual spread coverage (50%, 80%, 95%), PIT mean/SD and RMSE reported per
  quarter and overall before any money row.
- **Calibrated expected odds & EV:** raw predicted log shares `ln q_d + mu_hat` are renormalized per race via softmax
  (`q_hat = softmax_within_race(ln q_d + mu_hat)`) and mapped to JRA's 0.1-grid floored plug-in odds
  `O_plug = clip(floor((payout_rate / q_hat) * 10) / 10, 1.0, 9999.9)`, then multiplied by an empirical conditional
  calibration factor `kappa_b = E[O_final / O_plug | won, odds band b]` fitted strictly on earlier quarters (`< k`)
  with empirical Bayes shrinkage toward the global prior-fold mean; `EV = p * kappa_b * O_plug`, alongside per-ticket
  `SD_ticket`. Plug-in (`kappa = 1`), closed-form lognormal (`clip(payout_rate * exp(-ln q_hat + sigma_b^2 / 2), 1.0, 9999.9)`),
  raw `board_at_d` and `final_odds_ceiling` (unplayable look-ahead diagnostic) are reported alongside.
- **Money protocol:** #1294's flat-stake settlement (real Win dividends, non-starter refunds, matched market-only null
  bettor across 5 seeds, D7 one-sided 95% meeting-cluster bootstrap).

## Execution

Frozen and scored as `japan-win-forecast-price-v2`, spec sha256
`47cd22825a169b281e90e528c28975020ac064948648c7cf9c495ee4cddc4770` (git `ece2b3b`, 2026-12-10, exit 0; prior
`japan-win-forecast-price-v1`, spec sha256 `ea3f84cdb51bde2e90fe644ac466b95cefbcc1ad08b24020191c63c03aeb2961`, git
`dcfdaff`, kept in registry), with 6 forked worker processes (`HORSETRACK_MP_FORK=1`, `maxtasksperchild=1`) on the
32-core / 128 GB Azure VM. Zero failed folds. Per-quarter calibrated Win price forecasts, EV and `SD_ticket` exported
under
`$HORSETRACK_DATA_DIR/features/japan/models/win_forecast_price/{BET,T-3}/japan-win-forecast-price-v2-47cd22825a169b28/`
for downstream studies #1331 and #1346.

## Results

Withheld (D21). All coverage, PIT, RMSE, quarter-by-quarter and overall money rows and matched market-only null
comparisons live in `$HORSETRACK_DATA_DIR/reports/win-forecast-price/japan-win-forecast-price-v2-47cd22825a169b28.md`
and the family's registry records.

## Alternatives rejected and why

- **Winner-only (`_win`) drift models:** excluded from this study because conditioning drift training on winners
  introduces survivorship bias into all-runner share renormalization (`sum_i q_hat_i = 1`). Winner-conditioned drift is
  handled strictly out-of-fold through the empirical band multiplier `kappa_b`.
- **Closed-form lognormal expectation as the primary EV:** kept as a labelled diagnostic (`*_lognorm`) because JRA's
  0.1-grid flooring, late winner-drift covariance and heavy-tailed residuals violate homoscedastic lognormality.
- **Hardcoding upstream chosen member names in tracked code or specs:** rejected under D21/#1336; the runner resolves
  #1307's chosen member dynamically at runtime from its private comparison table.

## What this rules out

Withheld (D21): every coverage reading, RMSE, calibration multiplier, return and interval lives in the private report
and registry records. Read against the frozen protocol, the run evaluates calibrated Win final-odds pricing over the
development quarters 2021Q2-2026Q3 at BET and T-3 only. None of it speaks for race selectivity (#1331), multi-pool
pricing (#1342-#1346) or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen variant x decision (`board_at_d`, `ridge_calibrated`, `gbm_calibrated` at `BET` and `T-3`). Every
row is built on licensed sources, so only option ids are listed here, with no rank or figure (D21). The public
`docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-win-forecast-price-v2/board_at_d:{BET,T-3}`
- `japan-win-forecast-price-v2/ridge_calibrated:{BET,T-3}`
- `japan-win-forecast-price-v2/gbm_calibrated:{BET,T-3}`

## Follow-ups

Downstream consumers of this study's exported calibrated Win price forecasts, EV and `SD_ticket`: #1331 (Win race
selectivity and edge-margin gating) and #1346 (unified C6 multi-pool EV router).
