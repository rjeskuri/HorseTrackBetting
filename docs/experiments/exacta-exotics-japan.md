# Experiment report: Exacta, Trio and Bracket Quinella pool-blended ordering & capacity study (Japan, #1345)

Ticket #1345 (epic #1185). Family `japan-exacta-exotics-v1` (hypothesis `E1345`). Modules `studies/exacta_exotics.py` and `studies/exacta_exotics_run.py`, command `horsetrack japan exacta-exotics`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads Team-Nave single-winner exotic boards (`UMATAN`, `SANFUKU`, `WAKU`), JRA-VAN runs and payout/pool-size labels, and #1307's out-of-fold finishing-order export, so every multi-class log-loss gain, blend weight, prior-fold pool-depth quantile, conditional payout drift multiplier, return, bootstrap interval, SPA p-value, StepM superior set and resolved upstream ordering identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/exacta-exotics/japan-exacta-exotics-v1-1b18447f9fa4658d.md`), the private SPA/StepM JSON (`$HORSETRACK_DATA_DIR/reports/exacta-exotics/japan-exacta-exotics-v1-1b18447f9fa4658d-spa-stepm.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D5, D7, D16, D17, D19:** multi-class combination probabilities are evaluated first on paired per-race log loss against closing `LAST-ODDS` (`post_race_d5`, uniform across every live combination in races carrying `LAST-ODDS`), decision-time `q_pool`, and #1307's ordering `p_order`, followed by capacity-adjusted flat-stake money rows with D7 one-sided 95% meeting-cluster bootstrap and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`). No Kelly staking, no negative-EV cover legs, and no automatic adoption.
- **D14 & D21:** holdout days are skipped unread via Parquet footer `race_date` statistics and call-time `is_holdout_day`; all empirical outputs, SPA/StepM figures and chosen upstream ordering names stay in `$HORSETRACK_DATA_DIR/reports/exacta-exotics/` and the registry records.

## Hypothesis

Pool-blending each single-winner exotic pool's decision-time board (`q_pool`) with #1307's Plackett-Luce finishing-order probabilities (exact ordered pairs for Exacta `FORECAST`, exact unordered triples for Trio `TRIO`, and exact $8 \times 8$ bilinear bracket projection for Bracket Quinella `BRACKET_QUINELLA`), calibrated with strictly prior-quarter empirical-Bayes conditional payout drift `kappa_b` and conservative 25th-percentile pool depth `V_hat(pool, class_tier)` under explicit own-stake price impact (`research.exacta_impact.own_impact`), improves out-of-fold combination log loss and yields positive capacity-adjusted expected value after family-wide multiple-testing control at BET (primary) and T-3. The null: no rule beats break-even after own-stake dilution and family-wide snooping adjustment.

## Method (frozen in the spec before any scored read)

- **Pools, coverage & `TIERCE` scope boundary:** evaluates the three historical Team-Nave single-winner exotic pools at BET (primary) and T-3 across `2021Q3-2026Q3` (`2021Q2` burn-in):
  1. `FORECAST` (Exacta / 馬単, Team-Nave `UMATAN`, 75.0% payout rate, ordered top-2 `(i 1st, j 2nd)`).
  2. `TRIO` (Trio / 三連複, Team-Nave `SANFUKU`, 75.0% payout rate, unordered top-3 `{i, j, k}`).
  3. `BRACKET_QUINELLA` (枠連, Team-Nave `WAKU`, 77.5% payout rate, unordered top-2 brackets `(b_1, b_2)` with `b_1 <= b_2`, sold on cards with 9+ declared starters; same-bracket `(b, b)` valid iff bracket `b` holds $\ge 2$ starters).
  Trifecta (`TIERCE` / 三連単) has no historical pre-off time-series boards in Team-Nave (`SANTAN` not pulled) or JRA-VAN `0B41`/`0B42` (post-race final dividends/votes only, plus forward-logged days in `odds_snapshots/jra/`), so causal 2021–2026 pre-off walk-forward evaluation is not possible on `TIERCE`.
- **Board availability, zero-vote mass conservation & eligibility:** reads Team-Nave snapshots under `#1141` minute-floored stamps and `#1300` per-pool banded logger lags, excluding documented Team-Nave vendor gaps (`teamnave.gaps.vendor_gap`), unsettled races (`< 2` classified finishers or `y_has_price == 0`), jump races, and floor-bound boards (`any(odds_d <= 1.1)`, applied before out-of-fold parameter fitting so jump/floor boards never contaminate flat-race fits). Pre-decision exotic-board scratches (including same-minute higher-`seq` scratch pages) are removed and `p_order` renormalized over live combinations; live zero-vote combinations (`odds_d = NaN`) retain their normalized `p_order` mass `1 - M_r` while priced combinations split `M_r` via `softmax(alpha * ln q_pool + (1 - alpha) * ln p_order)` with `alpha` fitted strictly on prior quarters (`< k`).
- **Prior-quarter drift, conservative pool depth & own-stake dilution:** fits empirical-Bayes conditional payout drift `kappa_b = E[(div / 100) / odds_d | hit, band b]` and 25th-percentile pool size `V_hat(pool, class_tier)` strictly on earlier quarters (`< k`). Evaluates standalone post-impact `EV_cap(s, 1) >= 1 + m` across two capacity stake levels `s in {¥100, ¥1,000}`, two selection modes (`all_ev` and `top1_sharpe`, at most 1 ticket per race ranked by `(EV_cap - 1) / SD_ticket`), and four EV margins `m in {0.05, 0.10, 0.15, 0.25}` (`3 x 2 x 2 x 4 x 2 = 96` frozen variants). Realized dividends on winning tickets are diluted by `adjust_realized_dividend` using the race's true pool total and the count of live (non-refunded) backed tickets, floored to ¥10 steps with JRA's ¥110 Plus-10 minimum; non-starter legs and unestablished (`不成立`) pools settle as JRA refunds excluded from `sd_per_bet`.
- **Multiple-testing control:** tests all 96 variants jointly against break-even (`0` net loss per race) via `core.eval.snooping.spa` and `core.eval.snooping.stepm` over time-ordered meeting clusters (`stationary` bootstrap, `block_size = 5`, `stepm_fwer = 0.05`).

## Execution

Frozen and scored as `japan-exacta-exotics-v1`, spec sha256 `1b18447f9fa4658d1fb5955d18d465a04eccccea621756440938896d705a5b64` (git `a0244df`, 2026-12-10, exit 0). All 96 counted variants scored on development days only with zero failed records and zero holdout row groups opened.

## Results

Withheld (D21). All paired multi-class log-loss gains, out-of-fold blend weights, 25th-percentile pool-depth tables, capacity-adjusted and zero-impact diagnostic return tables, bootstrap intervals, and joint Hansen SPA / Romano-Wolf StepM test statistics live in `$HORSETRACK_DATA_DIR/reports/exacta-exotics/japan-exacta-exotics-v1-1b18447f9fa4658d.md`, `$HORSETRACK_DATA_DIR/reports/exacta-exotics/japan-exacta-exotics-v1-1b18447f9fa4658d-spa-stepm.json`, and the family's registry records.

## Alternatives rejected and why

- **Evaluating exotic returns without own-stake price impact:** rejected because exotic combination pools (`W = payout_rate * V / O`) are thin on medium- and long-odds combinations, where even `¥100` to `¥1,000` stakes materially dilute realized payouts; zero-impact numbers are reported strictly as an uncounted diagnostic alongside the capacity-adjusted family.
- **Dropping live zero-vote combinations (`odds_d = NaN, scratched = False`) from the race frame:** rejected because dropping unvoted combinations truncates closing `LAST-ODDS` D5 normalization, introduces `WINNER_UNPRICED` outcome conditioning when an unvoted combination at T-3 wins, and inflates `p_blend` and EV on thin boards by `1 / M_r`.
- **Including `TIERCE` without pre-off historical boards:** rejected because using post-race closing trifecta odds or dividends at pre-off decision times would violate as-of causality.

## What this rules out

Withheld (D21): every log-loss gain, capacity-adjusted return, interval and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the run evaluates flat-stake capacity-adjusted `FORECAST`, `TRIO` and `BRACKET_QUINELLA` selection over development quarters `2021Q3-2026Q3` at BET and T-3 only. None of it speaks for `TIERCE`, cross-pool routing with Win/Place/Quinella (#1346), or the locked holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `pool x mode x capacity_stake x margin x decision` (`3 x 2 x 2 x 4 x 2 = 96` rows). Built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-exacta-exotics-v1/{FORECAST,TRIO,BRACKET_QUINELLA}:{all_ev,top1_sharpe}:cap{100,1000}:m{0.05,0.10,0.15,0.25}:{BET,T-3}`

## Follow-ups

Evaluate integrating any capacity-viable exotic pool pocket alongside calibrated Win, Place and Quinella candidates under per-pool EV post-calibration and exact intra-race ticket covariance constraints, without opening the holdout.
