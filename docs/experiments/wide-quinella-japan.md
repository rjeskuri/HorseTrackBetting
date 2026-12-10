# Experiment report: Wide and Quinella pair-pool study (Japan, #1344)

Ticket #1344 (epic #1185). Family `japan-wide-quinella-v3` (hypothesis `E1344`). Modules `studies/wide_quinella.py`
and `studies/wide_quinella_run.py`, command `horsetrack japan wide-quinella`. **Nothing is adopted** (D16, D17, D19):
every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads Team-Nave pair boards, JRA-VAN runs and payout labels, the `form`
store's decision-time running-style column, and #1307's out-of-fold finishing-order export, so every pair log-loss
gain, blend weight, structural dividend calibration, return, interval and chosen upstream ordering lives in the private
report (`$HORSETRACK_DATA_DIR/reports/wide-quinella/japan-wide-quinella-v3-5ad00c1da5f63c72.md`) and the registry
records; this page gives no figure, sign, outcome count or selection identity.

## Hypothesis

Pool-blending each pair pool's own decision-time board (`q_pool`) with #1307's chosen top-3 finishing-order pair
probabilities (resolved dynamically at runtime by its frozen selection rule), paired with structural stake-back-share
co-placer pricing and prior-fold conditional dividend calibration `kappa_b` for Wide, improves out-of-fold pair log
loss and flat-stake EV selection across Quinella (`QUINELLA`) and Wide (`QUINELLA_PLACE`) at BET (primary) and T-3.
The null: it does not.

## Method (frozen in the spec before any scored read)

- **Pools & anchors:** Quinella (`QUINELLA`, 77.5% payout rate, target sum 1) and Wide (`QUINELLA_PLACE`, 77.5% payout
  rate, target sum 3) at BET (primary) and T-3 across 2021Q3-2026Q3 (`2021Q2` burn-in), excluding jump races and
  floor-bound pools (`core.pricing.floor_bound(..., 1.1)`). Decision-time `q_pool` is a proportional de-vig of each
  pool's displayed lower bounds (odds-only) read under `#1300` banded lags and the whole-board carrier rule. Post-race
  D5 baselines use closing `LAST-ODDS` boards uniformly across every pair in a race.
- **Pool-blended pair probabilities:** blends `q_pool` with #1307's chosen finishing-order pair probabilities in log
  space for Quinella (softmax to 1) and log-odds space for Wide (intercept shift to paid-pair count in `(0, 1)`), with
  (`blend_pace`, reading decision-time `style_early_pct` from the `form` store) and without (`blend`) pace
  compatibility; blend parameters fitted strictly on prior quarters (`< k`).
- **Wide co-placer structural pricing:** recovers odds-only implied Wide pair shares from displayed lower-bound `lo`
  via `models.nowcast.wide_money`, aligns #1307's `u` strictly to active priced runners by `horse_no`, computes exact
  structural expected dividend and conditional dividend SD by summing `core.pricing.stake_back_share_dividend` over
  third-placer probabilities from #1307's chosen finishing-order export, and applies an out-of-fold conditional
  calibration multiplier `kappa_b` fitted strictly on prior quarters.
- **Settlement & money grid:** exact JRA dead-heat rules (2nd-place ties excluded from Quinella wins; 3rd-place ties
  excluded from Wide wins), non-starter pair refunds, flat stake across frozen EV margin grid `m in {0.00, 0.04, 0.08,
  0.12, 0.18}`, D7 one-sided 95% meeting-cluster bootstrap.

## Execution

Frozen and scored as `japan-wide-quinella-v3`, spec sha256
`5ad00c1da5f63c72ae04c697114b73120c4003880fd3617d8317023ce5591f56` (git `750259b`, 2026-12-10, exit 0; prior
`japan-wide-quinella-v1` `c0c0c13b3b3987ac...` and `japan-wide-quinella-v2` `38b87b9f4d875814...` kept in the registry
after review-hardening active-runner `horse_no` alignment, closing `LAST-ODDS` D5 baselines, `style_early_pct`
`pace_compat`, whole-board carrier fallback and `#1300` banded lags). All 40 counted variants scored with zero failed
records. Calibrated per-pair `(p_pair, expected_odds_struct, kappa_b, ev, sd_ticket)` tables exported per quarter at
BET and T-3 under
`$HORSETRACK_DATA_DIR/features/japan/models/wide_quinella/{BET,T-3}/japan-wide-quinella-v3-5ad00c1da5f63c72/` for
#1346.

## Results

Withheld (D21). All pair log-loss gains, blend weights, money rows and power estimates live in
`$HORSETRACK_DATA_DIR/reports/wide-quinella/japan-wide-quinella-v3-5ad00c1da5f63c72.md` and the registry records.

## Alternatives rejected and why

- **Using #1307's ordering probabilities directly without blending the pair pool's own board:** rejected as sole
  probability source because pair pools carry late pool-specific money flow that single-runner Win boards miss; raw
  `p_order` and `q_pool` stay as paired log-loss references.
- **Pricing Wide directly at displayed `lo` or midpoint without third-placer share summation:** rejected because JRA's
  stake-back-share rule makes a Wide pair's final dividend depend on which third horse fills the podium; structural
  co-placer summation plus prior-fold `kappa_b` accounts for both co-placer dependence and BET-to-close drift.
- **Hardcoding #1307's chosen ordering name in tracked code or specs:** rejected under D21/#1336; the runner resolves
  #1307's chosen ordering dynamically at runtime from its private comparison table.

## What this rules out

Withheld (D21): every log-loss gain, blend parameter, return and interval lives in the private report and registry
records. Read against the frozen protocol, the run evaluates flat-stake Quinella and Wide pricing over development
quarters 2021Q3-2026Q3 at BET and T-3 only. None of it speaks for cross-pool ticket routing (#1346), Place pricing
(#1342/#1343) or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `decision x pool x variant x margin` (`{BET,T-3} x {QUINELLA,QUINELLA_PLACE} x {blend,blend_pace} x
{0.00,0.04,0.08,0.12,0.18}`, 40 counted variants). Built on licensed sources, so only option patterns are listed here,
with no rank or figure (D21).

- `japan-wide-quinella-v3/{QUINELLA,QUINELLA_PLACE}:{blend,blend_pace}:m{0.00,0.04,0.08,0.12,0.18}:{BET,T-3}`

## Follow-ups

Downstream consumer of this study's exported calibrated Quinella and Wide pair EV and `SD_ticket` tables: #1346
(unified C6 multi-pool EV router).
