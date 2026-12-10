# Experiment report: T-3 vs BET adverse-selection, late-flow gate and Bracket Quinella OOF study (Japan, #1358)

Ticket #1358 (epic #1185). Family `japan-late-flow-timing-v1` (hypothesis `E1358`). Modules `studies/late_flow_timing.py` and `studies/late_flow_timing_run.py`, command `horsetrack japan late-flow-timing`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads JRA-VAN runs and payout/pool-size labels, JRDB-backed feature-store market blocks, Team-Nave `WAKU` boards, and out-of-fold candidate exports from #1307, #1331, #1342, #1343 and #1344, so every return, bootstrap interval, flow-tercile diagnostic, adverse-flow cutpoint, SPA p-value, StepM superior set and resolved upstream gate/ordering identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/late-flow-timing/japan-late-flow-timing-v1-891af54b64e11f47.md`), the private SPA/StepM JSON (`$HORSETRACK_DATA_DIR/reports/late-flow-timing/japan-late-flow-timing-v1-891af54b64e11f47-spa-stepm.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **Locked candidate pool set (owner, 2026-12-10):** restricts the candidate pool universe strictly to the four low- and moderate-variance pari-mutuel pools (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`), excluding `WIDE` (`QUINELLA_PLACE`), `TRIO`, and `FORECAST` (Exacta).
- **D7, D14, D16, D17, D19 & D21:** flat-stake decision-time rules scored with D7 one-sided 95% meeting-cluster bootstrap and joint family multiple-testing control via Hansen's SPA and Romano-Wolf StepM (`block_size = 5`, `FWER = 0.05`). Holdout days are skipped unread via Parquet footer `race_date` statistics and `development_filter`; all empirical outputs stay outside git under `$HORSETRACK_DATA_DIR`.

## Hypothesis

Single-winner proportional pools (`WIN` and `BRACKET_QUINELLA`) vs co-placer/pair pools (`PLACE` and `QUINELLA`) face distinct late-window (`T-3 -> BET`, `post - 180s` to `post - 66s`) adverse-selection dynamics as informed and retail order flow enters before close. Exporting causal out-of-fold `BRACKET_QUINELLA` (`枠連`) candidate tables at `¥1,000` capacity-adjusted odds, gating `BET` entries against adverse `T-3 -> BET` implied-share moves fitted strictly on prior quarters (`< k`), and matching each pool to its causal two-pass horizon (`T-3` for `WIN` and `BRACKET_QUINELLA`, followed by `BET` for `PLACE` and `QUINELLA`) improves risk-adjusted returns after own-stake capacity dilution and family-wide multiple-testing adjustment. The null: no single-pool or two-pass timing policy beats break-even after own-stake dilution and family-wide snooping control.

## Method (frozen in the spec before any scored read)

- **Causal out-of-fold `BRACKET_QUINELLA` (`枠連`) candidate export:** across `2021Q3-2026Q3` (`2021Q2` fit burn-in), reads Team-Nave `WAKU` snapshots at `BET` and `T-3` under `#1141` minute-floored stamps and `#1300` banded logger lags (excluding documented Team-Nave vendor gaps, unsettled races, jump races, floor-bound boards `any(odds_d <= 1.1)`, and pre-decision combination scratches while preserving live zero-vote combinations). Fits mass-conserving log-linear blend weight `alpha` (combining `q_pool` with #1307's $8 \times 8$ bilinear Plackett-Luce bracket projection), 25th-percentile pool depth `V_hat(class_tier)`, and empirical-Bayes conditional payout drift `kappa_b` strictly on prior quarters (`< k`), pricing `EV` and `SD_ticket` at `¥1,000` capacity-adjusted `after_stake_odds` and exporting per-quarter parquets with `train_end_quarter < quarter` and decision-time active `horse_ids` under `$HORSETRACK_DATA_DIR/features/japan/models/bracket_quinella/{BET,T-3}/`.
- **Locked 4-pool alignment (`2021Q4-2026Q3`, `2021Q3` flow burn-in):** aligns `WIN` (#1331, keeping structurally eligible rows for `T-3` share continuity while masking gated-out segments to `NaN` EV), `PLACE` (#1343, recovering exact JRA stake-back pool shares on priced runners, with structural #1342/#1307 `2021Q3` burn-in shares), `QUINELLA` (#1344, `quinella-pairs.parquet` only), and exported `BRACKET_QUINELLA`. `WIDE`, `TRIO`, and `FORECAST` are refused fail-closed.
- **Causal flow attachment & prior-quarter cutpoints:** attaches `delta_ln_q = ln q_pool(BET) - ln q_pool(T-3)` strictly to `BET` rows (`T-3` rows remain bit-invariant to `BET` boards, carrying only `T-3` feature-store `T-10 -> T-3` log-share moves for pre-`T-3` tercile diagnostics). Fits per-pool adverse-flow veto cutpoints `quantile(delta_ln_q, 0.25)` strictly on prior quarters (`< k`) among eligible `EV >= 1.0` candidates.
- **Frozen 42-variant timing family across `m in {0.05, 0.10, 0.12}`:**
  1. Single-pool policies (`4 pools x 3 policies x 3 margins = 36`): `t3_commit` (top-1 `(EV - 1) / SD_ticket` at `T-3`), `bet_plain` (top-1 at `BET`), and `bet_flow_veto` (top-1 at `BET` among candidates not faded beyond the prior-quarter adverse-flow cutpoint).
  2. Causal two-pass portfolio policies (`2 policies x 3 margins = 6`): `natural_two_pass` and `natural_two_pass_veto` (at most 1 `T-3` ticket across `WIN` and `BRACKET_QUINELLA`, followed at `BET` by at most 1 ticket across `PLACE` and `QUINELLA`).
- **Settlement & multiple-testing control:** settles at real JRA-VAN dividends (applying JRA non-starter and unestablished-pool refunds plus `¥1,000` own-stake `adjust_realized_dividend` dilution on winning `BRACKET_QUINELLA` tickets) and tests all 42 variants jointly against break-even via `core.eval.snooping.spa` and `core.eval.snooping.stepm` (`block_size = 5`, `stepm_fwer = 0.05`).

## Execution

Frozen and scored as `japan-late-flow-timing-v1`, spec sha256 `891af54b64e11f477d290dddc4b5fcafc775d437e5335b2628cd2d1a85b7bbc8` (git `e390cca`, 2026-12-10, exit 0). All 42 counted variants scored across `2021Q4-2026Q3` (`2021Q3` flow burn-in) on development days only with zero failed records and zero holdout row groups opened.

## Results

Withheld (D21). All timing return tables, bootstrap intervals, `T-3 -> BET` and `T-10 -> T-3` flow-tercile adverse-selection tables, prior-quarter cutpoints, and joint Hansen SPA / Romano-Wolf StepM test statistics live in `$HORSETRACK_DATA_DIR/reports/late-flow-timing/japan-late-flow-timing-v1-891af54b64e11f47.md`, `$HORSETRACK_DATA_DIR/reports/late-flow-timing/japan-late-flow-timing-v1-891af54b64e11f47-spa-stepm.json`, and the family's registry records.

## Alternatives rejected and why

- **Using `T-3 -> BET` move `delta_ln_q` inside `T-3` policies:** rejected because `BET` prices are unobserved at `T-3` (`post - 180s`); a unit test enforces bit-invariance of `t3_commit` when all `BET` shares and prices are corrupted.
- **Including `WIDE`, `TRIO`, or `FORECAST` in the timing router:** rejected per owner decision (2026-12-10) locking the playable pool universe to `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA`.
- **Settling `BRACKET_QUINELLA` without `¥1,000` own-stake dilution:** rejected because `WAKU` pool totals require explicit own-stake dividend impact both in decision-time EV pricing and in realized payout settlement.

## What this rules out

Withheld (D21): every return, flow-tercile spread, interval and SPA/StepM statistic lives in the private report and registry records. Read against the frozen protocol, the run evaluates `T-3` vs `BET` entry timing and prior-quarter late-flow vetoes across `WIN`, `PLACE`, `BRACKET_QUINELLA`, and `QUINELLA` over development quarters `2021Q4-2026Q3` only. None of it speaks for per-pool isotonic EV post-calibration (#1359), intra-race covariance-penalized multi-ticket stacking (#1360), or the locked holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen variant (`36` single-pool + `6` two-pass portfolio = `42` rows). Built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-late-flow-timing-v1/{WIN,PLACE,BRACKET_QUINELLA,QUINELLA}:{t3_commit,bet_plain,bet_flow_veto}:m{0.05,0.10,0.12}`
- `japan-late-flow-timing-v1/MULTIPOOL:{natural_two_pass,natural_two_pass_veto}:m{0.05,0.10,0.12}`

## Follow-ups

Proceed to per-pool out-of-fold monotone EV post-calibration and cross-fitted DML orthogonal-alpha confidence scoring (#1359), followed by exact intra-race top-3 covariance multi-pool combination routing (#1360), without opening the holdout.
