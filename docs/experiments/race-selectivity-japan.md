# Experiment report: Win race selectivity diagnostic and 3x5 skipping family (Japan, #1331)

Ticket #1331 (epic #1185). Family `japan-race-selectivity-v4` (hypothesis `E1331`; prior `japan-race-selectivity-v1`, `japan-race-selectivity-v2` and `japan-race-selectivity-v3` kept in registry). Modules `studies/race_selectivity.py` and `studies/race_selectivity_run.py`, command `horsetrack japan race-selectivity`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads #1330's out-of-fold calibrated Win price forecasts (`japan-win-forecast-price-v2`), the 13-concept market store, and JRA-VAN runs/dividends/cards, so every segment log-loss gain, gate table, skip rate, bet count, return, interval, power estimate and resolved upstream variant identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/race-selectivity/japan-race-selectivity-v4-d5e7be473aacdffd.md`) and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D16, D17, D19:** every variant in the frozen 3x5 skipping family is recorded on the registry with flat-stake research scoring uncapped at ¥100 per ticket (no Kelly, no automatic adoption or live stake).
- **D21:** all empirical figures, segment gains, gate outcomes, returns and upstream variant selections stay in the private report and registry records.

## Hypothesis

Restricting Win betting to structurally eligible races (excluding jump races and floor-bound pools) and gating on prior-fold segment edge (`structural_only`, `point_positive`, `bound_positive`) paired with calibrated EV margins `m in {0.00, 0.03, 0.06, 0.10, 0.15}` improves flat-stake Win returns per ¥100 over ungated betting at BET (primary) and T-3. The null: segment gating and higher EV margins do not improve returns over `structural_only` at `m = 0.00` or cash.

## Method (frozen in the spec before any scored read)

- **Upstream input:** consumes #1330's exported out-of-fold calibrated Win price forecasts (`japan-win-forecast-price-v2`), resolving the calibrated forecast variant dynamically at runtime from #1330's private returns table (no variant name hardcoded in public code or frozen specs).
- **Pre-registered segment diagnostic (no betting):** slices paired winner log-loss gain against final price `q_final` and decision-time board `q_d` across `class_tier` (`newcomer_maiden`, `allowance_conditions`, `open_graded`), `surface` (`turf`, `dirt`), `class_tier x surface`, board Shannon-entropy tertiles and board-age tertiles (tertile cutpoints fitted strictly on prior quarters `< k`, NaN-guarded).
- **Frozen 3x5 skipping family:** at BET (primary) and T-3 across 2021Q3-2026Q3 (`2021Q2` burn-in, matching #1330's post-burn-in export window), excludes jump races (surface markers) and floor-bound Win pools (`core.pricing.floor_bound(..., 1.1)`), and evaluates three prior-fold eligibility gates (`structural_only`, `point_positive`, `bound_positive` over `class_tier x surface` fitted strictly on quarters `< k`) crossed with five EV margins `m in {0.00, 0.03, 0.06, 0.10, 0.15}` at flat ¥100 stake, real Win dividends with non-starter refunds, D7 one-sided 95% meeting-cluster bootstrap, skip rate, per-bet SD and 5%-edge power sample size.

## Execution

Frozen and scored as `japan-race-selectivity-v4`, spec sha256 `d5e7be473aacdffd8c210ba5afec95c7b31a6e667410ca432c0ee89a0c7711c3` (git `b8e3552`, 2026-12-10, exit 0; prior `japan-race-selectivity-v1`, spec sha256 `78a148c836489c7f4f68d6da5d73ba1ad2ac0bfc9bea7ca03269653ec4e4db53`, `japan-race-selectivity-v2`, spec sha256 `8158993b93d52b7e611ecd540169bc2f084f33a91159a78db7984a7c723381c8`, and `japan-race-selectivity-v3`, spec sha256 `6f90161d473480394b380e10827b6aa195ad05e549b685e5e50ba6547d6f408f`, kept in registry). All 30 counted variants (3 gates x 5 margins x 2 decisions) scored on development days only with zero failed records. Per-quarter Win candidates with gate eligibility flags, calibrated `ev` and `sd_ticket` exported under `$HORSETRACK_DATA_DIR/features/japan/models/race_selectivity/{BET,T-3}/japan-race-selectivity-v4-d5e7be473aacdffd/` for downstream study #1346.

## Results

Withheld (D21). All segment diagnostics, prior-fold gate tables, 3x5 money rows, skip rates, per-bet SDs and power estimates live in `$HORSETRACK_DATA_DIR/reports/race-selectivity/japan-race-selectivity-v4-d5e7be473aacdffd.md` and the family's registry records.

## Alternatives rejected and why

- **Fitting segment gates or tertile cutpoints in-sample across all quarters:** rejected as look-ahead leakage; both segment gate eligibility and entropy/board-age tertile thresholds are fitted strictly on quarters `< k` with `2021Q2` held as burn-in.
- **Allowing jump races or floor-bound Win pools (`<= 1.1` displayed odds):** excluded structurally across all three gates because floor-bound pools are truncated by JRA's ¥110 minimum and jump races have distinct dynamics and thin liquidity.
- **Hardcoding #1330's chosen forecast variant name in public code or frozen specs:** rejected under D21/#1336; resolved dynamically at runtime from #1330's private returns table after `freeze_family`.

## What this rules out

Withheld (D21): every segment gain, gate status, return, interval and skip rate lives in the private report and registry records. Read against the frozen protocol, the run evaluates Win race selectivity and EV-margin skipping over the development quarters 2021Q3-2026Q3 at BET and T-3 only. None of it speaks for Place/Wide/Quinella pools (#1342-#1344), multi-pool routing (#1346) or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen gate x margin x decision (`3 x 5 x 2 = 30` rows). Every row is built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-race-selectivity-v4/{structural_only,point_positive,bound_positive}:m{0.00,0.03,0.06,0.10,0.15}:{BET,T-3}`

## Follow-ups

Downstream consumer of this study's exported selective Win candidates (`eligible_*`, `ev`, `sd_ticket`): #1346 (unified C6 multi-pool EV router).
