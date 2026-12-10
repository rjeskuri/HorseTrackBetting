# Experiment report: Unified C6 multi-pool EV router across Win, Place, Wide and Quinella (Japan, #1346)

Ticket #1346 (epic #1185). Family `japan-multipool-router-v3` (hypothesis `E1346`; prior `japan-multipool-router-v1` and `japan-multipool-router-v2` kept in registry). Modules `studies/multipool_router.py` and `studies/multipool_router_run.py`, command `horsetrack japan multipool-router`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads #1331's selective Win candidates (`japan-race-selectivity-v4`), #1343's calibrated Place EV candidates (`japan-place-money-v3`), #1344's calibrated Wide and Quinella EV candidates (`japan-wide-quinella-v3`), and JRA-VAN runs/dividends, so every return, bootstrap interval, Sharpe proxy, bet count, pool mix, drawdown, recommended allocator/margin and resolved upstream Win gate identity lives in the private report (`$HORSETRACK_DATA_DIR/reports/multipool-router/japan-multipool-router-v3-37107b1fba3c095c.md`), the private live specification (`$HORSETRACK_DATA_DIR/features/japan/models/multipool_router/japan-multipool-router-v3-37107b1fba3c095c-live-spec.json`), and the registry records; this page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- **D16, D17, D19:** every allocator x margin x decision variant in the frozen family is recorded on the registry with flat-stake research scoring uncapped at ¥100 per ticket (no Kelly, no negative-EV cover legs, no automatic adoption or live stake; live flat stake and any daily cap remain owner-configured in `betting.yaml`).
- **D21:** all empirical returns, intervals, bet counts, pool breakdowns, recommended variant/margin and upstream gate identities stay in the private report, private live-spec JSON and registry records.

## Hypothesis

Routing candidate tickets across Win, Place, Wide and Quinella in one calibrated `(EV, SD_ticket)` currency — requiring `EV >= 1 + m` on every ticket (zero negative-EV covers) and applying correlated-exposure caps or per-ticket edge-to-SD ranking — improves flat-stake expected return and meeting-level risk-adjusted stability over single-pool `win_only` routing at BET (primary) and T-3. The null: multi-pool routing does not beat `win_only` or cash.

## Method (frozen in the spec before any scored read)

- **Upstream inputs & causal guard:** consumes per-quarter out-of-fold candidate exports from #1331 (`japan-race-selectivity-v4`, resolving the Win selectivity gate dynamically at runtime from #1331's private returns table with a minimum 10-meeting guard), #1343 (`japan-place-money-v3`) and #1344 (`japan-wide-quinella-v3`), aligned to JRA-VAN `runs` (via `development_filter`, inner join) and `y_price` dividends over the common scored window `2021Q4-2026Q3`. Every candidate row passes fail-closed `verify_causal_inputs` (`train_end_quarter < quarter`) and quarter directory verification.
- **Frozen 5 x 4 allocator family:** at BET (primary) and T-3 across four EV margins `m in {0.02, 0.05, 0.08, 0.12}` (strictly `m >= 0`; jump races and floor-bound pools excluded), evaluates five allocators:
  1. `win_only`: Win candidates only (reference).
  2. `best_ev_single`: at most 1 ticket per race, highest calibrated `EV >= 1 + m`.
  3. `best_sharpe_single`: at most 1 ticket per race, highest flat-stake edge-to-SD ratio `(EV - 1) / SD_ticket` clearing `EV >= 1 + m`.
  4. `capped_multi`: up to 2 tickets per race ranked by `(EV - 1) / SD_ticket`, subject to correlated exposure caps (at most 1 ticket per pool per anchor horse, and at most 2 tickets total involving any horse in a race).
  5. `capped_multi_ev`: raw-EV comparator of `capped_multi` under identical exposure caps.
- **Settlement & live specification export:** flat ¥100 research stakes settled at real JRA-VAN Win, Place, Wide and Quinella dividends with explicit JRA refund handling (scratched runners and refunded combinations), D7 one-sided 95% meeting-cluster bootstrap, per-bet SD and 5%-edge power sample size. Exports a private live decision specification JSON (selecting the top BET row meeting a minimum 10-meeting guard) before appending scored registry records.

## Execution

Frozen and scored as `japan-multipool-router-v3`, spec sha256 `37107b1fba3c095c22e5ac073e1c9c4447d87b177f91111067de4e86120dc4bd` (git `66b24e3`, 2026-12-10, exit 0; prior `japan-multipool-router-v1`, spec sha256 `b7c0749a67727dd9fdbc651d050531ef89a04b9fff785d335973dae8257d3f4c`, and `japan-multipool-router-v2`, spec sha256 `6be520f89136045657e78387e2c5e3063d19f5bc390a643e932edafadb8c2536`, kept in registry). All 40 counted variants (5 allocators x 4 margins x 2 decisions) scored on development days only with zero failed records. Private live decision specification written under `$HORSETRACK_DATA_DIR/features/japan/models/multipool_router/japan-multipool-router-v3-37107b1fba3c095c-live-spec.json`.

## Results

Withheld (D21). All overall and quarterly returns, bootstrap intervals, bet counts, pool breakdowns, per-bet SDs, power estimates and recommended live decision specification live in `$HORSETRACK_DATA_DIR/reports/multipool-router/japan-multipool-router-v3-37107b1fba3c095c.md`, the private live-spec JSON, and the family's registry records.

## Alternatives rejected and why

- **Negative-EV cover legs or Kelly / fractional-Kelly staking:** excluded under C6 and D19; every ticket must clear `EV >= 1 + m` on its own and stakes remain flat per ticket.
- **Unbounded multi-ticket betting on the same anchor horse across correlated pools:** capped at 1 ticket per pool per anchor horse and at most 2 tickets per race involving any horse so correlated Win/Place/Wide/Quinella outcomes do not concentrate meeting variance.
- **Hardcoding #1331's chosen Win selectivity gate or the recommended allocator/margin in tracked code or specs:** rejected under D21/#1336; resolved dynamically at runtime from private tables and exported only to `$HORSETRACK_DATA_DIR`.

## What this rules out

Withheld (D21): every return, interval, bet count, pool mix and recommendation lives in the private report, live-spec JSON and registry records. Read against the frozen protocol, the run evaluates flat-stake multi-pool EV routing over the development quarters 2021Q4-2026Q3 at BET and T-3 only. None of it opens the holdout or arms live staking (D19), and it is a single run (ledger).

## Leaderboard rows

One row per frozen allocator x margin x decision (`5 x 4 x 2 = 40` rows). Every row is built on licensed sources, so only option patterns are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-multipool-router-v3/{win_only,best_ev_single,best_sharpe_single,capped_multi,capped_multi_ev}:m{0.02,0.05,0.08,0.12}:{BET,T-3}`

## Follow-ups

Full-history development live model fit and paper-only race-day dry-run replay using the exported private live specification (zero holdout days opened, zero live placement per D19).
