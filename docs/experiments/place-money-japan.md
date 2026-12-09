# Experiment report: Place money test priced by JRA co-placer dividend rule (Japan, #1343)

Ticket #1343 (epic #1185). Family `japan-place-money-v3` (hypothesis `E1343`). Modules `studies/place_money.py` and
`studies/place_money_run.py`, command `horsetrack japan place-money`. **Nothing is adopted** (D16, D17, D19): every
variant is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads #1342's out-of-fold Place probabilities, #1307's finishing-order
export, Team-Nave and JRA-VAN Place `[lo, hi]` boards, and JRA-VAN runs/dividends, so every calibration multiplier,
bet count, skip rate, return, interval and chosen upstream identity lives in the private report
(`$HORSETRACK_DATA_DIR/reports/place-money/japan-place-money-v3-acecb150dddde0d0.md`) and the registry records; this
page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- On #1342 / #1343 (2026-12-09): decision-time Place dividend pricing uses only the displayed Place odds range
  (odds-only live parity, never per-runner pool money totals at BET) combined with co-placer structural pricing and
  prior-fold empirical dividend calibration.

## Hypothesis

Pairing #1342's dynamically resolved Place probabilities (`japan-place-model-v3`) with odds-only implied Place pool
shares, exact JRA co-placer structural expected dividends weighted by #1307's dynamically resolved finishing-order
export, and a prior-fold conditional dividend calibration multiplier `kappa_b` identifies positive-EV flat-stake Place
bets across `all_races` and `heavy_fav_overlay` at BET (primary) and T-3. The null: it does not.

## Method (frozen in the spec before any scored read)

- **Odds-only implied share recovery & co-placer dividend:** reads decision-time Place and Win boards under the
  whole-board carrier rule (`tn_late` preferred per race, `board` fallback only for races absent from `tn_late`),
  aligns active priced runners per race so a scratched/unpriced runner never drops active starters, recovers implied
  Place shares `s_hat` summing to 1 from displayed `place_lo_d` via `models.nowcast.stake_back_money`, computes exact
  structural expected Place dividend and conditional dividend SD by summing `core.pricing.stake_back_share_dividend`
  over all `(K_r - 1)` co-placer sets weighted by #1307's stage probabilities `(gamma_2, gamma_3)`, and calibrates
  BET-to-close drift via `kappa_b` fitted strictly on prior quarters (`< k`).
- **Frozen family:** at BET (primary) and T-3 across 2021Q4-2026Q3 (`2021Q3` calibration burn-in), excludes jump races
  and floor-bound Place pools (`core.pricing.floor_bound(..., 1.1)`), comparing `all_races` and `heavy_fav_overlay`
  across margins `m in {0.00, 0.02, 0.05, 0.08, 0.12}` at flat stake, settled at real JRA Place dividends (including
  dead heats, pre-sales `K` reductions, and non-starter refunds) with D7 one-sided 95% meeting-cluster bootstrap.

## Execution

Frozen and scored as `japan-place-money-v3`, spec sha256
`acecb150dddde0d0d7d86bb05a360d63f979ccac721caf0ccaf1bd2adc84ad22` (git `b77f36e`, 2026-12-10, exit 0; prior
`japan-place-money-v1` `fab5044c02887465...` and superseded failed `v2` `8d8f6b0d39f18c40...` kept in the registry
after review-hardening active-starter alignment, whole-board carrier selection, strict `development_filter` inner
joins, `record_params` parity and consuming `japan-place-model-v3`). All 20 counted variants scored with zero failed
records. Calibrated per-runner `(p_place, expected_div, ev, sd_ticket)` tables exported per quarter at BET and T-3
under `$HORSETRACK_DATA_DIR/features/japan/models/place_money/{BET,T-3}/japan-place-money-v3-acecb150dddde0d0/` for
#1346.

## Results

Withheld (D21). All money rows, intervals, skip rates and power estimates live in
`$HORSETRACK_DATA_DIR/reports/place-money/japan-place-money-v3-acecb150dddde0d0.md` and the registry records.

## Alternatives rejected and why

- **Pricing Place at raw displayed `place_lo_d` without co-placer summation:** rejected because JRA's stake-back-share
  rule makes a horse's Place dividend strongly dependent on whether heavy favorites co-place; structural co-placer
  summation plus prior-fold `kappa_b` captures both co-placer dependence and BET-to-close drift.
- **Per-runner outer-merging of Team-Nave and JRA-VAN boards:** rejected because mixing carriers within one race breaks
  pool-share coherence; fallback to `board` is strictly whole-race.
- **Hardcoding #1342 or #1307 chosen names in tracked code or specs:** rejected under D21/#1336; both upstream
  selections are resolved dynamically at runtime from their private comparison tables.

## What this rules out

Withheld (D21): every calibration multiplier, return, interval and skip rate lives in the private report and registry
records. Read against the frozen protocol, the run evaluates flat-stake Place betting over development quarters
2021Q4-2026Q3 at BET and T-3 only. None of it speaks for multi-pool ticket routing (#1346), Win pricing (#1330/#1331)
or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per frozen `decision x variant x margin` (`{BET,T-3} x {all_races,heavy_fav_overlay} x
{0.00,0.02,0.05,0.08,0.12}`, 20 counted variants). Built on licensed sources, so only option patterns are listed here,
with no rank or figure (D21).

- `japan-place-money-v3/{all_races,heavy_fav_overlay}:m{0.00,0.02,0.05,0.08,0.12}:{BET,T-3}`

## Follow-ups

Downstream consumer of this study's exported calibrated Place EV and `SD_ticket` tables: #1346 (unified C6 multi-pool
EV router).
