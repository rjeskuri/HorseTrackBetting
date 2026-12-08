# Experiment report: the first Win return study at the betting-time decision (Japan, #1294)

Ticket #1294 (epic #1185). Family `japan-win-return-v2` (hypothesis `E1294`; `japan-win-return-v1` kept with its
failed run, see Variants tried), modules `studies/win_return.py`
(the machinery) and `studies/win_return_run.py` (the run on the feature store), command
`horsetrack japan win-return`. **Nothing is adopted** (D16, D17, D19): every variant is a registry record and a
leaderboard row, no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave) and
the frame's runs and price labels (JRA-VAN: the board, the final odds and the dividends), so the returns, their
intervals, the log-loss gains, the bet counts, the null returns, the dropped-race counts, the ridge picks and the
coefficients live in the private report and the registry records named below. This page says what was run, how
it was frozen and scored, and where each result is; it gives no figure, sign, count of a result or ordering.

## Owner decisions used

- The owner's request of 2026-12-07 (#1294, after Astra's on-track review): test returns now, Win first, at the
  betting-time decision (#1290), paid the real dividend; pre-registered before any scored read.
- The owner's amendment of 2026-12-08 on #1294: per outer fold, the per-runner p, the race-centred margin f, the
  fitted b and u = b ln q + f exported out of the tree with the fitted pipeline; paired winner log loss against
  both market nulls beside the returns, one pre-declared betting row; the variant count frozen in the spec, no
  margin grid; future-perturbation invariance (tested).
- The owner's decision on #1292 (2026-12-07): drop races with under two runners priced at d, and races whose winner
  had no price at d; list them by reason per quarter; report the stake the frozen policy would have placed on the
  latter, never settling them.
- D7 (meeting-clustered bootstrap, 95% one-sided, `config/scoring.yaml`), D9's 7-day embargo (`config/folds.yaml`),
  D14 (holdout days dropped in the scan, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 as
  amended 2026-12-05 (research scoring uncapped, flat ¥100), D21.

## Hypothesis

A within-race conditional logit on the feature store, betting flat ¥100 Win on every runner with p x O_d >= 1 at
the board available at the betting-time decision and paid the actual dividend, returns more per ¥100 than the same
rule applied by the market's own probabilities. The null, the starting point: it does not; the rule loses the
takeout like any market bettor. **What would show it wrong** (frozen with the spec): the betting row's return per
¥100 over all scored quarters with its one-sided 95% meeting-bootstrap lower bound above 100 (a profit), and, as
the model comparison, the paired per-race winner log-loss gain over the raw and the calibrated market with its
lower bound above 0. Every other variant is reported beside it and ranked on the leaderboard, never chosen.

## Method

- **Pre-registration.** `win_return_run.study_spec()` (models, decisions, prices, the rule, the families and their
  declared fills, the late tier, the grids, inner splits, embargo, the scored quarters, D7's bootstrap with seed
  1294, the matched bettor's odds edges and seeds, the data rules, the quarters earlier studies read and what
  this run leaves out) is frozen on `japan-win-return-v2` with `freeze_family` before any store file is opened;
  `score_study` refuses (`SpecNotFrozen`) unless the registry holds exactly that spec.
- **Data.** Per decision, the feature store at BET and at T-3, 2003 to 2026, column-scoped, holdout days dropped
  in the scan; the frame's `long/runs` (`venue`, `finish_pos`, `is_scratched`, through
  `holdout.development_filter`) and `runners/y_price` (`y_final_win_odds`, `y_win_dividend`, read for the
  development races only). **The board at d** is the Win share of the board out by the instant d: at T-3 the
  store's t3 level; at BET the t5 level plus the t5-to-d phase, and before 2020-09-26 (the late tier
  `source_not_yet_existing`, JRA-VAN's last pre-close board carried) the t2 level, checked against the late share
  wherever that identifies the share at d (the count is in the private report). **The board's odds O_d** are the
  prices the board displayed, rebuilt from the shares (`win_return_run.displayed_odds`): the store's share is
  q = (1/O) / sum(1/O) over the board, so within a race every displayed price is one common scale over q, and JRA
  displays every Win price rounded down to the 0.1 grid. Per race the favourite's price is searched up the grid
  from 0.1 for the first scale that puts every priced runner within a relative 2e-7 of the grid (each price is
  read through float32), no price above 9999.9: the base board. Every whole multiple of it fits too, so when the
  board's prices in tenths share a common factor the base board is the board divided by it; the board is the
  multiple (favourite at least 1.0, no price above 9999.9) whose payout rate x sum(1/O) over the race's priced
  runners is nearest 1 on a log scale, as breakage puts a full board's at or a little above 1. A board with no
  common factor comes back whole at any realistic payout rate, so the rate only picks among common-factor fits. A
  race no scale fits falls back to the payout rate (0.80, `config/jra.yaml`) over the share, rounded down to the
  grid: an upper bound on the displayed price, flagged, and counted per decision and quarter in the private
  report. q_d is 1/O_d renormalised over the race's priced runners. A runner priced at d and scratched later
  stays in the choice set and is refunded.
- **Eligibility (#1292).** A race is dropped when (a) fewer than two runners are priced at d (checked first) or
  (b) no winner is among them; a dropped race is never trained on, predicted, bet or settled, and each (b) race of
  a scored quarter carries the stake the betting row would have placed. Both are listed by reason and quarter in
  the private report.
- **Features.** Waves 1 and 2 (#1215, #1240): the pre-registered handful of each of market, jrdb, form,
  connections, workouts, body_weight, pedigree and attributes, each with its concept's declared fill at the
  decision (`Concept.fill_at`) and missing flags; the market family adds #1291's late tier (the Win and Place
  phase from t5 to d, the 5-minute Win velocity, the Win rank change from t5, the Place and Quinella cross-pool gap
  changes since t5, beside wave 1's 10-minute velocity). **Wave 3** (going, course_draw, field_relative) is built
  but its study (#1278) is open, so this frozen spec uses waves 1 and 2 only; wave 3 joins as a later run of the
  frozen protocol, like #1293's forecast.
- **The model.** One within-race conditional logit per decision, u = a ln q_d + c era ln q_d + b'x: a free,
  unpenalised slope on ln q_d; era x ln q_d (era: before 2014-06-07) unpenalised, entered when the training rows
  span the reform; x filled and standardised on the fold's training rows; ridge on x, and the late tier's columns
  and flags at their own ridge from a stronger-or-equal grid; the pair with the lowest pooled winner log loss over
  two chronological inner splits (D9's embargo, every transform refitted inside each), then refitted on the
  fold. Dead heats count 1/k. **Main model** (the betting row's): trained from 2003. **Challenger**: the same fitted
  from 2020-09-26 only (its fills and standardisation too).
- **Policy (frozen, no margin grid).** Flat ¥100 Win on every runner priced at d in a kept race with p x O >= 1
  at the variant's price. **Prices**: the board at d (playable, the main row) and the actual final odds (the
  perfect-foresight ceiling: how much a perfect price forecast would be worth, `look_ahead`, never playable).
  #1293's final-odds forecast joins as a later run.
- **Settlement.** The actual Win dividend per ¥100 on a winner (each co-winner of a dead heat at its own), the
  stake back on a runner scratched after d, 0 otherwise; return per ¥100 = 100 x receipts / stakes, with bets,
  races, meetings, refunds and turnover, per quarter and overall; one-sided 95% bounds over whole meetings
  resampled (D7). Raw on the records; shrunk on the leaderboard (within the WIN pool) and, over this family's
  playable rows, in the private report.
- **Nulls under the same rule.** The raw market (p = q_d) and the in-fold calibrated market (u = a ln q_d) are
  models of the variant product; beside each variant, a market-only bettor matched on volume per quarter x odds
  band of the variant's price (five seeded uniform draws, never reading an outcome) and plain cash (100 per ¥100).
- **Paired log loss.** The per-race winner log loss of each fitted model against both market nulls (gain: the
  null's minus the model's), per quarter and overall, D7's bounds.
- **Folds.** Every complete development quarter from 2021-Q1 (the late tier defined throughout) to 2026-Q3 (the
  last before the holdout's start), each trained on the kept rows at least 7 days before its first day. Quarters
  already read by #1215, #1240 and #1272 (winner log loss of fills against the market, not returns): 2022-Q1,
  2023-Q3, 2025-Q2 and 2026-Q2. The quarters before 2021-Q1 (a separate diagnostic in the ticket) are not part of
  this family.
- **Artifacts.** Per decision, model and fold, `WinModel` (fills, standardisation, coefficients, decision, training
  cutoff, source versions) and its per-runner p, f, b and u under
  `$HORSETRACK_DATA_DIR/features/japan/models/condlogit/<decision>/japan-win-return-v2-<spec>/` (run 1's under
  `japan-win-return-v1-<spec>/`).
- **Records.** One registry record per variant, models x decisions x prices x rules (4 x 2 x 2 x 1 = 16),
  failures included, each with its development return per ¥100 (and bounds, bets, meetings), its per-quarter
  returns and, for the fitted models, its log-loss gains; every one marked with the licensed sources. A crash after
  the freeze is a failed record per variant with the same identity.

## Variants tried

The frozen 16 variants (4 models x 2 decisions x 2 prices x 1 rule), first frozen as `japan-win-return-v1`, spec
sha256 `d6db15b2fb89...`, on 2026-12-07 before any store file was opened.

**Run 1 under v1 (git `d13235f`, started 2026-12-07T21:55Z): failed.** v1 priced the board at d as the payout
rate over the share, 0.80 / q. The store read completed for both decisions (its
counts are in the private log, and the BET data rule before 2020-09-26 was checked against the late share with no
mismatch). The run scored 36 of the 46 outer folds, BET 2021-Q1 to 2026-Q3 and T-3 2021-Q1 to 2024-Q1, and was then
killed by the host on 2026-12-08 at 10:31Z (SIGKILL under system memory pressure, with three studies sharing the
machine). The study appends its records once every fold is scored, so the kill recorded no result. Sixteen failed
records, one per variant with a scored run's identity, were appended afterwards with the reason. The 36 folds'
models and per-runner p, f, b and u are on disk under the data dir. No figure exists yet. v1 is not rerun: review
found its board price biased (below).

**v2: the displayed price (review of #1314, 2026-12-08).** The store's share is q = (1/O) / sum(1/O) over the
displayed board, and JRA rounds every displayed Win price down to the 0.1 grid (breakage), so v1's 0.80 / q =
O x 0.80 x sum(1/O), and breakage makes 0.80 x sum(1/O) >= 1 on a full board: v1's price overstated the displayed
one in most races, so the frozen rule p x O_d >= 1 backed runners whose real board price gave p x O < 1, and the
matched bettor's odds bands moved with it. v2 rebuilds the displayed price from the shares (Method, Data) and
changes nothing else. A change to the frozen data rule is a new family version: `japan-win-return-v2`, the same 16
variants, frozen by the run before any store file is opened; v1 keeps its spec and its 16 failed records. Before
v2 was frozen, the rebuild took the first scale that fit from a 1.0 favourite, which returns a board whose prices
in tenths share a common factor g divided by g (or 2/3 of it when g = 3 and the favourite is 1.5, and 2/5 of it
when g = 5 and the favourite is 2.5), unflagged; on the owner's answer (2026-12-08) it now picks, among the fits,
the multiple whose payout rate x sum(1/O) is nearest 1 (Method), in v2's frozen data rule.

**Run 2 under v2 (git `6c3d564`, 2026-12-08): scored.** The common-factor fix above was made before v2 was
frozen, so run 2, v2's first, ran the rule as frozen. On the owner's answer on #1294 (2026-12-08),
`uv run horsetrack japan win-return` ran detached and alone on the host, its log
`$HORSETRACK_DATA_DIR/reports/win-return/run-20261208T120841Z.log`. It froze `japan-win-return-v2`, spec sha256
`b472ac2cd643...`, at 12:08:41Z before any store file was opened, and wrote its report at 14:15:33Z. All 46 outer
folds were scored (BET and T-3, 2021-Q1 to 2026-Q3), and the family's 16 registry records are all `scored`, none
failed. Store builds read (all 2003-2026): `runs/2003-2026@a55b9d275df96369`,
`y_price/2003-2026@c33695c46a0a025f`, `attributes/BET+T-3@6d98bb020cec56e3`, `body_weight/BET+T-3@4141cd23e8b97773`,
`connections/BET+T-3@6d9ad180b91f6da9`, `form/BET@154f5bbd88a8b02e`, `form/T-3@45d8aa7b184b41fb`,
`jrdb/BET@fe9931ee6013bb11`, `jrdb/T-3@007e150c1eda9146`, `market/BET@3993f081eaca31d9`,
`market/T-3@2af3bc34a12cd065`, `pedigree/BET@dad22a090d22a6d4`, `pedigree/T-3@f446462b11330a7f`,
`workouts/BET+T-3@0d00f6e8a0e45780`. Development days only: no holdout day was read and the holdout was never
opened. The private report is `$HORSETRACK_DATA_DIR/reports/win-return/japan-win-return-v2-b472ac2cd643bcd8.md`,
with its returns, log-loss, nulls, dropped-race and bets tables as parquet files beside it; the fold models are
under `$HORSETRACK_DATA_DIR/features/japan/models/condlogit/<decision>/japan-win-return-v2-b472ac2cd643bcd8/`.
Every figure is there and in the registry records, none here (D21).

## Alternatives rejected and why

- **A margin grid on the rule (p x O >= k for several k).** The owner's amendment: the rule is p x O >= 1; other
  margins would multiply the variants searched for a choice the study is not making.
- **Wave 3's concepts.** Their study (#1278) is open; adding them would freeze a fill not yet chosen. A later run.
- **#1293's final-odds forecast as a price.** Not landed; a later run of the frozen protocol.
- **The ln q offset at coefficient 1 (the missing-value studies' model).** The ticket fixes a free slope on ln q;
  the calibrated market null is that slope alone.
- **Training on the starters only.** At d nobody knows who will be scratched; the choice set is the runners priced
  at d, and a late scratch is refunded.
- **The odds at d read from the raw boards.** The store keeps shares (no pool totals), and the displayed prices
  are one common scale over the shares, rebuilt on the 0.1 grid up to a common factor of their tenths, which the
  payout rate x sum(1/O) settles; reading the frame's boards would duplicate the store's availability rules
  outside it.
- **The payout rate over the share (v1's rule).** It overstates the displayed price by the board's breakage
  (Variants tried); it survives only as the declared fallback, rounded down to the grid, for a race no scale fits.
- **A scale bounded by the payout rate (the largest scale at most 0.80 that fits).** A share renormalised over a
  subset of the board has its scale above the payout rate, and a board with no common factor does not depend on
  the payout rate; the base board and its multiples need no such bound. For the same reason the common-factor
  choice is the multiple nearest 1, not the largest with payout rate x sum(1/O) >= 1: over the card runners or a
  subset of the board that sum falls below 1.
- **A tree model (#1306).** The owner's amendment keeps this ticket on the ridge conditional logit first; the GBM
  challenger compares in margin space against the exported f.
- **The earlier quarters as a diagnostic.** Their late tier is undefined and the challenger cannot be fitted; left
  to a follow-up so this family's variant count stays the frozen 16.

## What this rules out

Run 2 (v2) is scored; run 1 (v1) failed before any record was scored and rules out nothing (Variants tried).
Withheld (D21): the returns per ¥100, their intervals, the null returns, the log-loss gains, the bet counts and the
dropped-race counts are in the private report `japan-win-return-v2-b472ac2cd643bcd8.md` and the family's 16
registry records; this public report gives none, nor which way any comparison fell. Read against the frozen rule,
the betting row's interval decides whether a flat Win bettor at the betting-time board with this model and feature
set beats the takeout on the development quarters 2021-Q1 to 2026-Q3 (its lower bound above 100), the paired
log-loss gain whether the model beats both market nulls at the winner (its lower bound above 0), and the ceiling
bounds what a perfect price forecast could add. None of it speaks for other models, features, pools or decisions,
the quarters before 2021-Q1 or the holdout, and it is a single run (ledger).

## Leaderboard rows

Sixteen rows per family version, one per variant, pool WIN, each with 16 variants searched (the frozen count,
failures included). v1's sixteen rows (`japan-win-return-v1/<the same option>`) stay on the leaderboard,
unmeasured (failed), and are kept; v2's rows, listed below, were added by run 2 (scored, 2026-12-08), and the
private leaderboard was regenerated after it.
Every row is built on licensed sources, so it is listed here by option id only, with no rank or figure (D21); the
ranks and shrunk values are in the private `reports/leaderboard-japan.md` after `uv run horsetrack japan
leaderboard`, and the family's raw and shrunk returns in the private report. The ceiling's rows carry the
selection `look_ahead` (never playable); every other row `decision_time`. The public `docs/leaderboard/japan.md`
is not regenerated by this PR (a rebuild would also carry every other family's newer runs).

- `japan-win-return-v2/condlogit_from_2003:BET:board_at_d:p_x_odds_ge_1` (the pre-declared betting row)
- `japan-win-return-v2/condlogit_from_2003:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2003:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2003:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2020_09_26:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2020_09_26:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2020_09_26:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/condlogit_from_2020_09_26:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/market:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/market:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/market:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/market:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/calibrated_market:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/calibrated_market:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v2/calibrated_market:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v2/calibrated_market:T-3:final_odds_ceiling:p_x_odds_ge_1`

A variant that bets nowhere, or whose run failed, is listed unranked with no measured return (D16).

## Follow-ups filed

Filed as `status:proposed` under epic #1185 (the owner promotes):

- #1320: #1293's final-odds forecast as a third price, a later run of this frozen protocol (new variants, same
  family).
- #1321: wave 3's concepts (#1278) added as a later run once their fills are declared.
- #1322: the earlier quarters (2016-Q1 to 2020-Q4) as a separate diagnostic family (main model, market nulls, no
  late tier).
- #1323: a store column for the Win share at d at BET (the store holds it only through the t5 level and the
  t5-to-d phase from 2020-09-26), so a reader needs no data rule.
- #1327: a ceiling whose p is conditioned on the final market too (this family's ceiling prices at the final odds
  with p at d).
- #1306: the GBM challenger compared to the exported margins f on the same folds.

## Run 3 under v3: the rebuilt store (#1328, 2026-12-08)

**Why a new family version.** The market concept was rebuilt at BET, T-3 and T-10 under #1288's logged-path rule
(a logged checkpoint takes each stamp's latest capture by its time) and #1325's history rule (the owner's answer of
2026-12-08: an unlogged stamp takes Team-Nave's highest-seq poll first), at git `7c90f72`. The frozen spec carries
no store hash, so rerunning v2 would have appended records from a different store to v2's family. v3 is v2's
protocol unchanged (the same 16 variants, folds, ridge grids, bootstrap, nulls and eligibility) with one added data
rule, `market_build`, naming the build; #1306's challenger reads v3's exported margins, so the anchor and the
challenger read the same store.

**The run (git `363f965`).** `uv run horsetrack japan win-return` ran detached (`setsid nohup`) and alone on the
host, its log `$HORSETRACK_DATA_DIR/reports/win-return/run-20261208T175526Z.log`. It froze `japan-win-return-v3`,
spec sha256 `7943ca0d4de2...`, at 17:55:26Z before any store file was opened, and wrote its report at 19:59:06Z.
All 46 outer folds were scored (BET and T-3, 2021-Q1 to 2026-Q3), and the family's 16 registry records are all
`scored`, none failed. Store builds read: v2's for every concept and frame table except the market,
`market/BET@1d7ff00fb1f609ed` and `market/T-3@0d95ffe47a2636a8` (v2: `@3993f081eaca31d9`, `@2af3bc34a12cd065`).
Development days only: no holdout day was read and the holdout was never opened. The private report is
`$HORSETRACK_DATA_DIR/reports/win-return/japan-win-return-v3-7943ca0d4de27be5.md`, with the returns, log-loss,
nulls, dropped-race and bets tables beside it in v2's layout; the fold models and their per-runner p, f, b and u
are under `$HORSETRACK_DATA_DIR/features/japan/models/condlogit/<decision>/japan-win-return-v3-7943ca0d4de27be5/`.
The private leaderboard was regenerated after it.

**v2 against v3.** `scripts/compare_win_return.py` reads both runs' tables and writes the private comparison
`$HORSETRACK_DATA_DIR/reports/win-return/japan-win-return-v2-vs-v3.md`: each variant's headline return, log-loss
gain and matched null side by side, the dropped races, and per variant the races whose bet set changed and the
paired return difference over the races either run bet (v3 - v2 per ¥100, meeting-clustered bootstrap, 2,000
draws, 95%). What the store change moved, without figures (D21):

- **The board at T-3 moved, the board at BET hardly.** Among races both runs bet, the T-3 board price at d of a
  bet runner moved in a small share of races in 2021-2022 and in a materially larger share from 2023 on, in line
  with #1325's estimate for the logged era; at BET almost no race moved (BET reads the t5 level and the t5-to-d
  phase, which the rebuild left nearly unchanged). The T-3 variants' bet sets changed accordingly; the BET
  variants' changed in few races.
- **The eligible races did not move.** Both runs dropped the same races for the same reasons (under two prices at
  d; winner unpriced at d), and every log-loss comparison scored the same races.
- **No paired interval excludes zero on a board-priced row.** Every playable (`board_at_d`) row's paired
  difference has a 95% interval covering zero, the pre-declared betting row's included; one ceiling row
  (`look_ahead`, never playable) does not. The paired log-loss gains moved by much less than their intervals'
  width.
- **One reading against the threshold changed.** The pre-declared betting row, both decisions' main-model rows and
  every log-loss reading sit on the same side of their thresholds in both runs (100 per ¥100; 0 for log loss); one
  other board-priced row's interval moved across 100, named in the private comparison. The store change is a
  data correction, not a new search, so v3 adds 16 rows without widening any row's variant count.

v3 supersedes nothing: v1's and v2's rows stay on the leaderboard (keep everything), each family ranked by its own
records. Read the v3 rows as the anchor on the store #1306 reads.

### Leaderboard rows (v3)

Sixteen rows, pool WIN, 16 variants searched each, listed by option id only (D21); the ceiling's rows carry the
selection `look_ahead`, every other row `decision_time`. The public `docs/leaderboard/japan.md` is not
regenerated by this PR.

- `japan-win-return-v3/condlogit_from_2003:BET:board_at_d:p_x_odds_ge_1` (the pre-declared betting row)
- `japan-win-return-v3/condlogit_from_2003:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2003:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2003:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2020_09_26:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2020_09_26:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2020_09_26:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/condlogit_from_2020_09_26:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/market:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/market:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/market:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/market:T-3:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/calibrated_market:BET:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/calibrated_market:BET:final_odds_ceiling:p_x_odds_ge_1`
- `japan-win-return-v3/calibrated_market:T-3:board_at_d:p_x_odds_ge_1`
- `japan-win-return-v3/calibrated_market:T-3:final_odds_ceiling:p_x_odds_ge_1`

**What v3 rules out beyond v2.** That #1325's and #1288's store rules, on their own, change any conclusion the
pre-declared betting row or the log-loss comparison supported under v2. It says nothing about a later store
change, wave 3 (#1321), the forecast price (#1320) or the challenger (#1306), and it is a single run (ledger).
Follow-ups: none new; #1306 now reads v3's exports.
