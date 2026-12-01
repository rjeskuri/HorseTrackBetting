# Experiment report: does board shape change where the stack's flag is useful (Japan, #1072)

Ticket #1072 (epic #1022; Astra's test 6, shared protocol of #1068 to #1073). Family `japan-board-shape-v1`,
module `research/board_shape.py`, command `horsetrack japan board-shape freeze|run`. **Nothing is adopted** (D16,
D17, D19): every candidate, placebo, the incumbent, the selector and the combined C4 is a registry record and a
leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The stack, its members, the boards and the dividends are built on JRA-VAN. This
report says what was run and counted and where each result is held; it gives no return, interval, gain,
coefficient, sign or count of bets from them.

## Hypothesis

The v2 stack's disagreement with the crowd is more useful under particular competitive structures than within a
narrowly chosen odds band: letting each member's weight move linearly with the decision board's shape raises the
return of #1045's watch-and-confirm rule beyond the runner's rank, its odds and the field size, and beyond the
same variable permuted within field-size bands. The null, the starting point: no variable changes where the flag
is useful. Evidence against: the effect is explained by rank, odds and field size, or disappears under
earlier-fold fitting (the out-of-fold returns), or the placebo matches it.

## Method

- **Pre-registration.** `board_shape.family_spec(shape_spec())` is frozen on `japan-board-shape-v1` by `freeze`
  before `run` reads a member row or an outcome; `run` refuses (`FamilyNotFrozen`) otherwise. The spec names the
  stack family (`japan-ensemble-c4-v2-flat`, member `stack_c4_v2`) and its spec hash, the variables, the
  controls, the placebo's field bands (config/race_types.yaml `field_band`), the incumbent's rule and the variant
  count 2N + 3 = 9. No exploratory read preceded the freeze.
- **Inputs.** The v2 stack's members and the decision-time frame (#1067), flat races only (#1065, the jump races
  dropped and counted on every record), holdout days dropped by name (D14). Quarterly expanding walk-forward folds
  of `config/folds.yaml`, D9-eligible ones scored (`ensemble._levels`).
- **Variables** (N = 3, fixed transformations, no cut-off sweep), per race x checkpoint on the decision board
  (the runners priced there, q = exp(ln_q_proj) normalised among them; the final price is never read):
  `fav_share` (max q), `entropy_norm` (-Σ q ln q / ln n) and `top2_gap` (the top share less the second).
- **How a variable enters.** One offset C4 meta-model per fold with the variable as a continuous
  `MetaSpec.segment_cols` column (`fit_candidate`): alpha_k(z) = alpha_k0 + alpha_kz z per member, never a
  strategy per cell; fitted at ln_q_final on the fold's training rows, predicted at ln_q_proj, ridge 100 (the
  incumbent's point).
- **Variants (9).** `incumbent` (the stack alone, #1045's frozen point); `candidate` per variable; `placebo` per
  variable (the variable permuted across races of the same checkpoint and field band, seeded); one nested
  `selector` (per fold the best of the incumbent and the candidates on the earlier folds' mean return, at least
  150 bets, else the incumbent); one combined `c4` (every variable at once).
- **Rule.** #1045's frozen watch and confirm on each variant's own p: watched at T-11 at p / q_proj >= k_w, k_w
  per fold walk-forward on the earlier folds' mean return (k 1.00 to 1.30 by 0.01, at least 150 bets), Win ¥100 at
  T-6 when the projected move m > 0.02. No re-sweep of ridge, k_w, c, segments or checkpoints.
- **Settlement.** Win ¥100 at the final dividend, a late scratch refunded, after the ¥30,000 race-day cap; every
  variant on the common eligible race set (the races every variant predicts at both checkpoints), each variant's
  own availability reported beside it.
- **Reported per variant** (private report and record params): the meeting-bootstrap interval, the return by
  year and by fold, the payout concentration (the top five winners' share; the return without them a sensitivity
  only), the gain over the incumbent per ¥100 paired by meeting (metric `gain_vs_incumbent_per_100`), and, for
  each candidate and placebo, the variable's effect per member adjusted for the runner's rank, its odds (-ln q)
  and the field size on the decision board (params `adjusted_effect`, beside `unadjusted_effect`).
- **Exports.** The candidates' and the C4's out-of-fold p, members `stack_c4_v2_flat_shape_<variable|c4>-t<k>`
  under `features/japan/members/` with their stack fold and training end; the bet ledger under
  `reports/ledgers/`.

## Variants tried

Frozen and run on the local store on 2026-12-01 at git `10db694`: spec sha256 `c0118cdad110...` (frozen before any
read), 9 records, all scored, no failed fold, no holdout day read. The stack ran on the 15 members with an export
at both checkpoints; `debut_v1` and `jrdb_v1` had none and are named as missing in the private report. Scored
folds (D9-eligible, both checkpoints): 2025-Q2 to 2026-Q4. Each variant's return per ¥100 with its one-sided
meeting-bootstrap interval, its return by year and by fold, its concentration, its gain over the incumbent and
the adjusted and unadjusted effects are in the records and in the private report
`$HORSETRACK_DATA_DIR/reports/board-shape/japan-board-shape-v1-cbf36ab5c041d1c6.md`; the bet ledger is
`reports/ledgers/japan-board-shape-v1-c0118cdad110.parquet`; the candidates' and the C4's out-of-fold members
`features/japan/members/stack_c4_v2_flat_shape_<fav_share|entropy_norm|top2_gap|c4>-t<11|6>.parquet`.

| variant | rule | split |
|---|---|---|
| `incumbent@T-6` | the stack alone (#1045's point) | walk-forward, 2025-Q2 to 2026-Q4 |
| `candidate@T-6\|fav_share` | favourite's share as segment column | same |
| `candidate@T-6\|entropy_norm` | normalised entropy | same |
| `candidate@T-6\|top2_gap` | top-two gap | same |
| `placebo@T-6\|fav_share` | permuted within field band | same |
| `placebo@T-6\|entropy_norm` | permuted within field band | same |
| `placebo@T-6\|top2_gap` | permuted within field band | same |
| `selector@T-6` | per fold best of incumbent and candidates | same |
| `c4@T-6` | every variable at once | same |

Intervals withheld (D21).

## Alternatives rejected and why

- Bands or cells of each variable (a strategy per cell): the protocol fixes one continuous interaction per
  variable, so no boundary is searched.
- `studies/entropy_tail.py`'s final-price analyses as features: they read the final price; the variables here are
  read off the decision board only.
- A re-sweep of the incumbent's ridge, k_w, c or checkpoints: frozen by #1045; anything added later is counted
  separately.

## What this rules out

Measured in the records and the private report only (D21): which variables' candidates beat the incumbent and
their own placebo beyond the interval, and whether the adjusted effect survives rank, odds and field size, are
not stated here. Nothing is adopted or rejected; each variant ranks on the leaderboard.

## Leaderboard rows

One Win row per variant, `japan-board-shape-v1/<variant>` (`incumbent@T-6`, `candidate@T-6|<variable>`,
`placebo@T-6|<variable>`, `selector@T-6`, `c4@T-6`), selection `predicted_final@T-6`, read by
`leaderboard_backfill` as a watch-list record; withheld (D21), so listed here by option id only (the nine
variants in the table above, each prefixed `japan-board-shape-v1/`).

## Follow-ups filed

None yet.
