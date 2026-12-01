# Experiment report: does Place, Quinella or bracket money lead Win, controlled for board freshness? (Japan, #1071)

Ticket #1071 (epic #1022, Astra's test 4). The owner asked on 2026-12-01 for this test before any further model
training. The family is `japan-cross-pool-lead-v1` (`research/cross_pool_lead.py`). **Nothing is adopted** (D16,
D17, D19): every variant is a registry record; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The boards, the stack's members and the dividends are built on JRA-VAN. This
report gives the pre-registration and where each result lives once it is run, never a return, interval, share,
sign or count of races or bets.

**Status: pre-registered; results pending the local run** (`horsetrack japan cross-pool-lead freeze`, then
`horsetrack japan cross-pool-lead run`). No record of the family exists yet.

## Owner decisions used

- The owner's request of 2026-12-01 (run Astra's test 4 first) and the epic's shared protocol for #1068 to #1073:
  #1067's decision-time rows, flat races only (#1065), the ¥30,000 race-day cap (#1066, D19), the refreshed
  `stack_c4_v2`, quarterly walk-forward folds with their embargo, #1045's watch and confirm as the frozen
  incumbent (its flat member at ridge 100, no quadratic, `stack_c4_v2_flat_r100q0-t<k>`, as #1068 reads it; the
  incumbent, its watch list and r11 all read this member's out-of-fold p), 2N + 3 variants frozen before any
  scored read.
- D7 (the meeting bootstrap, one-sided), D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and
  D17 (rank, not adopt), D21.

## Method

- **Availability.** At the Win decision d = post - k minutes, every pool's board, Win included, is the latest
  one (by `stamp_utc`) whose `avail_utc` is strictly before d, whatever its checkpoint label: Win and Place on the
  capture panel, Quinella and bracket on the pair panel. A pool with no such board adds nothing. Each pool's
  board age (d - stamp, seconds) and update time (the stamp) are features.
- **Features.** #821's Harville fits on each pool's own available board: `place_minus_win`, `qn_minus_win`,
  `bq_minus_win`, `consensus_minus_win` (each implied share less the Win share), their changes between each
  pool's latest available board and the one before it, and `qn_lead_gap` and `qn_lead_unpriced` from the lead
  Quinella board, the latest available one stamped within the fixed lag interval of 240 to 900 seconds before d.
- **Packs (N = 4).** Place, Quinella, bracket and the combined consensus. Each is an offset conditional logit
  (`models.meta`, offset ln q_proj at T-6) on r11 = ln(p11 / q_proj11), the projected move m, the pack's
  columns and each column x r11 and x m, fitted per stack fold on the earlier folds' days up to the fold's
  training end. A runner watched at T-11 (p / q_proj >= the fold's walk-forward k_w, as #1045) is bet Win at T-6
  when the pack predicts ln(p / q_proj) > 0.02.
- **Incumbent.** #1045's watch and confirm on the same watched runners: bet when m > 0.02 (Win-only history).
- **Placebos (N).** Each pack with its columns permuted as one tuple within each Win board age band x Win odds
  band stratum, so cross-pool information moves only between comparable board states.
- **Selector and C4.** A nested selector picks, per fold, the incumbent or a pack by its return on the earlier
  folds' bets (at least 150 of them); C4 fits every pack's columns together.
- **Freshness control.** Each pack's kept bets and the incumbent's are compared per Win board age band (edges
  0, 60, 180 and 600 seconds) on the common eligible race set, on every pack, placebo and C4 record.
- **Settlement.** Win ¥100 at the final dividend after the day cap, a runner scratched after T-6 refunded; one-
  sided meeting bootstrap; stability by fold and by year and the payout concentration in the private report.

## Hypothesis

Place, Quinella or bracket money reaches the Win price with a delay, most on the stack's watched runners: a pack
returns more per ¥100 than the Win-only incumbent on the same races within the same Win board age band, and more
than its placebo. The null, the starting point: the advantage vanishes once board freshness is matched, or the
leading signal is already on the available Win board.

## Variants tried

Pending the local run: 4 packs, 4 placebos, the incumbent, the selector and C4 (11), frozen on the spec before
any scored read. Figures will stay in the private report under `$HORSETRACK_DATA_DIR/reports/cross-pool-lead/`.

## Alternatives rejected and why

- Reading boards by checkpoint label (as #821 does): a late-published board under an earlier label would leak; the
  availability rule reads only what was published before d.
- Crediting a cross-pool gap without matching freshness: a stale Win board makes every other pool look like it
  leads; the comparison is made within Win board age bands.
- A placebo shuffled within race: it would keep each race's board state; the placebo permutes within comparable
  board states (age band x odds band) instead.
- Sweeping the lag interval: it is fixed on the spec, never searched.

## What this rules out

Pending the local run.

## Leaderboard rows

Pending the local run: one Win row per variant `japan-cross-pool-lead-v1/<variant>`, withheld (D21), once the
leaderboard backfill reads the family.

## Follow-ups filed

- None yet. The leaderboard backfill does not read this family's records yet; a follow-up adds its adapter.
