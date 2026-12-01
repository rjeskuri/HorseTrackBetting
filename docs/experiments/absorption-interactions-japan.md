# Experiment report: scratch and announcement absorption against the flag and the move (Japan, #1069)

Ticket #1069 (epic #1022, Astra's test 2 under the epic's shared protocol). Family
`japan-absorption-interactions-v1`, module `research/absorption_interactions.py`, command
`horsetrack japan absorption-interactions freeze|run`. **Nothing is adopted** (D16, D17, D19): every pack, placebo,
the incumbent, the selector and the C4 row are registry records and leaderboard rows; no holdout is opened and no
stake follows.

**Every figure is withheld (D21).** The stack, its members, the capture panel, the boards and the dividends are
built on JRA-VAN. This report says what is run and how it is counted; the results are in the private registry and
the private report under `$HORSETRACK_DATA_DIR/reports/absorption-interactions/`.

**Status: pre-registered code, not yet run.** This pull request adds the family and its tests on synthetic data.
The run on the local store is a separate step (needs-local, heavy): `freeze`, then `run`.

## Hypothesis

Some profitable confirmations happen when the stack flags a runner whose price has not fully absorbed a discrete
event: a late scratch, the body-weight announcement or a going change. `board_absorption_v1` (#829) is the member
with the largest leave-one-out gain in v2 (#835). If the hypothesis holds, a within-race stage on the events
interacted with the flag (r11) and the move (m), fitted on earlier folds, keeps confirmations that return more
than #1045's frozen watch-confirm on the same races, and more than its matched placebo.

The null, the starting point: the interactions add nothing over the stack that already holds the absorption
member. Evidence against (from the ticket): the gains disappear once the decision-time field and share
normalisation are handled (#1067), or add nothing beyond the existing member.

## Method

- **Pre-registration.** `family_spec(interaction_spec())` is frozen on the family before `run` reads a member row
  or an outcome; `run` refuses (`FamilyNotFrozen`) otherwise, with nothing read, recorded or written.
- **Inputs.** The flat v2 stack (`japan-ensemble-c4-v2-flat`, #1065) refitted out of fold at #1045's frozen point
  (ridge 100, no quadratic) on the #1067 decision rows; holdout days dropped by name, jump races dropped. #829's
  events from `absorption_mining.absorption_features` at T-6 only: `late_scratch`, `win_scratch_absorbed`,
  `win_weight_move`, `field_8_to_7`, `going_change`.
- **Features.** Per event e: e x r11 and e x m, NaN when e is missing (labelled `e_missing`, never filled), and the
  label's own partners `e_missing` x r11 and x m. No raw event or label is fitted: a race-level value cancels in a
  within-race conditional logit (#829).
- **The stage.** Per stack fold, a conditional logit within each race with offset ln p of the stack at T-6 and the
  pack's columns (a missing interaction contributes 0), ridge 1, fitted at `won` on the earlier folds' starters up
  to the fold's train_end (the 7-day embargo). A pack keeps the incumbent's bets where the stage's p is at least the
  stack's.
- **The 2N + 3 = 9 variants.** The incumbent (#1045's watch-confirm: k_w walk-forward by the mean, m > 0.02); three
  packs (scratch; weight and going; both); three placebos (each pack's events permuted jointly within stack fold x
  r11 band x m band); a nested selector (per fold, the pack with the best return on its earlier bets, at least
  n_min of them); C4 (one combined stage over the three packs' out-of-fold lifts).
- **Comparison.** Each candidate less the incumbent on the common races (the incumbent's bet races in the folds the
  candidate is scored on; the others are its abstentions, reported), one meeting bootstrap for both sides:
  `gain_per_100`, the incremental value over the stack with the existing absorption member.
- **Settlement.** Win ¥100 at T-6 at the final dividend, a late scratch refunded, the ¥30,000 race-day cap applied
  before settlement (#1066). Every bet is in the private ledger.
- **Counting.** 9 run variants plus #1045's 873 run and 380 exploratory variants inherited (the incumbent's rule,
  c = 0.02 included, was chosen after reading them): every row carries 1,262 variants searched.

## Variants tried

Pending the local run: the nine records of `japan-absorption-interactions-v1` will be listed here by option id.

## Alternatives rejected and why

- **A free Win rule on the stage's p (p_stage / q_proj >= k at T-6).** It would compare a different rule with the
  incumbent and mix the rule change with the interactions; the gate on the incumbent's own bets isolates the
  interactions' incremental value.
- **Filling a missing event with 0 or a mean in the features.** The ticket asks for missing events labelled; the
  stage sets a missing interaction to 0 only inside the fit, where its label's partners carry the missingness.
- **C4 as a restack of the v2 stack with the stage as a member.** The stage exists only at T-6 and only from the
  second scored fold, so no stack fold could meet D9's training window with it; the combined stage over the packs'
  out-of-fold lifts is the C4 offset form on what exists. The packs' stage p is still exported as members
  (`absorption_ix_<pack>_v1-t6`) for a later stack.

## What this rules out

Pending the local run.

## Leaderboard rows

`leaderboard_backfill` reads each record as one Win row `japan-absorption-interactions-v1/<variant>` and each
candidate's pairing as a descriptive row `.../vs-incumbent` (withheld, D21).

## Follow-ups filed

None yet.
