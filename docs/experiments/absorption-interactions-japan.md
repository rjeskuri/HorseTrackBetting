# Experiment report: scratch and announcement absorption against the flag and the move (Japan, #1069)

Ticket #1069 (epic #1022, Astra's test 2 under the epic's shared protocol). Family
`japan-absorption-interactions-v1`, module `research/absorption_interactions.py`, command
`horsetrack japan absorption-interactions freeze|run`. **Nothing is adopted** (D16, D17, D19): every pack, placebo,
the incumbent, the selector and the C4 row are registry records and leaderboard rows; no holdout is opened and no
stake follows.

**Every figure is withheld (D21).** The stack, its members, the capture panel, the boards and the dividends are
built on JRA-VAN. This report says what is run and how it is counted; the results are in the private registry and
the private report under `$HORSETRACK_DATA_DIR/reports/absorption-interactions/`.

**Status: run on the local store** (see Run below): the family is frozen and its nine variants are scored and
recorded; every figure is in the private records and report.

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

## Run

At git `44654ff` on 2026-12-01, development days only (0 holdout days in the stack's frame, none read;
`LockedHoldout` never opened):

1. `uv run horsetrack japan absorption-interactions freeze` at git `e677279`: spec hash `e6e6f75130fb...`, frozen at
   13:50 UTC, before any member row or outcome was read.
2. A first `uv run horsetrack japan absorption-interactions run` at `e677279` stopped in under 10 seconds, exit 1,
   before `run` was entered, so with nothing read from the stack, nothing scored and no record: `real_events`
   asked the capture panel for every year of #811's mining frame, which reaches back to 1987, and the panel starts at
   the frame's start (2003). `44654ff` reads the events only from the panel's years (a year before it has no
   capture, so no event known); the frozen spec is unchanged (it names no year), so the family was not re-frozen.
3. `uv run horsetrack japan absorption-interactions run` at `44654ff`: exit 0 in about 10 minutes (13:53 to 14:03 UTC),
   2.5 GB peak resident, on the cached #811 mining frame and the 29 member files `ensemble._real_inputs(v2=True)`
   names (#1067's decision-row exports). It printed the two missing members (`debut_v1`, `jrdb_v1`: no out-of-fold
   export, #835's), 0 holdout days dropped, 15 members stacked, 7 stack folds, every runner on both boards with at
   least one event known at T-6, 9 variants (0 failed), 9 records and 3 pack members written. Private outputs under
   `$HORSETRACK_DATA_DIR`: the report `reports/absorption-interactions/japan-absorption-interactions-v1-6c1a95e908e20aad.md`,
   the bet ledger `reports/ledgers/japan-absorption-interactions-v1-e6e6f75130fb.parquet` and the pack members
   `features/japan/members/absorption_ix_{scratch,weight_going,both}_v1-t6.parquet`.
4. `uv run horsetrack japan leaderboard`: the private `reports/leaderboard-japan.md` and `.json` regenerated; the
   family gives 9 Win rows and 8 descriptive `vs-incumbent` pairing rows, all withheld, each with 1,262 variants
   searched.
5. The committed summary `docs/experiments/registry/japan/japan-absorption-interactions-v1.md` by `write_summary`
   (`studies.ability.write_committed_summary` restricted to the family), every run withheld, and its index line.

## Variants tried

The nine records of `japan-absorption-interactions-v1`, all scored, none failed:

- `incumbent@T-6|r100q0|kwwf|m>0.02` (#1045's watch-confirm, the baseline every candidate is paired with);
- `pack@T-6|scratch`, `pack@T-6|weight_going`, `pack@T-6|both`;
- `placebo@T-6|scratch`, `placebo@T-6|weight_going`, `placebo@T-6|both`;
- `selector@T-6` (the nested choice; scored only from the fourth stack fold, where every pack has earlier bets to
  choose on, so it abstains on the incumbent's races before then, counted in its record);
- `c4@T-6` (scored from the third stack fold, where the packs' out-of-fold lifts first exist on an earlier fold;
  its abstentions likewise counted).

Each candidate's return, its one-sided meeting-bootstrap bounds and its paired gain over the incumbent are in its
record and the private report, with the stability by fold and year and the payout concentration. Built on JRA-VAN,
none is printed here (D21).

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

The records hold, per pack, the incremental value over the incumbent on the same races (`gain_per_100` with its
interval) beside the same gain for the pack's matched placebo, both in the private report's table. Figures
withheld. This is a measurement, not a verdict: nothing is adopted or rejected, and a weak variant ranks low.

Limits, stated so the rows are not over-read:

- The stage is fitted on earlier stack folds only, and the stack is scored only on its D9-eligible folds (2025-Q2 to
  2026-Q4), so a pack is scored on at most six quarters and the selector on fewer; the per-fold counts are small in
  2026, and the private report's payout concentration shows how much a few winners carry each row.
- One run of nine variants on top of #1045's 1,253: the leaderboard's shrinkage within the Win pool reads every row
  with 1,262 variants searched.
- The stack is provisional as in #1045: `debut_v1` and `jrdb_v1` have no export, so the incumbent and every pack
  sit on the 15 members present.

## Leaderboard rows

`leaderboard_backfill` reads each record as one Win row `japan-absorption-interactions-v1/<variant>` (kind `rule`
for the incumbent, the packs, the selector and C4; `comparator` for the placebos; selection `predicted_final@T-6`)
and each candidate's pairing as a descriptive row `.../vs-incumbent` (a difference, never ranked): 9 rows and 8
pairing rows, each with 1,262 variants searched. Built on JRA-VAN, they are listed by option id only, unranked here
(D21), in the private `reports/leaderboard-japan.md`. The public `docs/leaderboard/japan.md` is not regenerated by
this PR.

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- Stack the pack members `absorption_ix_<pack>_v1-t6` once a later stack has a training window for a T-6-only
  member (the C4 alternative above).
- Re-run the family on stack v3 (#1027) beside #1045's v2 re-run, as `japan-absorption-interactions-v2`.
