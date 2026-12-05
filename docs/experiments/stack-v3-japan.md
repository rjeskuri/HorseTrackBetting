# Experiment report: stack v3 with the JRDB and debut members, and its rule p x Ô_final >= 1 + margin (Japan, #1160)

Ticket #1160 (epic #1136). The C4 offset stack of #812 and #835, refitted as `japan-ensemble-c4-v3` with `jrdb_v2`
(#1042) in the JRDB group and `debut_v1` (#827) in the form group beside v2's members, exported out of fold as the
member `stack_c4_v3`, and scored by one Win rule on the decision board: bet every runner whose stacked p times the
projected final dividend Ô_final clears 1 + margin, at margins +5% (the owner's target) and 0 (break-even), against
cash, both protocol-2 nulls (#1148) and two comparators. **Nothing is adopted** (D16, D17, D19): every variant, the
declared late-board variants and the leave-one-out deltas are registry records; no holdout is opened and no stake
follows.

**Every figure is withheld (D21).** The members, the frame, the boards, the prices and the dividends are built on
JRA-VAN and JRDB. This report says what was run, which members were stacked or found missing and why, and which
registry family and private report hold each result; it gives no value, interval, sign, count of bets, or whether
any lower bound clears 100.

## Owner decisions used

- The owner, 2026-12-05 (the ticket's request): JRDB goes into the stack; the bar is the break-even, aiming for a
  5% edge in an efficient market. Hence the two margins and the power figure for +5%.
- D19 as amended 2026-12-05 (#1162): research scoring has no race-day cap; every bet at the flat ¥1,000 stake of
  `countries/japan/config/betting.yaml`.
- The owner, 2026-12-01 (#1051): jump races out of the ensemble (`flat_only`).
- D9 (walk-forward folds of `config/folds.yaml`, the five-season minimum of member predictions in a fold's
  training window), D7 (the meeting bootstrap), D10 as amended (the measured payout rate before 2014-06-07), D14
  (holdout days refused), D16 (leave one member out), D21.

## Method

- **Pre-registration.** `stack_v3.spec_body(v3_spec())` is frozen on `japan-ensemble-c4-v3` by
  `horsetrack japan stack-v3 run` after the frame and the member files are checked (holdout days, the payout rate
  and board price columns) and before any member row is joined to an outcome.
- **Members declared** (`stack_v3.V3_GROUPS`): v2's (#835) less `jrdb_v1` (never exported; `jrdb_v2` confirms its
  survivors at ridge 10) plus `jrdb_v2`: board `board_flow_v1`, `board_crosspool_v1`, `board_absorption_v1`,
  `draw_v1` and the eight `gbm_<variant>_v1`; form `form_ae_v1`, `debut_v1`, `layoff_v1`; JRDB `jrdb_v2`; same-day
  `same_day_v1`. A declared member with no `<stem>-t<k>` rows at a checkpoint is missing at both and is a failed
  record carrying its reason (#835's rule).
- **Absent members.** `absent: "zero"` (#1026): a race a member does not cover (`debut_v1` covers only the debut
  and maiden races) is kept with that member at logp 0, so the stack is not cut to the races every member predicts.
- **Stack.** Per checkpoint T-11 and T-6, the cached #811 mining frame (every row, the form history's rows without
  a projected price included, so the fold calendar starts at the frame's first day) joined to the members, the
  D9-eligible walk-forward folds, the offset C4 meta-model at one grid point (ridge 1, linear: v2's exported
  point) fitted at ln_q_final on each fold's training rows and predicting its test rows at ln_q_proj; exported as
  `features/japan/members/stack_c4_v3-t{11,6}.parquet`.
- **The rule** (`stack_v3.RULE`): Win ¥1,000 on every runner with p x Ô_final / 100 >= 1 + margin, p the policy's
  out-of-fold p as exported, Ô_final = 100 x payout_rate / exp(ln_q_proj) floored to jra.yaml WIN's dividend step
  and never under its minimum dividend; payout_rate is the race's Win rate from `takeout.payout_rate` (the boosts,
  the card's class label for an age-restricted race; before 2014-06-07 #805's measured rate), set only on decision
  rows with a finite ln_q_proj; a NaN p, ln_q_proj or rate never bets. Settled at the final win dividend, a runner
  scratched after the decision refunded.
- **Variants** (6, `MAX_VARIANTS`): policy {`stack_c4_v3`, `stack_c4_v2` (does v3 add to v2?), `jrdb_v2` alone (does
  the stack add to JRDB?)} x margin {+0.05, 0}, all on the T-6 JRA-VAN board and on the runners the stack scores.
- **Each scored variant reports**: the return per ¥100 with its one-sided meeting-bootstrap CI and whether its
  lower bound clears 100, p against cash (no bet), the bets +5% needs at the per-bet SD, the returns without the
  top 1 and top 5 payouts, the return per stack fold, and both nulls over the spec's 20 seeds: `placebo_full` (the
  out-of-fold p's residual over q_proj permuted within race at T-11 and T-6, the rule rerun) and the odds-matched
  null (random runners matched to the policy's bets by stack fold x T-6 Win odds band).
- **The late board** (Team-Nave's latest usable board at T-3/T-2): declared per margin and recorded failed, because
  no late-board projection of the final share exists yet (#1135).
- **D16.** At T-6, the stack's log-loss gain minus that of the same stack without each member, JRDB first, in
  `japan-ensemble-c4-v3-loo`.

## Hypothesis

The crowd's final price already holds what the stack says: with `jrdb_v2` and `debut_v1` in, no variant's one-sided
meeting-bootstrap lower bound clears 100 at either margin, no variant beats either null, `stack_c4_v3` returns no
more than `stack_c4_v2` or `jrdb_v2` alone at the same rule, and the leave-one-out deltas of the new members are not
clearly positive (the null, the starting point). A variant whose lower bound clears 100 and that beats both nulls,
with its return not resting on its top few payouts and stable across folds, would show a priced edge the
combination carries; the bets +5% needs say whether the scored sample could show the owner's target at all.

## Variants tried

Every variant is a registry record; the values are in the private records and report.

- **Members stacked** (17): every declared member, `jrdb_v2` and `debut_v1` among them. All four input groups
  (board, form, JRDB, same-day) are in, so the stack is the first not labelled provisional (`provisional: False`
  in the private report).
- **Members missing:** none, so no `stack_c4_v3|missing-<stem>` record.
- **Stack:** one grid point (ridge 1, linear) at T-11 and T-6, exported as `stack_c4_v3-t11` and `stack_c4_v3-t6`.
  Scored folds at both checkpoints: the seven quarters 2025-Q2 to 2026-Q4, the first whose training window holds
  D9's five seasons of member predictions (each fold's span is in the private report); earlier folds only train.
  The T-11 export feeds the `placebo_full` null, which permutes both checkpoints; the rule bets on T-6 only.
- **The rule on T-6:** 3 policies x 2 margins = 6 records in `japan-ensemble-c4-v3`, all scored:
  `stack_c4_v3@T-6|margin0.05`, `stack_c4_v3@T-6|margin0.0`, `stack_c4_v2@T-6|margin0.05`,
  `stack_c4_v2@T-6|margin0.0`, `jrdb_v2@T-6|margin0.05`, `jrdb_v2@T-6|margin0.0`. Each record carries the return
  per ¥100 with its interval, the meetings, the refunds, p against cash, the bets +5% needs, both nulls' p, the
  returns without the top 1 and top 5 payouts and per fold; the stack's own records carry its log-loss gain.
- **The late board:** 2 records, `stack_c4_v3@late|margin0.05` and `stack_c4_v3@late|margin0.0`, failed by design
  (`stack_v3.LATE_REASON`: no late-board projection until #1135).
- **D16:** 17 records in `japan-ensemble-c4-v3-loo` (one per stacked member at T-6, `jrdb_v2` first), all scored.
- **No failed run record:** the run completed; no fold of the stack failed.

## Run

At git `dc84b62` on 2026-12-05, development days only (holdout days refused before the freeze; `LockedHoldout`
never opened):

1. `uv run horsetrack japan stack-v3 run` (under `/usr/bin/time -l`, log `reports/ensemble/stack-v3-run.log` under
   the data directory): exit 0 in about 51 minutes, 3.5 GB peak resident. Spec hash `ff1206931463...` frozen on
   `japan-ensemble-c4-v3`; exported `features/japan/members/stack_c4_v3-t{11,6}.parquet`; 25 records appended; private
   report `reports/ensemble/japan-ensemble-c4-v3-8024ec563a2257a8.md`, which holds every figure: the rule table, cash
   and both nulls, fold stability, the counts of rows and races and the leave-one-out table.
2. The committed summaries `docs/experiments/registry/japan/japan-ensemble-c4-v3.md` and
   `japan-ensemble-c4-v3-loo.md` (by `write_summary`, values withheld).

## Alternatives rejected and why

- **Cutting the frame to the rows with a projected price** (the first implementation, never run on the real
  data): it moved the fold calendar to the first projected price, so the first D9-eligible fold would have come two
  quarters later than v2's; the review's finding (fix round 1) restored every row, as v2's stack keeps them, and the
  run scored the same seven quarters as v2.
- **The ratio rule p / q_proj >= k of #812 and #835:** it ignores the takeout, the boosts and the breakage, so a
  bet it calls value can still lose against the dividend actually paid; p x Ô_final prices the bet as paid.
- **A grid over ridge and quadratic terms:** v2's exported point is the stack the comparators are measured
  against; a grid would add variants without a selection rule that sees only training data.
- **Refitting `stack_c4_v2` on v3's rows as the comparator:** the question is whether v3 adds to the stack
  already exported, so v2 is read as exported, on the runners v3 scores.
- **Scoring the late board on the T-6 projection:** it would price a T-3/T-2 bet at a projection made four minutes
  earlier; the variant stays declared and failed until #1135's late projection exists.
- **A race-day cap:** none under D19 as amended 2026-12-05; the cap applies only to played bets.

## What this rules out

The records hold, per variant, the walk-forward return per ¥100 with its one-sided meeting-bootstrap interval,
whether its lower bound clears 100, p against cash, the bets +5% needs, both nulls' p, the returns without the top
1 and top 5 payouts and per stack fold, and the stack's log-loss gain; per member the leave-one-out delta. Figures
withheld (D21). This is a measurement, not a verdict: nothing is adopted or rejected.

Limits, stated so the rows are not over-read:

- Only the folds whose training window holds five seasons of member predictions are scored (D9), so the rule
  rests on the last quarters of the development window.
- The rule has no selection step: its two margins are fixed in the frozen spec, so `variants_searched` on every
  record is 6, the policies x margins.
- Ô_final rests on the fold nowcast's ln_q_proj; its error against the final share is #1050's and #1091's record,
  not re-measured here.

## Leaderboard rows

None yet. The family's T-6 rule records (options `stack_c4_v3@T-6|margin0.05`, `stack_c4_v3@T-6|margin0.0` and the
comparators' four) are registry records, but `leaderboard_backfill` has no adapter for the `japan-ensemble-c4-*`
families or for this rule's records (see follow-ups). Built on JRA-VAN and JRDB, any such row would be listed by
option id only (D21).

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- A leaderboard adapter for `japan-ensemble-c4-v3`'s rule records (each policy x margin a row, the late-board and
  missing-member records unranked with their reasons).
- The late-board variant once #1135's late projection of the final share exists (a new family; this spec stays
  frozen).
- A live fit of `stack_c4_v3` behind current.json's "ensemble" entry (`ensemble fit-live` on v3's spec), so
  `p_ensemble` and the rule can be shadowed.
