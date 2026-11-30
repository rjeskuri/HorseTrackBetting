# Experiment report: every member restacked, and the plans on the full stack (Japan, #835)

Ticket #835 (epic #790). The C4 offset stack of #812, refitted as `japan-ensemble-c4-v2` on every member with an
out-of-fold export and every #813 gradient-boosting variant, exported as the member `stack_c4_v2`, and #816's plan
grid re-run on it as `japan-plans-v2`. **Nothing is adopted** (D16, D17, D19): every stack grid point, every plan
and every placebo twin is a registry record and a leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The members, the frame and the plans are built on JRA-VAN boards, prices and
dividends. This report says what was run, which members were stacked or found missing and why, and which
registry family holds each result; it gives no value, interval, sign or count of bets from them.

## Owner decisions used

- Epic #790, decisions 2 and 6: one stack of every member and model variant, `provisional` until the four input
  groups (board, form, JRDB, same-day) are in.
- D9 (walk-forward folds of `config/folds.yaml`, the joined training window's five-season minimum), D7 (the
  meeting bootstrap), D10 as amended (the era term), D14 (holdout days refused), D16 (leave one member out), D21.

## Method

- **Pre-registration.** `ensemble.spec_body(ensemble_spec(**ensemble.V2))` is frozen on `japan-ensemble-c4-v2` by
  `horsetrack japan ensemble stack --v2` before any member row is joined to an outcome; `plans_run.family_spec(**V2)`
  on `japan-plans-v2` by `horsetrack japan plans-run freeze --v2` before `run --v2` reads a race.
- **Members declared** (`ensemble.V2_GROUPS`): board `board_flow_v1`, `board_crosspool_v1`, `board_absorption_v1`,
  `draw_v1`; form `form_ae_v1`, `debut_v1`, `layoff_v1`; JRDB `jrdb_v1`; same-day `same_day_v1`; and the eight
  `gbm_<variant>_v1` of #813 (in the board group: their inputs are the board flow and ln q, with the market form).
  Placebo twins are comparators, never members.
- **Missing members.** A declared member with no `<stem>-t<k>` rows in the member files at a checkpoint is missing
  at both checkpoints: the stack runs on the members present, and each missing member is a failed record of
  `japan-ensemble-c4-v2` carrying its reason, named in the private report and in the live fit file.
- **Stack** (unchanged from #812): per checkpoint T-11 and T-6, the frame's rows joined to the members (races where
  every stacked member predicts every runner), the D9-eligible walk-forward folds, the offset C4 meta-model fitted at
  ln_q_final on each fold's training rows and its test rows predicted at ln_q_proj, over ridge {1, 10, 100} x
  quadratic {no, yes}; the first point (ridge 1, linear) is exported as `stack_c4_v2-t<k>`. Rows: Win ¥100 on
  p / q_proj >= k for k in 1.1, 1.25, 1.5, 2, settled at the final dividend with the one-sided meeting bootstrap.
- **D16.** Per checkpoint and stacked member, the first grid point's log-loss gain minus that of the same stack
  without the member, in `japan-ensemble-c4-v2-loo`.
- **Plans.** #816's study unchanged (every `PLAN_GRID` plan at T-11 and T-6 on its fold's nowcast projection and
  ordering fit, the shuffled-p placebo, the cover against upside-only pairing), the model p now `stack_c4_v2-t<k>`.
- **Live.** `horsetrack japan ensemble fit-live --v2` fits the first grid point on every development row and moves
  current.json's "ensemble" entry to it; the fit file keeps the earlier entry as `previous_ensemble` (the rollback
  entry; null here, as v1 was never fitted live). The entry is provisional while the fitted members miss a group.

## Hypothesis

The crowd's final price already holds what every member says, alone and together: the full stack's walk-forward
log-loss gain over the final price is no larger than the best single member's, no Win row's interval excludes the
crowd's own return, and no plan on `stack_c4_v2` returns more than its stake or beats its placebo twin (the null,
the starting point). A stack row or plan whose interval clears the takeout, or a member whose leave-one-out delta
is clearly positive, would show information the crowd underprices that only the combination carries.

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- **Members stacked** (15): `board_flow_v1`, `board_crosspool_v1`, `board_absorption_v1`, `draw_v1`,
  `form_ae_v1`, `layoff_v1`, `same_day_v1` and the eight `gbm_<variant>_v1`. Three of the four input groups
  (board, form, same-day) are in, so the stack and its live fit are provisional.
- **Members missing** (2), each a failed record `stack_c4_v2|missing-<stem>` of `japan-ensemble-c4-v2`:
  - `debut_v1` (form): no rows of `debut_v1-t11` or `debut_v1-t6` in the member files; the family
    `japan-mining-debut-v1` (#827) has not run on the local data, so it has no out-of-fold export.
  - `jrdb_v1` (JRDB): no rows of `jrdb_v1-t11` or `jrdb_v1-t6`; `japan-mining-jrdb-v1` (#823) has its discovery
    and a frozen confirmation spec but no confirmation run, so no export.
- **Stack grid:** ridge {1, 10, 100} x quadratic {no, yes} x T-11, T-6 x k {1.1, 1.25, 1.5, 2}: 48 records in
  `japan-ensemble-c4-v2`, all scored. Scored folds at both checkpoints: the seven quarters 2025-Q2 to 2026-Q4,
  the first whose joined training window (the races every stacked member predicts) meets D9's five seasons;
  earlier folds only train.
- **D16:** 15 members x 2 checkpoints = 30 records in `japan-ensemble-c4-v2-loo`, all scored.
- **Live fit:** one record per checkpoint in `japan-ensemble-c4-v2-live` (fit `ensemble-8a03bb982bc7.json`).
- **Plans:** 66 plans x 2 checkpoints x real and placebo = 264 records in `japan-plans-v2` (263 scored, 1 failed:
  a variant with no bet), plus 2 failed records (one per checkpoint) from a first `run --v2` that stopped before
  reading a race because #797's per-fold ordering fits did not exist yet.

## Run

At git `f907804` on 2026-12-01, development days only (no holdout day read; `LockedHoldout` never opened):

1. `uv run horsetrack japan ensemble stack --v2`: exit 0 in about 6 minutes, 2.4 GB peak resident (the cached
   #811 mining frame, members read a checkpoint at a time); exported
   `features/japan/members/stack_c4_v2-t{11,6}.parquet`; private report
   `reports/ensemble/japan-ensemble-c4-v2-1b7785143dd939c6.md`. Spec hash `630130a24d87...`.
2. `uv run horsetrack japan plans-run freeze --v2` (spec hash `1574d11c6532...`), then `plans-run run --v2`: the
   first run stopped on the missing per-fold ordering fits; after (3) it ran to exit 0 in about 28 minutes,
   1.9 GB peak; private report `reports/plans-run-japan-1574d11c6532-<stamp>.md`. Races without `stack_c4_v2` p
   (before the stack's first scored fold) are counted, not scored.
3. Prerequisite of (2), #797's documented step, never run before on this data:
   `uv run horsetrack japan ordering-fit --folds --oof models/japan/v0/win_calibration_oof-aac501f927b0.parquet`
   (the in-sample Win calibration current.json names): manifest `manifest-ordering_folds-321975c33ec0.json`,
   27 of 28 folds scored, records in `japan-v0-ordering-folds-v1`; current.json untouched.
4. `uv run horsetrack japan ensemble fit-live --v2`: current.json's "ensemble" entry now names
   `ensemble-8a03bb982bc7.json`, the 15 members and `provisional: true`; the fit file's `previous_ensemble` is
   null (no earlier entry) and `missing_members` names debut_v1 and jrdb_v1. A copy of the pointer before the move
   is `current.json.bak-20261201-pre835`. The live shadow loader reads the new entry; no member supplies a live
   fit yet (`member_fits` null), so the feed's `p_ensemble` shows its missing-input status as under v1.
5. The committed summaries `docs/experiments/registry/japan/japan-ensemble-c4-v2{,-loo,-live}.md` and
   `japan-plans-v2.md` (by `write_summary`, values withheld); the private `reports/leaderboard-japan.md`
   regenerated by `uv run horsetrack japan leaderboard`.

## Alternatives rejected and why

- **Refusing the whole stack while a declared member has no export:** it would hold every other member hostage to
  the slowest family; keep-everything records the missing member instead and the stack runs on the rest.
- **Missing at one checkpoint only:** a member exported at one checkpoint would make the T-11 and T-6 stacks hold
  different members and the live entry two member lists; the member is missing at both until it exports both.
- **Filling a missing member's prediction with the crowd's price:** it would hide the absence inside a coefficient
  near zero and change the stack's meaning per race; the join keeps the races every stacked member predicts.
- **Placebo twins as members:** they are comparators of their own families, not inputs.
- **A gradient-boosting variant in the form group:** it reads both families' features; with ln q from the board
  it is counted in the board group, so the label never turns non-provisional on a gbm member alone.

## What this rules out

The records hold, per grid point, checkpoint and k, the walk-forward return per ¥100 with its one-sided meeting-
bootstrap interval and the log-loss gain; per member the leave-one-out delta; per plan its return, interval and
pairing gain; figures withheld. This is a measurement, not a verdict: nothing is adopted or rejected.

Limits, stated so the rows are not over-read:

- The stack covers only the races every stacked member predicts at that checkpoint, so it rests on a smaller set
  of races than any one member.
- The missing members (above) leave the JRDB group out: the stack and the plans on it stay provisional.
- The grid is searched in full; `variants_searched` on every stack row is the grid's size.

## Leaderboard rows

`leaderboard_backfill` reads `japan-plans-v2` as it reads every `japan-plans-*` family: one row per plan variant x
checkpoint (placebo twins as comparators), option `japan-plans-v2/<pool>|cover<n>|k<k>@T-<k>`, selection
`predicted_final@T-11` or `@T-6`, and one descriptive row per cover + upside pairing
(`japan-plans-v2/<variant>/vs-upside-only`), beside v1's family. Built on JRA-VAN, they are listed by option id
only, unranked here (D21), in the private `reports/leaderboard-japan.md`. The public `docs/leaderboard/japan.md`
is not regenerated by this PR.

The stack's own rows (`japan-ensemble-c4-v2`, like v1's family) are registry records but not yet leaderboard rows:
`leaderboard_backfill` has no adapter for the C4 stack families (see follow-ups).

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- A leaderboard adapter for `japan-ensemble-c4-*` Win rows (the stack as a member row, its `-loo` and `-live`
  families and the missing-member records left out).
- Re-run `ensemble stack --v2` and `fit-live --v2` once `debut_v1` (#827's confirmation) and `jrdb_v1` (#823's
  confirmation) export; the frozen spec already names them, and with `jrdb_v1` in the label turns non-provisional.
- Live fits for the members (`member_fits`), so `p_ensemble` can show on the feed.
