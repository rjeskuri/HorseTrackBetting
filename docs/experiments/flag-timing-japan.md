# Experiment report: when does the stack's flag become useful? (Japan, #1134)

Ticket #1134 (epic #1136, "Decide on the latest board a bettor can still act on, not on T-11 and T-6
alone"). Family `japan-flag-timing-v1`, module `research/flag_timing.py`, command
`horsetrack japan flag-timing freeze|run`. **Nothing is adopted** (D16, D17, D19): every variant x k is a
registry record and a leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The boards are Team-Nave's (withheld, `teamnave` in
`WITHHELD_SOURCES`), the stack and its labels are built on JRA-VAN and the stack stacks a JRDB member. This
report says what is run, how it is searched and counted, and which registry family and private file hold
each result; it gives no return, interval, log-loss gain, coefficient, sign or count from them.

**Results: run on the local store on 2026-12-04** (see Variants tried). The spec was frozen by
`horsetrack japan flag-timing freeze` before `run` read a row; every result is in the private registry and the
private report named there.

## Owner decisions used

- The owner's request of 2026-12-04: "start running the analysis on what timestamp our flag becomes
  useful ... our model flag works better when joined with t-x time instead of t-11 PLUS seeing the rate of
  odd change."
- The shared protocol of #1068 to #1073: the frozen incumbent member (#1045's flat
  `stack_c4_v2_flat_r100q0`), flat only (#1065, jump races dropped and counted on every record), the
  decision-time rows with refunds for a runner scratched after the decision (#1067), the ¥30,000 race-day
  cap before settlement (#1066), the meeting bootstrap (D7, one-sided), the 7-day embargo of
  `config/folds.yaml`.
- D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19
  (flat ¥100 Win bets), D21.

## Hypothesis

The v2 stack's flag (r = p / q_k >= k_w) carries more value against the final price at some decision minute
between T-15 and T-1 than at T-11, and the board's rate of change into the k board adds to it. The null, the
starting point: no k beats the takeout, and the rate adds nothing over the flag on the same races. **What would
show it wrong**: by k, the flag's capped return per ¥100 and its out-of-fold winner information at
ln q_final no better than its within-race placebo's, and the rate stage's gain over the flag on the races both
are scored on with an interval that excludes a useful gain; a wide interval is unresolved.

## Method (frozen in `family_spec`)

- **Boards.** The frame blocks `tn_late_t<k>` (#1130), k in 15, 11, 10 .. 1: Team-Nave's Win board stamped
  at or before post - k. A runner is priced at k when `has_` is 1 and its Win odds are positive; q_k is 1/O
  normalised over the race's priced runners. A race without a k board is dropped at k and counted; it is
  never filled from a neighbouring k, nor from stale odds under `has_` 0.
- **Decision time.** The k board is acted on when it is available, at its `avail_utc` (stamp + the JRA-VAN
  lag); no race is dropped for the lag. The coverage table gives per k the decision lead post - avail_utc
  (median, 10th and 90th percentile, seconds), so the owner sees how much of each k is actionable. Boards
  flagged `post_close` are kept as the block keeps them and counted per k.
- **p's source.** The latest export whose checkpoint is at or before post - k: T-11 for 11 >= k >= 7, T-6 for
  k <= 6. The ticket's literal line ("the T-11 export for k >= 11 and the T-6 export otherwise") would put the
  T-6 export, built on the T-6 board and features, into decisions at post - 10 .. post - 7, a look-ahead; it
  is corrected on the frozen spec. k = 15 precedes both exports and takes T-11: its rows are look-ahead.
- **Playability.** k = 1 is too late to place; k = 15 is look-ahead. Both are recorded with
  `playable: false` and their leaderboard rows are descriptive (shown, never ranked) with the reason in the
  note.
- **Terms.** r = p / q_k, rho = ln p - ln q_k, `rate_prev` = (ln q_k - ln q_prev) per minute between the
  stamps (q_prev the race's Win snapshot just before the k board; NaN without one), `rate_window` =
  (ln q_k - ln q_k') / (k' - k), k' the next earlier k (NaN at k = 15 and without a k' board). r_k reads only
  the board of its own k.
- **The stage.** `models.meta`'s conditional logit with the offset at coefficient 1 (ridge 1 on the terms),
  fitted per stack fold on the earlier folds' starters on race days at most the fold's start less the 7-day
  embargo; the first fold has none, and a race with a NaN term has no p.
- **Bets.** Win ¥100 per bet at the final dividend, a runner scratched after the decision refunded, capped at
  the ¥30,000 race day (decided at post - k) before settlement. k_w is each stack fold's walk-forward k over
  1.00 .. 1.30 (`watch_confirm.walk_forward_k`, objective mean, at least 150 earlier bets).

## Variants tried

One run on the local store, 2026-12-04, development folds only (the incumbent member's stack folds; no holdout
day read, `LockedHoldout` never opened), every record licensed (Team-Nave, JRA-VAN, JRDB):

- **`japan-flag-timing-v1`** (spec sha256 `ee8823bae300...`, frozen before the run read a row): 68 records,
  none failed; the records carry git `d51c0e5` (this branch's study commit). Private report
  `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v1-45f7083641e84e20.md`.

Playability at k = 2: the private report's coverage table gives each k's decision lead under the JRA-VAN lag
file; k = 2 is kept playable because the bet placer acts on the live post - 2 board (#1111), read from JRA's own
pages and not through JRA-VAN's history lag, and whether k = 2 is actionable live is the owner's to read in that
table.

The 68 variants, every one a record. Per k of 15, 11, 10 .. 1 (12 minutes, 48 variants):

- `flag@k`: Win on r_k >= k_w. The question itself: the flag on the board of its own minute.
- `flag_placebo@k`: the residual ln p - ln q_src (q_src the race's board at p's source) permuted among the
  race's runners, then the flag's rule. Rules out a k whose return comes from the board, not the model.
- `rate@k`: the stage ln q_k + rho + `rate_prev` + `rate_window` (`rate_prev` alone at k = 15), bet at
  p_stage / q_k >= its own k_w. The stage nests the flag (rho at 1, the rates at 0), so its gain over
  `flag@k` on the races both are scored on is the rate's.
- `rate_placebo@k`: the rate terms permuted together within race, then the rate stage. Rules out a gain that
  comes from refitting rho rather than from the rate.

Per k2 of 10 .. 1 (20 variants):

- `confirm@11->k2`: flag@11's watched runners, bet at k2 when ln q_k2 - ln q_11 > 0.02 (#1045's c). The
  owner's "joined with t-x time": the T-11 flag confirmed by the money at a later minute.
- `confirm_placebo@11->k2`: the move permuted within race, then the confirmation's rule.

Each flag and rate record also carries its stage's out-of-fold winner information at ln q_final (the terms
rho, or rho and the rates, over the final price), so the value of the flag by k is measured beside its return.
Each record carries the payout concentration (the top five payouts' share of the payout). The pairings, one
meeting bootstrap each on the races both are scored on: `rate@k` against `flag@k`, and every real variant
against its placebo.

## Alternatives rejected and why

- The ticket's literal p source: a look-ahead at post - 10 .. post - 7 (above).
- Filling a missing board from a neighbouring k: it scores a race on a board the bettor never saw at k.
- Dropping races whose board is available after post - k: the decision is taken when the board is
  available; the lead is reported instead, so the owner judges what is actionable.
- A rate rule without a stage (e.g. the flag kept only on a positive rate): the stage nests the flag and
  learns the rate's sign and size out of fold, so its gain over the flag is the rate's contribution.
- JRA-VAN's history boards: they stop at about T-6; Team-Nave's carry every minute to T-1.

## What this rules out

Withheld (D21): the returns, the winner information, the intervals, the payout concentration and the pairings
are in the private report and the registry records named above. The verdict per k is read there against the
frozen rule (Hypothesis, "What would show it wrong"); this public report gives none. Nothing is adopted or
rejected (D19): every variant is a ranked row (or a descriptive one at k = 1 and k = 15). Under that rule, a k
whose flag beats neither its placebo nor the takeout, with a narrow interval, rules that minute out as a decision
time for the flag; a wide interval rules nothing out.

## Leaderboard rows

`leaderboard_backfill` reads every record as the Win row `japan-flag-timing-v1/<variant>` (68 rows, the
non-playable `@1`, `@15` and `@11->1` rows descriptive) and every pairing as a descriptive row
`japan-flag-timing-v1/<variant>/vs:<against>`. On the run's records that is 114 rows (68 variant rows and 46
pairing rows; the non-playable variant rows and every pairing row descriptive with the reason in the note).
All are licensed (Team-Nave, JRA-VAN, JRDB): listed by option id only, no rank or figure here (D21).

## Follow-ups filed

None yet; any follow-up is filed `status:proposed` under epic #1136 after the run.

## v2 (protocol 2, owner scope 2026-12-05)

Family `japan-flag-timing-v2`, module `research/flag_timing_v2.py`, command
`horsetrack japan flag-timing freeze --v2|run --v2`. v1 above stays as frozen and run: its 68 records keep their
rows, and it is not re-run. **Every figure is withheld (D21)**, as for v1: the boards are Team-Nave's, the stack
and its labels JRA-VAN's, and the stack stacks a JRDB member.

**Results: run on the local store on 2026-12-05** (see "Run on the local store" below). The spec was frozen by
`freeze --v2` before `run --v2` read a row; the results are in the private registry and the private report named
there.

### Owner decisions used

- The owner's scope of 2026-12-05 on #1134: the evaluation protocol v2 (#1141, #1147, #1148, #1162); the
  playable boards are T-6, T-3 and T-2, each by its actual stamp offset and age, counted only when it is out
  before the placer's cutoff; the curve T-15, T-11 .. T-1 is descriptive; a fixed rule at the owner's margin, no
  threshold searched; one pooled rate-of-change stage with its placebo; the update, timed and dynamic variants;
  both nulls; history can only kill a lead, a lead goes to forward shadow confirmation.
- D19 as amended 2026-12-05: Win at betting.yaml's flat stake (¥1,000), no race-day cap on a research record.
- D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D21.

### Hypothesis

The v2 stack's flag, p / q_k >= (1 + margin) / win_payout_rate (margin 0.05, Win paying 80%: p x O_final_hat
>= 1.05 with O_final_hat = 0.8 / q_k, the random walk), beats the takeout on a board a bettor can still act on
(T-6, T-3, T-2, or the latest board out by the cutoff D = post - placer_close_s - placer_margin_s), and the
board's rate of change adds to it. The null, the starting point: no playable board beats cash or either null,
and the rate stage's gain over the flag and over its placebo on the same races is nil. **What would show it
wrong**: a playable flag whose return per ¥100 is not above 100, or whose p against cash, placebo_full p or
odds-matched p is not below 1 - level; a stage no better than its placebo in winner information and return.

### Method (frozen in `flag_timing_v2.family_spec`)

- **Boards and clocks.** The `tn_late_t<k>` blocks, each with its stamp and its availability (stamp +
  Team-Nave's calibrated lag, `teamnave.parity.load_lag()`, nominal and adverse). A playable k board counts
  only when win_avail_utc + placer_margin_s is before post - placer_close_s (即PAT's close); otherwise the race
  is dropped at k and counted, never filled. The coverage per k gives the races with a board, without one and
  not out in time.
- **p's source.** As v1: the latest export at or before post - k (T-11 for k >= 7 and the look-ahead k = 15,
  T-6 for k <= 6 and at D).
- **Motion.** A race's distinct Win boards are the stamps its blocks name; velocity is the ln-share change per
  minute from the previous distinct board, acceleration the change of velocity over the span back to the second
  previous one. NaN without them; never interpolated, never a zero move between two polls of one stamp.
- **The stage.** One conditional logit pooled over the playable boards, the offset ln q_k at coefficient 1,
  the terms rho, velocity, acceleration and rho x age_s, each race x board a choice set, fitted per stack fold
  on the earlier folds' starters on days at or before the fold's train_end (protocol 2's embargo). Its placebo
  permutes velocity and acceleration within each race x board.
- **Bets and scoring.** Win at the flat stake, a runner scratched after the decision refunded, uncapped;
  one-sided meeting-bootstrap bounds, p against cash and the bets a +5% edge needs, both nulls (the residual
  permuted within race with every fit and pick rerun, and the odds-matched draw on the decision board's Win
  odds) over the frozen seeds, winner information at ln q_final with its interval, the return without the top
  1 and top 5 payouts, the bets by year, stack fold and stamp offset.
- **Universe.** Development flat races with the incumbent's rows at T-11 and T-6 from Team-Nave's first day;
  holdout days and the vendor's documented gap races dropped before anything is scored and counted.

### Variants tried

26 variants, every one a record:

- `flag@k` for k in 15, 11, 10 .. 1 (12): the rule on the k board; T-6, T-3 and T-2 playable, the other nine
  descriptive with the reason in `not_playable` (T-1 too late to place, T-15 a look-ahead, the rest outside the
  playable boards).
- `stage@k` and `stage_placebo@k` for k in 6, 3, 2 (6): the rule on the pooled stage's out-of-fold p.
- `update@6->3`, `update@6->2`, `update@3->2` (3): the earlier board's watch kept fixed, bet when still flagged
  on the later board.
- `timed@D:nominal`, `timed@D:adverse` (2): the rule on the latest board out by D under each lag, reported by
  its actual stamp offset and age.
- `dynamic@D:nominal`, `dynamic@D:adverse` (2): the stage re-scored on that board.
- `watch_confirm@11->6` (1): #1045's watch-and-confirm, a comparator only.

Pairings on the races both are scored on: each update against its watch's flag, each stage against its placebo
and against the flag at its k, each dynamic against its timed variant. Every figure is in the private report.

### Alternatives rejected and why

- Searching the threshold per fold (v1's k_w): the owner fixed the margin; a searched threshold spends the
  history the nulls and the forward shadow days need.
- Projecting O_final from the displayed odds: they carry breakage; the random walk from q_k is the frozen
  projection until #1135's pooled late forecast replaces it in a later family.
- Age as a stage term on its own: constant within a race x board, it cancels in the conditional logit; it
  enters through rho x age_s.
- A capped figure: the research records are uncapped under D19 as amended; the day cap binds played bets only.

### What this rules out

Withheld (D21): read in the private report named below against the frozen rule. A playable
rule clearing cash and both nulls is labelled a lead for forward shadow confirmation and is not adopted; any
other playable rule is killed by history, its reasons named. History cannot confirm a lead.

### Leaderboard rows

`leaderboard_backfill` reads every v2 record as the Win row `japan-flag-timing-v2/<variant>` (26 rows: the nine
non-playable flag rows descriptive with the reason in the note; the stage placebos and the comparator with
kind `comparator`) and every pairing with a gain as a descriptive row
`japan-flag-timing-v2/<variant>/vs:<against>` (at most 11).
v1's rows are read as before. All are licensed: listed by option id only, no rank or figure here (D21).

### Follow-ups filed

None yet; any follow-up is filed `status:proposed` under epic #1136 after the run.

### Run on the local store (2026-12-05)

- **Spec and records.** `japan-flag-timing-v2`, spec sha256 `1471c6f7c669...`, frozen by `freeze --v2` before
  `run --v2` read a row. 26 records, none failed, each carrying git `b2e8f02`. The Team-Nave blocks were read
  under rule 2: every `tn_late_t<k>` build record for k in 15, 11 .. 1 and the years 2020 to 2026 (84) lists
  `reports/teamnave-board-lag.json` at its current sha256.
- **Coverage.** Withheld (D21): the scored races, race days and meetings, the races dropped before scoring
  (vendor gaps, jump races, races without both exports), the boards missing or not out in time per k and the
  races the timed and dynamic variants decide on are in the private report's Counts and Coverage sections.
  Holdout: the master frame carries no holdout day and the run drops any it finds; `LockedHoldout` was never
  opened.
- **Scope of the universe.** The incumbent's exports on disk (`stack_c4_v2_flat_r100q0-t11` and `-t6`,
  rewritten on 2026-12-05 by #1148's protocol-2 rerun) hold only `debut_v1` races: the v2 stack drops any race
  a present member lacks (`absent='drop'`), and `debut_v1`, a DEBUT and MAIDEN member, has been present since
  2026-12-04. This run's universe is therefore the debut and maiden flat races of the stack folds, a narrow
  subset of the flat races v1's run scored (the counts are in the private reports).
- **Private report.** `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v2-decf91c80d6f5649.md`
  (coverage by k, the timed boards, every variant with both nulls, the return by stamp offset and age band,
  the pairings, stability, the history labels).
- **Leaderboard.** The private leaderboard (`horsetrack japan leaderboard`) holds 37 v2 rows: 26 variant rows and
  11 pairing rows. Which are ranked, listed unranked or descriptive, and why, is in the private leaderboard.
- Every figure is withheld (D21): every record names the licensed sources Team-Nave, JRA-VAN and JRDB.

### Re-run on the full flat universe: `japan-flag-timing-v2-flat` (2026-12-05)

- **Why.** The first v2 run above was scored on a narrowed universe: the debut and maiden flat races only (the
  incumbent's exports held no other race at both checkpoints), not every flat race of v1's run. #1148's
  protocol-2 rerun had rewritten `stack_c4_v2_flat_r100q0` on v2's members including `debut_v1`, a DEBUT and
  MAIDEN member present since 2026-12-04, and the v2 stack drops every race a present member lacks
  (`absent='drop'`). The owner decided on 2026-12-05 that JRDB and debut join the stack in #1160, so the
  incumbent this ticket means is v2's members without `debut_v1`. The shared exports' problem is filed as #1180;
  those files belong to #1148's records and are left as they are. The first v2 run stays on the record, as an
  exploratory read.
- **Incumbent.** `stack_c4_v2_nodebut_flat_r100q0` at T-11 and T-6, its own member under
  `$HORSETRACK_DATA_DIR/features/japan/members/`, written by `horsetrack japan flag-timing export-incumbent`
  (`flag_timing_v2.export_incumbent`, never over an existing file). It is #1045's flat grid point (ridge 100, no
  quadratic, flat only), refitted out of fold through `watch_confirm`'s `_prepare` and `_points` on v2's members
  less `debut_v1`. `jrdb_v1` has no export and is left out as missing, so 15 members are stacked. Its coverage
  at each checkpoint is withheld (D21) and is read from its files; the races the run scores are in the private
  report. No holdout day is read, and the mining frame's jump races are left out. Its stack folds' train_ends
  are those of #1148's protocol-2 folds.
- **Spec and records.** `japan-flag-timing-v2-flat`, spec sha256 `0d33b7088b3e...`. It was frozen by
  `freeze --v2 --family-id japan-flag-timing-v2-flat` after the export and before
  `run --v2 --family-id japan-flag-timing-v2-flat` read a row. The design is v2's, unchanged: the same 26 variants,
  rule, margin, stage, nulls and thresholds. Only the incumbent differs. The frozen body names the incumbent and
  how it was exported (members, the excluded member and why, the point), and names the first v2 run as an
  exploratory read seen before this freeze. 26 records, none failed, each carrying git `62551fe`. This family is
  superseded by `japan-flag-timing-v2-flat2` (below), because its frozen body named a count withheld under D21;
  its records stay in the private registry and its preset is removed from the code.
- **Coverage.** Withheld (D21), as for the first v2 run: the counts are in the private report's Counts and
  Coverage sections. Holdout days are dropped before anything is scored, and `LockedHoldout` was never opened.
- **Private report.** `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v2-flat-00127a1eeae54cb9.md`
  (the same sections as v2's report).
- **Leaderboard.** The private leaderboard was rebuilt after a backup. It holds 37 rows of this family: 26 variant
  rows and 11 pairing rows; which are ranked, listed unranked or descriptive is in the private leaderboard. The
  public leaderboard and the registry summary are not regenerated here.
- **Stated limitation: the dynamic variant's stage extrapolates in age.** The pooled stage is fitted on the
  playable blocks' boards (T-6, T-3 and T-2), so it learns its rho x age_s term only over those boards' ages. At D
  the dynamic variant applies the stage to the latest board out by D, whose age_s is larger than the ages the stage
  was fitted on. The rho x age_s term is then used outside the range it was fitted over, so the dynamic rows
  measure an extrapolated stage, not the stage on boards like the ones it learnt from. A later family should fit
  the stage on boards with the ages it is applied to, or bound age_s; this one keeps the frozen design.
- Every figure is withheld (D21): every record names the licensed sources Team-Nave, JRA-VAN and JRDB.

### `japan-flag-timing-v2-flat2`, superseding `japan-flag-timing-v2-flat` (2026-12-05)

- **Why.** `japan-flag-timing-v2-flat`'s frozen body named, in its exploratory read of the first v2 run, a race
  count withheld under D21 (`docs/specs/teamnave.md`: no Team-Nave value or count in the repository). A frozen
  body cannot change, so that family is superseded and its preset removed from the code; its records stay in the
  private registry and its leaderboard rows stay. This report's coverage lines above now point to the private
  reports instead of giving counts.
- **Design.** `japan-flag-timing-v2-flat2` is the same design on the same incumbent
  (`stack_c4_v2_nodebut_flat_r100q0`, not re-exported): the same 26 variants, rule, margin, stage, nulls and
  thresholds. Its frozen body differs only in its id and its exploratory reads, which name the first v2 run
  without a count and `japan-flag-timing-v2-flat` as seen before this freeze. `japan-flag-timing-v2`'s body is
  unchanged (spec sha256 `1471c6f7c669...`).
- **Spec and records.** Spec sha256 `5b708e507688...`, frozen by
  `freeze --v2 --family-id japan-flag-timing-v2-flat2` before `run --v2 --family-id japan-flag-timing-v2-flat2`
  read a row. 26 records, none failed, each carrying git `dfaa1fd`: the run used the working tree with the
  preset change from this report's commit applied but not yet committed (the frozen spec hash pins the body).
  Holdout days are dropped before anything is scored, and `LockedHoldout` was never opened.
- **Private report.** `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v2-flat2-e980cc1bb4c7bbe2.md`.
- **Leaderboard.** The private leaderboard was rebuilt after a backup. It holds 37 rows of this family: 26 variant
  rows and 11 pairing rows. The public leaderboard and the registry summary are not regenerated here.
- Every figure is withheld (D21): every record names the licensed sources Team-Nave, JRA-VAN and JRDB.
