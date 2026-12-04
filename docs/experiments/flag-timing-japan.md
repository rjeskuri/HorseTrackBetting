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
pairing rows; 58 ranked, 56 descriptive with the reason in the note). All are licensed (Team-Nave, JRA-VAN,
JRDB): listed by option id only, no rank or figure here (D21).

## Follow-ups filed

None yet; any follow-up is filed `status:proposed` under epic #1136 after the run.
