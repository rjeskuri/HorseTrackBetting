# Experiment report: the co-placer (E15) refinement family (Japan, #1028)

Ticket #1028 (epic #1022, strand 2). E15, Place on the Win ranks 2 and 3 behind a favourite at or under 1.5
(#83's step 2; #713 and #798's rule `e15:PLACE:ranks2-3:fav-le1.5`), is the option closest to break-even at
decision time on three board sources. This family moves it along three axes, the favourite threshold, the ranks
bought and a stack filter, on #798's predicted final board at T-11 and T-6 (`japan-coplacer-refine-v1`) and, with
no stack filter, on JRDB's 10am board (`japan-coplacer-refine-10am-v1`). **Nothing is adopted** (D16, D17, D19):
every variant, pairing and placebo is a registry record and a leaderboard row; no holdout is opened and no stake
follows.

**Every figure is withheld (D21).** The boards, the stack's members and the dividends are built on JRA-VAN, the
10am board on JRDB. This report says what was run, how it was searched and counted, and which registry family and
private files hold each result; it gives no return, interval, gain, share, sign or count of races or bets.

## Owner decisions used

- The owner's request of 2026-11-30 ("follow up on the co-placer to see how we can nudge that edge a little
  farther") and the epic's binding answers of 2026-11-30: the co-placer is refined first, then used as a hedge
  (#1029, #1030); the family runs on the stack the live pointer names when it freezes, a later stack is a new
  family.
- D7 (the meeting bootstrap, one-sided), D9 and #798's walk-forward folds, D10 as amended (the full-era nowcast),
  D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 (flat
  stakes, ¥100 per ticket here), D21.

## Method

- **Pre-registration.** `horsetrack japan coplacer-refine freeze` freezes `coplacer_refine.family_spec(<stack>)` on
  `japan-coplacer-refine-v1` and `family_spec_10am()` on `japan-coplacer-refine-10am-v1` before either run reads a
  race. `<stack>` is the member of the live fit current.json's "ensemble" entry names at freeze (`stack_c4_v2`,
  #835's v2 stack); the spec names it and a run reads only `stack_c4_v2-t<k>` at T-k, wherever the pointer has
  moved since. Both runs refuse (`FamilyNotFrozen`) unless their family is frozen with exactly that spec. The grid
  is the pre-registration, in the spec.
- **The grid.** fav_max in {1.3, 1.4, 1.5, 1.6, 1.8, 2.0} x ranks in {(2, 3), (2, 3, 4), (2), (3)} x k in {none,
  1.0, 1.1, 1.25}: 96 variants; plain E15 is (1.5, (2, 3), none). `pick` ranks the Win board by ascending price,
  ties to the lower horse number, fires when the favourite is at or under fav_max and every rank of the spec is
  priced, and buys one Place ticket per rank. With k a runner stays only when its model Place chance is at least k
  x the crowd's. Plain E15 picks exactly what #798's rule picks (the test compares both on 300 boards with ties
  and unpriced numbers, and race by race in the run).
- **The main family (T-11, T-6).** #798's races (`predicted_final_inputs.race_inputs` over its day files from the
  first nowcast fold's test start, under the board-lag file), each board projected by its own fold's full-era
  nowcast (`predicted_final.project_board`). The crowd's Place chances are `plans.crowd_chances` on the
  projection (#797's per-fold ordering fit on the projected Win q, the places for the field at the start of
  sales); the model's are `plans.model_chances` of the stack's out-of-fold p with the same ordering fit. A
  variant without k reads neither, so it bets every race #798's E15 rule bets; a variant with k and its placebo
  read only the races whose fold has an ordering fit and where the stack has p (elsewhere they make no bet).
- **Settlement.** ¥100 per Place ticket at the race's final Place dividends as #713 settles them
  (`spread_scan._settle`: the paying row's dividend, the stake back on a refund row, else nothing); a race
  without a Place dividend row is no bet. The 10am family settles as #84 does (`jrdb_board.settle_place`: the
  store's Place dividend, the stake back on a refund row or a runner the store marks scratched), since the store
  it reads carries no Place refund rows.
- **Pairing.** Each real variant but plain E15 is paired with plain E15 at the same checkpoint on the races plain
  E15 bet (for a variant with k, those where its filter was read, as #716 pairs on the races its member covers):
  the variant's return per ¥100 on its bets there less plain E15's over all of them, one meeting bootstrap for
  both sides (`member_filter.paired_gain`), none when the variant staked nothing there.
- **Placebo.** Each variant with k has a twin with the stack's p permuted among the T-k runners of each race
  (`plans_run._shuffled`, seeded by the race and k): the filter's work beyond a p that knows nothing. A variant
  without k reads no p and has no twin.
- **The 10am family.** The 24 variants without k, selected on JRDB's 10am Win board (`studies.jrdb_board
  .board_10am`, #84's reader, unchanged) at each race's decision time (post minus D2's primary 2 minutes), the
  board released at 10:00 Tokyo plus the latest of #84's release lags (10 minutes; one lag, not a grid). The
  reader holds only the key columns and the two 10am figures; SED's final columns and the runners' final Win odds
  are never read (they are not even loaded by `read_10am`), and the test rewrites or removes them without moving
  a ticket.
- **Bet ledgers.** Every ticket of every variant and twin in #1023's columns, privately at
  `$HORSETRACK_DATA_DIR/reports/ledgers/<family>-<spec_hash[:12]>.parquet`, for the race-type search (#1031,
  #1032) and the hedges (#1029, #1030).

## Hypothesis

The crowd's price already holds what E15's refinements read: no threshold, rank set or stack filter returns more
than its stake at the final Place dividends, none beats plain E15 on the races plain E15 bets, and the stack filter
does no better than the same filter on a shuffled p (the null, the starting point). A variant whose paired gain over
plain E15 has its one-sided lower bound above 0, while its placebo twin's return does not separate from the real
variant's, would show a refinement that moves E15's edge; a variant whose own interval clears 100 would show one
that clears the takeout. The 10am family asks the same of the threshold and ranks on a board known at the decision
time without a nowcast.

## Variants tried

`japan-coplacer-refine-v1`: 96 variants x 2 checkpoints = 192 real records, plus 72 filtered variants x 2
checkpoints = 144 placebo twins: 336 records; 190 of the real records carry a pairing with plain E15.
`japan-coplacer-refine-10am-v1`: 24 records, 23 with a pairing. A variant with no bet is a failed record and an
unmeasured row (which ones: withheld, D21). The values are in the private records, reports and ledgers.

## Run

At git `8c22006` on 2026-12-01, development days only (no holdout day read; `LockedHoldout` never opened):

1. `uv run horsetrack japan coplacer-refine freeze`: `japan-coplacer-refine-v1` on `stack_c4_v2` (the live fit
   `ensemble-8a03bb982bc7.json` of `japan-ensemble-c4-v2`), spec hash `0f5330834501...`, and
   `japan-coplacer-refine-10am-v1`, spec hash `ea7ea25549d8...`, before either run read a race.
2. `uv run horsetrack japan coplacer-refine run`: exit 0 in about 19 minutes, 1.4 GB peak resident, over #798's
   746 day files (no holdout day among them), the full-era fold nowcasts, #797's ordering folds manifest
   `321975c33ec0` (its 2020-Q1 fold has no fit, so no filter is read in that quarter) and the `stack_c4_v2`
   export (its out-of-fold folds 2025-Q2 to 2026-Q4, every row numbered from the store's runners). 336 records.
   Plain E15's rows at T-11 and T-6 match #798's `e15:PLACE:ranks2-3:fav-le1.5` rows in the registry exactly
   (races, tickets and return; compared there, not shown here). Private outputs under `$HORSETRACK_DATA_DIR`:
   the report `reports/coplacer-refine/japan-coplacer-refine-v1-0f5330834501-20261201T032545690831Z.md` and the
   ledger `reports/ledgers/japan-coplacer-refine-v1-0f5330834501.parquet`.
3. `uv run horsetrack japan coplacer-refine run-10am`: exit 0 in about 1.5 minutes, 1.4 GB peak resident, on the
   store's development races of the price era (`read_10am`: no final price column loaded). 24 records. Private
   outputs: the report
   `reports/coplacer-refine-10am/japan-coplacer-refine-10am-v1-ea7ea25549d8-20261201T034057972510Z.md` and the
   ledger `reports/ledgers/japan-coplacer-refine-10am-v1-ea7ea25549d8.parquet`.
4. Checked after the runs: `leaderboard_backfill.legacy_rows` gives the main family 336 rows and 190
   descriptive pairing rows and the 10am family 24 and 23, all withheld; each ledger has #1023's columns and its
   tickets sum to each row's return. The committed summaries
   `docs/experiments/registry/japan/japan-coplacer-refine-v1.md` and `-10am-v1.md` are written by
   `write_summary` (`studies.ability.write_committed_summary` restricted to the two families), every run
   withheld. The private leaderboard is regenerated by `horsetrack japan leaderboard` at the end of the epic's
   run order, not here.

## Alternatives rejected and why

- **Scoring every variant only on the races the stack covers:** the v2 stack exports p for its D9-eligible folds
  alone, so the threshold and rank refinements, which need no p, would lose most of #798's races and plain E15
  would stop being #798's E15. The filtered variants are paired on the races their filter could read instead.
- **A lag grid for the 10am board (#84's two lags):** the family asks about the rule, not the release time; the
  latest of #84's lags is the conservative one (a board counted only once released under either assumption).
- **The stack's Win ratio p / q as the filter (#716's member filter):** E15 buys Place, so the filter compares
  Place chances through the fold's ordering fit, as #815's plans do.
- **Adding race-type cuts here:** the race-type search (#1031, #1032) scores every variant by race type from the
  ledger; no segment is cut in this family.
- **A walk-forward choice of fav_max, ranks or k:** each grid point is its own row, ranked with its variants
  searched; a chosen point would be a second search on the same rows.

## What this rules out

The records hold, per variant and checkpoint, the return per ¥100 at the final Place dividends with its one-sided
meeting-bootstrap interval, the paired gain over plain E15 with its interval and, for each filtered variant, its
placebo twin's return. Figures withheld. This is a measurement, not a verdict: nothing is adopted or rejected, and
a weak variant ranks low.

Limits, stated so the rows are not over-read:

- The stack filter is read only on the v2 stack's out-of-fold folds and only on the races every stacked member
  predicts, so the filtered variants rest on a short window; their pairing compares them with plain E15 on the
  same races, not with plain E15's row.
- The 96 variants are searched in full and counted; the leaderboard's shrinkage within the Place pool reads every
  row with its variants searched.
- The 10am board is a proxy for the board at t (#84): JRDB's record of the 10:00 board, released at an assumed
  time, settled from a store without Place refund rows (scratched runners refunded from the runners table).

## Leaderboard rows

`leaderboard_backfill` reads every `japan-coplacer-refine-*` record as one Place row, option
`<family>/<variant>`, kind `rule` (`comparator` for a placebo twin), selection `predicted_final@T-11` or `@T-6`
(the 10am family's `decision_time`), n in races, and each pairing as one descriptive row
`<family>/<variant>/vs-plain-e15` (a difference, never ranked). The variants:

- `japan-coplacer-refine-v1/fav<x>|ranks<r>|k<k|->@T-<11|6>` and `japan-coplacer-refine-v1/placebo:fav<x>|ranks<r>|k<k>@T-<11|6>`;
- `japan-coplacer-refine-10am-v1/fav<x>|ranks<r>|k-@10am`.

Built on JRA-VAN and JRDB, they are listed by option id only, unranked here (D21), in the private
`reports/leaderboard-japan.md`. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- The same-race hedge (#1029) and the day-level hedge (#1030) take their E15 cover from this family's rows and
  ledger.
- The race-type search (#1031, #1032) scores every variant of both families by race type from the ledgers.
- A rerun on stack v3 (#1027) once it is the live pointer's stack, as `japan-coplacer-refine-v2`.
