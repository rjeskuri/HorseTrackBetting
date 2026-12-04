# Experiment report: the stack's Win watch list, k walk-forward and a T-6 money confirmation (Japan, #1045)

Ticket #1045 (epic #1022). The v2 stack's Win rule (`japan-ensemble-c4-v2`, member `stack_c4_v2`), re-fitted out
of fold at every (ridge, quadratic) point of its grid, scored over a pre-registered k curve, with k chosen
walk-forward, with a rank threshold, and as a watch list: runners flagged at T-11 and bet at T-6 only when the
crowd's money confirms them. Family `japan-watch-confirm-v1`. **Nothing is adopted** (D16, D17, D19): every rule,
comparator and placebo is a registry record and a leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The stack, its members, the boards and the dividends are built on JRA-VAN. This
report says what was run, how it was searched and counted, and which registry family and private files hold each
result; it gives no return, interval, gain, share, correlation, sign or count of bets from them.

## Owner decisions used

- The owner's request of 2026-12-01 on the v2 stack's Win rule at T-11 (ridge 100, no quadratic, k 1.1): find the
  k rather than fix it, and use the flags as a watch list that the money confirms or not by T-6; and why the same
  rule is weaker at T-6 than at T-11.
- D7 (the meeting bootstrap, 95%, one-sided), D9 (walk-forward folds of `config/folds.yaml`, the joined training
  window's five seasons), D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank,
  not adopt), D19 (flat stakes, ¥100 per bet here), D21.

## Method

- **Pre-registration.** `watch_confirm.family_spec(watch_spec())` is frozen on `japan-watch-confirm-v1` by
  `horsetrack japan watch-confirm freeze` before `run` reads a member row or an outcome; `run` refuses
  (`FamilyNotFrozen`) unless the family is frozen with exactly that spec. The spec names the stack family and its
  spec hash, the grid points, every rule grid, the bootstrap and the exploratory reads below.
- **The exploratory read (2026-12-01, before the freeze).** A session reproduced the v2 stack's out-of-fold p at
  ridge 1, 10 and 100 (no quadratic) at T-11 and T-6, read the Win rule at k = 1.00 to 1.30 by 0.01, picked k
  walk-forward by quarter and split the T-11 flags by the crowd's move to T-6; development folds only, no
  holdout, no record. The directions it saw are in the ticket. Its cells are on the frozen spec as
  `exploratory_reads` and counted generously as searched variants: 186 (the k curve) + 6 (walk-forward k) + 186
  (the flags split by the sign of the move at every ridge and k) + 2 (every runner split) = 380. Every leaderboard
  row of the family carries the family's size plus these 380 as its variants searched.
- **The grid of stacks.** `oof_grid` refits the stack at every (ridge, quadratic) point of `ensemble.V2`'s grid
  (ridge {1, 10, 100} x quadratic {no, yes}) through `ensemble._levels` and `ensemble._oof`: the members present
  (as the stack itself), the D9-eligible folds, the offset C4 meta-model fitted at ln_q_final on each fold's
  training rows and its test rows predicted at ln_q_proj. Each point is written privately as a member
  `stack_c4_v2_r<ridge>q<0|1>-t<k>`; `stack_c4_v2` itself is untouched. The first point (ridge 1, linear)
  reproduces `stack_c4_v2`'s p exactly at both checkpoints, on the same rows, folds and training ends.
- **Rules.** Every bet is Win ¥100 settled at the final win dividend; the ratio is p / exp(ln_q_proj) and the move
  m = ln_q_proj(T-6) - ln_q_proj(T-11).
  - (a) `fixed_k`: every runner at ratio >= k, k = 1.00 to 1.30 by 0.01, per point and checkpoint (the curve).
  - (b) `walk_forward_mean` and `walk_forward_lower`: per stack fold, the k of the curve with the best return per
    ¥100 (or the best one-sided meeting-bootstrap lower bound) over the earlier folds' bets, among the ks with at
    least 150 bets there; no bet in a fold without one (the first fold always). The picks are on each record.
  - (c) `rank`: each race's top ratio only, when it reaches its own walk-forward k (each objective).
  - (d) `watch_confirm`: watched at T-11 at ratio >= k_w (k_w in {1.04, 1.06, 1.08, 1.10} or the T-11
    walk-forward k), decided at T-6 by m > c (c in {0, 0.02, 0.05}), by "still flagged" (T-6 ratio >= k_w), or by
    both: seven confirmations per k_w. Each is paired with watch-only (the same k_w, no confirmation) on the races
    the watch bet, one meeting bootstrap for both sides (`member_filter.paired_gain`).
  - (e) comparators: `crowd_move` (m > c on every runner, no model: the interaction test), `placebo` (p shuffled
    within each race at T-11, then every (d) variant, its walk-forward k_w picked on the shuffled p) and
    `t6_flags` (T-6 ratio >= k_w alone, no T-11 watch).
  - The confirmation reads only the boards at T-11 and T-6; the final odds and later boards are never read by a
    rule, only the dividends that settle it.
- **Why T-6 is not better** (descriptive, never ranked, in the private report): per point and fixed k_w, the share
  of the T-11 flags, of the T-6 flags and of every runner whose projected share fell; the T-6 flags by the sign
  of the move; the correlation of the T-11 and T-6 ratios.
- **Bet ledger.** Every bet of every variant in #1023's columns (family_id, option_id, race_id, race_date,
  meeting_id, checkpoint, pool, combination, stake, paid, placebo; yen), privately at
  `$HORSETRACK_DATA_DIR/reports/ledgers/japan-watch-confirm-v1-<spec_hash[:12]>.parquet`, for #1031 and #1032 to
  score these rules by race type.

## Hypothesis

The crowd's projected price already holds what the stack says: no k on the curve, walk-forward or by rank returns
more than its stake at the final dividend; a T-11 flag the money backs by T-6 returns no more than the flag alone
on the same races; and the crowd's move alone, a shuffled p with the same confirmation, and the T-6 flags alone do
as well (the null, the starting point). A watch-and-confirm variant whose paired gain over watch-only has its
one-sided lower bound above 0 while the crowd-move and placebo comparators do not would show an interaction
between the model's flag and the late money; a walk-forward k whose interval clears the takeout would show a k
that can be chosen before the race rather than read off the curve.

## Variants tried

Every variant is a registry record of `japan-watch-confirm-v1` (873 records, all scored, none failed); the values
are in the private records, report and ledger. Per grid point (6 points: ridge {1, 10, 100} x quadratic {no, yes}):

- (a) the k curve: 31 k x 2 checkpoints = 62 variants (372 in all);
- (b) walk-forward k: 2 objectives x 2 checkpoints = 4 (24 in all);
- (c) rank threshold: 2 objectives x 2 checkpoints = 4 (24 in all);
- (d) watch and confirm: 5 k_w (four fixed, one walk-forward) x 7 confirmations = 35 (210 in all), each with its
  paired gain over watch-only;
- (e) the placebo twin of every (d) variant: 35 (210 in all); T-6 flags alone: 5 (30 in all); and the crowd move at
  3 c, independent of the point: 3.

873 variants run, plus the 380 exploratory variants on the frozen spec: 1,253 searched, the variants searched of
every row. A variant with no bet at all is an unmeasured row (which ones: withheld, D21). Members stacked
(15) and missing (2: `debut_v1` and `jrdb_v1`, no out-of-fold export) are #835's.

## Run

At git `d1c54de` on 2026-12-01, development days only (no holdout day in the stack's frame, none read;
`LockedHoldout` never opened):

1. `uv run horsetrack japan watch-confirm freeze`: spec hash `9c63938def5e...`, before any member row or outcome
   was read.
2. `uv run horsetrack japan watch-confirm run`: exit 0 in about 37 minutes (most of it the 873 registry appends),
   1.6 GB peak resident, on the cached #811 mining frame and the 29 member files `ensemble._real_inputs(v2=True)`
   names. It printed the two missing members, 0 holdout days dropped, 15 members stacked, 12 grid members written,
   873 variants (0 failed), 380 exploratory variants and 873 records. Private outputs under
   `$HORSETRACK_DATA_DIR`: the report `reports/watch-confirm/japan-watch-confirm-v1-e318ca1b259c5e89.md`, the
   ledger `reports/ledgers/japan-watch-confirm-v1-9c63938def5e.parquet` and the grid members
   `features/japan/members/stack_c4_v2_r<ridge>q<0|1>-t<11|6>.parquet`.
3. `uv run horsetrack japan leaderboard`: the private `reports/leaderboard-japan.md` and `.json` regenerated; the
   family gives 873 rows and 420 descriptive pairing rows, all withheld, each with 1,253 variants searched.
4. The committed summary `docs/experiments/registry/japan/japan-watch-confirm-v1.md` by `write_summary`
   (`studies.ability.write_committed_summary` restricted to the family), every run withheld.

## Alternatives rejected and why

- **Picking the best fixed k off the curve and calling it the rule:** the curve is the search; only a k chosen on
  earlier folds is a rule that can be placed, so (b) and (c) carry the claim and the curve is on the record as
  searched variants.
- **One walk-forward objective:** the mean chases the spike the exploratory read saw; the one-sided lower bound
  penalises a k with few bets. Both are run and counted.
- **A watch k_w picked on each confirmation's own returns:** it would search the confirmation grid a second time
  per fold; the watch uses the T-11 walk-forward k of (b), so the confirmation is the only new choice.
- **Pairing the confirmation with the fixed-k row at T-11:** that row bets runners missing from the T-6 board;
  watch-only on the runners at both boards is the like-for-like side.
- **A smooth or parametric k (spline of return on k):** it would add a model of the curve with its own choices;
  the walk-forward pick on the pre-registered grid needs none.
- **Adding the move to the stack as a feature:** that is #1025's late-path work; here the move is a gate only.

## What this rules out

The records hold, per variant, the walk-forward return per ¥100 at the final dividend with its one-sided
meeting-bootstrap interval and, for (d) and its placebo, the paired gain over watch-only with its interval; the
private report adds the picks per fold and the "why T-6" table. Figures withheld. This is a measurement, not a
verdict: nothing is adopted or rejected, and a weak variant ranks low.

Limits, stated so the rows are not over-read:

- The stack is scored only on its D9-eligible folds, the seven quarters 2025-Q2 to 2026-Q4, and only on the races
  every stacked member predicts; a walk-forward pick has at most six earlier quarters to choose on, and none in the
  first.
- The fixed-k curve and the grid points are searched in full and counted; with the exploratory reads, the family's
  variants searched is large, and the leaderboard's shrinkage within the Win pool reads every row with it.
- The stack is provisional: its JRDB member (`jrdb_v1`) and `debut_v1` have no export yet (#835), so the grid is
  refitted on the members present, as `stack_c4_v2` is.

## Leaderboard rows

`leaderboard_backfill` reads every `japan-watch-confirm-*` record as one Win row, option
`japan-watch-confirm-v1/<variant>`, kind `rule` for (a) to (d) and `comparator` for (e), selection
`predicted_final@T-11` or `@T-6` (the decision checkpoint: T-6 for every confirmation and its comparators), n in
bets, and each (d) and placebo pairing as one descriptive row `<option>/vs-watch-only` (a difference, never
ranked). The variants:

- `fixed_k@T-<k>|r<ridge>q<0|1>|k<k>` (the curve), `walk_forward_<mean|lower>@T-<k>|r<ridge>q<0|1>`,
  `rank_<mean|lower>@T-<k>|r<ridge>q<0|1>`;
- `watch_confirm@T-6|r<ridge>q<0|1>|kw<k_w|wf>|<m>c|still|still&m>c>` and its `placebo@T-6|...` twin;
- `t6_flags@T-6|r<ridge>q<0|1>|kw<k_w|wf>` and `crowd_move@T-6|m><c>`.

Built on JRA-VAN, they are listed by option id only, unranked here (D21), in the private
`reports/leaderboard-japan.md`. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- Re-run the family on stack v3 once #1027 lands, as `japan-watch-confirm-v2` (the ticket's follow-up).
- #1031 and #1032 read the bet ledger to score these rules by race type.

## #1064: the placebo repaired, and v1's placebo rows relabelled

Ticket #1064 (epic #1022). v1's placebo (`shuffled_p`) permutes only the T-11 p. The "still" and "still & m > c"
confirmations then test the real model's T-6 ratio, so those placebo variants keep the real T-6 selection and are
not nulls. Their estimand is **a randomised T-11 watch, then the real T-6 selection**.

- **Relabelled, not deleted.** Every `japan-watch-confirm-v1` `placebo` record with `still_flagged` (four of the
  seven confirmations per k_w, "still" and each "still & m > c": 120 of the 210 placebo variants) keeps its record, figures and
  option id. `leaderboard_backfill` puts the estimand before its rule text and before its `vs-watch-only` pairing's
  text when it reads the record, so the registry is never rewritten. The "m > c" placebo variants read only the
  crowd's move at T-6, which the T-11 shuffle leaves alone. They stay valid nulls of the T-11 watch and keep their
  label.
- **The repaired placebo, `placebo_full`.** Per race, one permutation of its runners (numpy `default_rng(seed)`,
  races and runners in sorted order) moves the model's residual ln(p / q_proj) across the runners. The same
  permutation applies at T-11 and at T-6. Each checkpoint's p is exp(ln_q_proj + the permuted residual),
  renormalised per race x checkpoint. A runner on one board only keeps its residual. The placebo's T-6 flag is
  therefore another runner's, never the real model's, and the crowd's boards (ln_q_proj, so m) are untouched.
- **Its own family, `japan-watch-confirm-placebo-v1`.** It is pre-registered with `placebo_family_spec`, which names
  #1045's family and spec hash, the stack, the points and the grids. It is frozen with `horsetrack japan
  watch-confirm freeze --placebo` before any scored read, and `run --placebo` refuses (`FamilyNotFrozen`)
  otherwise. Its variants are #1045's watch-and-confirm variants: points x (watch_k and the walk-forward k_w) x
  confirmations, 6 x 5 x 7 = 210 on the default spec. The walk-forward k_w is picked on the placebo's T-11 rows.
  Each variant is paired with the placebo's watch-only on the same races. The grid is refitted out of fold as in
  v1, and #1045's grid member files are neither read nor rewritten. Every variant is one licensed record (rule
  `placebo_full`, kind `comparator`, selection `predicted_final@T-6`). It is read as a comparator Win row
  `japan-watch-confirm-placebo-v1/<variant>` with its `vs-watch-only` pairing row. Its bets go to its own private
  ledger (`placebo` True), and it adds no exploratory reads.
- **Not run in this PR.** The run on the local store waits on #1067. The tests are synthetic only, so no figure
  exists yet and none would be committed (D21). When it runs, the leaderboard reads each #1045 `watch_confirm` row
  against its `placebo_full` twin rather than v1's still-flagged placebo.

## #1077: the full-model placebo run on the local store

Ticket #1077 (epic #1022). #1064's pre-registered `japan-watch-confirm-placebo-v1` (the non-flat family, the
twin of #1045's `japan-watch-confirm-v1`) run on the local store now that #1067's decision-time boards have
landed and `stack_c4_v2` is refreshed. No source changed. Every figure is built on JRA-VAN, so none is printed
here (D21); counts and design numbers only.

- **Hypothesis, variants, alternatives rejected, what it rules out:** as in #1064's section; the run adds no
  variant and no exploratory read. The variants are #1045's 210 (6 points x 5 k_w x 7 confirmations).
- **Stack refresh.** The run read the members #1067 re-exported under `features/japan/members/` (50
  `japan-ensemble-c4-v2` records of 2026-12-01 with `data_builds` `decision_rows` = `#1067`). Members stacked: 15;
  missing: 2 (`debut_v1`, `jrdb_v1`, no out-of-fold export, #835's), as in the section above.

### Run

At git `7b7083c` on 2026-12-01, development days only (0 holdout days in the stack's frame, none read;
`LockedHoldout` never opened):

1. `uv run horsetrack japan watch-confirm freeze --placebo --no-flat-only`: spec hash `0a5332887e1e...`, frozen at
   12:46 UTC, before any scored read; the freeze record's time precedes all 210 run records (12:47 to 12:56 UTC).
2. `uv run horsetrack japan watch-confirm run --placebo --no-flat-only`: exit 0 in about 10 minutes. 210 variants
   measured, 0 failed, 210 records. Private outputs under `$HORSETRACK_DATA_DIR`: the report
   `reports/watch-confirm/japan-watch-confirm-placebo-v1-9ce723f957b6ecfb.md` and the ledger
   `reports/ledgers/japan-watch-confirm-placebo-v1-0a5332887e1e.parquet`, whose rows carry `placebo` True.
3. `uv run horsetrack japan leaderboard`: the private `reports/leaderboard-japan.md` and `.json` regenerated; the
   family gives 210 comparator Win rows and 210 descriptive pairing rows, all licensed (withheld), each with 210
   variants searched.
4. The committed summary `docs/experiments/registry/japan/japan-watch-confirm-placebo-v1.md` by `write_summary`
   (`studies.ability.write_committed_summary` restricted to the family), every run withheld, and its index line.
5. `uv run horsetrack japan leaderboard --public`: the public `docs/leaderboard/japan.md` regenerated; its
   'Withheld (D21)' section now lists the family's 420 option ids (210 comparator rows and 210 `vs-watch-only`
   pairing rows) beside #1045's, with no figures.

### Leaderboard rows

`leaderboard_backfill` reads each record as a comparator Win row `japan-watch-confirm-placebo-v1/placebo_full@T-6|r<ridge>q<0|1>|kw<k_w|wf>|<m>c|still|still&m>c>`
(selection `predicted_final@T-6`) and one descriptive pairing row `<option>/vs-watch-only`. Each #1045
`watch_confirm@T-6|...` row now has its `placebo_full` twin on the same point, k_w and confirmation. All 420 rows are
withheld (JRA-VAN source, D21): the public `docs/leaderboard/japan.md` lists them by option id only, in its
'Withheld (D21)' section beside #1045's rows, with no figures; their figures are only in the private
`reports/leaderboard-japan.md`.

### Caveat

#1045's `japan-watch-confirm-v1` rows were scored on the members as they stood before #1067. This placebo was scored
on the refreshed members (decision-time boards, late scratches settled as refunds). The pairing of a #1045
`watch_confirm` row with its `placebo_full` twin across the two families is therefore not on identical inputs. A
re-run of #1045 on the refreshed stack is not part of this ticket.

### Follow-ups filed

None filed by this PR. Candidate: re-run `japan-watch-confirm-v1` on the refreshed stack (as `-v2`) so each pair
shares inputs.
