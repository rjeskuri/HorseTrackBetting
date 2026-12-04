# Experiment report: does the T-6 move confirm the stack's flag, or is it momentum? (Japan, #1068)

Ticket #1068 (epic #1022), Astra's test 1 under the shared protocol of #1068 to #1073. Family
`japan-move-interaction-v3` (v1 and v2 superseded and kept on the record, see Variants tried), module
`research/move_interaction.py`, command `horsetrack japan move-interaction freeze|run`. **Nothing is adopted** (D16, D17, D19): every design, placebo, incumbent, selector, C4 and era
variant is a registry record and a leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The stack, its members, the boards and the dividends are built on JRA-VAN
(and the stack stacks a JRDB member). This report says what was run, how it was searched and counted, and which
registry family and private files hold each result; it gives no return, interval, gain, coefficient, share, sign
or count of bets from them.

## Owner decisions used

- The owner's request of 2026-12-01: run Astra's test 1 before any further model training.
- The owner's comment of 2026-12-01: era and recency terms are counted variants, each tested against the same
  design without them: (a) an era term (pre and post the 2014 reform plus year as a continuous trend), (b)
  training rows weighted towards recent years (half-life 2 and 4 seasons, chosen walk-forward on earlier folds),
  (c) the effect under test x year.
- The shared protocol: the frozen incumbent (#1045's watch-confirm at ridge 100, no quadratic, kw walk-forward,
  confirm m > 0.02, c counted as searched), flat only (#1065), the decision-time rows (#1067), the ¥30,000 day
  cap before settlement (#1066), the full-model placebo (#1064), the 2N + 3 variant count, the common eligible
  races, the meeting bootstrap, stability by year and fold, payout concentration, out-of-fold member exports.
- D7 (the meeting bootstrap, one-sided), D9 (the stack's walk-forward folds), D14 (holdout days dropped by name,
  `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 (flat stakes, ¥100 per bet), D21.

## Hypothesis

The T-11 -> T-6 move validates the stack's T-11 disagreement with the crowd, r11 = ln(p11 / q_proj11): the
interaction r11 x move adds out-of-fold return per ¥100 over the additive model that keeps both main effects, and
over the matched placebo. The null, the starting point: it adds nothing, and the move is momentum. **Evidence
against** (frozen on the spec): the interaction adds no outer-fold return over the additive model or the matched
placebo, with an interval narrow enough to exclude a useful gain; a wide interval is unresolved.

## Method

- **Pre-registration.** `move_interaction.family_spec(move_spec())` is frozen on `japan-move-interaction-v3` by
  `horsetrack japan move-interaction freeze` before `run` reads a row; `run` refuses (`FamilyNotFrozen`) unless
  the family is frozen with exactly that spec. Every modeling choice below is on the frozen spec.
- **Training window (v3).** Every fold's move forecast and every stage train on the earlier folds' rows whose race
  day is at most the fold's start less the protocol's 7-day embargo (`config/folds.yaml`, the spec's
  `embargo_days`), so no training row is later than the stack fold's D9 `train_end` and each exported member's
  member_train_end passes `stacking`'s provenance check. v2 trained up to the day before the fold, without the
  embargo.
- **Inputs.** The incumbent's flat out-of-fold p at T-11 and T-6 (`stack_c4_v2_flat_r100q0-t<k>`, refitted
  through `watch_confirm`'s grid machinery when it is not on disk), #811's mining frame after #1067 (ln_q_proj,
  outcomes, starters, the form features) and the master frame's `board_t11` and `board_t6` Win odds and spine
  (venue, race number, horse number, post time, for the day cap). Holdout days are dropped before any read.
- **The three moves, each its own column.** observed: the change of ln of the normalised 1/O on the boards;
  projected: ln_q_proj(T-6) - ln_q_proj(T-11), which carries the nowcast's own correction; unexpected: observed
  less its forecast, an OLS with an intercept on the T-11 price (ln_q_proj) and the form features (a missing value
  at the training mean), fitted per stack fold on the earlier folds' runners only (none in the first fold).
- **The designs (N = 3)**, each over the incumbent's watch (T-11 ratio >= k_w, k_w each fold's walk-forward k):
  (a) the fixed gate, the incumbent's m > 0.02 on the move under test (on the projected move it is the incumbent
  itself); (b) additive, a conditional logit with ln q_proj6 as offset + b_r r11 + b_m move; (c) interaction, (b)
  + b_x r11 x move. (b) and (c) use `models.meta.fit_meta` (offset form, ridge 1 on every term), fitted per fold
  on the earlier folds' starters of the races with a watched runner, every runner of those races in the
  likelihood, and bet Win at T-6 on the watched runners at p_stage / q_proj6 >= the stage's own walk-forward k.
- **Comparators and the count.** The incumbent (#1045's watch, confirmed by the projected move > 0.02) and its
  watch-only baseline; one matched placebo per design (#1064's `placebo_full` on the stack's p, then the whole
  design on it); one nested selector (per fold the design record with the best earlier-folds return, at least
  n_min bets); one combined C4 evaluation (the interaction stage on every runner of every race, ungated by the
  watch). **The 2N + 3 = 9 counted variants** are the three designs on the observed move, their three placebos,
  the incumbent, the selector and C4. Counted apart (frozen on the spec): the three designs on the unexpected
  move (counted candidates), the additive and interaction designs on the projected move (descriptive), the
  watch-only baseline and the three era variants. #1045's variants read before c = 0.02 was frozen (873 + 380)
  are added to every row's variants searched.
- **The era variants**, each on the interaction design on the observed move and paired against it: `era_term`
  (ln q_proj6 x post-reform and ln q_proj6 x years since 2014-06-07: a race-constant term enters a conditional
  logit only through a runner term, here the price's, as the mining harness's era term); `recency` (each training
  race weighted 0.5 ** (age / h), h in {2, 4} seasons picked per fold by the earlier folds' out-of-fold
  log-likelihood; the conditional logit gained optional race weights for it, the unweighted fit unchanged);
  `effect_x_year` (+ r11 x move x years since the reform).
  **Limitation: `era|era_term` is not a reform-era test on this run.** The incumbent member's folds are 2025-Q2
  to 2026-Q4, all after 2014-06-07, so the post-reform dummy is constant over every fold's training rows; fitted
  as is, ln q_proj6 x post-reform would only free the price's slope. v3 leaves the term out of any fold whose
  training rows lie on one side of the reform and records the reform contrast as unmeasured
  (`reform_contrast`, `reform_term_dropped_folds` in the record's params); what remains is ln q_proj6 x year, a
  within-era price trend. v2's `era|era_term` fitted the constant term and is equally no reform test. Likewise
  `recency` and `effect_x_year` here weigh or trend within 2025-2026 only. Follow-up #1100 ("Measure the era
  and recency variants of the move interaction on a history spanning the 2014 reform").
- **Scoring.** Every bet is Win ¥100 at the final dividend, a runner scratched after the decision refunded,
  capped at ¥30,000 per race day before settlement. The common eligible races (v2 and v3,
  `_defines_common`) are the complete races where every real policy is available: the design records on both
  counted moves, the incumbent and watch-only, and C4. Those, the placebos and the selector are scored on every
  common race, a placebo or the selector abstaining (no bet) in a fold where its own walk-forward k or pick is
  undefined; a descriptive or era variant is scored on the common races it is available on. (v1 also required the
  placebos' and the selector's own picks to define the common races, which left none.) Availability and abstentions are reported apart. Pairings (variant less
  against, per ¥100, one meeting bootstrap for both sides): every variant against watch-only, every design
  against the incumbent, the interaction against the additive on each move, each candidate against its placebo,
  each era variant against its base.
- **Members.** Each stage's out-of-fold p_stage (the additive and interaction design records and C4) is written
  as a member `move_<design>_<move>_v1-t6` and `move_c4_v1-t6` under `features/japan/members/`, member_fold the
  stack fold, member_train_end the last training race day (inside the embargoed window), so the C4 stack can
  take them later. v3's run overwrote v2's exports under the same names.

## Variants tried

Three runs on the local store, all on 2026-12-01, development folds only (the incumbent member's stack folds,
2025-Q2 to 2026-Q4; no holdout day read, `LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB):

- **`japan-move-interaction-v1`** (spec sha256 `6a4de1071ebd...`, git `9123de8`): 18 records, none failed. Its
  eligibility rule made the common races those where every counted variant was available, placebos and the
  selector included; their own walk-forward picks left no common race, so no variant was scored on any race.
  Kept on the record (every row unmeasured), superseded by v2.
- **`japan-move-interaction-v2`** (spec sha256 `730070b99b57...`, git `a156fc9`): the same variants, the common
  races set by the real policies only (the design records on both counted moves, the incumbent and watch-only,
  C4), the placebos and the selector scored on every common race and abstaining where their own pick is
  undefined. 18 records, none failed; private report
  `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-v2-66ea25e76e11f33a.md`. The
  incumbent's flat member `stack_c4_v2_flat_r100q0-t<k>` was refitted out of fold for the run (it was not on
  disk). Kept on the record, superseded by v3: its forecast and stages trained up to the day before each fold,
  without the protocol's 7-day embargo, so its members' member_train_end passed the stack folds' train_end.
- **`japan-move-interaction-v3`** (spec sha256 `7a0f78159579...`, git `6f52374`): v2's variants and common-race
  rule with the embargoed training window and the era term's reform flag (Method). 18 records, none failed;
  private report `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-v3-99ebaa3591783e23.md`;
  members `move_additive_observed_v1-t6`, `move_interaction_observed_v1-t6`, `move_additive_unexpected_v1-t6`,
  `move_interaction_unexpected_v1-t6` and `move_c4_v1-t6` under `features/japan/members/` (re-exported over
  v2's). Each export passes `stacking._check_provenance` against the stack folds' train_end (read from the
  incumbent member's provenance); a copy with member_train_end moved five days later is refused, so the check
  binds. `era|era_term`'s record says its reform contrast is unmeasured (every fold's training rows are
  post-reform).

**The placebo leg is unmeasured (v2 and v3).** The stage designs' matched placebos,
`placebo|additive|observed` and `placebo|interaction|observed`, got no walk-forward stage k in any fold, so they
placed no bets: they abstain on every common race and their records hold no return. The "evidence against" rule
compares the interaction with the additive model and with the matched placebo; only the first comparison is
measured on this run, and the pairings of `additive|observed` and `interaction|observed` against their placebos
are unmeasured. `placebo|fixed_gate|observed` needs no stage k. Follow-up #1101 ("Give the move-interaction
stage designs a matched placebo that bets").

The variants of each run (`<role>`: variant): design: `fixed_gate|observed`, `additive|observed`,
`interaction|observed`, `fixed_gate|unexpected`, `additive|unexpected`, `interaction|unexpected`; descriptive:
`additive|projected`, `interaction|projected`; placebo: `placebo|fixed_gate|observed`,
`placebo|additive|observed`, `placebo|interaction|observed`; incumbent: `incumbent|watch_confirm`,
`incumbent|watch_only`; selector: `selector`; c4: `c4|interaction|observed`; era: `era|era_term`, `era|recency`,
`era|effect_x_year`. Each one's return per ¥100 with its one-sided meeting-bootstrap interval, its availability
and abstentions, the pairings with their intervals (the interaction against the additive on each move, each era
variant against its base), the stages' coefficients per fold, the picks, stability by year and fold and payout
concentration are in the private report (D21).

## Alternatives rejected and why

- **Fitting the stage on the watched runners alone.** A conditional logit over a subset normalises p_stage over
  that subset, so p_stage / q_proj6 would not be a ratio to the crowd's full-field share; the stage is fitted on
  every runner of the watch's races and bets only on the watched ones.
- **An era dummy as a main effect.** It is constant within a race, so a conditional logit cannot identify it; the
  era enters through the price term instead.
- **Re-sweeping ridge, kw, c or the checkpoints.** The protocol freezes the incumbent; no family re-sweeps them.
- **Recency weights by duplicating rows.** Not exact for non-integer weights; the conditional logit takes race
  weights instead.

## What this rules out

Withheld (D21): the returns, intervals and pairings are in the private report and the registry records named
below. The verdict on the hypothesis is read there against the frozen "evidence against" rule; this public report
gives none. Two legs are unmeasured whatever the private figures say: the matched-placebo comparison of the stage
designs (no placebo bets, #1101) and the pre / post-reform contrast of `era|era_term` (no pre-reform training
row, #1100).

## Leaderboard rows

Every record is a Win row `<family>/<variant>` (selection `predicted_final@T-6`, watch-only's
`predicted_final@T-11`), withheld (D21), its variants searched the family's size plus #1045's 1,253; every pairing
is a descriptive row `<family>/<variant>/vs:<against>`, never ranked (`leaderboard_backfill._move_interaction_rows`).
Every family's rows (v1, v2, v3) are in the private leaderboard; v1's are all unmeasured. Ranks are withheld. The public
`docs/leaderboard/japan.md` is not regenerated in this change: run on the shared local registry, it would also
list another ticket's uncommitted family; its option ids join the public list at the next regeneration.

## Follow-ups filed

- #1100: Measure the era and recency variants of the move interaction on a history spanning the 2014 reform.
- #1101: Give the move-interaction stage designs a matched placebo that bets.

## #1148: the protocol-2 rerun (#1141's evaluation protocol v2)

Ticket #1148 (#1141 part three, epic #1136). #1068's eighteen variants re-run under the evaluation protocol v2 as
`japan-move-interaction-p2`, command `horsetrack japan move-interaction freeze|run --protocol 2`. It supersedes
`japan-move-interaction-v3` on the record, which is kept: v3's k_w, stage k, selector and half-life picks read every
earlier fold's rows up to the fold label, past the stack folds' train_end. **Every figure is withheld (D21).** Each
headline figure beside v3's, its change, and the counts of rows above 100 old and new are in the private report
`$HORSETRACK_DATA_DIR/reports/protocol-2-reruns-japan.md`. The old figures are `japan-move-interaction-v3`'s
latest and only run, #1068's at `6f52374`; v1 (`9123de8`) and v2 (`a156fc9`) stay on the record. The owner's
decisions on #1148 (2026-12-05) and the protocol's nulls, scoring and power figure are as set out in
`docs/experiments/watch-confirm-japan.md` (#1148's section).

### Hypothesis

As frozen on the spec: the T-11 -> T-6 move validates the stack's T-11 disagreement with the crowd (r11), so the
interaction r11 x move adds out-of-fold return per ¥100 over the additive model with both main effects and over the
matched placebo; read now against cash and the odds-matched null as well. The null, the starting point: it adds
nothing, the move is momentum, and v3's rows above 100 were selection and chance.

### Variants tried

v3's eighteen variants (Variants tried above), flat races only. The objective, as frozen, every step at or before
the stack fold's train_end: the watch's k_w is the k with the highest return per ¥100 (`mean`) of the earlier folds'
uncapped Win bets at the incumbent's T-11 p / q_proj >= k, among the ks with at least 150 such bets; each stage's and
C4's k the same on its eligible runners at p_stage / q_proj6 >= k; the selector, per stack fold, the design with the
highest return of its earlier folds' uncapped bets; the recency variant's half-life the one with the highest
out-of-fold log-likelihood per race (a fit of the winner, not a return). v3 picked on uncapped returns too, but
scored its headline after the ¥30,000 cap at ¥100 a bet; protocol 2 scores every bet at ¥1,000 uncapped, the capped
figure descriptive.

Runs on the local store, development days only (no holdout day read; `LockedHoldout` never opened), every record
licensed (JRA-VAN, JRDB):

1. Frozen at git `da59b48` before any scored read: spec sha256 `c445c2578abc...`.
2. At `9e7c543` on 2026-12-05: 18 records, 0 failed, five members written. The run printed a `placebo_full` entry
   as "holdout days dropped" (a shadowed variable, fixed in `95a665d`); its figures are unaffected. Private report
   `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-p2-1969464a2114132b.md`.
3. At `e05ffd0` on 2026-12-05, re-run with the count fixed: 18 records, 0 failed. These are the current figures.
   Private report `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-p2-b3ef3355eb008be3.md`;
   members `move_additive_observed_p2-t6`, `move_interaction_observed_p2-t6`, `move_additive_unexpected_p2-t6`,
   `move_interaction_unexpected_p2-t6` and `move_c4_p2-t6` under `features/japan/members/`.

As in v3, two legs stay unmeasured: the stage designs' matched placebos (`placebo|additive|observed`,
`placebo|interaction|observed`) got no walk-forward stage k and placed no bets (#1101), and `era|era_term`'s
reform contrast is unmeasured, because every fold's training rows are post-reform (#1100). Intervals withheld (D21).

### Alternatives rejected and why

- **Keeping v3's picks and only re-scoring uncapped:** v3's picks read past the stack folds' train_end; the
  protocol's embargo needs every pick recomputed.
- **The capped figure as the headline, or more than 20 null seeds:** as in the watch-confirm section.

### What this rules out

Withheld (D21). The private report gives the incumbent (`incumbent|watch_confirm`), the best row by uncapped return
among rows with at least 30 bets, and every row whose uncapped interval's lower bound clears 100. Each comes with its
bets, interval, p against cash, both nulls' means and p, the bets for +5% and the capped return, beside v3's figure
for the same variant and the change. It adds the incumbent's k_w picks per fold old and new, every v3 row above 100
re-measured, and the counts of rows above 100 old and new. Neither null's p can go below 1/21. The matched-placebo
comparison of the stage designs and the reform contrast stay unmeasured (#1101, #1100). Nothing is adopted or
rejected.

### Leaderboard rows

`leaderboard_backfill._move_interaction_rows` reads `japan-move-interaction-p2` by the `japan-move-interaction-`
prefix: one Win row per variant `japan-move-interaction-p2/<variant>` and one descriptive row per pairing
`<option>/vs:<against>`, never ranked, each with the record's protocol 2 and the protocol-2 headline (uncapped) as its
return. The `e05ffd0` records supersede the `9e7c543` ones as each option's latest. Withheld (D21): listed by option
id only. A row carries neither null's p nor the p against cash (#1177, as in the watch-confirm section).

### Follow-ups filed

None new: #1100 and #1101 stay open, and the leaderboard follow-up is #1177, listed in the watch-confirm section.
