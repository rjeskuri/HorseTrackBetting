# Experiment report: does the T-6 move confirm the stack's flag, or is it momentum? (Japan, #1068)

Ticket #1068 (epic #1022), Astra's test 1 under the shared protocol of #1068 to #1073. Family
`japan-move-interaction-v1`, module `research/move_interaction.py`, command `horsetrack japan move-interaction
freeze|run`. **Nothing is adopted** (D16, D17, D19): every design, placebo, incumbent, selector, C4 and era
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

- **Pre-registration.** `move_interaction.family_spec(move_spec())` is frozen on `japan-move-interaction-v1` by
  `horsetrack japan move-interaction freeze` before `run` reads a row; `run` refuses (`FamilyNotFrozen`) unless
  the family is frozen with exactly that spec. Every modeling choice below is on the frozen spec.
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
- **Scoring.** Every bet is Win ¥100 at the final dividend, a runner scratched after the decision refunded,
  capped at ¥30,000 per race day before settlement. Every variant that defines the common races (the design
  records on both counted moves, the placebos, the incumbent and watch-only, the selector, C4) is scored on the
  common eligible races (complete races where each of them is available); a descriptive or era variant on the
  common races it is available on. Availability and abstentions are reported apart. Pairings (variant less
  against, per ¥100, one meeting bootstrap for both sides): every variant against watch-only, every design
  against the incumbent, the interaction against the additive on each move, each candidate against its placebo,
  each era variant against its base.
- **Members.** Each stage's out-of-fold p_stage (the additive and interaction design records and C4) is written
  as a member `move_<design>_<move>_v1-t6` and `move_c4_v1-t6` under `features/japan/members/`, member_fold the
  stack fold, member_train_end the last training race day, so the C4 stack can take them later.

## Variants tried

Two runs on the local store, both on 2026-12-01, development folds only (the incumbent member's stack folds,
2025-Q2 to 2026-Q4; no holdout day read, `LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB):

- **`japan-move-interaction-v1`** (spec sha256 `6a4de1071ebd...`, git `9123de8`): 18 records, none failed. Its
  eligibility rule made the common races those where every counted variant was available, placebos and the
  selector included; their own walk-forward picks left no common race, so no variant was scored on any race.
  Kept on the record (every row unmeasured), superseded by v2.
- **`japan-move-interaction-v2`** (spec sha256 `730070b99b57...`, git `a156fc9`): the same variants, the common
  races set by the real policies only (the design records on both counted moves, the incumbent and watch-only,
  C4), the placebos and the selector scored on every common race and abstaining where their own pick is
  undefined. 18 records, none failed; private report
  `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-v2-66ea25e76e11f33a.md`; members
  `move_additive_observed_v1-t6`, `move_interaction_observed_v1-t6`, `move_additive_unexpected_v1-t6`,
  `move_interaction_unexpected_v1-t6` and `move_c4_v1-t6` under `features/japan/members/`. The incumbent's
  flat member `stack_c4_v2_flat_r100q0-t<k>` was refitted out of fold for the run (it was not on disk).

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
gives none.

## Leaderboard rows

Every record is a Win row `<family>/<variant>` (selection `predicted_final@T-6`, watch-only's
`predicted_final@T-11`), withheld (D21), its variants searched the family's size plus #1045's 1,253; every pairing
is a descriptive row `<family>/<variant>/vs:<against>`, never ranked (`leaderboard_backfill._move_interaction_rows`).
Both families' rows are in the private leaderboard; v1's are all unmeasured. Ranks are withheld. The public
`docs/leaderboard/japan.md` is not regenerated in this change: run on the shared local registry, it would also
list another ticket's uncommitted family; its option ids join the public list at the next regeneration.

## Follow-ups filed

None yet.
