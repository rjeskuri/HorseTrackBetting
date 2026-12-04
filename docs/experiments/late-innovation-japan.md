# Experiment report: the forecastable late move against residual winner information at T-6 (Japan, #1070)

Ticket #1070 (epic #1022), Astra's test 3 under the shared protocol of #1068 to #1073. Family
`japan-late-innovation-v1`, module `research/late_innovation.py`, command
`horsetrack japan late-innovation freeze|run`. **Nothing is adopted** (D16, D17, D19): every addition, placebo,
the incumbent, the selector, C4 and the era variants are registry records and leaderboard rows; no holdout is
opened and no stake follows.

**Every figure is withheld (D21).** The stack, its members, #1050's projection, the boards and the dividends are
built on JRA-VAN (and the stack stacks a JRDB member). This report says what was run, how it was searched and
counted, and which registry family and private file hold each result; it gives no log-loss gain, RMSE, return,
interval, coefficient, sign or count from them.

## Owner decisions used

- The owner's comment of 2026-12-01: era and recency terms are counted variants, each tested against the same
  design without them: (a) an era term (pre and post the 2014 reform plus year as a continuous trend), (b)
  training rows weighted towards recent years (half-life 2 and 4 seasons, chosen walk-forward on earlier folds),
  (c) the effect under test x year; each reported with its CI.
- The shared protocol: the frozen incumbent member (#1045's flat `stack_c4_v2_flat_r100q0`), flat only (#1065),
  the decision-time rows (#1067), the ¥30,000 day cap before settlement (#1066), the 2N + 3 variant count, the
  common races, the meeting bootstrap, the protocol's 7-day embargo.
- D7 (the meeting bootstrap, one-sided), D9 (the stack's walk-forward folds), D14 (holdout days dropped by name,
  `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 (flat stakes, ¥100 per bet), D21.

## Hypothesis

Astra: predicting where the crowd will move does not establish that the eventual price is wrong. A predictable
late price move and residual winner information are different signals: #1050's forecast of the remaining
T-6 -> final move (d_hat), the unexpected part of the T-11 -> T-6 move, or both, added to the incumbent stage
(ln q_proj6 as offset + r6 = ln p6 - ln q_proj6), improve its out-of-fold winner information beyond the final price
or its settled return. The null, the starting point: neither adds anything; forecasting the crowd's move is not
knowing the winner. **Evidence against** (frozen on the spec): each addition's out-of-fold log-loss gain at
ln q_final and return per ¥100 over the incumbent on the same races, with an interval narrow enough to exclude a
useful gain, and no better than its placebo; a wide interval is unresolved.

## Method

- **Pre-registration.** `late_innovation.family_spec(late_spec())` is frozen on `japan-late-innovation-v1` by
  `horsetrack japan late-innovation freeze` before `run` reads a row; `run` refuses (`FamilyNotFrozen`) unless the
  family is frozen with exactly that spec.
- **Inputs.** The incumbent's flat out-of-fold p at T-11 and T-6; #811's mining frame (#794's fold nowcast
  `ln_q_proj` at T-11, outcomes, starters, the form features, `ln_q_final`); #1050's out-of-fold
  `ln_q_proj_t6v1` (variant `hgb-d5-lr0.1`, `features/japan/nowcast_t6/`) as the T-6 projection, no new
  projection search; the master frame's `board_t11` and `board_t6` Win odds and spine (for the day cap).
- **The table** (`innovation_table`), one row per runner on both boards: ln_q_board6 (ln of 1/O at T-6
  normalised over the race), d_hat = ln_q_proj6 - ln_q_board6, observed = ln_q_board6 - ln_q_board11,
  r6 = ln p6 - ln_q_proj6, and the realised remaining move d = ln_q_final - ln_q_board6. **d is a training target
  and a scoring column only**: `decision_columns` names every column a stage or the auxiliary forecast may read,
  and none of d, ln_q_final or final_odds; the tests redraw every final price and check that no decision column,
  no unexpected move and no out-of-fold p moves.
- **The unexpected move** = observed less its forecast: the T-11 board shifted by a linear index of the features
  (#794's T-11 projection and the market-form features, read on the T-11 row, a missing value at the training
  mean) and renormalised over the race, the index fitted by race-demeaned least squares on earlier folds' runners
  only, on race days at most the fold's start less the 7-day embargo. Inside an outer split
  (`cross_fit_unexpected`) every training fold is forecast from the folds before it, so no forecast reads its own
  race, the outer test fold or a later one; the first fold has none.
- **The stage** (`fit_stage`, `models.meta.fit_meta`'s offset form, ridge 1 on every term): ln q_proj6 offset
  (coefficient 1) + r6 (the incumbent), plus (a) d_hat, (b) the unexpected move, (c) both (`oof_stage`, per stack
  fold on the earlier folds' starters; every stage trains and predicts on the same complete rows, so an addition
  differs from the incumbent only by its terms).
- **Comparators and the count.** Each addition's placebo (its column(s) permuted among the race's runners, one
  permutation per race from the seed and race id); the incumbent; one nested selector (per fold the addition with
  the best earlier-folds winner information); one combined C4 (r6 + d_hat + the unexpected move + its forecast
  part). **The 2N + 3 = 9 counted variants**: three additions, three placebos, the incumbent, the selector, C4.
- **The era variants** (counted apart), each on addition (c) and paired against it: `era_term` (ln q_proj6 x
  post-reform and x years since 2014-06-07), `recency` (training races weighted 0.5 ** (age / h), h in {2, 4}
  seasons picked per fold by the earlier folds' out-of-fold log-likelihood), `effect_x_year` (d_hat x year and
  unexpected x year).
- **Scoring.** Winner information beyond the final price (`winner_information`: the mean per race of
  ln(p_w / sum p) - ln q_final_w over the starters, q_final renormalised over them, with the one-sided
  meeting-bootstrap bounds); the settled return of Win ¥100 at p_stage / q_proj6 >= the stage's walk-forward k,
  capped at the ¥30,000 race day. **Forecast accuracy is reported apart from winner information** per addition:
  the RMSE of d_hat against d over every development runner with both, and of the move forecast against the
  observed move, each beside the no-move forecast's RMSE on the same runners. Every counted variant is scored on
  the common races (those every addition, the incumbent and C4 predict); an era variant on the common races it
  predicts. Pairings: each addition, the selector and C4 against the incumbent, each addition against its
  placebo, each era variant against its base, on the races both predict, as winner information (meeting
  bootstrap) and return per ¥100 (`member_filter.paired_gain`).

## Variants tried

One run on the local store, 2026-12-04, development folds only (the incumbent member's stack folds, 2025-Q2 to
2026-Q4; no holdout day read, `LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB):

- **`japan-late-innovation-v1`** (spec sha256 `e74cb1f1f43c...`, frozen before the run read a row): 12 records,
  none failed; the records carry git `fa2300e` (the ticket's tests commit; the module ran from this branch's
  working tree before its commit). Private report
  `$HORSETRACK_DATA_DIR/reports/late-innovation/japan-late-innovation-v1-5389a53097b32efe.md`.

The variants (`<role>`: variant): addition: `addition|d_hat`, `addition|unexpected`, `addition|both`; placebo:
`placebo|d_hat`, `placebo|unexpected`, `placebo|both`; incumbent: `incumbent`; selector: `selector`; c4: `c4`;
era: `era|era_term`, `era|recency`, `era|effect_x_year`. Each one's winner information and return per ¥100 with
their one-sided meeting-bootstrap intervals, the pairings with their intervals, the forecast accuracy table, the
stages' coefficients per fold, the picks and winner information by year are in the private report (D21).

**Limitation: `era|era_term` is not a reform-era test on this run.** The incumbent member's folds are all after
2014-06-07, so the post-reform term is constant over every fold's training rows and is left out
(`reform_contrast` and `reform_term_dropped_folds` in the record's params); what remains is ln q_proj6 x year, a
within-era trend. `recency` and `effect_x_year` likewise weigh or trend within 2025-2026 only. The first fold has
no earlier fold and the second no unexpected move to train on, so both are unscored for every stage.

## Alternatives rejected and why

- **d (the realised remaining move) as a feature.** It is the target; reading it at T-6 is look-ahead.
- **A new projection search for d_hat.** The ticket fixes #1050's out-of-fold forecast; #1050's comparisons with
  the random walk and v0 stay in #1050's family.
- **OLS with an intercept for the move forecast (#1068's).** A share's move carries a race-level renormalisation
  that an intercept cannot follow; the forecast shifts the T-11 board and renormalises it over the race instead.
- **Each stage on its own complete rows.** The incumbent could train on the first fold, which the unexpected move
  cannot; training every stage on the same rows keeps each pairing a difference of terms alone.
- **#1064's full-model placebo (`placebo_full`).** The thing under test is the added term, not the stack's p; the
  matched placebo permutes the added column(s) within race and keeps everything else.
- **The selector on earlier-folds return.** The ticket's primary measure is winner information; the selector
  picks on it, and its return is scored as any variant's.
- **Member exports of the stages.** Not asked by the ticket; a stage that ranks can be exported by a follow-up.

## What this rules out

Withheld (D21): the winner information, the forecast accuracy, the returns, the intervals and the pairings are in
the private report and the registry records named above. The verdict on the hypothesis is read there against the
frozen "evidence against" rule; this public report gives none. Unmeasured whatever the private figures say: the
pre / post-reform contrast of `era|era_term` (no pre-reform training row on this incumbent's history).

## Leaderboard rows

Every record is a Win row `<family>/<variant>` (selection `predicted_final@T-6`), withheld (D21), read by
`leaderboard_backfill._move_interaction_rows` for the `japan-late-innovation-` prefix; every return pairing is a
descriptive row `<family>/<variant>/vs:<against>`, never ranked. Option ids:
`japan-late-innovation-v1/incumbent`, `japan-late-innovation-v1/addition|d_hat`,
`japan-late-innovation-v1/addition|unexpected`, `japan-late-innovation-v1/addition|both`,
`japan-late-innovation-v1/placebo|d_hat`, `japan-late-innovation-v1/placebo|unexpected`,
`japan-late-innovation-v1/placebo|both`, `japan-late-innovation-v1/selector`, `japan-late-innovation-v1/c4`,
`japan-late-innovation-v1/era|era_term`, `japan-late-innovation-v1/era|recency`,
`japan-late-innovation-v1/era|effect_x_year`. Ranks are withheld. The public `docs/leaderboard/japan.md` is not
regenerated in this change; its option ids join the public list at the next regeneration.

## Follow-ups filed

- Proposed: the era and recency variants of this family on a history spanning the 2014 reform (as #1100 for
  #1068).
- Proposed: the re-run on stack v3 (#1027) and a longer incumbent history.
