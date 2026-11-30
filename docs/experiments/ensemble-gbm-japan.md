# Experiment report: gradient-boosting all-feature members (Japan, #813)

Ticket #813 (epic #790). One big model on every frozen feature of the member families available now, the board
flow of #810 (`money_flow.FEATURE_COLUMNS`) and the market form of #811 (`market_form.FEATURES`), fitted
walk-forward with scikit-learn's histogram gradient boosting, each grid point a member `gbm_<variant>_v1` with a
placebo beside it. **Nothing is adopted** (D16, D17): every member and placebo is a ranked leaderboard row, no
holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The frame is built on JRA-VAN boards, prices and dividends. This report says
what was run, where its outputs live and which registry family holds each result; it gives no value, interval,
sign or count of bets from them.

## Owner decisions used

- Decision 2 on epic #790 (2026-11-29): variants of one big all-feature model (scikit-learn gradient boosting;
  LightGBM is not a dependency), each member and variant a leaderboard row.
- D9 (`config/folds.yaml`: quarterly, expanding, one-week embargo; scored from 2020-Q1), D7 (the meeting
  bootstrap), D10 as amended (the era term `era_pre_reform` an input of every fit), D14 (holdout days refused by
  the joiner and by `run` before any fit), D21.

## Method

- **Frame** (`ensemble_gbm.joined_frame`, `real_joined_frame`): the outer join on (race_id, horse_id, checkpoint)
  of the board-flow harness frame (`money_flow.real_frame`, every flow feature, the full-era fold nowcasts) and the
  market-form mining frame (`market_form_run.load_frame`, its cached frame), both from the master frame's
  FRAME_START (2003-10-04, the capture panel's first day) to the run's last day, at T-11 and T-6. Each family's
  features are its own, NaN where it lacks the starter (the trees route NaN); ln_q_final, ln_q_proj and
  win_dividend come from the form side where it has the row, else the flow side; one meeting id per meeting (the
  bootstrap cluster). A repeated key, a won or race day the two frames disagree on, or a holdout day refuses the
  join. On the real data every (race, horse, checkpoint) is on both sides, so no row lacks a family.
- **Model** (`ensemble_gbm.run`): `HistGradientBoostingClassifier` on won, X era_pre_reform and the 47 features,
  in two forms: `input` (ln_q_final a column of X) and `offset` (logit P(won) = logit(q_final) + f(x), fitted by
  weighting each loser by q / (1 - q)). Each walk-forward fold fits on its training rows only, early-stopped
  (n_iter_no_change 10) on the latest tenth of its training race days; the early-stopped model predicts the
  fold's test rows with ln_q_proj in place of ln_q_final, p the softmax of the logits within race.
- **Pre-registration.** `family_spec(GbmSpec(features=feature_union()))`, with the grid, the k grid, the seed, the
  bootstrap and the frame's construction, was frozen on `japan-ensemble-gbm-v1` by
  `horsetrack japan ensemble-gbm freeze` before any row was read.
- **Bets.** Per member and k in 1.1, 1.25, 1.5 and 2: Win ¥100 on every horse with p / exp(ln_q_proj) >= k,
  settled at the final dividend with the one-sided meeting bootstrap (1000 replicates), beside the log-loss gain
  over the final price; the placebo (the features shuffled within race, seed 813) beside each real member.

## Hypothesis

The crowd's final price already holds what the board flow and the jockey and trainer form say, together and in
interaction: no member's walk-forward Win return per ¥100 at any k has an interval that excludes the crowd's own
(the null, the starting point), and no member's log-loss gain over the final price beats its placebo's out of
sample. A member that beats its placebo and whose interval clears the crowd's would show an interaction the
crowd underprices that the single-feature mining families could not see.

## Variants tried

Every variant is a registry record; the values are in the private records and report.

- The grid: form {input, offset} x max_depth {3, 6} x learning_rate {0.05, 0.1}, max_iter 300: 8 variants
  (`input_d3_lr0p05`, `input_d3_lr0p1`, `input_d6_lr0p05`, `input_d6_lr0p1`, `offset_d3_lr0p05`,
  `offset_d3_lr0p1`, `offset_d6_lr0p05`, `offset_d6_lr0p1`).
- Each variant x real and placebo x T-11 and T-6 x 4 values of k: 128 records in `japan-ensemble-gbm-v1`, a
  member that cannot predict being failed records at every k.

## Run

- Commands: `uv run horsetrack japan ensemble-gbm freeze` (spec hash `0e05387760b8...`), then
  `uv run horsetrack japan ensemble-gbm run` (defaults: last race day today, 1000 bootstrap replicates) at git
  `c0f5d1a` (2026-11-30), on the development days only (no holdout day was read or opened); exit 0 after about
  2 h 32 min on the 16 GB Mac (the joined frame about 10 minutes, then one fit at a time, about 10 s per fold fit
  and under 2 GB resident in the timing run).
- Records, source jravan, ticket 813: 128 in `japan-ensemble-gbm-v1` (8 variants x real and placebo x T-11, T-6
  x 4 k), all scored, none failed; 28 scored walk-forward quarters (2020-Q1 to 2026-Q4).
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-ensemble-gbm-v1-{frame,<stamp>}.md`; the 32 members
  `features/japan/members/gbm_<variant>_v1{,-placebo}-t{11,6}.parquet`, each accepted by
  `models.stacking.join_members` over the 28 scored folds at its checkpoint.
- The committed summary `docs/experiments/registry/japan/japan-ensemble-gbm-v1.md` (written by
  `write_summary` through the command) lists the records with every value withheld.

## Alternatives rejected and why

- **LightGBM:** not a dependency (the ticket's context); scikit-learn's histogram trees do the same job here.
- **A per-row offset in the trees:** scikit-learn's trees take no init score per row; weighting each loser by
  q / (1 - q) reaches the same f(x) as the offset model's log loss.
- **scikit-learn's own validation split:** it is random, so a fold would tune on days after some of its training
  days; the inner split is chronological (the latest training days validate).
- **Refitting on the validation days after early stopping:** the refit's iteration count would not be the one
  validated; the early-stopped model predicts.
- **Imputing missing features:** the trees route NaN, and a fill value would be one more modelling choice the
  spec does not freeze.
- **The form frame from 1987:** the flow features exist only from the master frame's first day; rows before it
  would carry no flow feature, so the joined frame starts there and both families share one training window.
- **Only the mining survivors as inputs:** the ticket asks for one big all-feature model; the survivors are the
  mining families' own members.

## What this rules out

The records hold, per member and k, the walk-forward return per ¥100 with its one-sided meeting-bootstrap
interval, the log-loss gain over the final price and the number of meetings; figures withheld. This is a
measurement, not a verdict: a weak member ranks low, and nothing is adopted.

Limits, stated so the members are not over-read:

- The grid is searched in full and each grid point is its own row; `variants_searched` on every row is the
  family's count (8 variants x 2 checkpoints x 4 k), so the leaderboard's shrinkage sees the search.
- The form features are known at 00:00 JST, so they are the same at T-11 and T-6; only the board features and
  the projected price differ between the checkpoints.
- Before 2020 the rows only train; every scored row has a projected price from its own fold's nowcast.

## Leaderboard rows

`leaderboard_backfill` reads `japan-ensemble-gbm-v1`: one Win row per variant x run x checkpoint x k, kind
`member` for the real run and `comparator` for the placebo, selection `predicted_final@T-11` or `@T-6`. They are
built on JRA-VAN and listed here by option id only, unranked here (D21):
`japan-ensemble-gbm-v1/<variant>|<run>@T-<k>|k<k>` for the 8 variants above, run in real, placebo, checkpoint 11,
6 and k in 1.1, 1.25, 1.5, 2.0: 128 rows (64 member, 64 comparator) in the private
`reports/leaderboard-japan.md` after `uv run horsetrack japan leaderboard`. The public `docs/leaderboard/japan.md`
is not regenerated by this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: #812 stacking the `gbm_<variant>_v1-t<k>` members with `board_flow_v1`
and `form_ae_v1`; a `japan-ensemble-gbm-v2` family when the next member group's features are frozen.
