# Experiment report: training from 2003 with an era term against from 2014-06-07, on a basic conditional logit (Japan, #1216)

Ticket #1216 (epic #1185). Family `japan-training-span-v1` (hypothesis `E1216`), modules
`studies/training_span.py` (the machinery) and `studies/training_span_run.py` (the run on the store), command
`horsetrack japan training-span`. **Nothing is adopted** (D16, D17, D19): both spans are registry records, no
holdout is opened and no stake follows.

**Every figure is withheld (D21).** The runs table the study reads (the frame's `long/runs`, #907) is built from
the JRA-VAN store, so the log-loss gains, intervals, returns, ridge picks, coefficients and the verdict live in the
private report and the registry records named below. This report says what was run, how it was frozen and scored,
and where each result is; it gives no figure, sign, count of a result or verdict.

## Owner decisions used

- The owner's request of 2026-12-05 (#1216): test on a basic regression model whether taking out the data before
  2014-06-07 helps or hurts the scores, before the bigger models.
- D7 (meeting-clustered bootstrap, 95% one-sided, `config/scoring.yaml`), D9 (quarterly expanding walk-forward
  folds with a 7-day embargo, `config/folds.yaml`), D10 as amended (final prices read in every era), D14 (holdout
  days dropped in the scan, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 as amended
  2026-12-05 (research scoring uncapped, flat ¥100), D21, and `docs/feature-spec.md` (#1209) for the feature
  definitions (debut as the flag of the structurally undefined history features, 1.2).

## Hypothesis

The races before the 2014-06-07 takeout reform carry information a model of the later races can use once their
different market is allowed for, so training from 2003 with an `era x ln q` term predicts the later races at least
as well as training from 2014-06-07 only. The null, the starting point: the span makes no difference. **What
would show it wrong** (frozen with the spec): the paired per-race winner log-loss gain of `from_2003` over
`from_2014` on the same later races, over all scored quarters, with its one-sided 95% meeting-bootstrap bounds;
`from_2003` when the lower bound is above 0, `from_2014` when the upper bound is below 0, otherwise no difference.

## Method

- **Pre-registration.** `training_span_run.study_spec()` (the model, the six features, D9's scheme, the first test
  quarter, the ridge grid, the inner splits, D7's bootstrap with seed 1216, the return rule's `min_edge`, the
  shrinkage prior and the data rules) is frozen on `japan-training-span-v1` with `freeze_family` before any store
  file is opened; `score_study` refuses (`SpecNotFrozen`) unless the registry holds exactly that spec.
- **Data.** The frame's `long/runs/<year>.parquet`, every built year, column-scoped (eight columns), through
  `holdout.development_filter` so no holdout day is materialised; JRA runs not scratched. The form history reaches
  back to 1954; the modelled rows are the JRA runners from 2003-01-01 with a final Win price, in races with at
  least two of them. `won` is a first place (a dead heat's co-winners each count 1/k); the meeting is the venue on
  the day. NAR and overseas form runs are left out of the history (their fields are partial in the table, so a
  finishing position could not be scaled by the field).
- **Features** (frozen, each from the horse's strictly earlier race days only): `debut`, `log_starts`,
  `log_days_since`, `last_finish_pct`, `win_rate_shrunk` (shrunk toward 0.07 with 5 pseudo-starts, fixed
  constants) and `last_ln_q`. The history features are missing on a debut (flagged by `debut`) and contribute
  zero after standardisation.
- **The model.** A within-race conditional logit, u = ln q + f(x), ln q (normalised 1/final Win odds) an offset at
  coefficient 1, features standardised on each training set, ridge-penalised. `from_2003` adds
  `era x ln q` (era = race before 2014-06-07), unstandardised and penalised with the rest; `from_2014` trains on
  races from 2014-06-07 only.
- **Penalty.** Per fold and span, the ridge on the frozen grid with the lowest pooled inner-validation winner log
  loss over three chronological inner splits (contiguous day blocks, each standardised on its own training rows,
  with D9's embargo); a ridge whose fit fails scores an infinite loss.
- **Folds.** D9's quarterly expanding walk-forward folds; every test quarter from 2016-Q1 to the last development
  day, all after 2014-06-07, so both spans are refitted on each fold and **scored on the same test races**. A fold
  where either span fails is recorded failed for both and left out of the paired scores.
- **Scoring.** Per race the winner log loss of the market (q), of `from_2003` and of `from_2014`; the paired gains
  `from_2003` vs market, `from_2014` vs market and `from_2003` vs `from_2014`, overall and by quarter, with D7's
  bounds; secondary, the return per ¥100 at the final price of a flat Win bet on every runner with p x O >= 1.0.
- **Records.** One registry record per fold x span (status, the fold's gain over the market with its bounds;
  ridge, coefficients and inner-CV losses in its notes), every one marked with the licensed source `jravan`; a
  crash after the freeze is a failed record per span.

## Variants tried

One run on the local store, 2026-12-05, `horsetrack japan training-span` with `HORSETRACK_DATA_DIR` set, development
days only (the holdout days dropped by `holdout.development_filter`; `LockedHoldout` never opened), every record
licensed (JRA-VAN):

- **`japan-training-span-v1`** (spec sha256 `b5d3af6fe8cf...`, frozen before the run opened a store file): 88
  records (44 test quarters, 2016-Q1 to 2026-Q4, x 2 spans), none failed; the records carry git `5b82261` (this
  branch's head, the study code committed before the run). Store build `long/runs/1954-2026@261199af46df50c9`.
  Private report `$HORSETRACK_DATA_DIR/reports/training-span/japan-training-span-v1-b5d3af6fe8cf5136.md`.
  Registry summary `docs/experiments/registry/japan/japan-training-span-v1.md` (values withheld).

The variants: `from_2003` (2003 on, with `era x ln q`) and `from_2014` (2014-06-07 on), each on every fold. Each
one's gain over the market, the paired gain between them, by quarter and overall with their one-sided intervals,
the flat-rule returns with their intervals, the ridge picked and the coefficients per fold are in the private
report (D21).

## Alternatives rejected and why

- **A from-2003 span without the era term.** The ticket fixes the long span with `era x ln q`: the reform changed
  the takeout and so the slope of the market, and pooling the eras without the term would test a model nobody
  would use.
- **Recency weights or a year trend.** Not asked; they would blur the span question into a weighting question. A
  follow-up can test them on the winning span.
- **Test quarters from 2014-Q3 (the first after the reform).** The short span would have almost no training rows
  on the first folds, so the comparison would be a sample-size test; from 2016-Q1 it has at least six quarters.
- **The country scheme's first test quarter (2020-Q1).** Fewer scored quarters; the earlier start spans more of
  the post-reform years at no cost to the short span.
- **Feature-store concepts (wave 1, #1211).** Only the debut concept is built; the form features are derived here
  from the runs table under the spec's definitions so the study does not wait on the store's later waves.
- **NAR and overseas runs in the form history.** Their races appear in the runs table only through the JRA-linked
  horses, so a finishing position cannot be scaled by the field and ln q is undefined.
- **A tuned return rule.** The return read is secondary and frozen (p x O >= 1.0); tuning it would add variants to
  a study about the training span.

## What this rules out

Withheld (D21): the gains, their intervals, the returns and the verdict are in the private report and the registry
records named above; this public report gives none. Read against the frozen rule, the verdict says whether the
bigger models should train from 2003 with the era term or from 2014-06-07 for this model class and feature set;
it does not speak for models with other features or a different market input.

## Leaderboard rows

None. The study compares two training spans of one model, not options with a return per ¥100 for play; the flat
rule's return is a descriptive secondary read. The rows come when the bigger models train on the chosen span and
score their bets at the final price.

## Follow-ups filed

Proposed, not filed (the owner files tickets):

- The bigger models' training span set from this study's verdict (private report), the era term kept or dropped
  with it, their records citing `japan-training-span-v1`.
- Recency weights or a year trend tested on the chosen span (rejected above as out of scope here).
- The frozen ridge grid's range checked against the per-fold picks in the private report; a widened grid is a new
  family (v2), v1 kept in the record.
- The span question re-run on the feature store's form concepts once its later waves are built (#1211), in place
  of the form features derived here from the runs table.
