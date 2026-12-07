# Experiment report: the fill per feature family, wave 2 (Japan, #1240)

Ticket #1240 (epic #1185), wave 2 of `docs/feature-spec.md` 1.2 "The preliminary study": the protocol frozen in
#1215 (`docs/experiments/missing-values-japan.md`) run on the wave-2 families, connections, workouts,
body_weight, pedigree and attributes, then the assembled policy of all eight families jointly. Family
`japan-missing-values-v2` (hypothesis `E1240`), module `studies/missing_values_wave2.py`, reusing
`studies/missing_values.py` (the machinery) and `studies/missing_values_run.py` (the store read and the report).
**Nothing is adopted as a bet or a model** (D16, D17, D19): every variant is a registry record, no holdout is
opened and no stake follows. The one output used downstream is each wave-2 concept's `Concept.fill`
(`features/registry.py`), the fill the frozen rule picked.

**Every figure is withheld (D21).** The study reads the feature store's concepts (built on JRA-VAN, JRDB and
Team-Nave: the wave-1 families, and JRDB's CYB and CHA inside workouts) and the frame's runs table (JRA-VAN), so
the log-loss gains, intervals, coverage shares, ridge picks, coefficients and counts derived from that data live
in the private report and the registry records named below. This page says what was run, how it was frozen and
scored, and the fill the frozen rule chose per family (which the feature registry carries in code); it gives no
figure, sign, interval, count of a result or ordering of the other variants.

## Owner decisions used

- The feature grill of 2026-12-05 (#1209, `docs/feature-spec.md` 1.2): no blanket fill; the fill is chosen per
  family by the preliminary study, one family at a time against a fixed base, then the assembled policy jointly.
- The owner on #1236: the connections priors were tuned on rides before 2013-01-01, so every scored quarter of
  this study is on or after 2013-Q1 (the two earlier pre-registered quarters, 2008-Q2 and 2011-Q1, are dropped;
  the training rows still expand from 2003).
- Feature spec 3 (models read only the store); D7 (meeting-clustered bootstrap, 95% one-sided,
  `config/scoring.yaml`), D9's 7-day embargo (`config/folds.yaml`), D14 (holdout days dropped in the scan,
  `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D21.

## Hypothesis

For each wave-2 family, how the missing values are filled changes the per-race winner log loss of the market plus
the family's features. The null, the starting point: the fill makes no difference, so the simplest fill on the
menu is the one to carry. **What would show it wrong** (frozen with the spec, as in #1215): for a family, the
variant with the lowest mean winner log loss clearly beating (paired, meeting-clustered, one-sided 95% lower bound
above 0) every simpler fill on the family's menu; the choice is the first fill of the menu, simplest first, that
the best fill does not clearly beat. The joint stage changes no fill: it measures the assembled policy of all
eight families in one model against the market, a record for the next models, not a second choice.

## Method

- **Pre-registration.** `missing_values_wave2.study_spec()` is frozen on `japan-missing-values-v2` with
  `freeze_family` before the run opens a store file; stage 1 (`missing_values.score_study`) and stage 2
  (`score_joint`) both refuse (`SpecNotFrozen`) unless the registry holds exactly that spec under that family. The
  spec holds the staged families and their features, each family's menu in simplicity order, the scored quarters,
  the decision T-10, the ridge grid, the inner splits, the embargo, D7's bootstrap with seed 1215, the choice rule,
  the data rules, and for stage 2 the fixed part (wave 1's frozen features per family with the fill its Concept
  declares: market `fold_mean`, jrdb `race_mean`, form `fold_mean`) and the joint procedure. Everything but the
  families, the menus, the quarters, the fixed part and the identity is wave 1's frozen value
  (`missing_values_run.study_spec()`, whose spec hash is unchanged by this ticket).
- **Data.** As #1215: the feature store at T-10, years 2003 to 2026, column-scoped, holdout days dropped in the
  scan; the outcome and the venue from the frame's `long/runs` through `holdout.development_filter`; q the market
  concept's Win share at the decision renormalised over the race's runners holding one; a race needs two such
  runners and a winner among them; the meeting is the venue on the day. The frame holds the fixed and the staged
  families' columns, merged on the runner keys.
- **Families** (frozen in the module and committed before the run; at most eight numeric features each, a spread
  of the concept's ideas):
  - connections: the jockey's overall win rate and A/E, the jockey's A/E on the race's surface and distance band,
    the trainer's overall win rate and A/E, the trainer's A/E after a layoff and by the horse's run index with
    him, and the jockey-trainer pair's A/E.
  - workouts: the count in the last 28 days, the days since the last workout, the final furlong against par
    (latest, best and trend), the 28-day count against the trainer's usual, JRDB's CYB training evaluation (code
    1) and CHA effort (all out).
  - body_weight: all five features, the announced weight, its change from the last run, its deviation from the
    horse's decayed normal and that deviation's z-score, and `first_weigh_in`.
  - pedigree: the sire's win rate and A/E in the race's cell, the dam sire's A/E, the sire's A/E on debut and in
    the first three runs, the dam's produce A/E, the breeder's A/E and the sale price relative to its sale.
  - attributes: age in months, female, career starts, class reached and log win prize, the owner's A/E, the stable
    size and NAR history.
- **The menu** (frozen order): the training-fold mean plus flag, the training median plus flag, the race mean plus
  flag (training-median fallback), native NaN. **No family has the neutral fill**: a wave-2 NaN is history absent,
  not published, not yet available or a source not yet existing; an observed absence already carries its 0 in the
  store (the workout counts are 0 in an observed window without one), and a 0 for an unobserved window would be
  synthesised (spec 1.2). A neutral after centring is the fold mean, already on the menu.
- **Stage 1** (one family at a time against the fixed base): exactly #1215's procedure, model, baselines (market,
  calibration, flags), folds, transforms, scoring and records, per wave-2 family.
- **Stage 2** (the assembled policy jointly): one within-race conditional logit at the market offset holding every
  family's columns, the wave-1 families with their fixed fill and the wave-2 ones with stage 1's choice, each
  family's columns filled and flagged by its fill and standardised on the training rows; per scored quarter the
  ridge picked by the same pooled inner chronological CV (every transform refitted inside each inner split), the
  pipeline refitted on the outer training rows, scored on every race of the quarter; the paired gain over the
  market overall, by quarter and on races with and without a missing value, with D7's bounds, and the calibration
  by band. One record per quarter.
- **Scored quarters** (pre-registered in #1215, filtered from 2013-Q1): 2013-Q3, 2014-Q3, 2016-Q2, 2018-Q1,
  2019-Q3, 2020-Q2, 2020-Q4, 2022-Q1, 2023-Q3, 2025-Q2, 2026-Q2.

## Variants tried

One run on the local store, 2026-12-07, `missing_values_wave2.run_study` with `HORSETRACK_DATA_DIR` set,
development days only (the holdout days dropped in every scan; `LockedHoldout` never opened), every record
licensed (JRA-VAN, JRDB, Team-Nave):

- **`japan-missing-values-v2`** (spec sha256 `9b4f4e3e161d...`, frozen before the run opened a store file): 396
  records (stage 1: 11 quarters x 35 family-variants, 7 per family; stage 2: one joint record per quarter, 11),
  none failed; the records carry git `8e2068a` (this branch, the study code and the frozen columns committed
  before the run). Store builds `market/T-10/2003-2026@39787d4d289fa996`, `jrdb/T-10/2003-2026@1dca6907dfeafc5a`,
  `form/T-10/2003-2026@45d8aa7b184b41fb`, `connections/T-10/2003-2026@6d9ad180b91f6da9`,
  `workouts/T-10/2003-2026@0d00f6e8a0e45780`, `body_weight/T-10/2003-2026@4141cd23e8b97773`,
  `pedigree/T-10/2003-2026@dad22a090d22a6d4`, `attributes/T-10/2003-2026@6d98bb020cec56e3`,
  `long/runs/2003-2026@a55b9d275df96369`. Private report
  `$HORSETRACK_DATA_DIR/reports/missing-values/japan-missing-values-v2-9b4f4e3e161d6124.md`. Registry summary
  `docs/experiments/registry/japan/japan-missing-values-v2.md` (values withheld).

The variants per wave-2 family: the three baselines (market, calibration, flags) and the menu (fold mean, median,
race mean, native NaN), each on every scored quarter; and the joint model on every scored quarter. Their gains
over the market, overall, by quarter and on races with and without a missing value, with their one-sided
intervals, the ridge picked, the coefficients, the calibration by band and the coverage panel are in the private
report (D21).

**The fill the frozen rule chose** (carried as `Concept.fill` in each concept module): connections `fold_mean`,
workouts `fold_mean`, body_weight `fold_mean`, pedigree `fold_mean`, attributes `race_mean`. Under the rule, a
choice later on the menu than the first fill means the best fill clearly beat every simpler fill on the family's
menu; a choice of the first fill means no fill clearly beat it. Nothing more about the size or direction of any
gain, or of the joint model's, is stated here.

## Alternatives rejected and why

- **Every feature of each concept.** Connections declares 80 features, pedigree 33, workouts 20, attributes 15;
  as in #1215, at most eight numeric features per family, spread over the concept's ideas, are frozen instead
  (body_weight's five are all in).
- **The neutral fill for counts, A/E or differences from a reference.** A missing count here is an unobserved
  window, not an observed zero; an A/E's 1 or a par difference's 0 for a runner without history would assert a
  value the store does not hold. Kept off the menus (see the menu above).
- **Scoring the quarters before 2013.** The connections priors were tuned on rides before 2013-01-01 (owner,
  #1236); a scored quarter there would read the tuning sample.
- **A second choice from the joint stage.** Step 3 assembles the policy and measures it jointly; changing a fill
  there would be a second, unfrozen search. The joint stage is recorded, the fills stay stage 1's.
- **A tree model for native NaN, a model-based imputer, T-3.** As in #1215: confounds the fill with the model
  form, kept for a material gap, one decision time first.

## What this rules out

Withheld (D21) beyond the choice itself: the gains, intervals and coverage live in the private report and the
registry records. Read against the frozen rule, the choice says which fill the wave-2 families carry into the
next models (`Concept.fill`); it does not speak for T-3, for a tree model's native missing-value handling, for
features of these concepts outside the frozen columns, or for jrdb_joa (not in either wave).

## Leaderboard rows

None. The study compares fills of feature families against the market by log loss, not options with a return per
¥100 for play.

## Follow-ups filed

Proposed, not filed (the owner files tickets):

- The same study for jrdb_joa, and at T-3.
- Native NaN on a tree model, once the model form is decided with the owner.
- A model-based imputer for a family where the private report shows the cheap fills leave a material gap.
