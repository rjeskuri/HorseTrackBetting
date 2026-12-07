# Experiment report: the fill per feature family, chosen by test (Japan, #1215)

Ticket #1215 (epic #1185), wave 1 of `docs/feature-spec.md` 1.2 "The preliminary study". Family
`japan-missing-values-v1` (hypothesis `E1215`), modules `studies/missing_values.py` (the machinery) and
`studies/missing_values_run.py` (the run on the feature store). **Nothing is adopted as a bet or a model** (D16,
D17, D19): every variant is a registry record, no holdout is opened and no stake follows. The one output used
downstream is each wave-1 concept's `Concept.fill` (`features/registry.py`), the fill the frozen rule picked.

**Every figure is withheld (D21).** The study reads the feature store's market, jrdb and form concepts (built on
JRA-VAN, JRDB and Team-Nave) and the frame's runs table (JRA-VAN), so the log-loss gains, intervals, coverage
shares, ridge picks, coefficients and counts derived from that data live in the private report and the registry
records named below. This page says what was run, how it was frozen and scored, and the fill the frozen rule
chose per family (which the feature registry carries in code); it gives no figure, sign, interval, count of a
result or ordering of the other variants.

## Owner decisions used

- The feature grill of 2026-12-05 (#1209, `docs/feature-spec.md` 1.2): no blanket fill; every feature keeps NaN
  plus a reason in the store, and the fill is chosen per family by a preliminary study whose seven steps this
  study follows.
- Feature spec 2.1 as amended 2026-12-06 (one official-board stream, the as-of market at the decision) and 3
  (models read only the store).
- D7 (meeting-clustered bootstrap, 95% one-sided, `config/scoring.yaml`), D9's 7-day embargo
  (`config/folds.yaml`), D14 (holdout days dropped in the scan, `LockedHoldout` never opened), D16 and D17 (rank,
  not adopt), D21.

## Hypothesis

For each wave-1 family (market, jrdb, form), adding the family's features to the as-of market changes the
per-race winner log loss, and how the missing values are filled changes it further. The null, the starting
point: the fill makes no difference, so the simplest fill on the menu is the one to carry. **What would show it
wrong** (frozen with the spec): for a family, the variant with the lowest mean winner log loss clearly beating
(paired, meeting-clustered, one-sided 95% lower bound above 0) every simpler fill on the family's menu; the
choice is the first fill of the menu, simplest first, that the best fill does not clearly beat.

## Method

- **Pre-registration.** `missing_values_run.study_spec()` (the families and their features, each family's menu in
  simplicity order, the neutral values, the development quarters, the decision T-10, the ridge grid, the inner
  splits, the embargo, D7's bootstrap with seed 1215, the choice rule and the data rules) is frozen on
  `japan-missing-values-v1` with `freeze_family` before the run opens a store file; `score_study` refuses
  (`SpecNotFrozen`) unless the registry holds exactly that spec.
- **Data.** The feature store at T-10 (`<store>/<concept>/T-10/<YYYY>.parquet`), years 2003 to 2026,
  column-scoped, holdout days dropped in the scan (`store.development_days`); the outcome (`finish_pos == 1`, dead
  heats co-win) and the venue from the frame's `long/runs`, through `holdout.development_filter`. The as-of market
  q is the market concept's Win share at the decision (`win_ln_share_t10`), renormalised over the race's runners
  holding one; a race needs two such runners and a winner among them. The meeting is the venue on the day.
- **Families** (frozen; eight numeric features each, chosen from the concept's declarations to mix the spec's
  missing reasons):
  - market: the Win phases open to morning, morning to T-60, T-60 to T-20 and T-20 to T-10, the 10-minute Win
    velocity, and the cross-pool log gaps at the decision of Place (low end), Quinella and Wide (Wide has no
    carrier before Team-Nave's start, 2020-09-26).
  - jrdb: the KYI IDM, total, jockey, info, training and ten indices, the base-odds log ratio and the IDM rank gap.
  - form: the last run's finish percentile, ln odds and speed figure, the decayed finish percentile, figure and
    form-vs-market, the figure trend and the early-position style.
- **The menu** (feature-spec 1.2 step 3, `features.registry.Fill`, in the frozen simplicity order): the
  training-fold mean plus flag, the training median plus flag, the race mean plus flag (training-median fallback
  when the whole race misses), the natural neutral plus flag (market only: 0, no move or no gap; jrdb indices and
  form history have no natural neutral, and a neutral after centring is the mean), and native NaN. Every flag is
  true exactly where the value was missing; a training column without any value fills 0.
- **Baselines** (step 4): market only (p = q), a fitted market calibration (b x ln q added), the market plus the
  family's missingness flags; each menu fill is the fourth baseline, the market plus the family's values and
  flags.
- **The model.** A within-race conditional logit, u = ln q + f(x), ln q an offset at coefficient 1, the columns
  standardised on the training rows, ridge-penalised. Native NaN in this linear model is a missing value
  contributing 0 after centring, with no flag; no tree model is fitted here (see the alternatives).
- **Folds and transforms** (steps 2 and 5). Thirteen pre-registered development quarters, 2008-Q2 to 2026-Q2:
  before the 2014-06-07 reform, around it, before and after Team-Nave's start and the recent years, all before the
  holdout. Each quarter is scored on every race in it and trained on every row at least 7 days before its first
  day (expanding from 2003), so races and days are never split. The ridge per family x variant x quarter is the
  grid value with the lowest pooled winner log loss over two chronological inner splits of the training rows,
  every learned transform (the fill's statistic, the standardiser) refitted inside each inner split; the chosen
  pipeline is refitted on the outer training rows.
- **Scoring** (step 6). Per race the winner log loss (a dead heat averaged over its winners) of the market and of
  every variant; the paired gain over the market overall, by quarter and on races with and without a missing value
  of the family, with D7's meeting-clustered one-sided bounds. A variant without a finite probability for a
  runner is refused, so no variant gains by dropping races. The coverage panel per family by year and by market
  band (missing share, whole-race against partial-field absence) is in the private report, and so is the
  calibration by band: per family and variant (the market's p = q included), the runners, mean p and observed win
  rate in each band of the variant's own pooled out-of-sample p (the market bands' edges). Reporting only; the
  rule does not read it.
- **Records.** One registry record per family x variant x quarter (status, the quarter's gain over the market
  with its bounds; ridge, inner-CV losses and coefficients in its notes), every one marked with the licensed
  sources; a family-quarter where any variant fails is recorded failed for every variant and left out; a crash
  after the freeze is a failed record per family.

## Variants tried

One run on the local store, 2026-12-07, `missing_values_run.run_study` with `HORSETRACK_DATA_DIR` set,
development days only (the holdout days dropped in every scan; `LockedHoldout` never opened), every record
licensed (JRA-VAN, JRDB, Team-Nave):

- **`japan-missing-values-v1`** (spec sha256 `4cf67dfe5c9e...`, frozen before the run opened a store file): 286
  records (13 quarters x 22 family-variants: market 8, jrdb 7, form 7), none failed; the records carry git
  `46527cb` (this branch, the study code committed before the run). Store builds
  `market/T-10/2003-2026@39787d4d289fa996`, `jrdb/T-10/2003-2026@1dca6907dfeafc5a`,
  `form/T-10/2003-2026@45d8aa7b184b41fb`, `long/runs/2003-2026@a55b9d275df96369`. Private report
  `$HORSETRACK_DATA_DIR/reports/missing-values/japan-missing-values-v1-4cf67dfe5c9e2713.md`. Registry summary
  `docs/experiments/registry/japan/japan-missing-values-v1.md` (values withheld).
- **Rerun, same family and frozen spec** (2026-12-07, git `26b33f3`): the review asked for calibration by band,
  which needs the pooled out-of-sample predictions the first run did not keep, so the study was run again on the
  same store builds with the spec unchanged (sha256 `4cf67dfe5c9e...`). It appended another 286 records (none
  failed) under the same family; every run stays a record. The fills it chose are the first run's, and it
  rewrote the private report above, now with the calibration table.

The variants per family: the three baselines (market, calibration, flags) and the family's menu (market: fold
mean, median, race mean, neutral, native NaN; jrdb and form: fold mean, median, race mean, native NaN), each on
every quarter. Their gains over the market, overall, by quarter and on races with and without a missing value,
with their one-sided intervals, the ridge picked, the coefficients and the coverage panel are in the private
report (D21).

**The fill the frozen rule chose** (carried as `Concept.fill` in each concept module): market `fold_mean`, jrdb
`race_mean`, form `fold_mean`. Under the rule, a choice later on the menu than the first fill means the best fill
clearly beat every simpler fill on the family's menu; a choice of the first fill means no fill clearly beat it.
Nothing more about the size or direction of any gain is stated here.

## Alternatives rejected and why

- **Every feature of each concept.** Market declares 200 features, jrdb 127, form 64; a fill study over all of
  them on the 16 GB Mac would cost memory and time without changing what a fill does to a feature with a given
  missing reason. Eight numeric features per family, mixing the reasons that apply, are frozen instead.
- **JRDB codes as categories.** A category's missing value is its own level, not a fill question; the study keeps
  the numeric indices.
- **A tree model for native NaN.** Feature spec 1.2 names native NaN "for the GBM". Comparing a gradient-boosted
  model against conditional logits would confound the fill with the model form, which is decided later with the
  owner; here native NaN is scored in the same linear model (a missing value at the centre, no flag). The GBM's
  own missing-value handling is a follow-up.
- **A model-based imputer or a segment model.** Step 3 keeps them for a family where the cheap options leave a
  material gap; they are a follow-up only where the private report shows one.
- **The joint policy of all families.** Step 3 runs one family at a time against a fixed base first; the
  assembled policy is a follow-up.
- **T-3.** Step 2 runs one decision time first, T-10.

## What this rules out

Withheld (D21) beyond the choice itself: the gains, intervals and coverage live in the private report and the
registry records. Read against the frozen rule, the choice says which fill the wave-1 families carry into the
next models (`Concept.fill`); it does not speak for the concepts outside wave 1, for T-3, for a tree model's
native missing-value handling, or for features of these concepts outside the frozen eight.

## Leaderboard rows

None. The study compares fills of feature families against the market by log loss, not options with a return per
¥100 for play. The rows come when the models built on these families score their bets at the final price.

## Follow-ups filed

Proposed, not filed (the owner files tickets):

- The joint policy (every wave-1 family filled as chosen, together against the market), step 3's second stage.
- Native NaN on a tree model, once the model form is decided with the owner.
- The same study at T-3, and for the concepts of the later waves (connections, body weight, workouts, pedigree,
  attributes, jrdb_joa). (Later waves: #1240. T-3: run by #1272, `docs/experiments/missing-values-t3-japan.md`.)
- A model-based imputer for a family where the private report shows the cheap fills leave a material gap.
