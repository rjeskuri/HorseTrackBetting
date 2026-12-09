# Experiment report: each wave-3 family's marginal gain on the assembled policy (Japan, #1278)

Ticket #1278 (epic #1185), wave 3 of `docs/feature-spec.md` 1.2 under the owner's decisions of 2026-12-07: each
wave-3 family (course_draw #1275, going #1276, field_relative #1277) scored by its **marginal** gain on top of the
assembled wave 1+2 policy with a free coefficient on ln q, with its declared fill (fold mean plus flag); #1215's
frozen choice rule run on each family's fill menu only as a check; then all families jointly. Family
`japan-missing-values-v3` (hypothesis `E1278`), module `studies/missing_values_wave3.py`, reusing
`studies/missing_values.py` (the machinery), `studies/missing_values_run.py` (the store read) and
`studies/missing_values_wave2.py` (wave 2's columns and quarters). **Nothing is adopted as a bet or a model** (D16,
D17, D19): every variant is a registry record, no holdout is opened and no stake follows, and the check changes no
declared fill.

**Every figure is withheld (D21).** The study reads the feature store's concepts (built on JRA-VAN, JRDB and
Team-Nave) and the frame's runs table (JRA-VAN), so the log-loss gains, intervals, coverage shares, ridge picks,
coefficients and counts derived from that data live in the private report and the registry records named below.
This page says what was run, how it was frozen and scored, and the fill the check's frozen rule picked per family
against the declared one; it gives no figure, sign, interval, count of a result or ordering of the variants.

## Owner decisions used

- 2026-12-07 (#1278, recorded in `docs/feature-spec.md` 1.2): from wave 3 on a concept declares fold mean plus
  flag; the per-family fill menu runs only as a check; a family is scored on top of the assembled policy of the
  earlier waves plus a free coefficient on ln q, not against the bare market. Waves 1 and 2 (#1215, #1240) stand.
- 2026-12-07 on #1278: the weather family (#1283) has not landed; it gets the same marginal test on the
  then-assembled policy once it does, as a later run of this frozen protocol. From #1287: jrdb_joa and debut
  declare fold mean with no study behind them, so the check runs the frozen rule on them too.
- The eligibility rule of 2026-12-07 (#1292); #1240's quarters from 2013-Q1 (owner on #1236); feature spec 3; D7
  (meeting-clustered bootstrap, 95% one-sided), D9's 7-day embargo, D14 (holdout days dropped in the scan,
  `LockedHoldout` never opened), D16 and D17, D21.

## Hypothesis

For each wave-3 family, its columns (fold mean plus flag) lower the per-race winner log loss of the base: one
within-race conditional logit holding ln q under a free coefficient (b x ln q) and the eight wave 1+2 families
with their declared fills. The null, the starting point: a family adds nothing the base does not already hold.
**What would show it wrong** (frozen with the spec): the paired, meeting-clustered one-sided 95% lower bound of
the mean gain ll_base - ll_with above 0 over all scored quarters. The check: under #1215's rule (the first fill of
the menu, simplest first, the best fill does not clearly beat) on the same base, does the rule pick the declared
fold mean? A different pick is reported and goes to the owner as a proposed follow-up; nothing switches here.

## Method

- **Pre-registration.** `missing_values_wave3.study_spec()` is frozen on `japan-missing-values-v3` with
  `freeze_family` before the run opens a store file; `score_marginal`, `score_check` and `score_joint` refuse
  (`SpecNotFrozen`) unless the registry holds exactly that spec under that family. The spec holds the base (each
  wave 1+2 family's frozen columns with the fill its Concept declares at T-10, read when the spec is built:
  market `fold_mean`, jrdb `race_mean`, form `fold_mean`, connections `fold_mean`, workouts `fold_mean`,
  body_weight `fold_mean`, pedigree `fold_mean`, attributes `race_mean`), the scored families and the checked
  ones with their columns and declared fill, the menu per family, and #1240's quarters, decision (T-10), ridge
  grid, inner splits, embargo, bootstrap (seed 1215) and choice rule, unchanged.
- **Data.** As #1240 (`missing_values_run.load_eligible`): the feature store at T-10, years 2003 to 2026,
  column-scoped, holdout days dropped in the scan; the outcome and venue from `long/runs`; q the market concept's
  Win share renormalised over the race's priced runners; the #1292 eligibility rule (dropped races listed per
  quarter and reason in the private report); the meeting is the venue on the day.
- **Families** (frozen in the module and committed before the run; at most eight numeric features each, a spread
  of the concept's ideas, none a base column):
  - course_draw: the relative draw and its product with field size, the draw third's win rate, A/E and starts,
    the draw x running-style cell's win rate, A/E and starts.
  - going: the horse's A/E and starts on the going, the going-off interactions with the horse's and the sire's
    going A/E, and the day-of-year sine and cosine with age in months and with female.
  - field_relative: the within-field z-score and rank of the decayed figure, the z-scores of the finish
    percentile, the IDM, the total index, the jockey's and the trainer's A/E, and class x decayed figure.
  - checked only: jrdb_joa (the CID score and its training and stable parts, the LS index, the base-odds ratio,
    the LS-index and CID rank gaps) and debut (`is_debut`, `first_jra_run`).
- **The model.** One within-race conditional logit at the market offset; the base adds ln q as a free column (so
  its coefficient is 1 + b) and every base family's columns filled and flagged by its declared fill; every column
  but ln q standardised on the training rows; per scored quarter the ridge picked by pooled inner chronological CV
  on the frozen grid (every transform refitted inside each inner split), refitted on the outer training rows.
- **Marginal.** Per scored family, base + the family against the base, on every race of each quarter; the mean
  paired gain and D7's bounds per quarter and overall, on all races and on races with and without a missing value
  of the family. One record per family x quarter.
- **Check.** Per scored and checked family, each fill of the menu (fold mean, median, race mean, native NaN) on the
  same base; the frozen rule's pick against the declared fill. One record per family x fill x quarter.
- **Joint.** Base + all three scored families in one model per quarter, against the base and the bare market. One
  record per quarter.
- **Scored quarters** (#1240's): 2013-Q3, 2014-Q3, 2016-Q2, 2018-Q1, 2019-Q3, 2020-Q2, 2020-Q4, 2022-Q1, 2023-Q3,
  2025-Q2, 2026-Q2.

## Variants tried

Three attempts on the local store under the one frozen spec, each `missing_values_wave3.run_study` with
`HORSETRACK_DATA_DIR` set and no resume, development days only (the holdout days dropped in every scan;
`LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB, Team-Nave). Keep everything: all three
attempts' records stay in the registry.

- **`japan-missing-values-v3`** (spec sha256 `143a9a576c5d...`, frozen with `freeze_family` before the first
  attempt opened a store file; the same hash at every attempt, so no new family id).
- **Attempt 1** (2026-12-07, git `fc5993b`): 53 records (33 marginal, 20 check), none failed; the process was
  killed from outside before the check stage finished, so no failure record, outcome or private report.
- **Attempt 2** (2026-12-07 to 2026-12-08, git `e580bed`): 263 records (33 marginal, 220 check, 10 joint), none
  failed; killed by the host's memory-pressure reaper after the 2025-Q2 joint, so the 2026-Q2 joint, the coverage
  panel and the private report were never written. Attempts 1 and 2 read the market store before #1325's rebuild
  (`market/T-10/2003-2026@39787d4d289fa996`).
- **Attempt 3, the run this report reads** (started 2026-12-08T19:59Z, finished 2026-12-09T01:01Z, git `846581c`,
  origin/main with #1325 merged): after the owner's 2026-12-08 decision, the store was rebuilt under #1325's rule
  for unlogged market stamps (Team-Nave's highest-seq poll settles a stamp priced differently elsewhere) and the
  whole study rerun from the start, detached from the Claude session. 264 records (marginal: 11 quarters x 3
  families; check: 11 quarters x 5 families x 4 fills; joint: one per quarter), none failed. Store builds
  `market/T-10/2003-2026@cca89fd1391a45c4` (the #1325 rebuild), `jrdb/T-10/2003-2026@1dca6907dfeafc5a`,
  `form/T-10/2003-2026@45d8aa7b184b41fb`, `connections/T-10/2003-2026@6d9ad180b91f6da9`,
  `workouts/T-10/2003-2026@0d00f6e8a0e45780`, `body_weight/T-10/2003-2026@4141cd23e8b97773`,
  `pedigree/T-10/2003-2026@f446462b11330a7f`, `attributes/T-10/2003-2026@6d98bb020cec56e3`,
  `course_draw/T-10/2003-2026@9540a1cce3ea89c3`, `going/T-10/2003-2026@c965551b4446fcff`,
  `field_relative/T-10/2003-2026@509a1af52713c4ce`, `jrdb_joa/T-10/2003-2026@3dfde838736db452`,
  `debut/T-10/2003-2026@2240cee235367f7e`, `long/runs/2003-2026@a55b9d275df96369`. Private report (written
  through `write_report`)
  `$HORSETRACK_DATA_DIR/reports/missing-values/japan-missing-values-v3-143a9a576c5d5ebb.md`. Registry summary
  `docs/experiments/registry/japan/japan-missing-values-v3.md` (values withheld; it lists every attempt's
  records).

The variants: per scored family (course_draw, going, field_relative), base + the family against the base on
every scored quarter; per scored and checked family (also jrdb_joa and debut), each fill of the menu on the same
base on every scored quarter; and the joint on every scored quarter. Their gains over the base (and the joint's
over the market), overall, by quarter and on races with and without a missing value, with their one-sided
intervals, the ridge picked, the coefficients, the calibration by band, the dropped races and the coverage panel
are in the private report (D21).

**The check: the frozen rule's pick against the declared fill** (fold mean plus flag for every family; the check
changes no declared fill, `Concept.fill` is untouched):

| family | declared | check pick | agrees |
| --- | --- | --- | --- |
| course_draw | `fold_mean` | `race_mean` | no |
| going | `fold_mean` | `fold_mean` | yes |
| field_relative | `fold_mean` | `fold_mean` | yes |
| jrdb_joa | `fold_mean` | `fold_mean` | yes |
| debut | `fold_mean` | `fold_mean` | yes |

Under the rule, a pick later on the menu than the first fill means the best fill clearly beat every simpler fill
on the family's menu; a pick of the first fill means no fill clearly beat it. course_draw's pick differs from its
declared fill, so it goes to the owner as a proposed follow-up (below); no fill is switched here. Nothing more
about the size or direction of any marginal, check or joint gain is stated here.

## Alternatives rejected and why

- **Scoring a family against the bare market.** The owner's decision of 2026-12-07: the families overlap, so a
  solo gain over the market overstates a family; and the calibration baseline gains on its own, so without b x ln q
  in the base a feature would be credited with the favourite-longshot correction.
- **Switching a fill by the check.** The declared fill is the owner's rule from wave 3 on; the check is reported,
  and a different pick goes to the owner as a proposed follow-up.
- **Every feature of each concept.** field_relative declares 24 features, course_draw and going 10, jrdb_joa 17;
  as in #1215 and #1240, at most eight numeric features per family are frozen. jrdb_joa's bulletin-board marks and
  returns and its LS evaluation and EM fields are left out: mostly missing in the store and partly coded.
- **The weather family.** Not landed (#1283); a later run of this protocol.
- **A tree model for native NaN, a model-based imputer, T-3.** As in #1215 and #1240.

## What this rules out

Withheld (D21) beyond the check's picks: the marginal and joint gains, intervals and coverage live in the private
report and the registry records. The study speaks for the frozen columns at T-10 on the conditional logit only;
not for T-3, a tree model, features of these concepts outside the frozen columns, or the weather family.

## Leaderboard rows

None. The study compares feature families against a base model by log loss, not options with a return per ¥100
for play.

## Follow-ups filed

- course_draw's check pick: the frozen rule picks `race_mean` against the declared `fold_mean`. Proposed
  follow-up #1339 for the owner to decide whether course_draw keeps fold mean plus flag or
  switches; nothing is switched here (feature-spec 1.2, from wave 3 on).
- The weather family (#1283): once it lands, the same marginal test on the then-assembled policy, as a later run
  of this ticket's frozen protocol (owner, 2026-12-07 on #1278).

## course_draw's fill: the owner's decision (2026-12-09, #1339)

course_draw keeps `fold_mean` plus flag, its declared fill. The check under #1215's frozen rule picked
`race_mean`; on #1339 the owner decided against switching (2026-12-09). The owner's rule: keep `fold_mean` unless
the paired lower bound of #1278 clearly preferred another fill, and it did not (`race_mean`'s overall gain and
lower bound are within noise of `fold_mean`'s; the figures stay in the private report's check section).
`native_nan` stays a variant on the GBM side (#1338). No code or frozen spec changes.
