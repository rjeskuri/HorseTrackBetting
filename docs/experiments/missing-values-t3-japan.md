# Experiment report: the fill per feature family at T-3 (Japan, #1272)

Ticket #1272 (epic #1185): the missing-value study's frozen protocol (#1215,
`docs/experiments/missing-values-japan.md`; wave 2 #1240, `docs/experiments/missing-values-wave2-japan.md`) rerun
at T-3, the placer's decision time, for every family whose T-3 store differs from its T-10 store. Families
`japan-missing-values-t3-v1` (wave 1's spec at T-3) and `japan-missing-values-t3-v2` (wave 2's spec at T-3, which
holds the joint stage), hypothesis `E1272`, module `studies/missing_values_t3.py`, reusing
`studies/missing_values.py`, `studies/missing_values_run.py` and `studies/missing_values_wave2.py`. **Nothing is
adopted as a bet or a model** (D16, D17, D19): every variant is a registry record, no holdout is opened and no
stake follows. The one output used downstream is the fill per decision time each concept declares
(`Concept.fill` at T-10, `Concept.fill_by_decision` where T-3 chose otherwise, read through
`Concept.fill_at(decision)`).

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave) and
the frame's runs table (JRA-VAN). The log-loss gains, intervals, coverage, ridge picks, coefficients and the
counts of the store comparison live in the private report and the registry records named below. This page says
what was run, how it was frozen, which families were in scope and why (in words), and the fill the frozen rule
chose; it gives no figure, sign, interval, count or ordering of the other variants.

## Owner decisions used

- The feature grill of 2026-12-05 (#1209, `docs/feature-spec.md` 1.2): the fill is chosen per family by the
  preliminary study, one family at a time against a fixed base, then jointly; one decision time first (T-10),
  T-3 after.
- The owner on #1236 (scored quarters of wave 2 from 2013-Q1), carried in wave 2's frozen spec unchanged.
- Feature spec 3 (models read only the store); D7, D9, D14, D16, D17, D21, as in #1215 and #1240.

## Hypothesis

For each family whose store differs between the two decision times, the fill chosen at T-10 may not be the one
the frozen rule chooses at T-3. The null, the starting point: the T-3 choice equals the T-10 one. **What would
show it wrong**: the frozen rule (the first fill of the menu, simplest first, the best fill does not clearly beat;
paired, meeting-clustered, one-sided 95%) picking a different fill at T-3. The joint stage changes no fill: it
measures the assembled T-3 policy against the T-3 market.

## Method

- **Pre-registration.** `wave_one_spec()` is `missing_values_run.study_spec()` and `wave_two_spec()` is
  `missing_values_wave2.study_spec()`, each changed only in the identity (family, hypothesis, ticket), the decision
  (T-3) and one added key, "scope", the scope rule below. Both were frozen with `freeze_family` (git `c4a91b4`,
  the study code committed before the run) before the run opened a store file; everything else (families and
  their frozen columns, menus, quarters, model, ridge grid, inner splits, embargo, bootstrap and seed, choice rule,
  data rules, wave 2's fixed part and joint procedure) is the T-10 studies' frozen value.
- **Scope rule** (frozen in the spec): a family (wave 1's, and wave 2's staged) is rerun at T-3 when its frozen
  study columns in the T-3 store differ from the T-10 store over development days: a runner present at one
  decision only, or among the runners at both a value, a missingness or a missing reason (`<column>__reason`)
  that differs (`store_difference`, summed per year by `compare_store`, column-scoped, holdout days dropped in the
  scan).
- **Data.** As #1215 and #1240 at the T-3 store: q is the market concept's Win share at T-3
  (`win_ln_share_t3`), renormalised over the race's runners holding one; one frame of all eight families'
  columns.
- **Stage 1** for the in-scope families only, each under its wave's T-3 family, exactly #1215's procedure.
- **Stage 2** (the joint), under `japan-missing-values-t3-v2`: wave 2's frozen joint procedure with every
  in-scope family at its T-3 choice and every other family at its declared T-10 fill.

## The store comparison (T-10 against T-3)

Counts withheld (they are derived from the licensed sources); the private report holds them per column.

- **market: differs.** The phase move ending at T-10, the 10-minute velocity and the three cross-pool log gaps
  (place, quinella, wide) take later boards at T-3; the velocity and the gaps also differ in missingness and
  missing reason. The earlier phases (open to morning, morning to T-60, T-60 to T-20) are identical.
- **jrdb: differs.** The base-odds log ratio and the IDM rank gap read the win board at the decision time, so
  their values differ; the six KYI indices are identical.
- **form, connections, workouts, body_weight, pedigree, attributes: identical** (same runners, values,
  missingness and reasons). Their T-3 store build hashes equal the T-10 build hashes recorded by #1240 (form
  `45d8aa7b184b41fb`, connections `6d9ad180b91f6da9`, workouts `0d00f6e8a0e45780`, body_weight
  `4141cd23e8b97773`, pedigree `dad22a090d22a6d4`, attributes `6d98bb020cec56e3`).

The ticket expected market only; jrdb is in scope because two of its frozen columns are relative to the board
at the decision. The phase move ending at T-10 differing at T-3 at all is worth a look (one possible cause, not
checked here: a board stamped at or before T-10 that only becomes available after T-10 is used at T-3 under the
grid's availability-first rule, #1258); proposed as a follow-up below.

## Variants tried

One run on the local store, 2026-12-07, `missing_values_t3.run_study` with the default registry, development
days only (`LockedHoldout` never opened), every record licensed (JRA-VAN, JRDB, Team-Nave):

- **`japan-missing-values-t3-v1`** (spec sha256 `b7727fbbc4affbe0c00b6b7e198b2e0a8c3eda302554c46a5f3bdde57c9f4639`):
  195 stage-1 records (market: 13 quarters x 8 variants; jrdb: 13 quarters x 7 variants), none failed.
- **`japan-missing-values-t3-v2`** (spec sha256 `a31f340b0d6106d8110fba27f831b36ee0d32f8c85f446bbcdbabf6c5f2ddf57`):
  11 joint records (one per quarter from 2013-Q3), none failed; no wave-2 family was in scope, so no stage-1
  record under this family.
- Records carry git `c4a91b4`. Store builds `market/T-3/2003-2026@33dba7761cd7b83a`,
  `jrdb/T-3/2003-2026@007e150c1eda9146` and the six identical builds above, `long/runs/2003-2026@a55b9d275df96369`.
  Private report `$HORSETRACK_DATA_DIR/reports/missing-values/japan-missing-values-t3-v2-a31f340b0d6106d8.md`.
  Registry summaries `docs/experiments/registry/japan/japan-missing-values-t3-v1.md` and `-t3-v2.md` (values
  withheld).

The variants per in-scope family: the three baselines (market, calibration, flags) and the family's frozen menu,
each on every scored quarter; and the joint model on every wave-2 scored quarter. Their gains, intervals, ridge
picks, coefficients, calibration and coverage are in the private report (D21).

**The fill per decision time:**

| family | T-10 | T-3 |
| --- | --- | --- |
| market | `fold_mean` | `fold_mean` (rerun, same choice) |
| jrdb | `race_mean` | `fold_mean` (rerun, differs: `fill_by_decision={"T-3": FOLD_MEAN}`) |
| form | `fold_mean` | `fold_mean` (out of scope, T-10 fill) |
| connections | `fold_mean` | `fold_mean` (out of scope, T-10 fill) |
| workouts | `fold_mean` | `fold_mean` (out of scope, T-10 fill) |
| body_weight | `fold_mean` | `fold_mean` (out of scope, T-10 fill) |
| pedigree | `fold_mean` | `fold_mean` (out of scope, T-10 fill) |
| attributes | `race_mean` | `race_mean` (out of scope, T-10 fill) |

`fold_mean` is the first fill on every menu, so a T-3 choice of `fold_mean` means no fill clearly beat the
simplest one at T-3 (at T-10, jrdb's `race_mean` meant the best fill clearly beat every simpler fill on its
menu). Nothing more about size or direction is stated.

## Alternatives rejected and why

- **Rerunning every family at T-3.** The ticket scopes by store difference; a family with an identical store was
  not rerun. **Caveat:** at T-3 the market offset ln q itself changes (q is the T-3 Win share), so even a family
  with an identical store could choose differently against the T-3 market. This study does not speak for those
  six families at T-3; they carry their T-10 fill there by declaration, not by test (follow-up below).
- **Scoping by every column of a concept rather than its frozen study columns.** The fill is chosen on the frozen
  columns; a difference elsewhere in the concept would not change what is scored.
- **A tolerance on value equality.** The comparison is exact: both decisions are built by the same code from the
  same inputs, so any difference is a real difference in the inputs available.
- **A second choice from the joint stage**, a tree model, a model-based imputer: as in #1215 and #1240.

## What this rules out

Withheld (D21) beyond the choice itself. Read against the frozen rule: at T-3 market keeps `fold_mean` and jrdb
carries `fold_mean` instead of `race_mean` (`Concept.fill_at("T-3")`). It does not speak for the out-of-scope
families against the T-3 market, for a tree model's native handling, or for features outside the frozen columns.

## Leaderboard rows

None. The study compares fills of feature families against the market by log loss, not options with a return per
¥100 for play.

## Follow-ups filed

Proposed, not filed (the orchestrator files tickets):

- The six out-of-scope families (form, connections, workouts, body_weight, pedigree, attributes) at T-3 under the
  same frozen protocol, since the offset ln q changes at T-3 even where their store does not.
- Why the market's phase move ending at T-10 differs between the T-10 and T-3 stores (board availability after
  T-10 for a board stamped at or before it, #1258), and whether the T-10 phase should be fixed at T-10's
  availability.
- jrdb_joa at both decision times; native NaN on a tree model; a model-based imputer where the private report
  shows a material gap (as before).
