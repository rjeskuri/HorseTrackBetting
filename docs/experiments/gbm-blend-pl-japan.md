# Experiment report: ridge + GBM margin blend, debut interactions and the top-3 ordering backbone (Japan, #1307)

Ticket #1307 (epic #1185). Family `japan-gbm-blend-pl-v1` (hypothesis `E1307`). Modules `studies/gbm_blend_pl.py`
(the helpers and the machinery, reusing `studies/gbm_challenger.py` and `studies/win_return.py`),
`studies/gbm_blend_pl_run.py` (the run on the feature store) and `models/gbm_softmax.py` (the top-3 Plackett-Luce
objective), command `horsetrack japan gbm-blend-pl`. **Nothing is adopted** (D16, D17, D19): every member and
ordering is a registry record and a leaderboard row, no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave), the
frame's runs and price labels (JRA-VAN), #1328's anchor export and #1338's export, so every gain, interval,
blend weight, stage discount, rounds count, the chosen member and the money rows live in the private report
(`$HORSETRACK_DATA_DIR/reports/gbm-blend-pl/japan-gbm-blend-pl-v1-c452e55ad4c4eacc.md`) and the registry records;
this page gives no figure, sign, count of a result or ordering.

## Owner decisions used

- The owner's comment of 2026-12-09 on #1307: sequenced on #1338 (all three waves); the blend is ridge + #1338's
  GBM; the rank-ordered (top-3 Plackett-Luce) likelihood is the shared finishing-order backbone for Place, Wide,
  Quinella and Exacta, its per-runner scores and top-3 probabilities (P(1st), P(top 2), P(top 3), pairwise
  P(both in the top 2 / top 3)) exported per quarter in #1294's layout; debut interactions inside the model;
  variants counted, frozen before any scored read; the run detached (`setsid nohup`).
- The owner's spec review of 2026-12-09 in the ticket: the ridge on all 13 concepts, `depth3_native_nan` with a
  600-round ceiling, a GBM-strength Plackett-Luce backbone, BET (primary) and T-3.
- Through #1338 and #1294: #1292's eligibility, BET as the betting-time decision, D7, D9's embargo, D16, D17,
  D19 as amended, D21 and #1336's withholding of outcome-conditional records.

## Hypothesis

On the 13-concept store, (1) a one-weight blend of the 13-concept ridge margin and #1338's GBM margin, (2) debut
and low-starts interactions inside the ridge, and (3) a top-3 Plackett-Luce likelihood (LightGBM or linear) each
predict the winner better than #1328's anchor and #1338's chosen member, and the top-3 orderings predict the first
three better than the references' plain Plackett-Luce orderings. The null, the starting point: they do not.
**What would show it wrong** (frozen): a variant's paired per-race log-loss gain over a reference, over the scored
quarters, with its one-sided 95% meeting-bootstrap lower bound above 0.

## Method (frozen in the spec before any scored read)

- **Folds.** #1294's quarterly folds 2021Q1-2026Q3 through #1338's spec; per quarter, training rows from 2003 to
  7 days before it. 2021Q1 is the burn-in of the blend weight and the stage discounts (no earlier out-of-fold
  rows): every comparison reads 2021Q2-2026Q3, the exports cover every quarter where defined.
- **Win members** (simplest first): `ridge13` (#1294's ridge pipeline on all 13 concepts), `ridge13_debut`
  (plus is_debut and low-starts (1 to 3 starts) indicators crossed with precocity, workout and pedigree columns),
  `pl_linear` (the linear top-3 down-weighted Plackett-Luce, w_2 = 0.5, w_3 = 0.25), `depth3` and
  `depth3_native_nan` (#1338's members, rounds to 600), `pl_gbm_native_nan` (LightGBM on the top-3 down-weighted
  Plackett-Luce objective, analytic gradient and floored diagonal hessian), `blend_depth3` and
  `blend_depth3_native_nan` (u = b ln q + w f_ridge13 + (1 - w) f_gbm, w in [0, 1] and b fitted per quarter on the
  earlier quarters' out-of-fold margins only).
- **Orderings:** the LightGBM and linear Plackett-Luce models' own orderings, and the chosen Win member's plain
  and discounted-stage orderings (P_2 ∝ p^gamma_2, P_3 ∝ p^gamma_3, the gammas fitted per quarter on earlier
  quarters only), scored on the top-3 Plackett-Luce log loss on races whose first three places are known.
- **Comparison:** paired per race against #1328's anchor and #1338's chosen member (its frozen rule applied to its
  private comparison table), one-sided 95% bounds with whole meetings resampled. Selection: #1306's rule on the
  anchor rows at BET.
- **Money rows:** #1294's protocol at the board at BET for the chosen Win member (outcome-conditional, #1336) and
  for `depth3_native_nan` (pre-declared).
- **Variants:** 8 Win members and 4 orderings at 2 decisions plus money rows, failures included (D17).

## Variants tried and execution

Frozen as `japan-gbm-blend-pl-v1`, spec sha256
`c452e55ad4c4eacc4118a88ff20d7e43404adbe062de52c1e06410483578c9b3`, before any store file was opened.

Earlier threaded/oversubscribed attempts were stopped before scoring (no scored records written; spec unchanged):
1-worker and 10-worker thread-pool runs were GIL-bound on the custom Plackett-Luce objective and ridge fits, and
22-worker / 16-worker persistent fork pools hit high RSS on 128 GB RAM before adding `maxtasksperchild=1`.

**Scored run (git `4891756`, 2026-12-09, exit 0):** 12 single-threaded forked worker processes with
`HORSETRACK_MP_FORK=1` (`maxtasksperchild=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)
on the 32-core / 128 GB Azure VM (`Standard_F32as_v6`). All 230 fold jobs (5 jobs x 23 quarters x 2 decisions)
completed with zero failed folds, zero swaps, and all 8 Win members and 4 orderings scored at both BET and T-3.
Every working Win member's fold models and out-of-fold `p`, `f`, `u`, and every ordering's per-runner `u`, `P(1st)`,
`P(top 2)`, `P(top 3)`, pair `P(both in top 2 / top 3)` and stage parameters were exported under
`$HORSETRACK_DATA_DIR/features/japan/models/gbm_softmax/{BET,T-3}/japan-gbm-blend-pl-v1-c452e55ad4c4eacc/`.
Private report: `$HORSETRACK_DATA_DIR/reports/gbm-blend-pl/japan-gbm-blend-pl-v1-c452e55ad4c4eacc.md`.
Log: `$HORSETRACK_DATA_DIR/logs/gbm-blend-pl-1307-fork12.log`.

Store builds read (all 2003-2026, matching #1338): `runs@a55b9d275df96369`, `y_price@c33695c46a0a025f`,
`attributes/BET+T-3@6d98bb020cec56e3`, `body_weight/BET+T-3@4141cd23e8b97773`,
`connections/BET+T-3@6d9ad180b91f6da9`, `course_draw/BET+T-3@9540a1cce3ea89c3`, `debut/BET@54a5bcd1e7fc9a4f`,
`debut/T-3@2240cee235367f7e`, `field_relative/BET+T-3@509a1af52713c4ce`, `form/BET@154f5bbd88a8b02e`,
`form/T-3@45d8aa7b184b41fb`, `going/BET+T-3@c965551b4446fcff`, `jrdb/BET@fe9931ee6013bb11`,
`jrdb/T-3@007e150c1eda9146`, `jrdb_joa/BET@6d037594a4ca4686`, `jrdb_joa/T-3@76b17218a327681f`,
`market/BET@1d7ff00fb1f609ed`, `market/T-3@0d95ffe47a2636a8`, `pedigree/BET@dad22a090d22a6d4`,
`pedigree/T-3@f446462b11330a7f`, `workouts/BET+T-3@0d00f6e8a0e45780`.

## Results

Withheld (D21). All paired winner log-loss and top-3 Plackett-Luce log-loss gains, meeting-bootstrap intervals,
quarter-by-quarter tables, blend weights, stage discounts, calibration tables, selection outcome and money rows
(with matched market-only bettor nulls) live in
`$HORSETRACK_DATA_DIR/reports/gbm-blend-pl/japan-gbm-blend-pl-v1-c452e55ad4c4eacc.md` and the family's registry
records.

## Alternatives rejected and why

- Stand-alone blend or debut-expert members (`docs/what-failed.md`) and a separate top-3 auxiliary member: the
  ticket tests each idea as a variant of the one model.
- A Tier-2 context-gated stacker, disjoint domain experts, CatBoost and a stand-alone top-3 ensemble (rejected by
  both reviewers on 2026-12-08, ticket Context).

## What it rules out

Withheld (D21): every comparison against #1328's anchor and #1338's chosen member, the blend weights, stage
discounts, selection outcome and money rows are in the private report and registry records. Read against the
frozen rule, the run evaluates these 8 Win members and 4 top-3 orderings on the development quarters
2021-Q2 to 2026-Q3 (with 2021-Q1 as burn-in). None of it speaks for forecast prices (#1330), race selectivity
(#1331), multi-pool pricing (#1342-#1346) or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per member and ordering x decision, plus the pre-declared `depth3_native_nan` money row (the chosen
member's money row is outcome-conditional and stays private, #1336). Every row is built on licensed sources, so
only option ids are listed here, with no rank or figure (D21). The public `docs/leaderboard/japan.md` is not
regenerated by this PR, and no committed registry summary is written (#1336).

- `japan-gbm-blend-pl-v1/ridge13:{BET,T-3}`
- `japan-gbm-blend-pl-v1/ridge13_debut:{BET,T-3}`
- `japan-gbm-blend-pl-v1/pl_linear:{BET,T-3}`
- `japan-gbm-blend-pl-v1/depth3:{BET,T-3}`
- `japan-gbm-blend-pl-v1/depth3_native_nan:{BET,T-3}`
- `japan-gbm-blend-pl-v1/pl_gbm_native_nan:{BET,T-3}`
- `japan-gbm-blend-pl-v1/blend_depth3:{BET,T-3}`
- `japan-gbm-blend-pl-v1/blend_depth3_native_nan:{BET,T-3}`
- `japan-gbm-blend-pl-v1/order_pl_gbm_native_nan:{BET,T-3}`
- `japan-gbm-blend-pl-v1/order_pl_linear:{BET,T-3}`
- `japan-gbm-blend-pl-v1/order_chosen_plain:{BET,T-3}`
- `japan-gbm-blend-pl-v1/order_chosen_discounted:{BET,T-3}`
- `japan-gbm-blend-pl-v1/depth3_native_nan:BET:board_at_d:p_x_odds_ge_1`

## Follow-ups

Downstream consumers of this run's exported Win predictions and top-3 finishing-order backbone: #1330 (calibrated
final-odds forecast), #1331 (race selectivity), #1342 (dedicated Place model), #1343 (Place co-placer money test),
#1344 (Wide and Quinella), and #1346 (unified C6 multi-pool EV router).
