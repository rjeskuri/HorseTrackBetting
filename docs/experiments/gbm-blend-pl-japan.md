# Experiment report: ridge + GBM margin blend, debut interactions and the top-3 ordering backbone (Japan, #1307)

> **STUB: the frozen run is still running.** This page holds the pre-registration and the method; the results
> sections, the leaderboard rows and the ledger rows are added when the run finishes (follow-up commit on this
> branch). Nothing below reports an outcome.

Ticket #1307 (epic #1185). Family `japan-gbm-blend-pl-v1` (hypothesis `E1307`). Modules `studies/gbm_blend_pl.py`
(the helpers and the machinery, reusing `studies/gbm_challenger.py` and `studies/win_return.py`),
`studies/gbm_blend_pl_run.py` (the run on the feature store) and `models/gbm_softmax.py` (the top-3 Plackett-Luce
objective), command `horsetrack japan gbm-blend-pl`. **Nothing is adopted** (D16, D17, D19): every member and
ordering is a registry record and a leaderboard row, no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave), the
frame's runs and price labels (JRA-VAN), #1328's anchor export and #1338's export, so every gain, interval,
blend weight, stage discount, rounds count, the chosen member and the money rows live in the private report
(`reports/gbm-blend-pl/`) and the registry records; this page gives no figure, sign or ordering of a result.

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
- **Variants:** 8 Win members and 4 orderings at 2 decisions plus 2 money rows, failures included (D17).

## Results

Pending the run.

## Alternatives rejected and why

- Stand-alone blend or debut-expert members (`docs/what-failed.md`) and a separate top-3 auxiliary member: the
  ticket tests each idea as a variant of the one model.
- A Tier-2 context-gated stacker, disjoint domain experts, CatBoost and a stand-alone top-3 ensemble (rejected by
  both reviewers on 2026-12-08, ticket Context).

## What it rules out

Pending the run.

## Leaderboard rows

Pending the run: one row per member and ordering x decision, plus `depth3_native_nan`'s money row (the chosen
member's money row is outcome-conditional and stays private, #1336).

## Follow-ups

Pending the run (#1330, #1331 and #1342-#1346 read the exported backbone).
