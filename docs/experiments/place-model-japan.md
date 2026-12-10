# Experiment report: dedicated Place model on the 13-concept store (Japan, #1342)

Ticket #1342 (epic #1185). Family `japan-place-model-v3` (hypothesis `E1342`). Modules `studies/place_model.py` and
`studies/place_model_run.py`, command `horsetrack japan place-model`. **Nothing is adopted** (D16, D17, D19): every
member is a registry record, no holdout is opened and no stake follows automatically.

**Every figure is withheld (D21).** The study reads the 13-concept feature store (built on JRA-VAN, JRDB and
Team-Nave), the frame's runs and price labels (JRA-VAN), and #1307's out-of-fold finishing-order export, so every
gain, interval, Brier score, calibration table, blend weight and upstream selection lives in the private report
(`$HORSETRACK_DATA_DIR/reports/place-model/japan-place-model-v3-8e53da0c8b8c53bb.md`) and the registry records; this
page gives no figure, sign, outcome count or selection identity.

## Owner decision used

- On #1342 (2026-12-09): `q_place` at the decision `d` is a proportional de-vig of the displayed Place odds' lower
  bounds (`place_ln_share_d` normalized to sum to `K_r`, odds-only so historical evaluation matches a live board);
  `xp_place_lo_*` and `xp_place_hi_*` enter as store features; the post-race D5 baseline uses closing Place board
  odds uniformly across all starters in each race.

## Hypothesis

A dedicated Place model (`place_ridge`, `place_gbm`, and their log-odds blend `blend_place_gbm_pl` with #1307's
Plackett-Luce top-`K_r` probabilities) trained on the 13-concept store with exact per-race sum-to-`K_r` normalization
improves out-of-fold Place log loss and Brier score over `q_place`, the post-race D5 baseline, and `pl_top_k` alone at
BET (primary) and T-3. The null: it does not.

## Method (frozen in the spec before any scored read)

- **Target & race normalization:** `placed` indicator over confirmed starters under JRA field-size rules (`K_r = 3`
  for 8+ priced starters, `2` for 5-7, `<= 4` excluded). Every member's per-race Place probabilities are constrained
  via a per-race log-odds intercept solver to sum to `K_r` while remaining strictly in `(0, 1)`.
- **Decision anchor & D5 baseline:** `q_place` is derived directly from unclamped `place_ln_share_d` so heavy Place
  favorites are never truncated by a synthetic 1.1 floor; `post_race_d5` uses closing `final_place_lo + 0.05` uniformly
  across all starters normalized to `K_r` (no outcome-conditioned dividend substitution on placers only).
- **Members:** `place_ridge` (13-concept ridge on `logit(q_place)` offset), `place_gbm` (native-NaN LightGBM binary
  log-loss challenger on the 13-concept store), `pl_top_k` (#1307's top-`K_r` probability resolved dynamically from its
  private comparison table and normalized to `K_r`), and `blend_place_gbm_pl` (one-weight log-odds blend of `place_gbm`
  and `pl_top_k`, blend weight fitted strictly on earlier quarters `< k` only).
- **References & scoring:** paired per-race placed binary log-loss and Brier gain (strict `skipna=False` within each
  race) against `q_place`, `post_race_d5`, and `pl_top_k` across 2021Q3-2026Q3 (`2021Q2` blend burn-in) at BET and
  T-3, D7 one-sided 95% meeting-cluster bootstrap.

## Execution

Frozen and scored as `japan-place-model-v3`, spec sha256
`8e53da0c8b8c53bbb31a34dff8348c611212c3f68462a767ddc8035f7ed1b1e0` (git `b2b007f`, 2026-12-10, exit 0; prior
`japan-place-model-v1` `e991795358e66ac1...` and superseded `v2` `b3c3b5f2dd1b9316...` kept in the registry after
review-hardening uniform closing-board D5, unclamped `q_place`, starter filtering, strict `skipna=False` race loss and
lazy LightGBM import). All 88 fold fits completed with 6 forked worker processes (`HORSETRACK_MP_FORK=1`,
`maxtasksperchild=1`), zero failures. Out-of-fold Place probabilities exported under
`$HORSETRACK_DATA_DIR/features/japan/models/place_model/{BET,T-3}/japan-place-model-v3-8e53da0c8b8c53bb/` for #1343.

## Results

Withheld (D21). All log-loss and Brier gains, intervals, calibration tables and blend weights live in
`$HORSETRACK_DATA_DIR/reports/place-model/japan-place-model-v3-8e53da0c8b8c53bb.md` and the registry records.

## Alternatives rejected and why

- **Using per-runner Place pool money totals to de-vig `q_place` at decision time:** rejected by owner decision on
  #1342 because live JRA Place boards publish odds ranges (`lo`–`hi`) rather than per-runner pool yen; proportional
  de-vig of `place_ln_share_d` ensures historical evaluation matches live scoring.
- **Unnormalized binary Place probabilities:** rejected because raw binary predictions do not respect JRA's exact
  per-race `sum_i P(placed_i) = K_r` conservation constraint.
- **Hardcoding #1307's chosen ordering name in tracked code or specs:** rejected under D21/#1336; the runner resolves
  #1307's chosen ordering dynamically at runtime from its private comparison table.

## What this rules out

Withheld (D21): every log-loss and Brier gain, calibration table and blend weight lives in the private report and
registry records. Read against the frozen protocol, the run evaluates probability calibration on 2021Q3-2026Q3 at BET
and T-3 only; Place money pricing and co-placer dividend modelling belong to #1343, and no holdout day is read.

## Leaderboard rows

One probability-scoring record per member x decision (`place_ridge`, `place_gbm`, `pl_top_k`, `blend_place_gbm_pl` at
`BET` and `T-3`). Built on licensed sources, so only option ids are listed here (D21).

- `japan-place-model-v3/place_ridge:{BET,T-3}`
- `japan-place-model-v3/place_gbm:{BET,T-3}`
- `japan-place-model-v3/pl_top_k:{BET,T-3}`
- `japan-place-model-v3/blend_place_gbm_pl:{BET,T-3}`

## Follow-ups

Downstream consumers of this study's exported out-of-fold Place probabilities: #1343 (Place co-placer dividend money
test) and #1346 (unified C6 multi-pool EV router).
