# Experiment report: gradient boosting v2, the rule findings and the late path as inputs (Japan, #1025)

Ticket #1025 (epic #1022). The rule findings that sit in no member (E15's co-placer, #82's L7 flattest
quintile and L3's tails, the favourite's strength) and #102's late price path enter #813's gradient-boosting
model as runner inputs, beside the owner's packs of 2026-12-01, each a counted variant against the same design
without it. **Nothing is adopted** (D16, D17): every variant and its placebo is a leaderboard row, no holdout is
opened, and no stake follows from them.

**Status: pre-registered, results pending.** The code, the spec and the commands are in this pull request. The
family is not frozen and has not run on the local store: the real run (`freeze --v2`, then `run --v2`) waits for
a session with the Mac free of other heavy jobs (the epic's order puts its tasks after 2026-12-05), and both
commands refuse until #1125 wires the pack inputs listed under "Inputs not yet in the build", so the frozen spec
and the frame it describes match. When it runs, this report gains a "Run" section with the records and private outputs,
directions only.

**Every figure is withheld (D21).** The frame is built on JRA-VAN boards, prices and dividends. The run writes its
report through `write_report` under `$HORSETRACK_DATA_DIR`; this report will give no value, interval, sign or
count of bets from it.

## Owner decisions used

- Epic #1022, "Owner answers" (2026-11-30, both rounds): the rule indicators go into gradient boosting, not the
  conditional-logit harness (a race-level indicator cancels in a within-race softmax); the late path enters as
  two inputs (the 5-minute move before T-k and C1's drift).
- #1025's owner comments of 2026-12-01, each a counted variant in the spec: price ratios at both checkpoints,
  the move in three forms, timing, d-hat, race-type interactions, the era term, recency weighting, effect x year,
  the Win and Place sales counts, and the trajectory pack.
- D9 (`config/folds.yaml`, scored from 2020-Q1), D7 (the meeting bootstrap), D10 as amended (era_pre_reform an
  input of every fit but the era pack's pair), D14 (holdout days refused by the frame and by `run` before any
  fit), D21.

## Method

- **Rule and late-path columns** (`research/rule_features.py`, `rule_indicators`), one row per runner priced on
  the observed T-k Win board: `win_rank`, `fav_odds`, `fav_q`; `e15_coplacer` (ranks 2 and 3 behind a favourite
  at or under 1.5 with at least three priced); `flat_quintile` and `flattest` (`entropy_quintile` of
  `normalised_entropy` with config/avoidance_price.yaml's frozen L7 cut points); `tail_51`, `tail_101` (L3's
  cut-offs, strictly above); `late_change_5` (ln O at T-k less ln O on the latest capture stamped at or before
  post - k - 5 min and available by T-k); `c1_drift` (ln_q_proj less ln q).
- **Packs** (the frozen spec's `packs`, each with its columns, its inputs and its (with, without) pairs at the
  pack design, the grid's first max_depth and last learning rate, per form):
  - `price_ratio`: ln(p / q_proj) of the out-of-fold `stack_c4_v2` at T-11 and T-6 and its change;
  - `move`: the T-11 to T-6 move observed, projected and unexpected (#1068's protocol);
  - `timing`: each pool's board age, minutes since the Win board changed, its changes in (T-11, T-6], the
    post's hour and the race's place on the card (`rule_features.timing_features`);
  - `d_hat`: #1050's forecast of the remaining move at T-6 (the realised move is never an input);
  - `race_type`: race class, surface, distance band and field band beside the ratio and move columns they
    cross; its pair is the ratio and move columns without the codes;
  - `era_term`: the year as a continuous trend beside era_pre_reform, against neither;
  - `recency`: training rows weighted 0.5 ** (age / h), h in {2, 4} seasons chosen per fold by the earlier
    folds' out-of-fold log loss;
  - `effect_x_year`: each rule column times the year from the 2014-06-07 reform, against the era term alone;
  - `sales`: the Win and Place pool totals at the decision, the Win pool's growth since T-11, T-6 and over 5
    minutes, and the runner's share of that new money (`rule_features.sales_features`, from the history's pool
    investments on each capture);
  - `trajectory`: velocity over 1, 3 and 6 stamped minutes and since T-11, acceleration, minutes since a price
    change, their ranks, the board's entropy change, the inflow's concentration and its favourite and long-shot
    shares, rising runners and the pool's velocity (`rule_features.trajectory_features`); on board stamps,
    never fetch times, and NaN for a window without a capture.
- **Model** (`ensemble_gbm.run` with `v2_spec()`): #813's harness unchanged, `HistGradientBoostingClassifier` in
  the input and offset forms, walk-forward, early-stopped on the latest tenth of each fold's training days, the
  placebo the features shuffled within race (seed 1025). Variants: v1's grid (form x max_depth {3, 6} x
  learning_rate {0.05, 0.1}) on v1's inputs plus the rule columns; the rules-only input (ln q, era and the rule
  columns) at the pack design per form; each pack's variants. Members `gbm_<variant>_v2-t<k>` and
  `gbm_<variant>_v2-placebo-t<k>` in `models.stacking.join_members`' format.
- **Bets.** As v1: Win ¥100 on every horse with p / exp(ln_q_proj) >= k, k in 1.1, 1.25, 1.5 and 2, settled at
  the final dividend with the one-sided meeting bootstrap, beside the log-loss gain over the final price.
- **v1 unchanged.** `japan-ensemble-gbm-v1`'s spec body, hash, variant and member names and records are as #813
  froze them (the test `test_v1s_family_spec_is_unchanged` pins the hash).

## Inputs not yet in the build

`real_v2_frame` fills the rule, trajectory, sales and timing columns from the capture panel and the board
blocks, and the observed and projected moves from the T-11 and T-6 boards. Four inputs are not yet joined:
the price ratios (the out-of-fold `stack_c4_v2` export), the unexpected move (#1068's earlier-fold forecast),
d-hat (#1050's `ln_q_proj_t6v1` export) and the race-type codes. A column the build lacks is NaN and the frame
report names it. A `missing_inputs` note alone would not keep such a run off the leaderboard
(`leaderboard_backfill` reads a measured record's metrics, not its notes), so `ensemble-gbm freeze --v2` and
`run --v2` build the frame first and refuse while any pack column is NaN on every row at a checkpoint where it
is not NaN by design (`ensemble_gbm.unbuilt_columns`; the by-design set is `nan_by_design`: the T-6 ratio,
its change, the moves, `velocity_t11`, `win_updates_t11_t6` and the Win pool's growth since T-11 at T-11,
and the growth since T-6 at both checkpoints). The refusal names each unbuilt column, freezes nothing, and a
refused `run` leaves one failed record (`run:inputs`) and no scored one. Until #1125 wires these four inputs,
the v2 family cannot be frozen or run. A record's `notes.missing_inputs` names only a column NaN where it
should not be (never a by-design one).

## What the build check found (structure only)

A read-only check of one development year's build (2025, no holdout day, nothing written) found:

- **Sales history.** The capture panel carries the Win and Place pool totals (the history's `__pool__`
  investments) on its captures in that year, so the sales pack has a history input; the years before it are
  checked at the run (the frame report counts each column's missing rows).
- **Stamp grid.** The kept captures hold the T-11 and T-6 boards and window captures before T-11, with
  essentially none between T-11 and T-6. At T-6 the 1- and 3-minute trajectory windows are therefore empty and
  NaN by the owner's rule (never a zero move); the late panel's minute stamps (#1092) are where those windows
  fill.
- **Stamps decide.** The T-k board is the latest capture stamped at or before post - k (the board blocks' and
  #1103's convention); `rule_features` reads the captures the same way, so its "now" board is the board_t11 /
  board_t6 board.

## Hypothesis

The crowd's final price already holds what the rule findings, the late path and the owner's packs say: no v2
member's walk-forward Win return per ¥100 at any k has an interval that excludes the crowd's own (the null, the
starting point); no v2 member's log-loss gain over the final price beats the same design on v1's inputs or its
placebo out of sample; and no pack's variant beats its pair. A member that beats its pair and its placebo, with
an interval that clears the crowd's, would show the trees crossing a rule finding with a runner's price in a way
the crowd underprices.

## Variants tried

None run yet. The pre-registered variants (`variants(v2_spec())`): v1's grid on v1's inputs plus the rule
columns (8), the rules-only input (2), and each pack's variants at the pack design per form (with the era and
race-type packs' pair designs, `no_era` and `ratio_move`), each x real and placebo x T-11 and T-6 x 4 values of
k, one record each in `japan-ensemble-gbm-v2`.

## Alternatives rejected and why

- **The rule indicators in the conditional-logit mining harness:** a race-level indicator cancels in a
  within-race softmax; only the trees can cross it with each runner's price (the epic's decision).
- **The late path as its own mining family:** at the 5-minute grain of the JRA-VAN history #810's board flow
  already carries the recent move, and C1's drift is the nowcast's own projection (the epic's decision).
- **Every pack at every grid point:** it would multiply the fits by the grid's size on the 16 GB Mac; each pack
  is measured at one design per form against the same design without it, which is what the owner asked.
- **A velocity base before the window when the window holds no capture:** the owner's rule is NaN for a window
  without a capture, never a zero or a stretched move.

## What this rules out

Nothing yet: no run. When the run lands, each variant's return per ¥100 and its interval, each pack against its
pair and each member against its placebo are in the private report and records, cited here by family and option
id only.

## Leaderboard rows

Once run: one row per (variant, run, checkpoint, k) in `japan-ensemble-gbm-v2`, option id
`japan-ensemble-gbm-v2/<variant>|<run>@T-<k>|k<k>`, the real members `member` rows and the placebos
`comparator` rows, every one withheld (D21), read by `leaderboard_backfill` as v1's are.

## Follow-ups filed

- Join the price-ratio, unexpected-move, d-hat and race-type inputs into `real_v2_frame`, then
  `ensemble-gbm freeze --v2` and `run --v2` on the local store: #1125 (proposed, epic #1022). Both commands
  refuse until it lands.
