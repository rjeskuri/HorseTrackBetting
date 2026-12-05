# The rule features and the late-board families

Part of the [feature catalogue](../feature-catalogue.md). The cross-family section there compares these features with the other parts.

The families below share three ideas. The section for each family says when its feature is one of them, but the definitions sit here once:

- **The flag ratio r.** It compares the stack's chance p with the crowd's chance. Most families divide by the **projected** final share, `r = p / q_proj` (`watch_confirm._ratio`, `a593b4c:research/watch_confirm.py:595`). There `q_proj = exp(ln_q_proj)` comes from #794's per-fold nowcast in the mining frame. The flag-timing families divide by the **observed** board share instead, `r = p / q_k`. `rho` and `r11` / `r6` are logs of these ratios.
- **The move.** The *observed* move is the change in `ln q`, where q = 1/O is normalised over the race's priced runners on each board, between two Win boards (usually T-11 to T-6). The *projected* move is the change in `ln_q_proj` over the same span (`a593b4c:research/watch_confirm.py:651`, the incumbent's `m`), so it includes the nowcast's own correction. The *unexpected* move is the observed move less a forecast of it. Two families each build their own version of this forecast, with different formulas (see below).
- **The incumbent.** Every policy family here (board shape, cross-pool lead, move interaction, late innovation, late confirm, flag timing) tests a feature against #1045's watch-and-confirm on the flat stack member `stack_c4_v2_flat_r100q0-t<k>`. The rule watches at T-11 on `r >= k_w` (k_w walk-forward) and bets at T-6 when `m > 0.02`. A feature enters in one of two ways: as an extra term in a small offset conditional logit fitted per stack fold on earlier folds (`models/meta.py`), or as a gate on that rule. None of these features feeds the C4 stack itself, and none has a live implementation. The gradient-boosting members are the exception on the stack side: they are stack-eligible members, but v2 has never run.

Short module paths (`research/...`, `models/...`, `frame/...`, `board/...`) are under `src/horsetrack/countries/japan/`. Every public report named here withholds its figures and, except late confirm's, its direction. Each family's result is in the private report named beside it, and this catalogue copies neither figure nor verdict from it.

## Rule and late-path inputs for gradient boosting v2 (`rule_features.py`, feeds `japan-ensemble-gbm-v2`, #1025)

`a593b4c:src/horsetrack/countries/japan/research/rule_features.py` turns the rule findings (E15, L7, L3, C1) and the late price path into runner columns. A race-level indicator cancels inside a within-race softmax, so these columns are meant for the gradient-boosting trees, which can cross them with each runner's price. There are four builders:
- `rule_indicators`: the T-k board and the capture 5 minutes before it.
- `trajectory_features`, `sales_features` and `timing_features`: the capture panel as known at T-k.

**Shared fields:**
- **Source:** the master frame's capture panel (`frame/blocks/captures.py` `load_captures`: kept JRA-VAN captures with `stamp_utc`, `min_to_post`, `win_odds`, `place_lo`, `scratched`, and `win_pool_yen` / `place_pool_yen` / `quinella_pool_yen` / `bracket_pool_yen`, the history's `__pool__` investments). `rule_indicators` also reads the frame blocks `board_t11` / `board_t6` (`win_odds`) and `ln_q_proj` from the GBM joined frame. `timing_features` also reads the spine's `post_utc` and `race_no` (`a593b4c:research/ensemble_gbm.py:1156` `_v2_year` wires all of these).
- **Known when:** the captures *stamped* at or before post - k, where post = stamp + min_to_post per capture (`a593b4c:research/rule_features.py:158-179`). The latest of them is the race's "now" board, the same board as `board_t11` / `board_t6`. This is the stamp rule, not the protocol-v2 availability rule. A capture stamped in time but delivered later is still read.
- **Shares:** s = (1/O) / sum(1/O) over a capture's priced, unscratched runners.
- **Windows:** a w-minute window's base is the *earliest* capture stamped inside [post - k - w, post - k] before now. The actual elapsed time can therefore be shorter than w.
- **Missing values:** "no window, no move": a missing base gives NaN, never 0. A runner that is unpriced at now has no row, so it is NaN after the join into the GBM frame. The GBM trees route NaN. `nan_by_design` (`a593b4c:research/rule_features.py:120`) lists the columns that are NaN on every row at a checkpoint.
- **Thin history:** the public build check found essentially no capture between T-11 and T-6 (`docs/experiments/gbm-v2-japan.md`, "What the build check found"). At T-6 the 1- and 3-minute windows are therefore almost always empty in history.
- **Scaling:** none. Columns are raw (log-share changes per minute, decimal odds, 0/1 flags, minutes) and cast to float32 in the GBM frame.
- **Era:** none in this module. GBM v2 adds `era_pre_reform`, and its `effect_x_year` pack multiplies each `RULE_COLUMNS` entry by (year - 2014-06-07) (see the GBM section).
- **Live:** no.
- **Evidence:** untested. `japan-ensemble-gbm-v2` has never been frozen or run, and `ensemble_gbm.unbuilt_columns` refuses it until #1125 wires four packs (`docs/experiments/gbm-v2-japan.md`, "Inputs not yet in the build"; `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/what-failed.md`, "Unresolved, not dead").

| feature | module:line | formula | missing | duplicates |
|---|---|---|---|---|
| `win_rank` | `a593b4c:research/rule_features.py:265` | 1 = shortest T-k Win odds; ties go to the lower horse number | priced runners only | `board_shape` `board_rank` (on `ln_q_proj`, ties to the lower rank) |
| `fav_odds`, `fav_q` | `a593b4c:research/rule_features.py:266`, `:267` | the rank-1 odds, and its normalised share on the T-k board | as above | `board_shape` `fav_share` (max q over **projected** shares) |
| `e15_coplacer` | `a593b4c:research/rule_features.py:268` | 1 for ranks 2 and 3 when fav_odds <= 1.5 and at least 3 runners are priced (E15) | 0 otherwise | the E15 hedge and co-placer families (#83, #1028, #1029) |
| `flat_quintile`, `flattest` | `a593b4c:research/rule_features.py:269`, `:270` | the board's normalised entropy (`studies/calibration.normalised_entropy`, clipped to [0, 1]), cut into quintiles at `config/avoidance_price.yaml` `l7_entropy_cut_points`; `flattest` = quintile 5 (L7) | NaN with fewer than 2 priced runners | `board_shape` `entropy_norm` (same formula on projected shares, no cut); `entropy_change_6` below |
| `tail_51`, `tail_101` | `a593b4c:research/rule_features.py:271`, `:272` | O strictly above L3's two cut-offs (`l3_tail_odds`) | 0/1 | none in group C |
| `late_change_5` | `a593b4c:research/rule_features.py:279` | ln O on the T-k board less ln O on the latest capture stamped at or before post - k - 5. Raw **odds**, not a normalised share | NaN without such a capture or price | `draw_mining` `late_move` (T-30 share); `velocity_*` below |
| `c1_drift` | `a593b4c:research/rule_features.py:273` | `ln_q_proj` less ln q on the T-k board (C1's projected drift) | NaN without a projection | `late_innovation` `d_hat` and the GBM `d_hat` pack: same idea and sign, but they use #1050's `ln_q_proj_t6v1` |
| `velocity_1`, `velocity_3`, `velocity_6` | `a593b4c:research/rule_features.py:321` | (ln s_now - ln s_base) / minutes between the two stamps, base the earliest capture in the w-minute window | NaN without a base (the 1- and 3-minute windows almost always at T-6 in history) | `flag_timing` `rate_prev`; `flag_timing_v2` `velocity` (previous distinct board, per minute); `a593b4c:models/v0/nowcast_tn.py` velocity |
| `velocity_t11` | `a593b4c:research/rule_features.py:322` | the same, base the latest capture at or before post - 11 | NaN by design at T-11 | observed move (T-11 to T-6) divided by the elapsed minutes |
| `acceleration_1`, `acceleration_3` | `a593b4c:research/rule_features.py:323`, `:324` | velocity_1 - velocity_3, and velocity_3 - velocity_6: a difference of overlapping-window velocities, **not** divided by time | NaN if either velocity is NaN | `flag_timing_v2` `acceleration` = 2 (v - v_before) / minutes, a true second difference |
| `minutes_since_change` | `a593b4c:research/rule_features.py:328` | minutes from now back to the latest capture on which the runner's Win price changed | NaN if it never changed | `minutes_since_win_update` (race level) |
| `velocity_rank`, `acceleration_rank` | `a593b4c:research/rule_features.py:330`, `:331` | within-race rank of velocity_6 / acceleration_3, 1 = fastest rise | NaN velocity gives NaN rank | none |
| `velocity_rel_6` | `a593b4c:research/rule_features.py:332` | velocity_6 less the race mean | NaN-skipping mean | none |
| `entropy_change_6` | `a593b4c:research/rule_features.py:355` | the race's normalised entropy now less on the 6-minute base capture | NaN without a base | `flat_quintile` (level, not change) |
| `inflow_herfindahl_6`, `inflow_fav_share_6`, `inflow_longshot_share_6` | `a593b4c:research/rule_features.py:356-358` | over the runners whose share rose in 6 minutes: sum of squared parts of the inflow, the part on the current favourite, and the part on runners with O > 21 | NaN when no share rose | `money_flow` `became_fav` / `lost_fav` (favourite change, not inflow) |
| `n_rising_6` | `a593b4c:research/rule_features.py:360` | count of runners whose share rose | NaN without a base | none |
| `pool_velocity_6`, `velocity_x_pool_6` | `a593b4c:research/rule_features.py:367`, `:370` | ln Win pool growth per minute over the 6-minute window; times velocity_6 | NaN without pool totals | `win_pool_growth_5` below |
| `ln_win_pool`, `ln_place_pool` | `a593b4c:research/rule_features.py:396` | ln of the pool total on the now capture | NaN for zero or missing | none in group C |
| `win_pool_growth_t11`, `win_pool_growth_t6` | `a593b4c:research/rule_features.py:402` | ln P_now - ln P_base, base the latest capture at or before post - 11 or post - 6 | NaN by design when the base would be the now board (both at T-6, the t11 one at T-11) | `late_confirm` `pool_growth` (T-6 to T-k on our logs) |
| `win_pool_growth_5` | `a593b4c:research/rule_features.py:404` | the same over the 5-minute window | NaN without a base | `pool_velocity_6` |
| `new_money_share_5` | `a593b4c:research/rule_features.py:409` | (P_now s_now - P_base s_base) / (P_now - P_base): the runner's share of the last 5 minutes' new Win money | NaN when no new money | **`money_flow` `win_flow_share_5`, the same formula** with the base at the latest capture at or before post - k - 5 (here: the earliest capture inside the window). Both enter GBM v2's X |
| `win_board_age`, `place_board_age`, `quinella_board_age`, `bracket_board_age` | `a593b4c:research/rule_features.py:431` | minutes from post - k back to the latest capture carrying that pool's column | NaN if never carried | `cross_pool_lead` `<pool>_board_age_s` (seconds, availability rule); `late_confirm` `*_age_min` (page clock); `flag_timing_v2` `age_s` |
| `minutes_since_win_update` | `a593b4c:research/rule_features.py:439` | minutes since a capture on which any runner's Win price changed | NaN if none | `minutes_since_change` (runner level) |
| `win_updates_t11_t6` | `a593b4c:research/rule_features.py:445` | count of Win-update captures in (post - 11, post - 6] | **0** when none, NaN at T-11 by design | none |
| `post_hour`, `card_position` | `a593b4c:research/rule_features.py:453`, `:454` | JST hour plus minute/60 of the post; the race number on the card | NaN without the spine | none in group C |

### Open questions for the owner
1. The capture panel is read by **stamp**, not by availability. A capture stamped before post - k but delivered later is used. Cross-pool lead and flag timing v2 use availability instead. Should the build move to `board/availability.board_available`?
2. History has essentially no captures between T-11 and T-6, so at T-6 `velocity_1`, `velocity_3` and both accelerations are almost always NaN. Should the trajectory pack be kept only for the minute boards (Team-Nave, our logs), or dropped?
3. There are two definitions of acceleration: here a difference of overlapping-window velocities with no time divisor, and in flag timing v2 a proper second difference. Which one should survive?
4. `late_change_5` is a move in raw ln odds, while every other move in the repository is a move in normalised ln share. Is that deliberate?
5. `c1_drift` (from #794's nowcast) and `d_hat` (from #1050's nowcast) are the same quantity. Should one be kept?
6. `new_money_share_5` duplicates money flow's `win_flow_share_5`, with a different base capture, and both sit in GBM v2's X. Should one be dropped?
7. `win_updates_t11_t6` is 0 both when no capture exists in the span and when captures exist but nothing changed. Should "no capture" be NaN?

## Gradient boosting all-feature members (`japan-ensemble-gbm-v1`, #813; `japan-ensemble-gbm-v2`, #1025)

`a593b4c:src/horsetrack/countries/japan/research/ensemble_gbm.py` trains scikit-learn's `HistGradientBoostingClassifier` on `won`, walk-forward, with early stopping on the latest tenth of each fold's training days. Each grid point (max_depth 3/6 x learning rate 0.05/0.1, 300 iterations) is a member `gbm_<variant>_v<1|2>-t<k>` with a within-race-shuffled placebo. The model comes in two forms:
- **"input":** ln q is a column of X.
- **"offset":** f(x) is fitted with each loser weighted q/(1-q) (`a593b4c:research/ensemble_gbm.py:567-570`) to mimic logit P = logit q + f(x).

At fit time q is the final price; at prediction time it is `ln_q_proj`. p is the within-race softmax of the logits. The input frame is `joined_frame` (`a593b4c:research/ensemble_gbm.py:1113`, built in `_join` at `:1057`): an **outer** join on (race_id, horse_id, checkpoint) of the money-flow harness frame and the market-form mining frame. Each family's features are NaN where that family lacks the row, and prices and `starter` come from the form side when it has the row. v2 (`real_v2_frame`, `:1219`) adds `rule_features`' columns and the board moves, a year at a time (`_v2_year`, `:1156`).

**Shared fields:**
- **Known when:** T-11 / T-6, as each input's own rule.
- **Missing values:** a NaN feature is left to the trees. A race where a runner lacks `ln_q_final` is left out of the fit, and a race where one lacks `ln_q_proj` is left out of the prediction. A column the v2 build lacks is NaN and named in `missing_inputs`.
- **Scaling:** none (trees, float32).
- **Live:** no. No GBM member is in the live pointer.
- **Evidence:** v1 is measured. Its records are under `japan-ensemble-gbm-v1`, and `docs/experiments/ensemble-gbm-japan.md` ("What this rules out") gives no verdict, only the measurement. v2 is untested: never run (#1125).

| feature / term | module:line | source | formula | era | duplicates / notes |
|---|---|---|---|---|---|
| v1 base: `feature_union()` | `a593b4c:research/ensemble_gbm.py:322` | `money_flow.FEATURE_COLUMNS` + `market_form.FEATURES` | as in the money-flow (#810) and market-form (#811) sections | via `era_pre_reform` | other families (cross-pool, layoff, draw, ...) were never added |
| `ln q` (input form) | `a593b4c:research/ensemble_gbm.py:573-575` | `ln_q_final` at fit, `ln_q_proj` (#794 fold nowcast) at predict | first column of X | none | the offset form uses loser weights instead |
| `era_pre_reform` | `a593b4c:research/ensemble_gbm.py:590` | mining frame | 0/1 race before 2014-06-07, a column of X unless the variant is `no_era` | yes | the mining harness's slope term `era_pre_reform x ln q` |
| v2: `RULE_COLUMNS` in every v2 variant | `a593b4c:research/ensemble_gbm.py:161` | `rule_features` | see the previous section | `effect_x_year` pack | |
| pack `price_ratio`: `ratio_t11`, `ratio_t6`, `ratio_change` | declared `a593b4c:research/ensemble_gbm.py:163`, described `:180-183` | out-of-fold `stack_c4_v2` export (planned) | ln(p / q_proj) at T-11 and T-6, and their change (the T-6 ones NaN at T-11) | none | **not built**: NaN in `real_v2_frame`. Same idea as `r11` (move interaction, cross-pool lead) and `rho` (flag timing) |
| pack `move`: `move_observed` | `a593b4c:research/ensemble_gbm.py:1208` | `board_t11` / `board_t6` Win odds | ln q(T-6 board) - ln q(T-11 board), q normalised per race x checkpoint (`money_flow._ln_normalised`), on T-6 rows only | none | = `move_interaction` `observed`, `late_innovation` `observed` |
| pack `move`: `move_projected` | `a593b4c:research/ensemble_gbm.py:1209` | `ln_q_proj` | ln_q_proj(T-6) - ln_q_proj(T-11), T-6 rows only | none | = the incumbent's `m` |
| pack `move`: `move_unexpected` | declared `a593b4c:research/ensemble_gbm.py:164` | (planned) #1068's earlier-fold forecast | observed less forecast | none | **not built** |
| pack `timing` | `a593b4c:research/ensemble_gbm.py:169` | `rule_features.TIMING_COLUMNS` | see the previous section | none | |
| pack `d_hat` | declared `a593b4c:research/ensemble_gbm.py:170`, described `:194` | (planned) #1050's `ln_q_proj_t6v1` | ln_q_proj_t6v1 - ln q at T-6 | none | **not built**; = `late_innovation` `d_hat`, about the same as `c1_drift` |
| pack `race_type`: `class_code`, `surface_code`, `distance_band`, `field_band` | declared `a593b4c:research/ensemble_gbm.py:165` | (planned) race class, surface, distance and field band known at T-k | codes; the pack's pair is "ratio_move" (the ratios and moves without the codes) | none | **not built**; `board_shape` uses `race_types` field band for its placebo strata |
| pack `era_term`: `year` | `a593b4c:research/ensemble_gbm.py:584`, `:595` | race_date | year + (day of year - 1)/365.25 | yes | its pair `no_era` drops `era_pre_reform` **and** the year, so the pair changes two things at once |
| pack `recency` (row weights) | `a593b4c:research/ensemble_gbm.py:619` | race_date, fold `train_end` | weight 0.5^(age / h), h in {2, 4} seasons, chosen per fold by the earlier folds' out-of-fold log loss | yes | same design as `move_interaction` / `late_innovation` recency |
| pack `effect_x_year` | `a593b4c:research/ensemble_gbm.py:598` | `RULE_COLUMNS`, race_date | each rule column x (year - the reform's fractional year) | yes | only the rule columns get a year interaction; the base features get none |
| packs `sales`, `trajectory` | `a593b4c:research/ensemble_gbm.py:175-176` | `rule_features` | see the previous section | none | |

### Open questions for the owner
1. v2 cannot freeze until four inputs are wired: the price ratios, the unexpected move, d-hat and the race-type codes (#1125). Should these be wired as planned, or rebuilt from scratch on the frame?
2. The model is a binary classifier with loser weights that mimic an offset. It never sees the race as a set (`model-build-audit.md`, Part 3 item 7). Is a ranking or conditional-logit objective wanted for the rebuild?
3. The `price_ratio` pack would feed the stack's out-of-fold p into another walk-forward fit. Should it check that each p's `member_train_end` falls before the GBM fold's training window ends?
4. Because the frame is an outer join, rows from one side carry all of the other family's features as NaN. The trees can then learn "which frame the row came from". Should the join be inner?
5. The `era_term` pair drops both the era flag and the year trend, and `effect_x_year` touches only the rule columns. Is that the era test you intended?

## Board shape (`japan-board-shape-v1`, `japan-board-shape-p2`, #1072)

`a593b4c:src/horsetrack/countries/japan/research/board_shape.py` asks whether the competitive shape of the board changes where the stack's flag is useful. `shape_features` (`:135`) computes three race-level variables per race x checkpoint. Each enters the offset C4 meta-model as one continuous segment column, which gives every member a coefficient alpha_k0 + alpha_kz z (ridge 100). Each variable is also tested against its placebo (permuted across races of the same checkpoint and `race_types` field band, `:177`), and all three are fitted at once in a "c4" stack. The bets follow #1045's watch-and-confirm on each variant's own p. The "adjusted" effect also carries each member's interaction with three controls.

**Shared fields:**
- **Source:** `ln_q_proj` on the v2 stack's level-2 rows (`ensemble._stems`; #794's per-fold nowcast in the mining frame). It reads projected shares, the decision board as board shape defines it (`a593b4c:research/board_shape.py:9`, `:136-138`), not the observed T-k board: q = softmax of `ln_q_proj` over the runners with a finite value.
- **Known when:** T-11 and T-6, as the projection.
- **Missing values:** a race missing a variable is dropped from both the fit and the prediction (`_fit` `:232-235`, `_predict` `:252`), so it gets NaN p.
- **Scaling:** raw. The variables are bounded in [0, 1] but enter interaction terms penalised at ridge 100 without standardisation, so the penalty bites differently on each.
- **Era:** the stack's alpha x era segment when a fold holds both eras (`ensemble._meta_spec`). In practice no fold does: the stack folds start after the reform.
- **Live:** no.
- **Evidence:** private: v1 in `$HORSETRACK_DATA_DIR/reports/board-shape/japan-board-shape-v1-cbf36ab5c041d1c6.md`, the protocol-2 rerun in `$HORSETRACK_DATA_DIR/reports/board-shape/japan-board-shape-p2-*.md`, and the private review's reading in `what-failed.md` ("Unresolved, not dead"). The protocol-2 rerun ran on an export that held only debut and maiden races (#1180). `docs/experiments/board-shape-japan.md` withholds the figures and the direction.

| feature | module:line | formula | missing | duplicates |
|---|---|---|---|---|
| `fav_share` | `a593b4c:research/board_shape.py:158` | max q (projected) in the race | race dropped | `rule_features` `fav_q` (observed board) |
| `entropy_norm` | `a593b4c:research/board_shape.py:162` | -sum q ln q / ln n over the n projected runners (not clipped) | NaN when n <= 1, race dropped | `rule_features` `flat_quintile` (observed board, clipped, quintiled) |
| `top2_gap` | `a593b4c:research/board_shape.py:163` | top q less second q | race dropped | none |
| `field_size` | `a593b4c:research/board_shape.py:158` | runners with a finite `ln_q_proj`; used for the placebo's field band | - | `race_types` field band; the GBM `field_band` pack (not built) |
| controls `board_rank`, `board_ln_odds`, `board_field_size` | `a593b4c:research/board_shape.py:213-215` | rank on `ln_q_proj` (1 = favourite); -ln q normalised (ln fair odds); priced count. Used in the adjusted effect only | NaN on an unpriced runner | `rule_features` `win_rank` (observed board) |

### Open questions for the owner
1. The shape is computed on the **projected** final shares, not on the observed T-k board. Is that intended, or should it read `board_t<k>_win_odds` like `rule_features` does?
2. Should these variables be standardised before they meet ridge 100? At present the penalty depends on each variable's spread.
3. v1 was scored against an incumbent the private review calls selection-inflated, and the protocol-2 rerun hit #1180. Is a clean rerun after #1180 needed before anything else is built on board shape?
4. Entropy normalised by ln n still moves with field size, and the placebo controls only for field band. Should field size enter as its own control in the unadjusted fit?
5. Should there be one definition of favourite share and of entropy for the whole repository (observed or projected)?

## Cross-pool lead (`japan-cross-pool-lead-v1`, #1071)

`a593b4c:src/horsetrack/countries/japan/research/cross_pool_lead.py` asks whether Place, Quinella or bracket money leads Win once board freshness is matched. `lead_features` (`:276`) reads every pool's latest board **available** strictly before d = post - k. Post is the race's *earliest* capture stamp plus `min_to_post`, rounded to the second. The implied Win shares come from `cross_pool_mining`'s Harville fits (#821), each on its own available board. There are four packs: Place, Quinella, bracket and consensus. Each pack replaces the incumbent's T-6 confirmation with an offset conditional logit (ridge 10) on r11, m, the pack's columns, each column x r11 and each column x m (`_design` `:618`). The packs are fitted per stack fold up to the fold's `member_train_end`. A placebo permutes each pack's columns within (Win board age band x Win odds band) strata. The pack columns are used at T-6 only (`_inputs` `:762`).

**Shared fields:**
- **Source:** the capture panel with `avail_utc` (Win, Place and the pool totals) and the pair panel `pairs_board` (`frame/blocks/pairs.py`) for Quinella and bracket, boards t30 / t20 / t11 / t6, with `stamp_utc` and `avail_utc`. The stack export supplies p.
- **Known when:** `avail_utc` < d. A pair board's availability is its latest row's, so a partly late board is never read.
- **Missing values:** a pool with no available board gives NaN. In the stage design, every non-finite value is set to **0** (`:626`) and then z-scored on the fold's training rows (`:666`), with no missing flag.
- **Scaling:** z-scored per fold inside the stage.
- **Era:** none.
- **Live:** no.
- **Evidence:** private: `$HORSETRACK_DATA_DIR/reports/cross-pool-lead/japan-cross-pool-lead-v1-db09c46480824fb3.md` and `what-failed.md`. This was a protocol-1 run (¥100 stakes under the race-day cap), so a protocol-2 rerun is pending. `docs/experiments/cross-pool-lead-japan.md` withholds the direction.

| feature | module:line | formula | duplicates |
|---|---|---|---|
| `place_minus_win` | `a593b4c:research/cross_pool_lead.py:269` | Harville-fitted implied Win share from the Place board (target m (1/place_lo) / sum, m = 3 with 8+ runners, 2 with 5-7, none below; `xp._fit_places`) less the Win share w | **same name, same formula** as `cross_pool_mining` (#821, checkpoint labels, no availability rule); **same name, different quantity** in `late_panel` / `late_confirm` (marginal less Harville marginal) |
| `qn_minus_win` | `a593b4c:research/cross_pool_lead.py:270` | implied share from the Quinella pair chances (`xp._fit_pairs`) less w | as above |
| `bq_minus_win` | `a593b4c:research/cross_pool_lead.py:271` | implied share from the bracket pairs (`xp._fit_brackets`) less w | as above |
| `consensus_minus_win` | `a593b4c:research/cross_pool_lead.py:272` (mean at `:263`) | pool-total-weighted mean of the w, Place, Quinella and bracket shares, less w | `cross_pool_mining` `consensus_minus_win` |
| `<feature>_change` (four columns) | `a593b4c:research/cross_pool_lead.py:360` | the feature on each pool's latest available board less the same feature on each pool's previous available board | none |
| `qn_lead_gap` | `a593b4c:research/cross_pool_lead.py:361` | the lead Quinella board is the latest available one stamped 240-900 s before d (`LAG_INTERVAL`, fixed). Its implied share less the Win share on the latest capture stamped at or before it | `cross_pool_mining` Quinella lead (T-20 / T-11 label) |
| `qn_lead_unpriced` | `a593b4c:research/cross_pool_lead.py:362` | the lead share less w now | as above |
| `<pool>_board_age_s`, `<pool>_board_utc` | `a593b4c:research/cross_pool_lead.py:386`, `:387` | d less the board's stamp, in seconds; the stamp. Used for freshness bands (Win age 0/60/180/600 s) and placebo strata, not as model inputs | `rule_features` `*_board_age` (minutes, stamp rule); `late_confirm` `*_age_min` |
| stage terms `r11`, `m`, `<col>*r11`, `<col>*m` | `a593b4c:research/cross_pool_lead.py:619-624` | r11 = ln(p11 / q_proj11); m = ln_q_proj6 - ln_q_proj11 (projected move) | `move_interaction` `r11` and `projected` |

### Open questions for the owner
1. Missing becomes **0** before z-scoring, so a race with no Quinella board reads as "the pools agree". Should missing stay NaN (race dropped) or get a `has_` flag, by your 11-30 rule?
2. Three modules use `place_minus_win` / `qn_minus_win` / `bq_minus_win` for two different quantities. Should one set be renamed?
3. The pair boards exist only at the t30 / t20 / t11 / t6 labels, so the "lead" at T-6 is often several minutes stale. Should this be rebuilt on Team-Nave's minute Quinella / bracket boards (UMAFUKU, WAKU)?
4. The `LAG_INTERVAL` of 240-900 s and the age and odds bands are fixed by hand. Do you accept them?
5. Post comes from the race's earliest capture, whereas `rule_features` uses each capture's own `min_to_post`. Should there be one post time for every family?

## Move interaction (`japan-move-interaction-v3`, `japan-move-interaction-p2`; v1, v2 on the record; #1068)

`a593b4c:src/horsetrack/countries/japan/research/move_interaction.py` asks whether the T-11 to T-6 move confirms the stack's T-11 flag (r11 x move) or is simple momentum. `move_table` (`:514`) builds one row per runner on both boards with r11 and three moves. There are three designs, each over the incumbent's watch:
- `fixed_gate`: move > 0.02.
- `additive`: an offset logit, ln q_proj6 + b_r r11 + b_m move.
- `interaction`: additive plus r11 x move.

The logits use ridge 1 and are fitted on earlier folds up to a 7-day embargo. Beside them run matched placebos, a selector, a C4 and the owner's era and recency variants.

**Shared fields:**
- **Source:** the frame blocks `board_t11` / `board_t6` (`win_odds`, JRA-VAN, `real_rows` `:1780`, `_board` `:1754`), and #811's mining frame (`ln_q_proj` from #794's fold nowcast, outcomes, the `market_form.FEATURES`). The incumbent's out-of-fold p.
- **Known when:** the board blocks' stamp rule at T-11 / T-6. The form features are known at 00:00 JST.
- **Missing values:** the run keeps only *complete races*, where every runner on both boards has every column. The move forecast fills a missing feature with its training mean.
- **Scaling:** raw, ridge 1.
- **Era:** `era_term` adds ln_q_proj6 x post_reform and ln_q_proj6 x year. `effect_x_year` adds the effect x years since 2014-06-07. `recency` weights rows with half-life 2 or 4 seasons (`_extra` `:565-574`). Every stack fold is after the reform, so the post_reform term is dropped and the reform contrast is never measured (#1100).
- **Live:** no.
- **Evidence:** private: `$HORSETRACK_DATA_DIR/reports/move-interaction/japan-move-interaction-v3-99ebaa3591783e23.md` and `what-failed.md`. Public (`docs/experiments/move-interaction-japan.md`, "What this rules out"): the stage placebos were never measured (#1101), and the pre/post-reform contrast has no pre-reform training row (#1100). Protocol 2 waits on #1180.

| feature | module:line | formula | duplicates |
|---|---|---|---|
| `r11` | `a593b4c:research/move_interaction.py:550` (ratio at `a593b4c:research/watch_confirm.py:640`) | ln(p11 / q_proj11) | `cross_pool_lead` `r11`; GBM `ratio_t11` (planned); `flag_timing` `r11` is p / q_11 **board** |
| `projected` | `a593b4c:research/move_interaction.py:527` (computed `a593b4c:research/watch_confirm.py:651`) | ln_q_proj(T-6) - ln_q_proj(T-11) | the incumbent's `m`; GBM `move_projected`; `cross_pool_lead` `m`; `late_confirm` `m` |
| `observed` | `a593b4c:research/move_interaction.py:551` (shares at `:452`) | ln share on the T-6 board less on the T-11 board, each normalised over the race's priced runners | GBM `move_observed`, `late_innovation` `observed` (same formula); `flag_timing` `m` (Team-Nave boards) |
| `unexpected` | `a593b4c:research/move_interaction.py:553` (forecast `:483-511`) | observed less a **pooled OLS with intercept** on `ln_q_proj` (T-11) and the market-form features, fitted per fold on earlier folds' rows whose race day is at most fold start - 7 days. NaN in the first fold | **`late_innovation` `unexpected` uses a different forecast** (within-race demeaned, renormalised); GBM `move_unexpected` (not built) |
| `r11:move` | `a593b4c:research/move_interaction.py:586` | r11 x the move under test | none |
| era terms `ln_q_proj6:post_reform`, `ln_q_proj6:year`, `<effect>:year` | `a593b4c:research/move_interaction.py:568-573` | years = (race_date - 2014-06-07) / 365.25 | the same helper is reused by `late_innovation` |

### Open questions for the owner
1. There are two "unexpected move" forecasts: a pooled OLS here, and a within-race, renormalised forecast in late innovation. Which one is the definition?
2. The incumbent gates on the **projected** move, which mixes the nowcast's correction with the crowd's money, while this study's primary move is the observed one. Which move should the live rule use?
3. The reform term cannot be estimated on post-2020 stack folds. Should the era variants be dropped here, or kept until the stack history goes back past 2014 (#1143)?
4. The `MOVE_C = 0.02` gate was chosen after reading #1045's variants (the `EXPLORED` count). Should a fresh read of it be counted as searched?
5. Should the stage placebos (#1101) be finished before anything is built on this family?

## Late innovation (`japan-late-innovation-v1`, #1070)

`a593b4c:src/horsetrack/countries/japan/research/late_innovation.py` separates the *forecastable* late move from residual winner information at T-6. `innovation_table` (`:351`) builds one row per runner on both boards. The stage is an offset logit (ridge 1) on ln_q_proj6 + r6, with one of three additions: (a) `d_hat`, (b) the unexpected move, or (c) both. Beside these run within-race placebos, a selector, a C4 (which adds `expected`) and the era and recency variants. Scoring is winner information at ln q_final plus capped Win returns. `d` is a target and scoring column only, never an input (`decision_columns`, `:210`).

**Shared fields:**
- **Source:** the board blocks `board_t11` / `board_t6` and #811's mining frame (`real_rows` `:1246`). `ln_q_proj` comes from two nowcasts: at T-11, #794's fold nowcast; at T-6, #1050's out-of-fold `ln_q_proj_t6v1` (variant hgb-d5-lr0.1).
- **Known when:** T-11 / T-6 boards (stamp rule). Features are read on the T-11 row.
- **Missing values:** the move forecast fills a missing feature with its training mean. The stage keeps only rows where all of r6, d_hat, unexpected and expected are finite, so the first fold (no forecast) drops out.
- **Scaling:** raw, ridge 1.
- **Era:** as in move interaction (`era_term`, `recency`, `effect_x_year` on the added terms).
- **Live:** no. #1050's `nowcast_t6_live` exists (display-only), so a live `d_hat` input could be computed.
- **Evidence:** private: `$HORSETRACK_DATA_DIR/reports/late-innovation/japan-late-innovation-v1-5389a53097b32efe.md` and `what-failed.md`. This was protocol 1 and ran from an uncommitted tree, so it needs a rerun before it is cited. Public (`docs/experiments/late-innovation-japan.md`, "What this rules out"): the pre/post-reform contrast is unmeasured; the figures and the verdict are withheld.

| feature | module:line | formula | duplicates |
|---|---|---|---|
| `ln_q_board11`, `ln_q_board6` | `a593b4c:research/late_innovation.py:364`, `:373` | ln of 1/O normalised over the race's priced runners | every family's ln q |
| `d_hat` | `a593b4c:research/late_innovation.py:381` | ln_q_proj6 (#1050) - ln_q_board6: the forecast remaining move | GBM `d_hat` (planned); `rule_features` `c1_drift` (#794's nowcast) |
| `observed` | `a593b4c:research/late_innovation.py:382` | ln_q_board6 - ln_q_board11 | `move_interaction` `observed`, GBM `move_observed` |
| `r6` | `a593b4c:research/late_innovation.py:384` | ln p6 - ln_q_proj6. **p6 was predicted at #794's projection but is divided by #1050's** | `flag_timing` `rho` (board), `r11` (projected, T-11) |
| `expected` | `a593b4c:research/late_innovation.py:431`, `:442` | T-11 board share + x'b, renormalised over the race, less the T-11 share. b is fitted *within race* (race-demeaned least squares) on earlier folds up to fold start - 7 days. x = `ln_q_proj11` + market-form features | `move_interaction` forecast (pooled OLS) |
| `unexpected` | `a593b4c:research/late_innovation.py:442` | observed - expected; `cross_fit_unexpected` (`:446`) does the same inside one outer split | `move_interaction` `unexpected` (different forecast) |
| `d` (target only) | `a593b4c:research/late_innovation.py:385` | ln_q_final - ln_q_board6, the realised remaining move | `late_panel` y (ln O_final - ln O_k) |

### Open questions for the owner
1. r6 divides the stack's p, which was built at #794's projection, by #1050's projection. Should the stack be refitted at the same offset, or should r6 be measured against the T-6 board?
2. The forecast's feature list is implicit: every column of `rows` that is not in `CORE` and not named "final". Should it be written out explicitly?
3. The run came from an uncommitted tree. Should it be rerun under protocol 2 on the v3 stack before it is cited (#1122)?
4. If the private result shows no winner information from `d_hat` or the unexpected move, is there any reason to keep `d_hat` as a GBM pack?

## Late confirm (`japan-late-confirm-v1`, #1073)

`a593b4c:src/horsetrack/countries/japan/research/late_confirm.py` re-confirms the incumbent's T-6 bets at T-3 and T-2 on **our own logged days**. `update_inputs` (`:156`) reads each pool's board at post - k by **fetch time** (`late_window.board_at`: `fetched_utc`, else `snapshot_utc`, at or before post - k), with the page clock `source_update_utc`. There is no fitted model, only rules:
- **Extension:** a bet with an update is kept when m + innovation > 0.02, and a bet without an update stands.
- **Placebo:** the innovation is permuted among the race's runners.
- **C4:** the latest fresh update is used, and a bet is kept unless the mean cross-pool disagreement is negative.

**Shared fields:**
- **Source:** our odds logs (`countries/japan/logger`), read through `late_window.RaceLog` and `late_panel`'s helpers.
- **Known when:** fetch time at or before post - k.
- **Scaling:** none (thresholds).
- **Era:** none.
- **Live:** no. `late_panel.late_inputs_live` (`a593b4c:research/late_panel.py:395`) builds similar late inputs, display-only.
- **Evidence:** unresolved: too few logged races against the frozen minimum race and meeting counts (`docs/experiments/late-confirm-japan.md`, "What this rules out": "Nothing"). The variants' figures are private: `$HORSETRACK_DATA_DIR/reports/late-confirm/japan-late-confirm-v1-af0e975d722ea343.md`.

| feature | module:line | formula | missing | duplicates |
|---|---|---|---|---|
| `innovation` | `a593b4c:research/late_confirm.py:143` | ln q_k - ln q_6 on our logged Win boards, each q over its own board's priced runners | NaN unless `updated` (never a zero move) | `late_panel` `move_t6`; the "observed move" idea over T-6 to T-k |
| `updated` | `a593b4c:research/late_confirm.py:144` (`late_panel._updated`) | the Win board at post - k has a later page clock than the one at post - 6 | False without both clocks | `late_panel` `updated_*` |
| `place_minus_win`, `qn_minus_win`, `bq_minus_win` | `a593b4c:research/late_panel.py:253-293`, called at `a593b4c:research/late_confirm.py:128` | **pool marginal less the Harville marginal from the Win shares at k**: Place m (1/lo normalised - Harville top-m normalised); Quinella each runner's share of the priced pairs' 1/odds less Harville's on the same pairs; bracket gap split to runners by Win share | NaN without the pool's board (Place: fewer than 5 runners) | **same names, different quantity** in `cross_pool_lead` / `cross_pool_mining` (implied Win share less w) |
| mean cross disagreement (`_x`) | `a593b4c:research/late_confirm.py:385` | mean of the three, NaN-skipping; C4 keeps a bet unless < 0 | NaN treated as "not negative" | none |
| `pool_growth` | `a593b4c:research/late_confirm.py:134`, `:146` | ln(Win pool total available by post - k / by post - 6) | NaN without an update | `rule_features` `win_pool_growth_t6` (history captures) |
| `win_age_min`, `place_age_min`, `qn_age_min`, `bq_age_min` | `a593b4c:research/late_confirm.py:147-150` | (post - k) less the board's page clock, in minutes | NaN without a clock | `rule_features` `*_board_age`; `cross_pool_lead` `*_board_age_s`; `flag_timing_v2` `age_s` |
| `m` (input from the incumbent) | `a593b4c:research/watch_confirm.py:651` | projected T-11 to T-6 move on the JRA-VAN history | - | see move interaction |

### Open questions for the owner
1. The rule sums m (projected, JRA-VAN history, T-11 to T-6) and innovation (observed, our logs, T-6 to T-k). These are two sources and two kinds of move. Is that sum meaningful, or should both moves be observed on one source?
2. The T-6 reference for the innovation is our logged T-6 board, not the JRA-VAN T-6 board the incumbent decided on. Should the two be aligned?
3. Team-Nave's late boards now cover T-3 and T-2 from 2020 (flag timing v2). Should this be rerun there instead of waiting for our logs to accrue (#1110)?
4. "No update means the bet stands" makes the rule asymmetric: it can only remove bets. Is that intended?
5. Should the cross-pool columns get distinct names from the cross-pool-lead ones?

## Flag timing (`japan-flag-timing-v1`, `japan-flag-timing-v2`, `japan-flag-timing-v2-flat2`, #1134)

`a593b4c:src/horsetrack/countries/japan/research/flag_timing.py` (v1, protocol 1) asks at which minute k, from T-15 down to T-1, the v2 stack's flag carries the most value. It also asks whether the board's rate of change adds to it, on Team-Nave's Win boards. `a593b4c:research/flag_timing_v2.py` (protocol 2) restricts this to the boards a bettor can act on (T-6, T-3, T-2, `executable` only) and uses the fixed rule p / q_k >= 1.05 / 0.8 (`ratio_threshold`, `:184`). It adds velocity and acceleration from distinct stamps, a pooled stage (rho, velocity, acceleration, rho x age_s; ridge 1, offset ln q_k) with a placebo that permutes the motion within race x board, and "timed" variants on the latest board out by D = post - close - margin. `-flat2` is the same design on the no-debut incumbent `stack_c4_v2_nodebut_flat_r100q0`.

**Shared fields:**
- **Source:** the frame blocks `tn_late_t<k>` (`frame/blocks/tn_late.py`; store table `teamnave_odds`, TAN): `win_odds`, `stamp_utc`, `prev_stamp_utc`, `prev_win_odds`, `has_tn_late_t<k>`, plus `post_close` (v1) or `win_avail_utc` (v2), and the spine's `post_utc`. p comes from the incumbent's out-of-fold export at `p_source(k)`: T-11 for k from 7 to 11 and at k = 15 (a look-ahead), T-6 for k <= 6 (`a593b4c:research/flag_timing.py:112`).
- **Known when:**
  - v1 uses rule 1 (latest snapshot stamped at or before post - k, acted on at stamp + the JRA-VAN lag, `post_close` boards kept).
  - v2 uses rule 2 (`board_available` at Team-Nave's calibrated lag), and a board counts only when `win_avail_utc` + placer margin is before the 即PAT close; otherwise the race is dropped at k and counted.
  - The data runs from 2020-09-26, holdout days are dropped, and vendor-gap races are missing.
- **Missing values:** a race without a k board is dropped at k, never filled. In the stages, a race (or race x board) with any NaN term has no stage p (`_complete`).
- **Scaling:** raw, ridge 1. Velocity is per minute while `age_s` is in seconds.
- **Era:** none (everything is after the reform).
- **Live:** no. A live minute-board feed exists (`board/feed.py`), but no flag-timing rule runs on it.
- **Evidence:**
  - v1: private, `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v1-45f7083641e84e20.md`.
  - v2-flat2: private, `$HORSETRACK_DATA_DIR/reports/flag-timing/japan-flag-timing-v2-flat2-e980cc1bb4c7bbe2.md`, with the private review's reading in `what-failed.md` ("Late board and timing"), including how many races have a T-3 or T-2 board out in time.
  - `docs/experiments/flag-timing-japan.md` withholds the figures.

| feature | module:line | formula | missing | duplicates |
|---|---|---|---|---|
| `ln_q` (k board) | `a593b4c:research/flag_timing.py:161`, `:170`; v2 `a593b4c:research/flag_timing_v2.py:643` | ln of 1/O normalised over the k board's priced runners (`has_` = 1, positive price) | runner absent | every family's ln q |
| `r`, `rho` | v1 `a593b4c:research/flag_timing.py:246`, `:247`; v2 `a593b4c:research/flag_timing_v2.py:808` | p / q_k and ln p - ln q_k, against the **observed** k board | - | `r11` / `ratio_11` / `r6` use q_proj (projected) |
| `rate_prev` (v1) | `a593b4c:research/flag_timing.py:177` | (ln q_k - ln q_prev) / minutes between the board's stamp and the previous Win snapshot's; q_prev normalised over `prev_win_odds` | NaN without a previous snapshot or a positive gap | `rule_features` `velocity_*`; v2 `velocity` |
| `rate_window` (v1) | `a593b4c:research/flag_timing.py:180` | (ln q_k - ln q_k') / (k' - k), k' the next earlier decision minute. Divides by **label** minutes, not the stamp gap | NaN at k = 15 or without the k' board | v2 `velocity` (actual stamps) |
| `m`, `r11` (v1 `confirm_table`) | `a593b4c:research/flag_timing.py:265`, `:267` | m = ln q_k2 - ln q_11 on Team-Nave boards (observed); r11 = p11 / q_11 (board) | runner on both boards only | `move_interaction` `observed` (JRA-VAN, T-6 only); incumbent `m` (projected) |
| `velocity` (v2) | `a593b4c:research/flag_timing_v2.py:717` | (ln q_s - ln q_s1) / minutes, s1 the race's previous **distinct** board stamp among every board the blocks name (polls of one stamp count once) | NaN without a previous distinct board; never interpolated | `rule_features` `velocity_*`; v1 `rate_prev`; `a593b4c:models/v0/nowcast_tn.py` velocity |
| `acceleration` (v2) | `a593b4c:research/flag_timing_v2.py:719` | 2 (velocity - velocity_before) / minutes from the second previous distinct board | NaN without two earlier boards | `rule_features` `acceleration_*` (no time divisor); `nowcast_tn` acceleration |
| `offset_s`, `age_s` (v2) | `a593b4c:research/flag_timing_v2.py:744`, `:745` (timed `:775`, `:776`) | post - stamp; (post - 60 k) - stamp (timed: D - stamp), seconds | - | `tn_late` block `age_s`; `rule_features` `win_board_age` (minutes) |
| `executable` (v2) | `a593b4c:research/flag_timing_v2.py:738` (timed `:777`) | win_avail_utc (or stamp + lag) + placer_margin_s < post - placer_close_s (`config/betting.yaml`) | False: the race is dropped at k | `board_available`'s availability rule |
| `rho:age_s` (v2 stage term) | `a593b4c:research/flag_timing_v2.py:886` | rho x age_s | race x board dropped | none |

### Open questions for the owner
1. Which ratio is "the flag": p / q_board (here) or p / q_proj (every other family)? They answer different questions: beating the board now, or beating the projected final.
2. p is stale at every k: the T-11 export serves k from 7 to 11, the T-6 export serves k <= 6, and the stack is never refitted at T-3 or T-2. Is a late refit wanted before more timing studies run?
3. Should v1's `rate_window` (label minutes) and `rate_prev` be retired in favour of v2's distinct-stamp velocity?
4. `rho:age_s` is in seconds, velocity is per minute, and the ridge is 1 with no standardisation. Should the stage terms be standardised?
5. `tn_late` also carries Place boards (`place_lo`, `place_hi`) and `n_snapshots_10m`, and neither is used. Should Place velocity and a poll-count activity measure be built?
6. The share of races with a T-3 or T-2 board out in time is in the private v2 report. If it is small, is the late-board idea operationally dead for 即PAT, or worth a faster feed?
