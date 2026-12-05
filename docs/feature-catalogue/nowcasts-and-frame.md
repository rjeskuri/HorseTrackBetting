# The price nowcasts, the frame blocks read directly, and the live side

Part of the [feature catalogue](../feature-catalogue.md). The cross-family section there compares these features with the other parts.

The nowcasts are not betting families. Each one forecasts the **final Win price** from an earlier board, and the
families use that forecast as their market term: `ln_q_proj`, the projected final share, is the offset that the mining
members, the stack and the rules are measured against. If a nowcast is weak, every family built on it inherits the
error. Seven modules build one:

| Nowcast | Module | Ticket | Board source | Decision time | Model | Live |
|---|---|---|---|---|---|---|
| C1 structural | `models/nowcast.py` | #85 | our own logs and JRA-VAN history | the D2 grid (60, 30, 16, 5, 2, 1 min) | phi x board + (1 - phi) x a logistic-normal late composition | can be loaded behind the shadow's draws interface (`models/v0/loader.py`); not the current pointer |
| v0 drift | `models/v0/nowcast.py` | #116 | our own logs | the D2 grid | shrunk mean move per (pool, tau, odds band) | **yes**: `current.json` "nowcast" is a v0 fit (#796's live fit) |
| v0 fold drift | `models/v0/nowcast_folds.py` | #794, #795, #796 | JRA-VAN history | T-11, T-6 at their real ages | the same cells, one fit per walk-forward fold, with an era term | the live fit (`live_fit`) is the pointer above |
| T-6 v1 | `a593b4c:models/v0/nowcast_t6.py` | #1050 | JRA-VAN history | T-6 | band cells, ridge, gradient boosting | features only (`nowcast_t6_live`), no live fit, no caller |
| T-6 v2 | `a593b4c:models/v0/nowcast_t6_v2.py` | #1091 | JRA-VAN history | T-6 | #1050's boosting plus six packs | features only (`nowcast_t6_live`), no live fit, no caller |
| Team-Nave late | `a593b4c:models/v0/nowcast_tn.py` | #1135 | Team-Nave (frame `tn_late_t<k>`) | T-6 to T-1, pooled | increment over T-6 v2: ridge, boosting, inner-CV `select` | features only (`nowcast_tn_live`), no live fit, no caller |
| Late panel | `a593b4c:research/late_panel.py` | #1092 | our own logs | T-6 to T-1.5 | T-6 v1 carried forward plus a ridge, leave one day out | features only (`late_inputs_live`), no caller |

Shared notation: O is a Win price (decimal odds), q = (1/O) normalised over the runners priced on that board, and
y = ln O_final - ln O_t is the target. Every model below predicts y and projects ln O_hat = ln O_t + y_hat. "Final" is
each combination's latest row in the source.

---

## C1 structural nowcast (`japan-c1-nowcast-final-shares-v2`, #85)

This model splits the final share into the money already on the board and the money still to come:
s_final = phi s_t + (1 - phi) s_late. Here phi = V_t / V_final is the pool's growth to the off, and
s_late = softmax(ln s_t + beta . f + sigma eps) is the late money's composition. One cell per (pool, tau), for WIN,
PLACE and Wide. Module: `src/horsetrack/countries/japan/models/nowcast.py`. The `ShadowNowcast` wrapper lets the
pointer switch to it. The current pointer names a v0 drift fit instead.

| Name | module:line | Source | Formula | Known when | Missing | Scaling | Era | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| `velocity_5`, `velocity_15` | `src/horsetrack/countries/japan/models/nowcast.py:1324` | the pool's shares on the board at t and at t - 5 and t - 15 min (`race_view`, `_pool_board` :756) | ln s_t - ln s_(t-lag), per combination | each row at its `fetched_utc` (else `snapshot_utc`), with no lag (owner 2026-11-26); for JRA-VAN rows, the board rule | **0** when the lag share is missing or non-positive; no missing flag | log shares, unstandardised | none | via `ShadowNowcast` only if the pointer names a C1 fit | `m` (T-6 v1), `move_t11`/`move_t6` (late panel, Team-Nave), `path_move_early`/`path_last_move` (T-6 v2) | measured against the random walk and v0 drift (`docs/experiments/nowcast-japan.md`, "What this rules out"); the figures are withheld (D21); private `$HORSETRACK_DATA_DIR/reports/nowcast-japan-6cc31a7fc685.md` |
| `ln_rank` | `src/horsetrack/countries/japan/models/nowcast.py:1328` | the shares at t | ln of the combination's rank by share in its race (1 = the most backed) | as above | never missing | log rank | none | as above | `m_rank` in T-6 v1 ranks the move, not the share | as above |
| phi (pool growth) inputs: minutes to post, `venue`, `race_no`, `grade` | `src/horsetrack/countries/japan/models/nowcast.py:1258` (`PoolGrowth.log_growth`) | the `__pool__` totals on every training snapshot; venue, race number and grade from the race | ln(V_final / V_m) = h(m) exp(theta . x): h is piecewise linear over `KNOTS`, and x is one-hot venue, race number and grade with ridge `EFFECT_RIDGE` | the board's minutes to post (known); the effects come from the card | a board without a total still gets phi from its minutes; V_final falls back to the training mean of ln V_final | one-hot plus ridge | none | as above | the volume pack's `vol_*_growth` (T-6 v2) measures the same growth directly instead of modelling it | as above |

The Place shares come from inverting JRA's stake-back-share rule (`place_shares`, `place_money_fit`). That inversion
failed first and was corrected in #410 (`docs/experiments/nowcast-japan.md`, "#410"). Wide was never scored: no
logged training day has Wide.

### Open questions for the owner
- Velocity is set to 0 when the lag board is missing, so "no earlier board" looks exactly like "no move". Should it
  be NaN with a flag, as the Team-Nave model does?
- Is C1 still a candidate at all? The pointer names v0, and #1050, #1091 and #1135 superseded it for Win. Keep it on
  the record as a diagnostic, or rebuild it?
- phi uses venue, race number and grade effects that are fitted once per training set and never re-checked by
  year. Is that acceptable for a 2014+ fit?

---

## v0 drift nowcast (`nowcast_v0`, #116; D8's price baseline)

The baseline. y is modelled as a shrunk cell mean per (pool, tau, odds band), and a forecast draws
ln O = ln O_t + mu + sigma eps. Module: `src/horsetrack/countries/japan/models/v0/nowcast.py`. Its configuration is
`config/nowcast_v0.yaml`: bands at 2, 5, 10, 20, 50 and 100, `prior_n` 50, and `max_board_age_s` per tau.

| Name | module:line | Source | Formula | Known when | Missing | Scaling | Era | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| odds band of O_t (`band`) | `src/horsetrack/countries/japan/models/v0/nowcast.py:266` | the low figure of the price at t from the logged board (`board_at`) | the number of cut points at or below O_t | the board at post - tau (fetch time); a board older than `max_board_age_s[tau]` drops its examples (:175) | an old or absent board drops the example | band index; cell mu = n ybar / (n + prior_n) (:279) | none (logged days only) | **yes**: the pointer's v0 fit, read by `board/best_bets.py` and the C6 shadow | the same bands are reused by #794 and #1050 (`band`); a different odds banding is `race_types.yaml` `fav_band` | the in-sample leave-one-day-out scores from `run_fit`; the shadow calibration (`docs/experiments/shadow-calibration-japan.md`) notes the price half was fitted on the scored meeting |
| tau (horizon) | `src/horsetrack/countries/japan/models/v0/nowcast.py:266` (cell key) | the decision grid (`config/decision.yaml`) | the cell key; an off-grid tau maps through `bucket_for` | known | n/a | categorical | none | yes | `stamp_offset_s` (Team-Nave) is the continuous version | as above |

### Open questions for the owner
- The cell means shrink to a (pool, tau) prior that has no mean of its own (an empty cell has mu = 0). So a sparse
  long-shot band is pulled to "no drift", not to the pool's average drift. Is that intended?
- The live pointer is this model. T-6 v1 and v2 were each scored against it (results withheld, D21), and neither
  was adopted. Should the live projection stay v0, or should one of them get a live fit?

---

## v0 fold drift nowcast (`japan-v0-nowcast-folds-v1` / `-v2`, #794 / #795; live fit `japan-v0-nowcast-live-v1`, #796)

#116's cells refitted per walk-forward fold, on JRA-VAN history boards read at their real ages (T-11 and T-6 by
stamp, under the lag file). It covers WIN and PLACE, plus Quinella and bracket from #795. The `full-era` variant
trains on pre-2014 days through an era offset. Module: `src/horsetrack/countries/japan/models/v0/nowcast_folds.py`.
It supplies `ln_q_proj` for most mining families (the fold nowcasts under `models/japan/v0/folds/full-era`).

| Name | module:line | Source | Formula | Known when | Missing | Scaling | Era | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| odds band of O_age | `src/horsetrack/countries/japan/models/v0/nowcast_folds.py:333` (y, and the band key `bisect_right` beside it) | the JRA-VAN `odds_timeseries` day files: the `history_checkpoint` board at age 11 or 6 | as v0; y = ln O_final - ln O_age, accumulated as (n, sum y, sum y^2) per cell | stamp at or before post - age, read at post - age + lag_s; nothing inside `post_close_min` | no board, no pair | band cells | **era term**: the per (pool, age) least-squares coefficient of the pre-2014 indicator beside the band means (`_era_terms` :482), subtracted from the pre-2014 moves (:577); `reform` variant: none | **yes**: `live_fit` mixes history cells (WIN and PLACE at 11 and 6) with logged-day cells (other pools, T-3 and T-2) | as v0 | measured per fold against the random walk (`docs/experiments/nowcast-folds-japan.md`, "What this rules out"); the figures are withheld; the Wide cells are in-sample |
| age (11, 6) | the same | the board's stamp | cell key | as above | n/a | categorical | as above | yes | v0's tau | as above |

### Open questions for the owner
- The era is a single additive shift per (pool, age), the same for every odds band. Pre-2014 favourite-longshot
  drift may differ by band. Is one shift enough?
- The Wide cells are borrowed from the logged live fit, so they are not walk-forward. Should Wide be left out of the
  fold fits until there is logged history for it?

---

## T-6 v1 nowcast (`japan-nowcast-t6-v1`, #1050)

The final Win price predicted at T-6 from the T-6 board, the T-11 to T-6 move, and the race type. Flat races only:
jump races are dropped and counted. Six variants: band cells, ridge, and four HistGradientBoosting grid points. They
are fitted per walk-forward fold from 2020-Q1 and exported out of fold as `ln_q_proj_t6v1`. Module:
`a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py`.

| Name | module:line | Source | Formula | Known when | Missing | Scaling | Era | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| `ln_o_t6` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:237` | JRA-VAN T-6 Win board (`history_checkpoint`) | ln O_T6 | stamp <= post - 6, read at post - 6 + lag_s | a runner unpriced at T-6 has no row | log | `era_pre` beside it | `nowcast_t6_live` (display-only, no live fit) | `ln_o` (Team-Nave), `win_odds` (late panel, raw) | measured against #794's fold nowcast and the random walk (`docs/experiments/nowcast-t6-japan.md`, "What this rules out"); the figures are withheld; private `$HORSETRACK_DATA_DIR/reports/nowcast-t6/japan-nowcast-t6-v1-7f7233e4fbc5-20261201T054857Z.md` |
| `band` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:281` | O_T6 | `nowcast_v0.yaml` bands (as v0) | as above | never | one-hot in ridge; not an input to the boosting | as above | as above | v0's band | as above |
| `m` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:229` | T-11 and T-6 Win boards | ln q_T6 - ln q_T11, each q normalised over its own board (a runner scratched between the boards stays in T-11's sum) | both boards by the history rule | **NaN** when unpriced at T-11 or there is no T-11 board; ridge: 0 plus a missing flag (:627); boosting: NaN native | raw (ridge penalty on the unstandardised value) | none | as above | `move_t6` (late panel: NaN unless the page clock updated), `move_t6` (Team-Nave: no update check), `path_move_early` (T-6 v2), draw's `late_move` (T-30 to checkpoint), move_interaction's observed move | as above |
| `m_rank` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:233` | m | rank of m in the race (1 = the largest m; ties go to the lower horse number) | as above | NaN without m | rank | none | as above | none | as above |
| `class_group` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:195` | the card `races.race_class` (store `races.parquet`) | `race_types.yaml` `class_group` map | the card (00:00 JST race day) | `unknown`; in the boosting, an `unknown` code is NaN | one-hot / categorical | none | as above | `race_types.segment_labels` class group (same map); T-6 v2's `rt_race_class` (the raw class) | as above |
| `surface` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:196` | the card `races.surface` | turf or dirt (jump races dropped) | the card | `unknown` | one-hot / categorical | none | as above | many families read the card's surface | as above |
| `field_band` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:192` | the count of runners priced on the T-6 Win board | <= 10, 11-14, 15-18 (`FIELD_EDGES`) | the T-6 board | never | categorical | none | as above | **different edges** in `race_types.yaml` `field_band` (<= 8, 9-12, 13+) | as above |
| `era_pre` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6.py:551` | race date | race day < 2014-06-07 (`PRICE_ERA_START`) | known | never | 0/1 | **era indicator** (ridge, boosting); band cells use #794's era term | n/a | spine `era_pre_reform` (same date) | as above |

The ridge design (`_ridge_design` :622) adds the interactions m x band and m x class group. The boosting
(`_hgb_matrix` :673) sees `ln_o_t6`, m, `m_rank`, class group, surface, field band and `era_pre`. It is early-stopped
on the latest tenth of each fold's training days.

### Open questions for the owner
- The ridge penalises unstandardised columns (m is in log units, everything else is one-hot), so the penalty's
  meaning depends on scale. Standardise per fold, as the Team-Nave model does?
- The field band edges (10 and 14) disagree with `race_types.yaml` (8 and 12). Pick one banding for the project?
- The `m` of a runner scratched between T-11 and T-6 keeps the scratched runner in T-11's normalisation. So every
  survivor shows a positive move. Renormalise T-11 over the T-6 runners?
- The variants learn from 2020 to the present but train on pre-2014 days through one era indicator. Is a single
  intercept shift enough for the pre-reform takeout?

---

## T-6 v2 nowcast (`japan-nowcast-t6-v2`, #1091, six input packs)

#1050's rows and inputs (all of the T-6 v1 table above, by reference) plus six packs. Each pack is added alone to
#1050's `hgb-d5-lr0.1`, and `all` adds every pack. Exported out of fold as `ln_q_proj_t6v2`. Module:
`a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6_v2.py`. The `cross-pool` variant is the offset the Team-Nave
model learns on (`OFFSET_VARIANT`).

Known when, for every board column: rows readable by the T-6 history board (stamp + lag_s, never inside
`post_close_min`), with the T-6 read at post - 6 min + lag_s. The T-20 board is read at post - 20 + lag_s.
Quinella and bracket rows are read only within 60 minutes of the post. Missing values stay NaN; the boosting routes
them natively. Scaling: none (boosting). Era: #1050's `era_pre`, plus the year trend and recency weights in
`recency` and `all`.

| Name | module:line | Source | Formula | Missing | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|
| `path_n` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_t6_v2.py:371` | every JRA-VAN Win capture from the T-20 board to T-6 | the number of path points in the race (the same value for every runner) | 0 points gives NaN for the others | `nowcast_t6_live` | `n_snapshots_10m` (Team-Nave, per board) | measured against v1, v0 and the random walk (`docs/experiments/nowcast-t6-v2-japan.md`, "What this rules out"); the figures are withheld; private `$HORSETRACK_DATA_DIR/reports/nowcast-t6-v2/japan-nowcast-t6-v2-307bc514c26d-20261204T025055Z.md` |
| `path_move_early` | `...nowcast_t6_v2.py:358` | path | ln q on the latest point by T-11 less ln q on the runner's first point | NaN without either | as above | `m` (v1) spans T-11 to T-6; this spans T-20 to T-11 | as above |
| `path_slope` | `...nowcast_t6_v2.py:363` | path | least-squares slope of ln q on minutes | NaN with fewer than 2 points | as above | `velocity` (Team-Nave: one interval only) | as above |
| `path_vol` | `...nowcast_t6_v2.py:364` | path | sqrt(sum of squared moves / minutes spanned) | as above | as above | none | as above |
| `path_last_move` | `...nowcast_t6_v2.py:365` | path | the last interval's move per minute | as above | as above | `velocity` (Team-Nave), C1 `velocity_5` | as above |
| `path_accel` | `...nowcast_t6_v2.py:367` | path | last move per minute less the one before (**not divided by time**) | NaN with fewer than 3 points | as above | Team-Nave `acceleration` **divides by the minutes between stamps** (a different unit) | as above |
| `path_range` | `...nowcast_t6_v2.py:377` | path | max - min ln q | NaN without points | as above | none | as above |
| `path_since_change` | `...nowcast_t6_v2.py:369` | path | minutes from the runner's last price change (else its first point) to the T-6 read | as above | as above | `prev_gap_min` (Team-Nave) | as above |
| `path_age` | `...nowcast_t6_v2.py:379` | path | minutes from the newest point to the T-6 read | as above | as above | `age_s` (Team-Nave), `page_age_min` (late panel) | as above |
| `xp_*` (`qn_implied`, `place_implied`, `bq_implied`, `qn_minus_win`, `place_minus_win`, `bq_minus_win`, `consensus`, `consensus_minus_win`, `qn_lead`, `qn_lead_gap`, `qn_lead_unpriced`, `place_range_width`) | `...nowcast_t6_v2.py:523` (`_cross_pool`, which calls `research.cross_pool_mining.cross_pool_features` at checkpoint 6) | T-11 and T-6 history boards (Win, Place, totals), the 't6' Quinella and bracket boards, the 't11' Quinella lead board | the cross-pool family's formulas (see that family's section); prefixed `xp_` | NaN where a pool or pair is absent | as above | **the same names with a different formula** in `late_panel` (forward Harville marginal, not the iterative implied fit); `cross_pool_lead` packs | as above |
| `xp_place_age`, `xp_qn_age`, `xp_bq_age` | `...nowcast_t6_v2.py:517` | the newest priced row of each pool readable by T-6 | minutes from that row to the T-6 read | NaN without the pool | as above | `place_age_min`, `qn_age_min`, `bq_age_min` (late panel) | as above |
| `vol_win_ln_t6` | `...nowcast_t6_v2.py:424` | the Win `__pool__` total on the T-6 board | ln total | NaN without a total, never filled | as above | money_flow's pool features (their own formula) | as above |
| `vol_win_growth`, `vol_place_growth`, `vol_qn_growth`, `vol_bq_growth` | `...nowcast_t6_v2.py:412` | pool totals at T-20 and T-6 | ln(total T-6 / total T-20) | NaN propagates | as above | C1's phi models the growth to the off | as above |
| `vol_win_growth_late` | `...nowcast_t6_v2.py:412` | Win totals at T-11 and T-6 | ln(T-6 / T-11) | as above | as above | as above | as above |
| `vol_new_share` | `...nowcast_t6_v2.py:418` | Win totals and shares at T-20 and T-6 | (P6 q6 - P20 q20) / (P6 - P20): the runner's share of the money staked in between | NaN unless P6 > P20 | as above | C1's `late_composition` (the same identity); money_flow's flow features | as above |
| `vol_new_excess` | `...nowcast_t6_v2.py:431` | as above | `vol_new_share` - q6 | as above | as above | as above | as above |
| `vol_new_share_late` | `...nowcast_t6_v2.py:418` | totals and shares at T-11 and T-6 | as above, from T-11 | as above | as above | as above | as above |
| `mv_ln_ratio_t11`, `mv_ln_ratio_t6` | `...nowcast_t6_v2.py:743` | the out-of-fold `stack_c4_v2-t<k>` export and the T-k board's q | ln p - ln q_k | NaN where the export lacks the runner; an in-sample export row raises `InvalidProvenance` | **no** (`NOT_LIVE`) | the stack's own flag p / q (the watch-confirm and flag-timing families) | **untested**: no fit row ever carried it (the export starts 2025-Q2), so the `model-view` variant equals #1050's fit (ledger, #1091 row) |
| `rt_race_class` | `...nowcast_t6_v2.py:281` | the card `race_class` | the raw class if it appears in the class-group map, else `unknown` | `unknown` | yes | `class_group` (v1, coarser) | measured, withheld |
| `rt_distance_band` | `...nowcast_t6_v2.py:282` | the card `distance_m` | `race_types.yaml` `distance_band` | `unknown` | yes | `race_types.segment_labels` distance band (same edges) | as above |
| `rt_venue` | `...nowcast_t6_v2.py:283` | the card venue | the label | `unknown` | yes | C1's venue effect | as above |
| `rt_race_no` | `...nowcast_t6_v2.py:284` | the card race number | the number | NaN | yes | C1's race-number effect | as above |
| `rt_post_hour` | `...nowcast_t6_v2.py:285` | the card `post_time_local` | JST hour + minutes / 60 | NaN if unreadable | yes | none | as above |
| year trend (no row column) | `...nowcast_t6_v2.py:870` | race date | decimal year | never | n/a | none | as above |
| recency weight (no row column) | `...nowcast_t6_v2.py:913` | race date, fold `train_end` | 0.5 ** (age in years / half-life), half-life from (1, 2, 4, 8) chosen walk-forward | never | n/a | Team-Nave `select`'s half-life (None, 1, 2) | as above |

(`...` is `src/horsetrack/countries/japan/models/v0/`.)

### Open questions for the owner
- The model view was never tested because of fold timing (ledger #1091 row). Rerun once #1172/#1143 extend the stack
  export back in time, or drop the pack?
- `xp_*` and `late_panel`'s `*_minus_win` use the same names for two different disagreement measures. Rename one,
  or build one shared function?
- `path_accel` (difference of per-minute moves) and Team-Nave's `acceleration` (also divided by the elapsed minutes)
  share a word but not a unit. Unify?
- `vol_*` and the cross-pool pack depend on whether the JRA-VAN series carries totals and pair rows in a given year
  (recorded privately). Are those years' NaNs informative about the era rather than about the race?
- The recency variant searches four half-lives plus the year trend. Is that worth the variant count, given that the
  base model already has `era_pre`?

---

## Team-Nave late nowcast (`japan-nowcast-tn-v2`, #1135)

One pooled model over the decision times T-6 to T-1 on Team-Nave's late boards. It learns only the increment over
#1091's T-6 forecast: target y - d6, prediction y_hat = d6 + f(x). Variants: rw, t6v2, ridge, two boosting settings,
and `select` (feature set x ridge penalty x half-life chosen by inner chronological CV on winner log-likelihood).
Rows that are not executable are predicted but never trained on. Module:
`a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_tn.py`. It reads the frame directly (`load_frame` :1559, the
columns of `frame_columns` :356).

Known when, for every board column: block `tn_late_t<k>`, each pool's `board_available` board (rule 2, #1147) at
decision post - k + Team-Nave's calibrated lag, cutoff post - k. Block t<k+1> supplies the older velocity, and blocks
t11 and t6 the moves. Nothing from a later block is read. Era: none (the span starts 2020-09-26). Scaling: ridge
features standardised per fold on training rows (`_standardise` :811), with NaN set to 0 plus a missing flag
(`_design` :825); the boosting is raw, with NaN native.

| Name | module:line | Source | Formula | Missing | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|
| `ln_o` | `a593b4c:src/horsetrack/countries/japan/models/v0/nowcast_tn.py:508` | `tn_late_t<k>_win_odds` | ln O_k | runner unpriced at k: no row | `nowcast_tn_live` (display-only) | `ln_o_t6` (v1), `win_odds` (late panel) | measured against rw and t6v2, plus the Win policy against both nulls (`docs/experiments/nowcast-tn-japan.md`, "What this rules out"); the figures are withheld; private `$HORSETRACK_DATA_DIR/reports/nowcast-tn/japan-nowcast-tn-v2-1dc88ab595a2-20261205T022712Z.md` |
| `ln_q` | `...nowcast_tn.py:509` | as above | ln of the normalised 1/O over the race's runners priced at k | as above | as above | every family's ln q | as above |
| `stamp_offset_s` | `...nowcast_tn.py:523` | `tn_late_t<k>_stamp_utc`, spine `post_utc` | post - stamp, in seconds | NaN without either | as above | v0's tau (discrete) | as above |
| `age_s` | `...nowcast_tn.py:564` | `tn_late_t<k>_age_s` | (post - k) - stamp, in seconds | as given | as above | `path_age`, `page_age_min` | as above |
| `d6` | `...nowcast_tn.py:580` | `ln_q` and #1091's `ln_q_proj_t6v2` (`cross-pool` export) | ln q_k - ln q_proj_t6v2: the carried T-6 forecast's remaining move; **both a feature and the offset** | a race missing an offset row is dropped (`no_offset`); an in-sample offset row raises | **no** (`offsets=None` live, so d6 is NaN) | the late panel's `y_hat_carry` (the same idea, from #1050) | as above |
| `move_t11`, `move_t6` | `...nowcast_tn.py:510` | blocks t11 and t6 | ln q_k - ln q on that block, each normalised over its own block | NaN if unpriced there; `_missing` flag | as above | late panel `move_t11`/`move_t6` (NaN unless the page clock updated; **here a repeated board gives 0**), v1 `m` | as above |
| `prev_gap_min` | `...nowcast_tn.py:514` | the block's `stamp_utc`, `prev_stamp_utc` | minutes between the board and its previous stamp | NaN; flag | as above | `path_since_change` | as above |
| `velocity` | `...nowcast_tn.py:352` | block k's board and its previous board | (ln q_k - ln q_prev) / elapsed minutes, q_prev over the runners with a previous price | NaN without a previous board or with equal stamps; flag | as above | `path_last_move` (T-6 v2), C1 `velocity_5`, flag_timing's rate | as above |
| `acceleration` | `...nowcast_tn.py:519` | velocity on blocks k and k+1 | (v_k - v_(k+1)) / minutes between the two stamps | NaN unless both exist and the stamps differ; flag | as above | `path_accel` (no division by time) | as above |
| `n_snapshots_10m` | `...nowcast_tn.py:575` | `tn_late_t<k>_n_snapshots_10m` | Team-Nave snapshots in the last 10 min (the block's count) | as given | as above | `path_n` | as above |
| `<x>_missing` (5 flags) | `...nowcast_tn.py:576` | the five columns that can be NaN | 1 where x is NaN | never | as above | the only family in this group with explicit flags (T-6 v1's ridge has one for m) | as above |
| `class_group`, `surface`, `field_band` | `...nowcast_tn.py:543`, `:545` | the frame's `card` block (`race_class`, `surface`), runners priced at k | as in T-6 v1 (the same maps and field edges) | `unknown` | as above | T-6 v1 | as above |
| `executable`, `repeat` (row filters, not inputs) | `...nowcast_tn.py:536`, `:535` | `win_avail_utc`, betting.yaml's placer close and margin, block t<k+1>'s stamp | out by the placer cutoff, and a new stamp versus t<k+1>; k = 1 never executable | n/a | as above | flag_timing_v2's `executable` (the same rule) | n/a |

### Open questions for the owner
- `d6` is both the offset and an input, so the model can learn to partly undo the offset. Intended, or should d6
  leave the feature set?
- Live has no d6 (no offset rows), so the live features cannot reproduce the trained model even once a live fit
  exists. Should a live T-6 v2 projection be built first?
- `move_t6` here is 0 when the block repeats the T-6 board, while the late panel sets NaN when the page clock has not
  updated. Which convention should the project keep?
- The span starts in 2020-09, with folds under `late_min_train`, so there are few scored quarters. Is the `select`
  search (37 candidates per fold) too wide for that span?

---

## Late panel and its late forecast (`japan-late-panel-v1`, #1092)

The sub-T-6 panel from our own JRA odds logs, one row per race x runner x k for k in 6, 5, 4, 3, 2.5, 2 and 1.5 min.
It carries a descriptive late forecast: the T-6 v1 forecast carried forward as an offset, plus a ridge fitted
**leave one day out**. Module: `a593b4c:src/horsetrack/countries/japan/research/late_panel.py`. Each pool's board at k is
`late_window.board_at`'s: the latest capture whose rows of that pool were fetched by post - k. A row fetched later is
never read.

Era: none (logged days from 2026-11). Scaling: ridge on standardised `RIDGE_COLUMNS` (`_ridge` :428). NaN is set to 0
with **no flag** (:472).

| Name | module:line | Source | Formula | Known when | Missing | Live | Duplicates | Evidence |
|---|---|---|---|---|---|---|---|---|
| `win_odds` | `a593b4c:src/horsetrack/countries/japan/research/late_panel.py:341` | logged Win board at k | O_k (raw, not logged) | fetched by post - k | runner unpriced: no row | `late_inputs_live` | `ln_o` (Team-Nave), `ln_o_t6` | descriptive only: "Nothing yet" (`docs/experiments/late-panel-japan.md`, "What this rules out"); private `$HORSETRACK_DATA_DIR/reports/late-panel-japan.md` |
| `page_age_min` | `...late_panel.py:342` | the board's page clock | (post - k) - page clock, in minutes | as above | NaN without a clock | yes | `age_s`, `path_age` | as above |
| `move_t11`, `move_t6` | `...late_panel.py:347` | Win boards at k and at post - 11 / post - 6 | ln q_k - ln q_ref | as above | **NaN unless the board at k has a later page clock than the reference** (`updated_*`) | yes | Team-Nave `move_*` (0 on a repeat), v1 `m` | as above |
| `updated_t11`, `updated_t6` | `...late_panel.py:345` | page clocks | the board at k is newer than the reference | as above | False without both clocks | yes | Team-Nave's `executable` "new decision" test | as above |
| `place_minus_win` | `...late_panel.py:269` | Place board at k, Win shares at k | P x (normalised Place 1/lo minus Harville top-P from Win, normalised), P = 3 with 8+ runners, 2 with 5-7 | as above | NaN under 5 runners or without Place | yes | `xp_place_minus_win` / cross_pool_mining (iterative implied fit) | as above |
| `qn_minus_win` | `...late_panel.py:278` | Quinella board at k | each runner's share of priced pair 1/odds minus the forward Harville marginal over the same pairs | as above | NaN without Quinella | yes | `xp_qn_minus_win` (different formula) | as above |
| `bq_minus_win` | `...late_panel.py:293` | bracket board at k, drawn field (largest horse number fetched) | the bracket's gap, split to runners by Win share | as above | NaN without a bracket board | yes | `xp_bq_minus_win` (different formula) | as above |
| `place_age_min`, `qn_age_min`, `bq_age_min` | `...late_panel.py:261` | each pool board's page clock | page age, in minutes | as above | NaN | yes | `xp_*_age` | as above |
| `win_odds_t6` | `...late_panel.py:339` | logged Win board at post - 6 | O_T6 (for the carried offset) | fetched by post - 6 | NaN: the offset falls back to the random walk | yes | `ln_o_t6` | as above |
| `class_group`, `surface`, `field_band` | `...late_panel.py:330` | the store card (`nowcast_t6.race_labels`) | as T-6 v1 (field band of the runners priced at k) | the card | `unknown`; live has no card, so always `unknown` | labels only, not ridge inputs | T-6 v1 | as above |
| `y_hat_carry` (offset) | `...late_panel.py:441` (`_offset`) | `win_odds_t6`, #1050's `hgb-d5-lr0.1` out-of-fold `y_hat` | ln O_T6 + y_hat_t6 - ln O_k | as above | y_hat_t6 = 0 where #1050 has no row; 0 without O_T6 | no | Team-Nave `d6` | as above |

### Open questions for the owner
- Leave one day out lets later days train the forecast for earlier days. That is fine for a description, but not for
  any number used downstream (e.g. by `late_confirm`). Switch to walk-forward once enough days exist?
- #1050's export probably has no row for most logged days (they fall after its folds), so the "carried T-6 forecast"
  is often just the random walk. Check the coverage?
- Live has no card, so the labels are always `unknown`. Pass the day's card log?
- NaN is set to 0 with no flag in the ridge, while Team-Nave adds flags. Align?

---

## Frame blocks read directly as features

`frame/mask.py`'s `mask_at` is called only by `research/race_types.py`. Every other consumer applies its own timing
to the columns it reads, which is a silent-leak risk for new families (private audit
`$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/model-build-audit.md`, Part 3 §6). Block rules come from
`frame/rules.py` `block_rule(table)` over `config/availability.yaml`. Label blocks (`y_price`, `y_result`) are read by
nearly every consumer as outcomes only and are not listed per consumer.

| Block | Consumer (read at) | Columns read | Used as | Block rule / availability |
|---|---|---|---|---|
| `spine` | every frame reader; `a593b4c:research/move_interaction.py:1762`, `a593b4c:research/watch_confirm.py:2089` read it straight from the files | keys, `venue`, `race_no`, `post_utc`, `era_pre_reform` | keys, decision times; the era is recomputed from the date in money_flow (`research/money_flow.py:391`) and T-6 v1 rather than read | runners rule: 00:00 JST race day; no avail column |
| `card` | `a593b4c:research/debut_mining.py:678` | `race_class`, `surface`, `distance_m`, `trainer_code` | debut segment and A/E cells | races/runners offset 00:00 JST race day (`field_size`, `is_scratched` are the accepted results-derived leak) |
| `card` | `a593b4c:research/draw_mining.py:484`, `:513` | `venue`, `surface`, `distance_m`, `rail_setting`, `draw`, `actual_wt_kg`, `is_scratched` | draw-bias cell, weight vs field | as above |
| `card` | `a593b4c:research/layoff_mining.py:413` | `jockey_code`, `trainer_code`, `actual_wt_kg` | trainer layoff A/E, weight | as above |
| `card` | `a593b4c:research/same_day_mining.py:613` | `surface`, `distance_m`, `draw`, `jockey_code`, `is_scratched` | same-day bias cells | as above |
| `card` | `a593b4c:research/absorption_mining.py:422`, `a593b4c:research/absorption_interactions.py:861` | `surface` | going-change grouping | as above |
| `card` | `research/race_types.py:182` (through `mask_at`) | `race_class`, `surface`, `distance_m`, `weight_type` | segment labels | as above, masked at post - k |
| `card` | `a593b4c:models/v0/nowcast_tn.py:1559`; `a593b4c:research/flag_timing.py:1051`, `a593b4c:research/flag_timing_v2.py:1938` | `race_class`, `surface` | class group, surface; jump filter | as above |
| `card_weights` | `a593b4c:research/layoff_mining.py:413` | `horse_wt_kg` | body weight vs own median | gate post_utc - 60 min (always open at T-11/T-6) |
| `card_going` | `a593b4c:research/absorption_mining.py:422` | `going` + `card_going_avail_utc` | going change (gated on its avail) | gate post_utc - 60 min |
| `card_going` | `a593b4c:research/draw_mining.py:513`; `research/race_types.py:182` | `going` | sire-going cell; going label | as above (draw reads the value without its avail column, safe only for k <= 60) |
| `pedigree` | `a593b4c:research/draw_mining.py:513` | `ped_sire_name`, `ped_sire_lineage_name` | sire line | static (`horse_pedigree`) |
| `sale` | `a593b4c:research/debut_mining.py:678` | `sale_price_yen` | sale price | column rule `sales.available_utc` (latest sale before the race) |
| `runner_extra` | `a593b4c:research/debut_mining.py:678` (`runner_extra_avail_utc` checked at :684) | `runner_extra_owner_code` | owner debut A/E | `runner_extras` offset 00:00 JST race day |
| `runs` (long) | `a593b4c:research/debut_mining.py:625`, `a593b4c:research/layoff_mining.py:388` | horse, date, jurisdiction, surface, distance, trainer/jockey, weight, finish, `win_odds`, scratched | form history, strictly before race day in each family | `horse_runs`: a run is known from 00:00 JST the next day |
| `board_t11`, `board_t6` | `research/money_flow.py:465`, `a593b4c:research/cross_pool_mining.py:496`, `a593b4c:research/same_day_mining.py:613`, `a593b4c:research/ensemble_gbm.py:1161`, `research/race_types.py:182`; files direct in `a593b4c:research/move_interaction.py:1769`, `a593b4c:research/watch_confirm.py:2069` | `board_t<k>_win_odds` | ln q at the checkpoint (market term), same_day's favourite q, the fav and field labels, the decision price | odds_timeseries; JRA-VAN boards at stamp <= post - k, read at stamp + lag_s (`history_checkpoint`) |
| `captures` (long) | `research/money_flow.py:458`, `a593b4c:research/absorption_mining.py:419`, `a593b4c:research/absorption_interactions.py:860`, `a593b4c:research/cross_pool_mining.py:533`, `a593b4c:research/cross_pool_lead.py:1111`, `a593b4c:research/draw_mining.py:518`, `a593b4c:research/ensemble_gbm.py:1181` (feeds `rule_features`); live `board/ensemble_live.py:253` (`panel_values`) | `stamp_utc`, `min_to_post`, `win_odds`, `place_lo`/`place_hi`, `scratched`, the four pool totals, `avail_utc` (cross_pool_lead) | every board-flow, cross-pool, absorption, trajectory, sales, timing and late-move feature | odds_timeseries; `avail_utc` = stamp + lag_s; families filter on stamp <= post - k themselves |
| `pairs_board` (pairs) | `a593b4c:research/cross_pool_mining.py:534`, `a593b4c:research/cross_pool_lead.py:1112` | `pool`, `pair`, `checkpoint`, `odds` | Quinella and bracket implied shares, Quinella lead | odds_timeseries, avail |
| `tn_late_t<k>` (k = 15, 11 .. 1) | `a593b4c:models/v0/nowcast_tn.py:1559` (t1-t7, t11, t6); `a593b4c:research/flag_timing.py:1051`, `a593b4c:research/flag_timing_v2.py:1938` (all k) | `win_odds`, `stamp_utc`, `prev_stamp_utc`, `prev_win_odds`, `age_s`, `n_snapshots_10m`, `win_avail_utc` (v2 and tn), `post_close` (v1) | the board, velocity, acceleration, executability | `avail` (set in the block): `board_available` at post - k + Team-Nave's lag, cutoff post - k (rule 2; the frozen v1 family names rule 1) |

The market-form family (`research/market_form.py` `load_runs`) and `board/ensemble_live.py`'s form history read the
jravan `runners`/`races` store tables, **not** the frame's `runs` block. So two form histories exist. JRDB (`jrdb_mining`)
reads `jrdb_pre_race` from the store, not the frame's `jrdb_*` blocks. Debut's DM/TM read the store's
`mining_predictions`, not `mining_dm`/`mining_tm`.

### Blocks no feature family reads

Grepped across `research/`, `models/` and `board/`. "(not built)" means the block is declared but has no files, per
the private audit's Floor 0.

- `board_eve`, `board_morning`, `board_t60`, `board_t30`, `board_t20` (not built). The capture panel is read
  instead.
- `pairs_eve`, `pairs_morning`, `pairs_t60` .. `pairs_t6` (the per-horse pair summaries, not built). Only
  `pairs_board` is read.
- `log_t3`, `log_t2`, `log_pairs` (not built). The late panel rejected them because they take rows fetched up to the
  post.
- `ck_horse`, `ck_jockey`, `ck_trainer` (the CK career counts, point in time from 2007-10-06, earlier by subtraction).
- `exclusions` (the JG lists).
- `jrdb_kyi`, `jrdb_cyb`, `jrdb_cha`, `jrdb_tyb`, `jrdb_kka`, `jrdb_bac`, `jrdb_kab`, `jrdb_oz`, the pending
  `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds`, and `jrdb_joa` (built since, #984; the feature
  concept `jrdb_joa`, outside this grep, reads it).
- `mining_dm`, `mining_tm` (JRA-VAN's mining predictions).
- `race_extra`, `race_extra_going`, `runner_extra` (all columns except the owner code).
- `horse_extra`, `owner_master`, `breeder_master`, `jockey_master`, `trainer_master`, `horse_static`.
- `special_reg`, `schedule`, `course_note` (the TK, YS and CS notices).
- `track_first`, `track_last` (cushion and moisture; year files built, no values until #228 writes `track_condition`).
- `wx_t180`, `wx_t60`, `wx_t0` (weather).
- `sale`'s other columns, the `card`'s names, prize, course config and season, and `card_weights`'
  `horse_wt_change_kg`.

---

## The live side (`board/ensemble_live.py`, `board/snapshot.py`)

`board/snapshot.py` builds boards (board at t, history and live checkpoints, final board, post times, decision grid)
and computes no feature itself. `board/ensemble_live.py` computes member inputs for **two** members only: the money
flow columns (`money_flow.flow_features` on the day's log through `captures.panel_values`) and the market-form columns
(`market_form.features_at` on the day's card log over the store runs). `ensemble_p` predicts only the linear mining
form. GBM members cannot score live. Members without a live fit raise `MissingInput`, or give logp 0 under
absent="zero". The pointer's ensemble names 15 members, so on race day `p_ensemble` resolves to a status, not a number
(private audit Part 2). Live q is the raw board's 1/O in `board/shadow_feed.py:639`, and the v0-projected board's 1/O
in `board/plans_live.py:238`. Training used the fold nowcasts' `ln_q_proj`.

| Feature or input | History implementation | Live implementation | Status |
|---|---|---|---|
| money flow (`money_flow.FEATURE_COLUMNS`, member `board_flow_v1`) | `research/money_flow.py` on the capture panel | `ensemble_live.member_inputs_live` (`board/ensemble_live.py:236`) | **live** (the same code path), but no member live fit is persisted (#992) |
| market form (`market_form.FEATURES`, member `form_ae_v1`) | `research/market_form.py` / `market_form_run.py` | `member_inputs_live` via `market_form.features_at` | **live**, the same caveat |
| cross-pool (`board_crosspool_v1`) | `a593b4c:research/cross_pool_mining.py` | none | no |
| absorption (`board_absorption_v1`, `absorption_ix_*`) | `a593b4c:research/absorption_mining.py`, `a593b4c:research/absorption_interactions.py` | none (scratch timing would need the live panel) | no |
| draw (`draw_v1`) | `a593b4c:research/draw_mining.py` | none | no |
| layoff (`layoff_v1`) | `a593b4c:research/layoff_mining.py` | none | no |
| same-day (`same_day_v1`) | `a593b4c:research/same_day_mining.py` | none | no |
| debut (`debut_v1`, segment stack) | `a593b4c:research/debut_mining.py` | none | no |
| JRDB (`jrdb_v1`, `jrdb_v2`) | `a593b4c:research/jrdb_mining.py` | none | no |
| GBM members (`gbm_*_v1`, `gbm_*_v2`) and `rule_features` packs | `a593b4c:research/ensemble_gbm.py`, `a593b4c:research/rule_features.py` | none; `ensemble_p` cannot evaluate a tree model | no |
| level-1 exports (rating, ability, interactions, competition, lineage, p_speed) | `a593b4c:research/member_exports.py` | none | no (and not in any stack) |
| v0 drift projection | `models/v0/nowcast.py`, `nowcast_folds.live_fit` | `current.json` "nowcast" via `models/v0/loader.py`; `board/best_bets.py` projects with it | **live** |
| C1 structural projection | `models/nowcast.py` | `ShadowNowcast`, only if the pointer names a C1 fit | loadable, not current |
| T-6 v1 inputs | `a593b4c:models/v0/nowcast_t6.py` | `nowcast_t6_live` (`a593b4c:models/v0/nowcast_t6.py:289`) | features only: no live fit, no caller |
| T-6 v2 inputs (path, cross-pool, volume, race type) | `a593b4c:models/v0/nowcast_t6_v2.py` | `nowcast_t6_live` (`a593b4c:models/v0/nowcast_t6_v2.py:797`, rule 2 by default) | features only; the model view is `NOT_LIVE`; no live fit, no caller |
| Team-Nave late inputs | `a593b4c:models/v0/nowcast_tn.py` | `nowcast_tn_live` (`a593b4c:models/v0/nowcast_tn.py:645`) on live `teamnave_odds` rows | features only; `d6` is NaN live (no offset); no live fit, no caller |
| late panel inputs | `a593b4c:research/late_panel.py` | `late_inputs_live` (`a593b4c:research/late_panel.py:395`) | features only; no card, so labels are `unknown`; no caller |
| T-11 / T-6 boards | `snapshot.history_checkpoint` (stamp + lag) | `snapshot.live_checkpoint_by_stamp` (page clock floored to the minute, first fetch), both via `board_available` | **live**, one rule (#1141) |
| segment labels | `research/race_types.segment_labels` | the same function on the live card (`ensemble_live.entry_for`) | live |
| era segment | `era_pre_reform` | fixed 0 (`LIVE_SEGMENTS`) | live by construction |

### Open questions for the owner
- Should the live projection fed to `ensemble_p` be one thing? Today the shadow feed uses the raw board, plans use the
  v0 projection, and training used the fold-nowcast projection.
- Three nowcast `*_live` functions and `late_inputs_live` exist with no caller and no live fit. Wire one (which?) or
  mark them as dead code?
- Is a feature store keyed by (race, horse, t) and shared by history and live (audit Part 4) the way to give every
  member a live path, rather than porting family by family?
