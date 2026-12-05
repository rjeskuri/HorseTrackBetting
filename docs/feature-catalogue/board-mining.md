# The board and market mining families

Part of the [feature catalogue](../feature-catalogue.md). The cross-family section there compares these features with the other parts.

The five families below share one machine, the mining harness `src/horsetrack/countries/japan/research/mining.py` (#807, #808), described once in [form-mining.md](form-mining.md#the-mining-harness-researchminingpy-807-808): its discovery and confirmation fits, its missing-value rule (a race where any runner lacks a feature leaves that fit; a race-constant feature is a failed fit), its z-scoring inside each fit (features are written raw, as float32) and its one era term `era_pre_reform x ln q_final`. What this group adds:

- **Board timing (shared by the four board families).** A capture is readable at T-k when its JRA-VAN stamp is at or before post - k (`min_to_post >= k`), on the master frame's capture panel `captures` (#899). That is the stamp rule, "rule 1". The protocol-v2 availability rule, `board/availability.py` `board_available` (stamp plus lag, out by the decision), is not applied, even though the panel carries `avail_utc`. The panel holds one eve capture, one morning capture (the first at or after 07:00 JST) and window captures from post - 60 min only (`frame/checkpoints.py`).
- **Live.** `src/horsetrack/countries/japan/board/ensemble_live.py` `member_inputs_live` computes the money-flow and market-form features on race day (lines 253-262). It computes no other family in this group. Even for those two the live stack never scores, because no member live fit is written: `member_fits` is null (`$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/model-build-audit.md`, Part 2).
- **Evidence sources.** Per-feature discovery results, and each member's confirmation and stack v3 (`japan-ensemble-c4-v3`) leave-one-out results, are private: the discovery file named in each table, `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/what-failed.md` and `golden-draft.md` beside it. The public reports withhold every figure and give no verdict, and this catalogue copies neither.

## Market-relative form (japan-mining-market-form-v1, #811)

This family measures whether the jockey, the trainer and the jockey-trainer pair win more or less often than the crowd's final price implies. The measure is a shrunk actual-over-expected ratio (A/E). The runs come from the jravan `runners` x `races` tables from 1986, read with the full era (`market_form.load_runs`). Affiliation comes from each run's own `jockey_code` and `trainer_code`, never from the master tables. The frame starts in 1987, so discovery covers 1987 to 2019 (the board families start in 2003).

Two modules do the work:
- `src/horsetrack/countries/japan/research/market_form.py` builds the features.
- `src/horsetrack/countries/japan/research/market_form_run.py` builds and caches the frame (`features/japan/market_form/frame-<key>.parquet`), runs the harness and exports the member `form_ae_v1`.

Its `ln_q_proj` is built differently from the other four families. It comes from #798's day files through `predicted_final.project_board`, while the others use the master frame's `board_t<k>_win_odds` through `money_flow.harness_frame`.

**Shared fields for every feature in this family:**
- **Source:** the jravan `runners` table (jockey_code, trainer_code, horse_id, actual_wt_kg, win_odds, finish_pos, is_scratched), with the race's own card for the weight feature.
- **q_final:** 1/win_odds normalised over the race's starters (`market_form.py:126`). It is not adjusted for takeout.
- **Prior:** `PRIOR = 10` expected wins (`market_form_run.py:77`).
- **Known when:** the race day at 00:00, built only from runs on earlier days (`race_date < as_of`), holdout days dropped. The value is the same at T-11 and T-6.
- **Era:** the harness term only. The windows straddle the 2014-06-07 reform for up to a year, but A/E against a normalised q mostly cancels the takeout change.
- **Live:** yes, `ensemble_live.member_inputs_live` (line 262, `market_form.features_at` on the day's card log, runs to the day before). A runner without a card row gets NaN in every form column live.

| feature | module:line | formula | missing | scaling | duplicates | evidence |
|---|---|---|---|---|---|---|
| `jockey_ae_{30,90,365}`, `trainer_ae_{30,90,365}`, `pair_ae_{30,90,365}` | `research/market_form.py:332` (ratio at `:293`) | (wins + 10) / (sum q_final + 10) over the subject's runs with race_date in [day - w, day) | a subject with no run in the window gets 1.0 (the prior's value), with no flag | raw ratio, not logged | `same_day_mining` `jockey_ae_today` (today only, prior 1); frame blocks `ck_jockey` / `ck_trainer` (career counts, not market-relative) | private: `$HORSETRACK_DATA_DIR/reports/japan-mining-market-form-v1-discovery-83193fa84de8b4ed.md` (discovery) and `$HORSETRACK_DATA_DIR/reports/japan-mining-market-form-v1-confirmation-3955421915c7f448.md` (confirmation); `docs/experiments/market-form-japan.md` gives no verdict |
| `jockey_changed` | `research/market_form.py:347` (test at `:344`) | 1 when the horse has an earlier run and its last run's jockey differs from today's | 0 for a horse with no earlier run, so a debut reads as "no change" | 0/1 | none in group A | private: `$HORSETRACK_DATA_DIR/reports/japan-mining-market-form-v1-discovery-83193fa84de8b4ed.md` |
| `jockey_ae_delta` | `research/market_form.py:348` (delta at `:346`) | today's jockey's 365-day A/E minus the last-run jockey's 365-day A/E, when the jockey changed | 0 when unchanged or no earlier run | raw difference | none | private: the same discovery file |
| `new_trainer` | `research/market_form.py:355` | 1 when the horse has an earlier run but none with today's trainer | 0 for a debut | 0/1 | none | private: the same discovery file |
| `weight_vs_standard_kg` | `research/market_form.py:356` (`_standard_weight` `:305`) | actual_wt_kg minus the race's modal carried weight (ties go to the heavier) | NaN when the weight is missing | kg, raw | `draw_mining` `wt_vs_field_kg` (minus the field **mean**) | private: the same discovery file |
| `trainer_layoff_ae` | `research/market_form.py:338` (layoff flag `:251`) | the trainer's 365-day A/E over runs that came after a gap of 60 days or more since the horse's previous **jravan** run | 1.0 without such runs | raw ratio | same name in `layoff_mining` `trainer_layoff_ae`, where the layoff is read from the full form, so a NAR run shortens it | private: the same discovery file |
| `trainer_debut_ae` | `research/market_form.py:338` (debut flag `:250`) | the trainer's 365-day A/E over the horse's first **jravan** run | 1.0 without such runs | raw ratio | same name in `debut_mining` `trainer_debut_ae`, where the debut is the first run of any jurisdiction. Here a NAR transfer's first JRA run counts as a debut | private: the same discovery file |

### Open questions for the owner
1. The no-run fill of 1.0 makes "no history" look exactly like "average", and there is no flag. Should the rebuild keep NaN plus a `has_<subject>_history` flag, the frame's rule from 11-30?
2. `load_runs` merges `race_class` and `surface`, and `ae_table` takes a `by=` split, but no feature uses either. Do you want A/E by surface, class or distance band? It is cheap to add.
3. History reads the store's final `jockey_code` and `actual_wt_kg`. A jockey change or weight change announced on race day after T-k would leak in. Is that worth measuring against the morning card log?
4. Two features share names with other families (`trainer_layoff_ae`, `trainer_debut_ae`) but read layoffs and debuts differently (JRA-only here, full form there). Which definition should survive?
5. The family covers 1987 onwards while the board families start in 2003. Is it worth keeping the 1987-2002 rows? (The member's stack contribution is in the private v3 leave-one-out.)

## Money flow against the stock (japan-mining-money-flow-v1, #810)

This family measures money arriving on a horse in the Win and Place pools relative to the horse's existing share. It also measures the trend of its ln odds, its run of shortenings, favourite changes and its largest single move. The module is `src/horsetrack/countries/japan/research/money_flow.py`, with `flow_features` at line 248 and `harness_frame` at line 342. Every feature is written once per pool with the prefix `win_` or `place_` (line 244).

Notation used in the table:
- **s:** the share (1/O) / sum(1/O) over the runners not scratched now. For Place, O is `place_lo`.
- **P:** the pool total (`win_pool_yen` / `place_pool_yen`).
- **"now":** the latest capture stamped at or before post - k.

**Shared fields for every feature in this family:**
- **Source:** the capture panel `captures` (`win_odds`, `place_lo`, `scratched`, the `__pool__` totals).
- **Known when:** the stamp rule at T-11 and T-6, as in the group header.
- **Era:** harness term only. Note that `*_yen` is raw yen, and pool sizes change across 2003-2026.
- **Live:** yes, `ensemble_live.member_inputs_live` line 255, from the day's odds log through `panel_values` and the same `flow_features`. Our logs capture far more often than the JRA-VAN history, so the count-based and trend features (`shortenings`, `slope_30`, `min_since_max_move`) are distributed differently live than in training.

| feature (per pool) | module:line | formula | missing | scaling | duplicates | evidence |
|---|---|---|---|---|---|---|
| `{win,place}_yen` | `research/money_flow.py:201` | P_now x s_now: the yen implied on the horse | NaN without a pool total | raw yen, heavy-tailed, not logged | `rule_features` `ln_win_pool` (race-level, logged) | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-money-flow-v1-discovery.json` |
| `{win,place}_flow_share_{5,15,60}`, `{win,place}_flow_stock_{5,15,60}` | `research/money_flow.py:208` (`_flow` `:114`, base `:205`) | share = (P_now s_now - P_base s_base) / (P_now - P_base), the horse's share of the new money; stock = share / s_base. Base = latest capture at or before post - k - w | NaN without a base capture or without new money | raw ratios | `rule_features` `new_money_share_5`; `nowcast_t6_v2` new-money pack; `late_panel` Win share moves | private: the same discovery file |
| (note on `_60`) | `research/money_flow.py:203-205` | the panel has no window capture before post - 60, so the 60-minute base resolves to the **morning** capture. `_60` is therefore the morning-to-T-k flow; the name is frozen in the v1 spec | as above | | `absorption_mining` `win_weight_move` (also, in practice, a morning-based move) | |
| `{win,place}_overnight_flow_share`, `{win,place}_overnight_flow_stock` | `research/money_flow.py:214` | the same flow from the last eve capture to the first morning capture | NaN without both captures | raw | none | private: the same discovery file |
| `{win,place}_slope_30`, `{win,place}_curvature_30` | `research/money_flow.py:220` (`_trend` `:123`) | least-squares slope of ln O on minutes over captures in [post - k - 30, post - k], and 2c of the quadratic fit | NaN with fewer than 2 (slope) or 3 (curvature) captures | slope of ln odds per minute | `rule_features` `velocity_*` / `acceleration_*`; `flag_timing_v2` velocity and acceleration | private: the same discovery file |
| `{win,place}_shortenings` | `research/money_flow.py:222` | the number of consecutive captures, ending now, on which O shortened | **0** with a single capture, not NaN | count | `rule_features` `minutes_since_change` (related) | private: the same discovery file |
| `{win,place}_became_fav`, `{win,place}_lost_fav` | `research/money_flow.py:228-229` | lowest O now and not on the morning capture, or the reverse (ties go to the lower horse number) | NaN without a morning capture | 0/1 | `same_day_mining` `fav_q_shift` (different idea: today's favourites) | private: the same discovery file |
| `{win,place}_min_since_max_move`, `{win,place}_max_move_per_new_money` | `research/money_flow.py:238`, `:240` | of the steps in [post - k - 60, post - k], the one with the largest abs(delta ln O): minutes from its later stamp to post - k, and delta ln O over that step's pool growth | NaN with fewer than 2 captures or zero growth | minutes; ratio | none | private: the same discovery file |

Member evidence: private. The confirmed member `board_flow_v1`'s result as a bettor, against its own placebo and in the v3 leave-one-out is in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-money-flow-v1-experiment.md` and `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/what-failed.md`. The private audit (`model-build-audit.md`, Part 3, item 6b) asks whether its log-loss gain is a correction of the price projection rather than information beyond the final price. There is no public report.

### Open questions for the owner
1. Should features be read at stamp + lag (`board_available`, protocol v2) instead of the stamp alone? Every board family here uses the stamp rule.
2. `_60` is a mislabelled morning-to-T-k flow. Rename it in a v2, and widen the capture window if a true 60-minute flow is wanted?
3. History and live capture at very different densities. Should the count and trend features be computed on a fixed time grid, for example 1-minute resampling, so training and live match?
4. `*_yen` is raw yen across 23 years of pool growth. Log it, or express it relative to the pool, or drop it?
5. If these features predict the T-6-to-close move rather than the winner (the private audit's question, item 6b), should the rebuild score them as price-forecast inputs (as #1135 does) rather than as winner information?
6. The pair pools (Quinella, bracket) were left out "for a later family" that was never built. Is it still wanted?

## Cross-pool disagreement (japan-mining-cross-pool-v1, #821)

This family turns each pool's board into an implied win share per runner, using Harville strengths fitted to that pool. It then compares those shares with the Win share. The module is `a593b4c:src/horsetrack/countries/japan/research/cross_pool_mining.py`, with `cross_pool_features` at line 321 and the fits at lines 160-246. Its harness frame is money flow's `harness_frame`.

How the Harville fits work:
- Every fit is a multiplicative fixed-point update that matches the model marginals to the board's marginals (`_solve` `:160`, tolerance 1e-12).
- Every implied share sums to 1 over the race's runners.
- **w** is the Win share, (1/win_odds) normalised over the priced runners now (`:344`).

**Shared fields for every feature in this family:**
- **Source:** the capture panel (Win, Place lo/hi, the four pool totals) and the pair panel `pairs_board`. Only boards `t<k>` and the lead board `t<LEAD[k]>` are read (`LEAD = {6: 11, 11: 20}`).
- **Known when:** the stamp rule. `pairs_board`'s `t<k>` is the latest board stamped at or before post - k.
- **Era:** harness term only.
- **Live:** no. `ensemble_live` does not compute it. `a593b4c:models/v0/nowcast_t6_v2.py` reuses `cross_pool_features` (prefixed `xp_`) as a nowcast input pack, with its own `nowcast_t6_live` display path.

| feature | module:line | formula | missing | scaling | duplicates | evidence |
|---|---|---|---|---|---|---|
| `qn_implied` | `a593b4c:research/cross_pool_mining.py:362` (`_fit_pairs` `:181`) | Harville strengths whose Quinella chances match the `t<k>` Quinella board (1/odds normalised over priced pairs) | NaN for a runner in no priced pair, or when the fit diverges | probability share | frame block `pairs_<cp>` qn share (raw sums, totals 2); `late_panel` / `cross_pool_lead` (below) | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-cross-pool-v1-discovery.json` |
| `place_implied` | `a593b4c:research/cross_pool_mining.py:377` (`_fit_places` `:196`) | Harville strengths whose top-m chances match m (1/place_lo) / sum(1/place_lo); m = 3 with 8+ runners, 2 with 5-7 | NaN with 4 or fewer runners or no `place_lo` | probability share | as above | private: the same discovery file |
| `bq_implied` | `a593b4c:research/cross_pool_mining.py:389` (`_fit_brackets` `:208`) | bracket strengths fitted to the `t<k>` bracket board, split within the bracket by Win share (B_b w_h / W_b). Brackets are rebuilt from the drawn horse numbers (`_bracket_of` `:237`) | NaN without a priced bracket pair | probability share | none | private: the same discovery file |
| `qn_minus_win`, `place_minus_win`, `bq_minus_win` | `a593b4c:research/cross_pool_mining.py:418-420` | implied share minus w | NaN when either side is | **difference of probabilities** (not a log ratio) | **same names, different formulas:** `a593b4c:research/late_panel.py` (pool marginal less the Harville marginal from Win shares, in marginal space) and `a593b4c:research/cross_pool_lead.py` (these fits, but on `board_available` boards, plus `_change` columns) | private: the same discovery file |
| `consensus`, `consensus_minus_win` | `a593b4c:research/cross_pool_mining.py:402`, `:422` | pool-weighted mean of the defined shares (w, place, qn, bq), weights = each pool's total now; minus w | NaN when no share is defined | probability | `cross_pool_lead` `consensus_minus_win` | private: the same discovery file |
| `qn_lead` | `a593b4c:research/cross_pool_mining.py:366` | `qn_implied` on the lead board (T-20 for T-11, T-11 for T-6) | NaN without the lead board | probability | `cross_pool_lead` lead board (availability-gated, `lag_interval`) | private: the same discovery file |
| `qn_lead_gap` | `a593b4c:research/cross_pool_mining.py:424` (w_lead `:412`) | qn_lead minus the Win share on the latest capture at or before post - LEAD[k] | NaN without either | difference | as above | private: the same discovery file |
| `qn_lead_unpriced` | `a593b4c:research/cross_pool_mining.py:425` | qn_lead minus w now | NaN without the lead board | difference | as above | private: the same discovery file |
| `place_range_width` | `a593b4c:research/cross_pool_mining.py:379` | ln(place_hi / place_lo) now | NaN without both prices | log ratio | none | private: the same discovery file |

Member evidence: private. The confirmed `board_crosspool_v1`'s result as a bettor and its v3 leave-one-out are in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-cross-pool-v1-experiment.md` and `what-failed.md`; the private audit (item 6b) raises the same price-projection question as for money flow. There is no public report for this family (`docs/experiments/cross-pool-japan.md` and `-v2.md` are #435's pool study, not this one).

### Open questions for the owner
1. Three modules write `qn_minus_win`, `place_minus_win` and `bq_minus_win` with three different meanings: strength space here, marginal space in `late_panel`, availability-gated boards in `cross_pool_lead`. Which one should the rebuild keep, and under what name?
2. Every gap is a difference of probabilities, so favourites dominate it in magnitude. Should gaps be log ratios, ln(implied / w), as the move features already are?
3. `consensus` includes w itself and is nearly collinear with the three `*_minus_win` gaps. Drop it?
4. `place_implied` uses only `place_lo`. Should the place midpoint, or a Place-pool fit using both ends, replace it?
5. Wide, exacta and trio boards are in Team-Nave from 2020-09 (and JRA-VAN has Wide). Extend the consensus to them?
6. Stamp rule versus `board_available`: `cross_pool_lead` already reads these fits at availability. Should the rebuild use one rule everywhere?

## Announcement absorption (japan-mining-absorption-v1, #829; interactions japan-absorption-interactions-v1, #1069)

This family tests whether the board absorbs race-day news: late scratches, the body-weight announcement, a field crossing from 8 to 7 runners (Place pays two places instead of three) and a going change. The module is `a593b4c:src/horsetrack/countries/japan/research/absorption_mining.py`. Scratch times are dated on the capture panel by `scratch_times` (line 117) and written privately to `features/japan/scratch_times/<year>.parquet`. That table is a measured alternative to the card views' scratch flags, which carry the accepted leak; nothing reads it yet except this family.

`a593b4c:src/horsetrack/countries/japan/research/absorption_interactions.py` (#1069) reuses the same events, read at T-6 only. It interacts them with the stack's T-11 flag ratio and the T-11-to-T-6 projected move. It gates #1045's watch-confirm with a within-race stage and exports `absorption_ix_<pack>_v1-t6`.

**Shared fields for every feature in this family:**
- **Source:** the capture panel (`win_odds`, `scratched`, stamps). `going_change` also uses the frame's `card_going` block and the card's surface.
- **Known when:** the stamp rule. A scratch is known at T-k when its dating capture is at or before post - k.
- **Missing:** null kept (`frame_spec` `fill: none`), so a race missing a feature is dropped from that feature's fit.
- **Era:** harness term only.
- **Live:** no. Neither `ensemble_live` nor any `*_live` function computes these events.

| feature | module:line | formula | missing | scaling | duplicates | evidence |
|---|---|---|---|---|---|---|
| `late_scratch` | `a593b4c:research/absorption_mining.py:272` (`_late_scratches` `:171`) | 1 when a known scratch of the race is dated after post - 60. On the panel, a scratch made between the morning capture and the window is dated on the first window capture, so it counts as late | 0 without one | 0/1, **race-level** | `market_form_run` late-scratch counts (#1067); card `is_scratched` | failed fit by design: race-level, so not identifiable within race (`$HORSETRACK_DATA_DIR/reports/mining/japan-mining-absorption-v1-discovery.json`) |
| `win_scratch_absorbed` | `a593b4c:research/absorption_mining.py:259` | for the latest known late scratch: (s_at - s_before) / sum of the scratched horses' s_before. The share of the scratched money this runner took | NaN without a known late scratch, so the feature is fitted only on races that had one | ratio, sums to 1 over remaining runners | none | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-absorption-v1-discovery.json` |
| `win_weight_move` | `a593b4c:research/absorption_mining.py:265` | ln O at the latest capture at or before post - 50 minus ln O at the latest at or before post - 70. **On the panel the post - 70 base is the morning capture**, so this is the morning-to-T-50 move, not a move around the weight announcement. The value is the same at T-11 and T-6 | NaN without both captures or when they are the same capture | log-odds difference | `money_flow` `win_flow_*_60` and `win_slope_30` (morning-based and late moves); `draw_mining` `late_move` (T-30 to T-k) | private: the same discovery file; the member's v3 leave-one-out is in `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/what-failed.md` |
| `field_8_to_7` | `a593b4c:research/absorption_mining.py:268` | the field had 8 or more runners on the first capture and has 7 or fewer now | 0 | 0/1, **race-level** | `draw_mining` `field_size` | failed fit by design (race-level) |
| `going_change` | `a593b4c:research/absorption_mining.py:314` (`going_changes` `:189`, comparison `:217`) | 1 when the race's going known by post - k differs from that of the meeting's earliest same-surface race known by then; `card_going` is known from post - 60 | NaN without going or when the race's own going is not yet known | 0/1, **race-level** | frame `race_extra_going`; `draw_mining` `sire_going_bias` | failed fit by design (race-level) |
| `r11`, `m` (#1069) | `a593b4c:research/absorption_interactions.py:160-161` (from `watch_confirm._paired` `:640`, `:651`) | r11 = stack p / exp(ln_q_proj) at T-11; m = ln_q_proj(T-6) - ln_q_proj(T-11) | runner must be on both boards | ratio; log difference | `move_interaction` / `watch_confirm` (same definitions) | partners only |
| `<e>`, `<e>_missing`, `<e>_x_{r11,m}`, `<e>_missing_x_{r11,m}` (#1069) | `a593b4c:research/absorption_interactions.py:147-151` | each event e of a pack (scratch, weight_going, both), its missing label, and each times r11 and m. Only the `_x_` columns enter the stage (`model_columns` `:111`), because a race-level event cancels within race | **the only explicit missing label in group A**: the label is 1 where e is NaN, and NaN interactions are set to 0 in the stage (`:497`) | raw products; stage ridge 1 | none | private: `$HORSETRACK_DATA_DIR/reports/absorption-interactions/`; `docs/experiments/absorption-interactions-japan.md`, "What this rules out", gives no verdict |

Public report: `docs/experiments/absorption-mining-japan.md` (figures withheld). The audit (item 1) uses this member as an example of the stack's near-duplicate inputs making its weights unreadable.

### Open questions for the owner
1. `win_weight_move` is really a morning-to-T-50 move, because the history panel holds no captures between morning and post - 60. Rename it, and measure the true move around the weight announcement only where our own logs have the captures?
2. The real announcement content (the announced body weight and its change) is never used, only the price reaction to it. Add the weight change itself (overlaps `layoff_mining`'s weight against the horse's median)?
3. Three of five features are race-level and can never fit within race. Keep them only as interaction partners (as #1069 does), or drop them from the mining family?
4. `late_scratch` counts any scratch between the morning capture and post - 60 as late, an artefact of the panel. Should the boundary use the capture before the scratch instead?
5. `scratch_times` is a cleaner scratch timing than the card views' accepted leak. Should the as-of views read it?
6. The #1069 stage gates on a stack that already contains `board_absorption_v1`. Is a test of "incremental over the stack with the absorption member" the question you want?

## Same-day crowd state (japan-mining-same-day-v1, #824)

This family reads the day's earlier results, as known at T-k, to describe the day's crowd. It covers whether favourites are over- or under-delivering, how today's jockey is riding, the draw and running-style bias at this venue and surface, and the market's calibration by style. The module is `a593b4c:src/horsetrack/countries/japan/research/same_day_mining.py`, with `same_day_features` at line 390, `day_features` at line 407 and `real_frame` at line 604.

Notation used in the table:
- **q:** (1/O) / sum(1/O) over a race's priced runners at the final Win price (`:211`).
- **Favourite:** win_fav_rank 1, else the lowest final price (`:215`).
- **Finish score:** (nf - pos) / (nf - 1) - 0.5 over finishers (`:226`).

**Shared fields for every feature in this family:**
- **Source:** the jravan `runners` and `races` tables (`finish_pos`, `win_odds`, `win_fav_rank`, `running_positions`, `result_published_utc`). The card and the T-k boards come from the master frame (`draw`, `jockey_code`, `is_scratched`, `board_t<k>_win_odds`).
- **Known when:** a race is readable at t = post - k when its logged `result_published_utc`, else post + 30 min (`RESULT_LAG` `:74`, `:202`), is at or before t. The target race itself is never read. In history, jravan carries no logged result time, so the post + 30 rule always applies.
- **Era:** harness term only.
- **Live:** no.

| feature | module:line | formula | missing | scaling | duplicates | evidence |
|---|---|---|---|---|---|---|
| `same_day_races_n` | `a593b4c:research/same_day_mining.py:307` | readable races today, every venue (an output column, not a feature) | 0 | count | none | not tested |
| `fav_wins_today`, `fav_win_rate_today`, `fav_ae_today` | `a593b4c:research/same_day_mining.py:314-319` (`fav_ae_today` `:317`) | favourites' wins; wins / races; wins / sum q_fav (**no prior**) | NaN when no race is readable yet | raw, **race-level** | none | failed fits by design (race-level) (`$HORSETRACK_DATA_DIR/reports/mining/japan-mining-same-day-v1-discovery.json`) |
| `fav_ae_x_ln_q` | `a593b4c:research/same_day_mining.py:322` | ln((fav wins + 1) / (sum q_fav + 1)) x ln q_t, with q_t from `board_t<k>`. **Prior 1 here, none in `fav_ae_today`** | NaN off the board or with no readable race | log x log | none | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-same-day-v1-discovery.json` |
| `fav_q_shift` | `a593b4c:research/same_day_mining.py:323-324` | for the board's favourite at t: q_t minus the mean q_fav of today's readable races | 0 for every other runner; NaN off the board | probability difference | `money_flow` `became_fav` (different idea) | private: the same discovery file |
| `jockey_wins_today`, `jockey_rides_today`, `jockey_ae_today` | `a593b4c:research/same_day_mining.py:334-336` | today's readable wins and rides of the card jockey; (wins + 1) / (sum q + 1) | NaN without a jockey. A jockey with no ride yet gets wins 0, rides 0 and A/E **1.0** (a fill, no flag) | count; ratio | `market_form` `jockey_ae_30` (30 days excluding today, prior 10) | private: the same discovery file |
| `draw_bias_today` | `a593b4c:research/same_day_mining.py:352` (draw third `:107`, field `_declared_at` `:282`) | sum of finish scores of today's readable finishers at this venue and surface in the runner's draw third, over (count + 5) | NaN without a draw; **0** when nobody has finished in that third yet | shrunk mean | `draw_mining` `draw_bias` (walk-forward across days by venue, surface, distance, rail; won - q_final); `same-day-bias` #348 (superseded); #138 track bias | private: the same discovery file |
| `style_bias_today` | `a593b4c:research/same_day_mining.py:355` (expected style `expected_styles` `:442`) | the same by expected running style, which is the most frequent first-corner style of the horse's last 5 runs within 730 days | NaN without an expected style; 0 when no finisher of that style yet | shrunk mean | `handicap.factors` styles | private: the same discovery file |
| `style_ae_today` | `a593b4c:research/same_day_mining.py:357` | (wins + 1) / (sum q + 1) of today's readable starters of the runner's style at the venue and surface | NaN without a style; 1.0 when none yet | ratio | none | private: the same discovery file |

Member evidence: private. The confirmed `same_day_v1`'s result as a bettor and its v3 leave-one-out are in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-same-day-v1-experiment.md` and `what-failed.md`. Public report: `docs/experiments/same-day-mining-japan.md` (figures withheld, no verdict).

### Open questions for the owner
1. The early races of each day have no readable result, so every feature is NaN and the harness drops those races. Should "no information yet" be a flag with a neutral value instead, so the member covers the whole card?
2. The A/E shrinkage is inconsistent: none in `fav_ae_today`, a prior of 1 in `fav_ae_x_ln_q`, `jockey_ae_today` and `style_ae_today`, and a prior of 10 in market form. Pick one rule?
3. Fills differ by feature: `draw_bias_today` is 0, `jockey_ae_today` is 1.0 and other features are NaN when nothing is known. Is that acceptable?
4. Post + 30 min is assumed for every historical result. Do you want it checked against our logged result times on recent days?
5. Same-day signals that are not built: today's going and rail effects, today's final times against standard (track speed), pace bias by early position, and today's trainer record. Worth a v2?
6. `jockey_rides_today` may be a busy-jockey proxy (top jockeys ride more). Is it measuring the day or just the jockey?
