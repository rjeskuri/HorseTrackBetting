# The mining harness and the form and card families

Part of the [feature catalogue](../feature-catalogue.md). The cross-family section there compares these features with the other parts. The board families that run through the same harness are in [board-mining.md](board-mining.md).

## The mining harness (`research/mining.py`, #807, #808)

Shared by every mining family, in this part and in [board-mining.md](board-mining.md).

Every family below hands the harness a long frame: one row per race x horse x checkpoint (T-11 and T-6), its own feature columns, and a set of shared columns that `money_flow.harness_frame` adds (`src/horsetrack/countries/japan/research/money_flow.py:342`). The harness itself builds no feature. It does two things. **Discovery** (race days up to 2019-12-31) fits one conditional logit per feature and checkpoint, with the final price as an offset, and screens the results with Benjamini-Hochberg. **Confirmation** (walk-forward quarters from 2020-Q1) fits every survivor of a checkpoint together, fold by fold, and writes the out-of-fold predictions as the family's member file `features/japan/members/<member>-t<k>.parquet`. A placebo run repeats both stages on the features shuffled within each race.

### Shared columns added to every family's frame

| column | module:line | source | formula | known when | missing |
|---|---|---|---|---|---|
| `meeting_id` | `src/horsetrack/countries/japan/research/money_flow.py:489` | frame spine (`race_date`, `venue`) | `race_date:venue`; the cluster for standard errors and the bootstrap | card | never |
| `won` | `src/horsetrack/countries/japan/research/money_flow.py:490`, `:389` | frame `y_result.y_finish_pos` | finish_pos == 1, and only on starters | label | never (a missing value is refused, `mining.py:217`) |
| `starter` | `src/horsetrack/countries/japan/research/money_flow.py:353` | frame `y_price.y_final_win_odds` | final Win odds finite and > 0. False marks a runner priced at T-k that was scratched later (#1067); its bet is refunded | label | never |
| `ln_q_final` | `src/horsetrack/countries/japan/research/money_flow.py:352` (`_ln_normalised` `:301`) | frame `y_final_win_odds` | ln((1/O_final) / sum over the race's starters of 1/O_final) | label (the off) | NaN for a late scratch |
| `ln_q_proj` | `src/horsetrack/countries/japan/research/money_flow.py:361` (`_projected` `:311`, cell `:334`, floor `:339`) | frame `board_t11_win_odds` / `board_t6_win_odds`; the full-era fold nowcasts (`models/v0/nowcast_folds`, `NOWCAST_VARIANT = "full-era"`) | O_proj = max(1, exp(ln O_k + mu)), where mu is the fold nowcast's WIN cell at (k, odds band). Then ln of (1/O_proj) normalised over the race's T-k board | T-k board (the frame's board checkpoint rule) | NaN when the fold nowcast refuses the day or the cell; such a race is not predicted |
| `win_dividend` | `src/horsetrack/countries/japan/research/money_flow.py:390` | frame `y_win_dividend` | per ¥100 | label | null when the horse lost |
| `era_pre_reform` | `src/horsetrack/countries/japan/research/money_flow.py:391` | `race_date` | race_date < `PRICE_ERA_START` (2014-06-07, `models/v0/store.py:46`) | card | never |

### What the harness does to a feature

- **Missing values (the harness's rule).** If any runner in a race lacks the feature, the whole race leaves that fit. In discovery this is `incomplete` at `mining.py:246`. In confirmation, `_fit_rows` / `_complete` at `mining.py:743-744` drop the race from the fit (judged on starters) and from the prediction (judged on every decision row, which also needs `ln_q_proj`). Every family in this group therefore fills its own nulls first with `layoff_mining.fill_unknown` (`a593b4c:src/horsetrack/countries/japan/research/layoff_mining.py:308`): the race mean over runners that have a value, else 0. It runs per checkpoint, so a race always keeps its full field.
- **Scaling.** Discovery z-scores each feature over that checkpoint's fitted rows (`mining.py:260`). Confirmation z-scores on each fold's training rows only, and the test rows reuse the training mean and std (`mining.py:710-713`, `:758`). No log, rank or winsorising is applied unless the family applies it.
- **Race-constant features.** A feature that never varies within a race is refused as a failed fit (`mining.py:256-259`). The conditional logit cannot identify it.
- **Model.** The fit is u = ln_q_final + beta·x, fitted on starters (`models/condlogit.py`). Discovery takes p from meeting-clustered sandwich standard errors (`mining.py:284`) and applies BH at `fdr_q` 0.10 (`mining.py:309`). Confirmation fits all survivors jointly at the spec's ridge (default 0, `mining.py:138`; only `jrdb_v2` uses 10), with no inner CV.
- **Prediction.** The final price is swapped for the projection: u = ln_q_proj·(1 + gamma·era) + beta·(x − mean)/std, followed by a softmax within the race (`mining.py:758`).
- **Era handling.** The only era term is `era_pre_reform x ln_q_final`, a market-slope term added when any fitted row is pre-reform (`mining.py:265`, `:717`). There are no feature x era interactions. Confirmation test rows are all post-reform, so gamma only shapes training.
- **Bets (confirmation diagnostic).** Win ¥100 when p / exp(ln_q_proj) >= k, over the grid 1.1 / 1.25 / 1.5 / 2.0 (`mining.py:797`).
- **Placebo.** `shuffle_within_race` (`src/horsetrack/core/eval/fdr.py:39`), seeded by the spec.
- **Live.** None. `_fit_fold` (`mining.py:704`) discards each fold's beta, mean and std. `ensemble.fit_live` is never called with `member_fits` (`a593b4c:research/ensemble.py:963`, `:1208-1214`). `board/ensemble_live.py` builds live inputs only for `board_flow_v1` (money flow) and `form_ae_v1` (market form) (`board/ensemble_live.py:89` `COLUMNS`). **No family in this section has a live implementation.**
- **Evidence on the harness.** The private review explains the problem. Each member exports logp = log softmax(ln_q_proj + f(x)), so every member shares the ln_q_proj term and the stack sees near-duplicates. The log-loss gain "over the final price" is scored at ln_q_proj, so a feature that only predicts the T-6-to-off move looks informative without any edge. See `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/model-build-audit.md`, Part 3, items 1, 5 and 6b.

### Open questions for the owner (harness)

1. Discovery screens one feature at a time, and confirmation then fits the survivors jointly and unpenalised. Keep univariate BH as a screen at all? Or move to one penalised model on the union, with the penalty chosen by inner chronological CV (your #1153 design)?
2. The model trains at `ln_q_final` but predicts at `ln_q_proj`, and the "gain over the final price" is measured at ln_q_proj. Should the information score be taken at the final price, with the price forecast scored separately (audit item 6b)?
3. Should members export the correction f(x) instead of logp, so the stack does not see ln_q_proj seventeen times?
4. Race-mean fill: it keeps the race, but it makes a missing value look average and adds no flag except in layoff (`no_run_found`). Adopt the frame's NaN + `has_<block>` rule throughout?
5. The only era handling is one slope on ln_q_final. Is that enough, or do some features (A/E and bias tables built on q_final across the 2014 takeout change) need their own era term?

---

## Layoff and fitness (japan-mining-layoff-v1, member `layoff_v1`, #828)

This family measures how long a horse has been off, how many runs it has had since coming back, its body weight against its own history, its hill workouts since its last run, and its trainer's record with horses returning from a layoff. It reads the **full form**: the frame's `runs` block from 1986, covering JRA, NAR and overseas runs (#907). A NAR run between two JRA runs therefore shortens the layoff. Module: `a593b4c:src/horsetrack/countries/japan/research/layoff_mining.py` (`features_at` `:233`, `prepare` `:157`, `real_frame` `:403`). `LAYOFF_DAYS` = 60.

These fields apply to every row below:
- **Scaling:** none in the family; the harness z-scores.
- **Era:** the harness's slope term only.
- **Live:** no.
- **Form rule:** a past run counts from 00:00 JST of the day after its race (race_date strictly before race day). Scratched entries and holdout days are dropped (`:160-164`).
- **Missing:** `fill_unknown` with the race mean, else 0 (`:308`, called per checkpoint at `:430`).

| feature | module:line | source | formula | known when | missing (before the fill) | duplicates | evidence |
|---|---|---|---|---|---|---|---|
| `days_since_run` | `a593b4c:research/layoff_mining.py:257` (`since` `:254`) | runs block `race_date` | race_date − the day of the horse's latest earlier run in any jurisdiction | 00:00 JST race day | NaN with no earlier run | market_form's layoff flag (gap >= 60 on **jravan runs only**, `market_form.py:251`); `debut_mining` latest-run lookup (`:486`) | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-layoff-v1-discovery.json` |
| `runs_since_layoff` | `a593b4c:research/layoff_mining.py:258` (spell `:171-172`, `:255`) | runs block | runs since the latest gap of >= 60 days between consecutive runs, counting the gap up to today; 0 if today is the first run back; all earlier runs if no gap ever reached 60 | 00:00 JST race day | NaN with no earlier run | none | private: the same discovery file |
| `no_run_found` | `a593b4c:research/layoff_mining.py:259` | runs block | 1 if the form holds no earlier run, else 0. Deliberately **not** "debut": absent form is unknown | 00:00 JST race day | never | debut's definition of a debut (first run in the same runs block, `a593b4c:research/debut_mining.py:248-249`) | private: the same discovery file |
| `body_wt_vs_median_kg` | `a593b4c:research/layoff_mining.py:264` (median `:178`, gate `:208-213`, `:263`) | frame card `horse_wt_kg`; runs block `horse_wt_kg` | race-day body weight − the expanding median of the horse's earlier weighed runs (NAR and overseas weights included) | race-day weight from post_utc − 60 min (runners gate), so the same at T-11 and T-6 | NaN with no earlier weighed run or before the gate | `debut_members.py` (#438) `body_weight` (race-day weight and its change, not vs median) | private: the same discovery file |
| `workouts_since_run` | `a593b4c:research/layoff_mining.py:272` (`:266-271`) | store `workouts` (jravan), `course == "hill"` | count of hill workouts after the last run's day and before race_date; no window | a workout counts from the end of its training day (#229) | NaN with no run, without the table, or when the last run precedes the table's first workout day | `debut_mining.workouts_before` (window 180 days, `:395`); `debut_members` `workouts_jravan` (#229, best and trend vs a par) | private: the same discovery file |
| `trainer_layoff_ae` | `a593b4c:research/layoff_mining.py:280` (via `market_form.features_at`, `market_form.py:336`) | runs block (full form) | today's trainer: (wins + 10) / (sum q_final + 10) over the trainer's runners off a >= 60-day layoff in the 365 days before race_date. q_final = 1/win_odds normalised over the race's priced runs (`_ae_runs` `:132`); a NAR or overseas run carries no price (won 0, q 0) | strictly before race day | 1.0 with no history (never NaN) | **`market_form.trainer_layoff_ae`** (same function, but on jravan runs from `market_form_run.RUNS_START`, so its layoff ignores NAR runs) | private: the same discovery file |
| `jrdb_rest_reason_1`, `jrdb_rest_reason_other`, `jrdb_days_since_stabled`, `jrdb_runs_since_stabled` (private variant) | `a593b4c:research/layoff_mining.py:224-229` | `jrdb_pre_race` KYI `kyi_rest_reason_code`, `kyi_days_since_stabled`, `kyi_runs_since_stabled` | rest reason code 1 vs any other as 0/1 flags; the two counts pass through | 00:00 JST race day | NaN if JRDB does not print the runner | `jrdb_mining` passes `kyi_days_since_stabled` through as well | untested: built but never mined (the family records JRA-VAN only) |

Member-level evidence: private. The confirmation (Win bets at p/q_proj >= k) is in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-layoff-v1-confirmation-3213241946d09f83.md`, summarised in `$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/what-failed.md`; the v3 stack's leave-one-out is the record `japan-ensemble-c4-v3-loo` (public report `docs/experiments/stack-v3-japan.md`, figures withheld; private reading in `model-build-audit.md`, Part 3, item 1). The public report is `docs/experiments/layoff-mining-japan.md`, sections "Method" and "What this rules out" (figures withheld, no verdict).

### Open questions for the owner (layoff)

1. Why is `LAYOFF_DAYS` 60? It is a single cut shared with market_form. Would a continuous `days_since_run` plus a spline, or 30/60/90/180 bands, be better than a hard threshold for `runs_since_layoff` and `trainer_layoff_ae`?
2. `trainer_layoff_ae` exists twice: here on the full form and in `form_ae_v1` on JRA runs only. Both members sit in the v2/v3 stack. Keep one definition?
3. The body weight is gated at post − 60, so every feature is identical at T-11 and T-6. Is the second checkpoint worth fitting at all for this family?
4. Hill workouts only, because the wood series starts in 2021. Add wood as a separate post-2021 feature with a `has_wood` flag rather than drop it?
5. A horse with no form (`no_run_found` = 1) gets the race mean for `days_since_run` and the other features, so it looks like an average rested horse. Is a race-mean fill plus a flag the right encoding, or should these horses be modelled as their own segment?
6. The JRDB rest-reason variant was built and never mined. Run it inside the JRDB family, or drop it?

---

## Draw, weight and field size against the late move (japan-mining-draw-v1, superseded by japan-mining-draw-v2; member `draw_v1`, #830)

This family asks whether the crowd corrects a draw bias, a weight burden, a sire line's going preference or a field size, and whether it does so early or late. Each of those is crossed with the late Win move from T-30 to T-k. Module: `a593b4c:src/horsetrack/countries/japan/research/draw_mining.py` (`_base` `:178`, `_finish` `:196`, `History` `:310` / `history_of` `:328`, `real_frame` `:497`). The commands run `RUN_FAMILY = japan-mining-draw-v2`. The first run (`-v1`) filled T-11 nulls with a mean taken over both checkpoints, so a T-11 value could read T-6 captures (a look-ahead). It is kept on the registry as a failed variant. The member name stays `draw_v1`.

These fields apply to every row below:
- **Scaling:** none in the family; the harness z-scores. `late_move` is a log ratio.
- **Era:** the bias tables use normalised q_final across both eras, with no era split.
- **Live:** no.
- **Field:** the card's runners minus those declared scratched as known at T-k (`declared_at` `:456`, #1067) and minus those scratched on the board "now".
- **Missing:** `fill_unknown` per checkpoint (`:525`).

| feature | module:line | source | formula | known when | missing (before the fill) | duplicates | evidence |
|---|---|---|---|---|---|---|---|
| `late_move` | `a593b4c:research/draw_mining.py:186`, `:190` (captures `:149-162`) | capture panel (`frame.blocks.captures`), `win_odds` | ln(s_now / s_base), with s = (1/O) / sum(1/O) over the field. "now" is the latest capture with min_to_post >= k; "base" is the latest with min_to_post >= 30 | capture stamped at or before post − k (no fetch-lag term) | NaN with no capture at or before T-30, when base = now, or with a missing price | money_flow `win_flow_share_*` / `win_slope_30`; `move_interaction` T-11→T-6 move; `rule_features.trajectory_features`; `late_window` ln-price moves; `debut_members` `late_win` | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-draw-v2-discovery.json`; the private audit (`$HORSETRACK_DATA_DIR/reports/janitor-review-2026-12-05/model-build-audit.md`, Part 3, item 6b) asks whether it corrects the nowcast rather than the market |
| `draw_bias` | `a593b4c:research/draw_mining.py:199` (lookup `:318-325`; cells `:244-260`, `:328-346`) | frame card `venue, surface, distance_m, rail_setting, draw`; history `y_final_win_odds`, `y_finish_pos` | per cell (venue, surface, distance_m, rail, draw): sum(won − q_final) / (runs + 20) over every earlier run of the cell from FRAME_START; q_final = normalised 1/final odds; a null rail is its own value | history strictly before race day (`_last_lookup` with side="left"); card at 00:00 JST | NaN when the cell has no earlier run | **`same_day_mining.draw_bias_today`** (today's finishers' (nf − pos)/(nf − 1) − 0.5 at the draw, prior 5) | private: the same discovery file |
| `draw_bias_x_move` | `a593b4c:research/draw_mining.py:201` | as above | draw_bias × late_move | T-k | NaN if either is NaN | none | private: the same discovery file |
| `wt_vs_field_kg` | `a593b4c:research/draw_mining.py:191` | frame card `actual_wt_kg` (carried weight) | actual_wt_kg − the mean over the field | card, 00:00 JST | NaN without a weight | **`market_form.weight_vs_standard_kg`** (weight − the race's modal weight, `market_form.py:305`) | private: the same discovery file |
| `wt_vs_field_x_move` | `a593b4c:research/draw_mining.py:201` | as above | wt_vs_field_kg × late_move | T-k | NaN if either is NaN | none | private: the same discovery file |
| `sire_going_bias` | `a593b4c:research/draw_mining.py:200` (cell `:302-306`; sire line `:434-436`) | frame `ped_sire_lineage_name`, else `ped_sire_name`; `going` (card_going) | as draw_bias, per (sire line, going), prior 20 | history strictly before race day; going from post − 60 min | NaN when the cell is unseen or either key is null | lineage (#752, `jrdb_horse_pedigree`, `a593b4c:studies/lineage.py`); `debut_members` `pedigree_prior` (sire × surface × distance band) | private: the same discovery file |
| `sire_going_x_move` | `a593b4c:research/draw_mining.py:201` | as above | sire_going_bias × late_move | T-k | NaN if either is NaN | none | private: the same discovery file |
| `field_size` | `a593b4c:research/draw_mining.py:192` | card + board scratches at T-k | number of runners in the T-k field | T-k | never | the frame card's `field_size` (results-derived, the accepted leak) | **failed fit at both checkpoints**: constant within every race, so the conditional logit cannot identify it (a design error, not a finding) |
| `field_size_x_move` | `a593b4c:research/draw_mining.py:201` | as above | field_size × late_move | T-k | NaN without a move | none | private: the same discovery file |

Member-level evidence: private. The confirmation (against its placebo and as a Win bettor) is in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-draw-v2-confirmation-be7894e4ca60d943.md` and `what-failed.md`; the v3 leave-one-out in `model-build-audit.md`, Part 3, item 1. The public report is `docs/experiments/draw-mining-japan.md`, sections "The first run, superseded" and "What this rules out" (figures withheld, no verdict).

### Open questions for the owner (draw)

1. `field_size` alone can never be fitted by a within-race model. Drop it, and keep only `field_size_x_move`?
2. Four of the nine features are products with `late_move`, and the private audit reads late-move terms as nowcast corrections (Part 3, item 6b). Should the late move leave this family, which would then become a plain draw / weight / sire-going card family, and the move be studied once in a board family?
3. The bias tables accumulate from 2003 with no decay, so early rows read little history and late rows a great deal. Use a rolling window or exponential decay, or add a "runs in cell" column so the model can discount thin cells?
4. The sire line mixes levels: a named lineage where the table has one, else the individual sire. Pick one level (the sire, or its sire's lineage via the pedigree's second generation)?
5. `going` here is the store's race going, gated at post − 60. Is it the going as announced before T-11, or a value that could have been revised later in the day (the same question as the card's accepted leak)?
6. `late_move` reads captures by stamp, with no Team-Nave / fetch lag (`board_available` was not used). Rebuild it on the one availability rule (#1141)?
7. `wt_vs_field_kg` (field mean) and market_form's `weight_vs_standard_kg` (race mode) encode the same idea differently. Keep one?

---

## Debut and maiden pack (japan-mining-debut-v1, member `debut_v1`, #827)

This family covers runners in DEBUT and MAIDEN races only (`race_class` in `SEGMENTS`, `a593b4c:research/debut_mining.py:679`). It builds pedigree debut records, age, the sale price, owner, breeder and trainer debut records, hill workouts and the JV-Data DM/TM mining predictions. A **debut** is a horse's first run of any jurisdiction in the full `runs` block from 1954, never a race class. Module: `a593b4c:src/horsetrack/countries/japan/research/debut_mining.py` (`prepare` `:230`, `features_at` `:415`, `real_frame` `:663`). A/E cells use `_cell_ae` (`:188`): (wins + 10) / (sum q_final + 10) over the cell's debuts strictly before race day (`searchsorted` side="left", `:200`). The value is 1.0 for a known key with no earlier debut and NaN for an unknown key. q_final comes from `layoff_mining._ae_runs` (normalised 1/odds of the run's race; 0 without a price).

These fields apply to every row below:
- **Scaling:** none in the family (only `ln_sale_price` is logged); the harness z-scores.
- **Era:** none beyond the harness. The A/E tables span all years on normalised q.
- **Live:** no.
- **Missing:** `fill_unknown` per checkpoint (`:715`).

| feature | module:line | source | formula | known when | missing (before the fill) | duplicates | evidence |
|---|---|---|---|---|---|---|---|
| `sire_debut_ae`, `dam_debut_ae`, `dam_sire_debut_ae` | `a593b4c:research/debut_mining.py:449` (cells `:270-273`) | runs block (debuts); jravan `produce` `pedigree_breeding_ids` slots 0, 1, 4 (`load_pedigree` `:605`) | A/E of the debuts of earlier foals of the runner's sire / dam / dam sire in the card race's surface × `distance_band`; no time window | strictly before race day | NaN if the runner has no pedigree row or parent | `debut_members` `pedigree_prior` (#438/#95: sire offspring record by surface × distance band); `a593b4c:studies/debut_prior.py` (#573); lineage (#752); `draw.sire_going_bias` | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-debut-v1-discovery.json` |
| `first_crop_sire` | `a593b4c:research/debut_mining.py:457` (`:456`, first crop `:300-310`) | `produce` `birth_date`, sire | 1 if no foal of the sire in `produce` was foaled in a year before the runner's | static | NaN without sire, birth date or pedigree row | none | private: the same discovery file |
| `age_days` | `a593b4c:research/debut_mining.py:458` | `produce.birth_date` | race_date − birth date | static | NaN without a birth date | frame card `age` (years) | private: the same discovery file |
| `ln_sale_price` | `a593b4c:research/debut_mining.py:463` | frame `sale` block `sale_price_yen` (#914, latest HOSN sale) | ln(price) | 00:00 JST race day | NaN when unsold → race mean | `gbm v2` "sales" pack is a different concept (board sales); none for the auction price | private: the same discovery file |
| `has_sale` | `a593b4c:research/debut_mining.py:464` | as above | 1 if a price exists, else 0 | 00:00 JST race day | 0 when unsold; NaN only without the column | none | private: the same discovery file |
| `owner_debut_ae` | `a593b4c:research/debut_mining.py:469` (cell `:278-296`; gate `:706`) | card `runner_extra_owner_code` (only once `runner_extra_avail_utc` <= t); debut owners from jravan `runner_extras.owner_code` | A/E of the debuts of the owner's earlier horses, any surface or distance, no window | owner availability time | NaN before the owner is available or without a code | none | private: the same discovery file |
| `breeder_debut_ae` | `a593b4c:research/debut_mining.py:475` (cell `:277`) | `produce.breeder_code` | A/E of debuts of the breeder's earlier horses, no window | strictly before race day | NaN without a breeder | none | private: the same discovery file |
| `trainer_debut_ae` | `a593b4c:research/debut_mining.py:481` (cell `:275`) | runs block `trainer_code` at each debut | A/E of debuts by the trainer over the 365 days before race_date | strictly before race day | NaN without a trainer | **`market_form.trainer_debut_ae`** (same idea on jravan runs from RUNS_START; a NAR-debuted horse's first JRA run counts as a debut there and not here); `a593b4c:studies/debut_prior.py` (#573, by segment); #93 trainer-debut interaction block | private: the same discovery file |
| `workouts_before` | `a593b4c:research/debut_mining.py:395` (window `:390-391`) | store `workouts` (jravan), `course == "hill"` | count of hill workouts after the latest earlier run's day and within 180 days before race_date | a workout counts from the end of its training day | 0 if none (never NaN when the table is given) | **`layoff.workouts_since_run`** (no 180-day window); `debut_members` `workouts_jravan` (#229) | private: the same discovery file |
| `workout_best_3f_s` | `a593b4c:research/debut_mining.py:397` | `workouts.split_mid_s` | minimum 3-furlong time over those workouts | as above | NaN with no workout | `debut_members` `workouts_jravan` (best vs a par) | private: the same discovery file |
| `days_since_workout` | `a593b4c:research/debut_mining.py:398` | `workouts.workout_date` | race_date − the latest such workout | as above | NaN with no workout | none | private: the same discovery file |
| `dm_time_s`, `tm_score` | `a593b4c:research/debut_mining.py:368` (`_mining` `:326`) | jravan `mining_prediction_versions.parquet` (#826), every version | the runner's value in the latest DM / TM version of its race with `created_utc` <= t (owner's rule C); a deletion version (`data_kubun` 0, `:340`) blanks it | the version's creation time | NaN when no version qualifies → race mean → constant | frame `mining_dm` / `mining_tm` blocks (kept version only, #917) | **failed fit at both checkpoints**: constant on the fitted rows, because no stored version is known by t on the discovery rows. Untested, not null (`docs/experiments/debut-mining-japan.md`, "Run" and "What this rules out") |
| `jrdb_idm` (private variant) | `a593b4c:research/debut_mining.py:412` | `jrdb_pre_race.kyi_idm` | pass-through | 00:00 JST race day | NaN when not printed | `jrdb_mining.kyi_idm` | untested: built but never mined |

Member-level evidence: private. The confirmation is in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-debut-v1-confirmation-1182ea6d306941e1.md` and `what-failed.md`, the all-race v3 leave-one-out in the same review. The member covers only debut and maiden races and enters the stack at logp 0 elsewhere under absent "zero" (#1026), which is why the private review proposes a debut/maiden segment model (`golden-draft.md`). Its arrival also shrank v2's flat exports to debut and maiden races (#1180; `model-build-audit.md`, Part 3, item 8). The public report is `docs/experiments/debut-mining-japan.md`.

### Open questions for the owner (debut)

1. DM/TM could never be tested: rule C finds no version created by t on the 2003-2019 rows. Should DM/TM be discovered on the years where versions exist instead (a later discovery window), or dropped?
2. In a MAIDEN race (not a debut), the runner's own debut sits inside its sire, dam and breeder cells, and for a dam with few foals it can dominate `dam_debut_ae`. Exclude the runner's own debut from its parents' cells?
3. Parent cells have no time window, so a sire's 1990s debuts count as much as last year's. Add a window or decay as the trainer cell has (365 days)?
4. A horse that debuted in NAR has no JRA debut here, but market_form calls its first JRA run a debut. Which definition should the catalogue keep for "debut" across families?
5. `first_crop_sire` relies on the `produce` table only, so an imported sire's first Japanese crop counts as his first crop. Is that intended?
6. Workout windows differ: 180 days here, no window in layoff, newest-with-a-par in #229/#438. Settle on one workout feature set?
7. Should this family become the input of a debut/maiden segment model (#1033 / #1007) rather than an all-race stack member scored at logp 0 elsewhere?

---

## JRDB indices against the crowd (japan-mining-jrdb-v1 and japan-mining-jrdb-v2; members `jrdb_v1` (no file) and `jrdb_v2`; #823, #1042)

This family takes JRDB's pre-race indices and record counts at face value and asks whether they carry information the T-k Win board lacks. Module: `a593b4c:src/horsetrack/countries/japan/research/jrdb_mining.py` (`jrdb_features` `:187`, `real_frame` `:334`). It reads the store table `jrdb_pre_race` directly, not the frame, joined on (race_id, horse_no) because JRDB's horse_id is not the spine's (`_printed` `:169`). Rows run from `FIRST_YEAR` 2010, with discovery 2010-2019. Every record, report and member file names JRDB and stays private (D21); this catalogue lists names and formulas only. TYB columns are refused (`refuse_tyb` `:159`) because TYB has no release rule (#832).

**v1 → v2.** v1's confirmation fitted every survivor of a checkpoint jointly and unpenalised. It was singular because the KKA counts are collinear, it never finished, and it is recorded as failed. v2 confirms the **same survivors from v1's discovery** on v1's frame at a fixed ridge, `RIDGE_V2` = 10 (`:72`). There is no new discovery and no CV on the ridge.

These fields apply to every row below:
- **Known when:** 00:00 JST of race day (availability.yaml's `jrdb_pre_race` rule), so the value is identical at T-11 and T-6 except for `base_odds_gap`.
- **Missing:** every feature is NaN for a runner JRDB does not print (`:217`). `fill_unknown` then fills the race mean, else 0, per checkpoint (`:363`). There is **no "printed" flag**.
- **Scaling:** none in the family; the harness z-scores.
- **Era:** none (all rows post-2010; the harness's era slope applies only to the 2010-2014 pre-reform rows).
- **Live:** no.

| feature | module:line | source | formula | missing (before the fill) | duplicates | evidence |
|---|---|---|---|---|---|---|
| `kyi_idm`, `kyi_total_index`, `kyi_info_index`, `kyi_training_index`, `kyi_stable_index`, `kyi_upset_index`, `kyi_longshot_index`, `kyi_pace_index`, `kyi_position_index`, `kyi_days_since_stabled` (`KYI_INDICES` `:81`) | `a593b4c:research/jrdb_mining.py:203` | `jrdb_pre_race` KYI | pass-through | NaN if not printed | `debut_mining.jrdb_idm`; `layoff_mining.jrdb_days_since_stabled`; frame `jrdb` blocks (#903) | private: `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-jrdb-v1-discovery.json` |
| `cyb_workout_index`, `cyb_fitness_index` (`CYB_INDICES` `:93`) | `a593b4c:research/jrdb_mining.py:203` | `jrdb_pre_race` CYB | pass-through | NaN if not printed | `debut_members` `workouts_jrdb` (#137, CHA and CYB, published race day − 1 20:00 JST) | private: the same discovery file |
| `kka_<condition>_{1st,2nd,3rd,out}` for 23 conditions (jra, exchange, other, surface, surface_distance, track_distance, rotation, turn, jockey, going_good/yielding/heavy, pace_slow/mid/high, season, draw, jockey_distance, jockey_track_distance, jockey_trainer, jockey_owner, jockey_blinkers, trainer_owner) (`KKA_COLUMNS` `:119`) | `a593b4c:research/jrdb_mining.py:203` | `jrdb_pre_race` KKA (#910) | raw finishing counts passed through: no rate, no shrinkage, no total | NaN if not printed | frame `jrdb_kka` block; the CK career counts `ck_horse` / `ck_jockey` / `ck_trainer` (#904, JRA-VAN) cover similar ground | private: the same discovery file. v1's joint confirmation fit over these collinear counts was singular (see "v1 → v2" above) |
| `kka_sire_turf_top2_pct`, `kka_sire_dirt_top2_pct`, `kka_sire_top2_avg_distance`, `kka_damsire_turf_top2_pct`, `kka_damsire_dirt_top2_pct`, `kka_damsire_top2_avg_distance` | `a593b4c:research/jrdb_mining.py:203` | `jrdb_pre_race` KKA | pass-through | NaN if not printed | debut parent A/E; draw `sire_going_bias`; lineage (#752) | private: the same discovery file |
| `base_odds_gap` | `a593b4c:research/jrdb_mining.py:207` (`:205-206`) | KYI `kyi_base_odds`; frame `board_t<k>_win_odds` | kyi_base_odds − the T-k board Win odds (odds <= 0 treated as unpriced) | NaN without either | the only "forecast vs board" feature; `market_form` / `rule_features` price ratios are board-only | private: the same discovery file |
| `kyi_pace_forecast_x_position` | `a593b4c:research/jrdb_mining.py:210` (`PACE_CODES` `:140`) | KYI `kyi_pace_forecast`, `kyi_position_index` | (H = +1, M = 0, S = −1) × position index; the race-level forecast alone cannot be fitted within race | NaN for another code | same-day `style_bias_today` (realised, not forecast) | private: the same discovery file |
| `kyi_grazing_farm_named` | `a593b4c:research/jrdb_mining.py:212` | KYI `kyi_grazing_farm` | 1 if a farm is named, else 0 | NaN if not printed | none | private: the same discovery file |
| `kyi_grazing_farm_rank_code` | `a593b4c:research/jrdb_mining.py:214` (`_rank_code` `:152`) | KYI `kyi_grazing_farm_rank` | letter A = 1 … Z = 26 (treated as ordinal) | NaN without a letter | none | private: the same discovery file |
| `cyb_fitness_change_code` | `a593b4c:research/jrdb_mining.py:215` | CYB `cyb_fitness_change` | the code read as a number (treated as ordinal) | NaN if non-numeric | none | private: the same discovery file |

Member-level evidence: private. Discovery and its placebo are in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-jrdb-v1-experiment.md`. v1's confirmation failed: the fit was singular and was stopped. v2's confirmation is in `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-jrdb-v2-confirmation-eb280f6b9abd57b4.md`; the member's standing as a bettor and in the v3 leave-one-out are in `what-failed.md`, `golden-draft.md` and `model-build-audit.md` (Part 3, item 1; public `docs/experiments/stack-v3-japan.md`, figures withheld). Two v2 cells failed because a winner had no `win_dividend` (a label gap, not a JRDB issue). There is no committed public report for this family (`inventory.md`).

### Open questions for the owner (JRDB)

1. The KKA counts go in raw, as 4 places × 23 conditions. Convert each condition to a shrunk rate (top-3 share with a prior) plus one total-runs column? That would remove the collinearity v1 hit and the need for an arbitrary ridge.
2. `RIDGE_V2` = 10 is fixed, not chosen by inner CV. Re-run with the penalty chosen by chronological CV, as your #1153 design says?
3. A runner JRDB does not print gets the race mean on every one of its features and no flag. Add `jrdb_printed`?
4. The grazing-farm rank letter and the fitness-change code are treated as ordinal numbers. Are they ordered? If not, one-hot them?
5. Every feature is assumed known at 00:00 JST race day, from year packs assumed to be the original pre-race files and never revised (unverified, `model-build-audit.md`, item 6). Can a sample be checked against day files fetched in real time (#718)?
6. `base_odds_gap` is a raw odds difference, so a 2-point gap on a 3/1 shot counts the same as on a 50/1 shot. Use ln(base odds / board odds) instead?
7. Should the JRDB columns join a single model on the feature union, rather than sitting alone in `jrdb_v2`? It is the only member that pays.
