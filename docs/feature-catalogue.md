# Feature catalogue (Japan)

Every feature every Japan family builds: where it is computed, from what, by which formula, when it is known, what
happens when its input is missing, how it is scaled, how it handles the 2014 reform, whether it has a live
implementation, where the same idea is built again, and what evidence exists for it. It is the reading list for the
owner's family-by-family review sessions (epic #1185, ticket #1188), written for a data scientist who has not read
the code. It describes the code at commit `d4e33c9`; a later change can move a line number. #1227 archived 81
shelved modules ([archive index](archive-index.md)): a reference to one carries the prefix `a593b4c:`, the last commit
that has it (its lines there are those of `d4e33c9`); read it with `git show a593b4c:src/horsetrack/countries/japan/<path>`
(drop the `src/...` part when the reference already holds it).

## How to read it

Each family has its own section in one of the six parts below: a paragraph on what the family is and its modules, a
table of its features, and **Open questions for the owner** to take into the review session. A row can group features
that share every field except a window (for example "A/E over 30, 90 and 365 days"). The fields are:

- **name**: the column name as the code writes it.
- **module:line**: the line where it is computed. Short paths (`research/...`, `models/...`, `frame/...`,
  `board/...`, `studies/...`) are under `src/horsetrack/countries/japan/`.
- **source**: the store table, frame block, capture panel, log or export it reads.
- **formula**: in words or a short expression (windows, priors, shrinkage, normalisation).
- **known when**: the availability rule (decision time T-k, as-of view, block rule, strictly before race day,
  board stamp plus lag).
- **missing**: what happens when the input is absent (NaN kept, filled at the race mean, 0, row or race dropped, a
  flag column).
- **scaling**: standardised, logged, ranked or raw.
- **era**: era term, pre/post-2014 takeout, year effects, or none.
- **live**: the live implementation, or "no".
- **duplicates**: the same idea built elsewhere with a different formula.
- **evidence**: which study says it helps, hurts or is untested, in words only.

Evidence figures stay private (D21). Public reports under `docs/experiments/` are cited by name and section, and
they withhold every figure; most give no verdict. Anything only a private report says (a per-feature discovery
result, a member's result as a bettor, a stack leave-one-out) is cited by its path under
`$HORSETRACK_DATA_DIR/reports/...` and never quoted. This catalogue contains no figure from a private report.

## Contents

**[The mining harness and the form and card families](feature-catalogue/form-mining.md)**
- [The mining harness](feature-catalogue/form-mining.md#the-mining-harness-researchminingpy-807-808) (`research/mining.py`, #807, #808), shared by every mining family
- [Layoff and fitness](feature-catalogue/form-mining.md#layoff-and-fitness-japan-mining-layoff-v1-member-layoff_v1-828) (`japan-mining-layoff-v1`, #828)
- [Draw, weight and field size against the late move](feature-catalogue/form-mining.md#draw-weight-and-field-size-against-the-late-move-japan-mining-draw-v1-superseded-by-japan-mining-draw-v2-member-draw_v1-830) (`japan-mining-draw-v1` / `-v2`, #830)
- [Debut and maiden pack](feature-catalogue/form-mining.md#debut-and-maiden-pack-japan-mining-debut-v1-member-debut_v1-827) (`japan-mining-debut-v1`, #827)
- [JRDB indices against the crowd](feature-catalogue/form-mining.md#jrdb-indices-against-the-crowd-japan-mining-jrdb-v1-and-japan-mining-jrdb-v2-members-jrdb_v1-no-file-and-jrdb_v2-823-1042) (`japan-mining-jrdb-v1` / `-v2`, #823, #1042)

**[The board and market mining families](feature-catalogue/board-mining.md)**
- [Market-relative form](feature-catalogue/board-mining.md#market-relative-form-japan-mining-market-form-v1-811) (`japan-mining-market-form-v1`, #811)
- [Money flow against the stock](feature-catalogue/board-mining.md#money-flow-against-the-stock-japan-mining-money-flow-v1-810) (`japan-mining-money-flow-v1`, #810)
- [Cross-pool disagreement](feature-catalogue/board-mining.md#cross-pool-disagreement-japan-mining-cross-pool-v1-821) (`japan-mining-cross-pool-v1`, #821)
- [Announcement absorption](feature-catalogue/board-mining.md#announcement-absorption-japan-mining-absorption-v1-829-interactions-japan-absorption-interactions-v1-1069) (`japan-mining-absorption-v1`, #829; `japan-absorption-interactions-v1`, #1069)
- [Same-day crowd state](feature-catalogue/board-mining.md#same-day-crowd-state-japan-mining-same-day-v1-824) (`japan-mining-same-day-v1`, #824)

**[The rule features and the late-board families](feature-catalogue/late-board.md)**
- [Rule and late-path inputs for gradient boosting v2](feature-catalogue/late-board.md#rule-and-late-path-inputs-for-gradient-boosting-v2-rule_featurespy-feeds-japan-ensemble-gbm-v2-1025) (`rule_features.py`, #1025)
- [Gradient boosting all-feature members](feature-catalogue/late-board.md#gradient-boosting-all-feature-members-japan-ensemble-gbm-v1-813-japan-ensemble-gbm-v2-1025) (`japan-ensemble-gbm-v1`, #813; `-v2`, #1025)
- [Board shape](feature-catalogue/late-board.md#board-shape-japan-board-shape-v1-japan-board-shape-p2-1072) (`japan-board-shape-v1`, `-p2`, #1072)
- [Cross-pool lead](feature-catalogue/late-board.md#cross-pool-lead-japan-cross-pool-lead-v1-1071) (`japan-cross-pool-lead-v1`, #1071)
- [Move interaction](feature-catalogue/late-board.md#move-interaction-japan-move-interaction-v3-japan-move-interaction-p2-v1-v2-on-the-record-1068) (`japan-move-interaction-v3`, `-p2`, #1068)
- [Late innovation](feature-catalogue/late-board.md#late-innovation-japan-late-innovation-v1-1070) (`japan-late-innovation-v1`, #1070)
- [Late confirm](feature-catalogue/late-board.md#late-confirm-japan-late-confirm-v1-1073) (`japan-late-confirm-v1`, #1073)
- [Flag timing](feature-catalogue/late-board.md#flag-timing-japan-flag-timing-v1-japan-flag-timing-v2-japan-flag-timing-v2-flat2-1134) (`japan-flag-timing-v1`, `-v2`, `-v2-flat2`, #1134)

**[The level-1 members (C2 and C3) and how they reach the stack](feature-catalogue/level-1-members.md)**
- [Dynamic horse rating](feature-catalogue/level-1-members.md#dynamic-horse-rating-japan-c2-rating-final-win-91) (#91)
- [C2 ability](feature-catalogue/level-1-members.md#c2-ability-japan-c2-ability-final-win-v2-92) (#92)
- [C2 interaction blocks](feature-catalogue/level-1-members.md#c2-interaction-blocks-japan-c2-interactions-final-win-v2-v3-adds-all_blocks-93-571) (#93, #571)
- [Competition terms](feature-catalogue/level-1-members.md#competition-terms-japan-c2-competition-final-win-94-terms-531-study-751-export) (#94, #531, #751)
- [Lineage prior](feature-catalogue/level-1-members.md#lineage-prior-japan-c2-lineage-e37-netkeiba-v3-95-538-752-export) (#95, #538, #752)
- [p_speed, the finish-speed member](feature-catalogue/level-1-members.md#p_speed-finish-speed-member-japan-c3-p-speed-final-win-96-97-305-328-347-753-export) (#96, #97, #305, #328, #347, #753)
- [How level-1 members reach the C4 stack](feature-catalogue/level-1-members.md#how-level-1-members-reach-the-c4-stack-researchmember_exportspy-1024-modelsstackingpy-modelsmetapy) (#1024, `models/stacking.py`, `models/meta.py`)

**[The price nowcasts, the frame blocks read directly, and the live side](feature-catalogue/nowcasts-and-frame.md)**
- [C1 structural nowcast](feature-catalogue/nowcasts-and-frame.md#c1-structural-nowcast-japan-c1-nowcast-final-shares-v2-85) (#85)
- [v0 drift nowcast](feature-catalogue/nowcasts-and-frame.md#v0-drift-nowcast-nowcast_v0-116-d8s-price-baseline) (#116)
- [v0 fold drift nowcast](feature-catalogue/nowcasts-and-frame.md#v0-fold-drift-nowcast-japan-v0-nowcast-folds-v1---v2-794--795-live-fit-japan-v0-nowcast-live-v1-796) (#794, #795, #796)
- [T-6 v1 nowcast](feature-catalogue/nowcasts-and-frame.md#t-6-v1-nowcast-japan-nowcast-t6-v1-1050) (#1050)
- [T-6 v2 nowcast](feature-catalogue/nowcasts-and-frame.md#t-6-v2-nowcast-japan-nowcast-t6-v2-1091-six-input-packs) (#1091)
- [Team-Nave late nowcast](feature-catalogue/nowcasts-and-frame.md#team-nave-late-nowcast-japan-nowcast-tn-v2-1135) (#1135)
- [Late panel and its late forecast](feature-catalogue/nowcasts-and-frame.md#late-panel-and-its-late-forecast-japan-late-panel-v1-1092) (#1092)
- [Frame blocks read directly as features](feature-catalogue/nowcasts-and-frame.md#frame-blocks-read-directly-as-features), and the blocks no family reads
- [The live side](feature-catalogue/nowcasts-and-frame.md#the-live-side-boardensemble_livepy-boardsnapshotpy) (`board/ensemble_live.py`, `board/snapshot.py`)

**[The studies' own inputs: debut and maiden members, handicap factors, track bias](feature-catalogue/studies-and-handicap.md)**
- [Debut and maiden members](feature-catalogue/studies-and-handicap.md#debut-and-maiden-members-japan-debut-maiden-members-v2-438) (`japan-debut-maiden-members-v2`, #438)
- [Handicap factors and score](feature-catalogue/studies-and-handicap.md#handicap-factors-and-score-japan-handicap-speed-96-final-win-v2-129-219) (#129, #219)
- [Within-day track bias](feature-catalogue/studies-and-handicap.md#within-day-track-bias-japan-same-day-bias-final-win-138-348) (#138, #348)
- [Other study inputs](feature-catalogue/studies-and-handicap.md#other-study-inputs-434-435-102-218-474-462-573) (#434, #435, #102, #218, #474, #462, #573)

## Across families

The same ideas recur across the families with different formulas, fills, scales and clocks. This section collects
them by concept, so that the review can choose one definition per idea before anything is rebuilt. Each item names
the families (linked) and the lines.

### 1. Duplicated concepts

**Same name, different quantity.**

- **`place_minus_win`, `qn_minus_win`, `bq_minus_win`**: three meanings under one set of names.
  - [Cross-pool disagreement][xpool]: each pool's Harville-implied win share (strength space) minus the Win share w,
    on the checkpoint-labelled boards (`a593b4c:research/cross_pool_mining.py:418-420`).
  - [Cross-pool lead][xlead]: the same Harville fits on each pool's latest *available* board
    (`a593b4c:research/cross_pool_lead.py:269-271`).
  - [Late panel][lpanel] and [late confirm][lconfirm]: the pool's marginal less the Harville marginal implied by the
    Win shares, in marginal space (`a593b4c:research/late_panel.py:269`, `:278`, `:293`).
  - A fourth Quinella share, raw pair sums, sits in the frame's `pairs_<cp>` blocks
    ([frame blocks][frame]); [T-6 v2][t6v2] reuses #821's fits as `xp_*`.
- **`r11`**: the log flag ratio at T-11, with two denominators. In [move interaction][move], [cross-pool lead][xlead]
  and #1069's [absorption interactions][absorb] it is ln(p / q_proj), the projected final share from #794's fold
  nowcast (`a593b4c:research/watch_confirm.py:595`, `a593b4c:research/move_interaction.py:550`). In [flag timing][flag] it is
  p / q on the observed Team-Nave board (`a593b4c:research/flag_timing.py:265`). [Late innovation][linnov]'s `r6` divides a p
  built at #794's projection by #1050's projection (`a593b4c:research/late_innovation.py:384`).
- **`trainer_layoff_ae`**: [market form][mform] dates the layoff from the horse's previous **jravan** run
  (`research/market_form.py:251`); [layoff][layoff] calls the same A/E on the full form, so a NAR or overseas run
  shortens the layoff (`a593b4c:research/layoff_mining.py:280`). Both members are in the v2 and v3 stacks.
- **`trainer_debut_ae`**: [market form][mform] counts a horse's first jravan run as its debut, so a NAR transfer's
  first JRA run is a "debut" (`research/market_form.py:250`); [debut][debut] uses the first run of any jurisdiction
  (`a593b4c:research/debut_mining.py:481`). #93's `trainer_debut` block in [interactions][ix] and #573's segment label (first
  row in the JRA results store from 2010, `a593b4c:studies/debut_prior.py:77`; [other study inputs][studyx]) are a third and
  fourth version.

**Same idea, different formula.**

- **Price moves** (at least eight): [money flow][mflow] slopes, shortenings and flows (`research/money_flow.py:208`,
  `:222`); [draw][draw]'s `late_move`, the ln share change from T-30 (`a593b4c:research/draw_mining.py:186`); the incumbent's
  projected move `m` (`a593b4c:research/watch_confirm.py:651`), reused by [move interaction][move], [cross-pool lead][xlead],
  [late confirm][lconfirm] and the GBM's `move_projected`; #438's `late_win`, the ln share move to T-2 from T-20 and
  T-5 ([debut members][dmem], `studies/debut_members.py:1046`); #102's `path_change`, a 5-minute odds ratio
  ([other study inputs][studyx]); the observed T-11 to T-6 move in [move
  interaction][move] (`:551`) and [late innovation][linnov] (`:382`); [flag timing][flag]'s `m` on Team-Nave
  boards; [T-6 v1][t6v1]'s `m` (`a593b4c:models/v0/nowcast_t6.py:229`); [T-6 v2][t6v2]'s `path_move_early`; [late
  panel][lpanel]'s `move_t11` / `move_t6` (`a593b4c:research/late_panel.py:347`); [Team-Nave][tn]'s `move_*`
  (`a593b4c:models/v0/nowcast_tn.py:510`); and [C1][c1]'s `velocity_5` / `_15` (`models/nowcast.py:1324`).
- **The unexpected move**: [move interaction][move] forecasts the observed move by pooled OLS with an intercept, no
  renormalisation (`a593b4c:research/move_interaction.py:553`); [late innovation][linnov] demeans within race and
  renormalises (`a593b4c:research/late_innovation.py:442`). The GBM's `move_unexpected` is declared but not built
  ([GBM][gbm]).
- **d_hat and c1_drift**: the same quantity, the projected final less the board, on two nowcasts: [late
  innovation][linnov]'s `d_hat` on #1050 (`a593b4c:research/late_innovation.py:381`) and [rule features][rules]'
  `c1_drift` on #794 (`a593b4c:research/rule_features.py:273`). #102's `c1_drift` is a third quantity under the same name, the
  mean ratio of the board share to C1's drawn final share, less 1 (`a593b4c:studies/late_path.py:261`; [other study
  inputs][studyx]).
- **Velocity** (five definitions): [rule features][rules] from the earliest capture in the window
  (`a593b4c:research/rule_features.py:321`); [flag timing][flag] v1 `rate_prev` from the previous snapshot and
  `rate_window` over label minutes, not stamp gaps (`a593b4c:research/flag_timing.py:177`, `:180`); flag timing v2 from the
  previous distinct stamp (`a593b4c:research/flag_timing_v2.py:717`); [Team-Nave][tn] likewise
  (`a593b4c:models/v0/nowcast_tn.py:352`); [T-6 v2][t6v2]'s `path_slope` / `path_last_move`.
- **Acceleration**: [rule features][rules] differences overlapping-window velocities with no time divisor
  (`a593b4c:research/rule_features.py:323`); [flag timing][flag] v2 and [Team-Nave][tn] take a true second difference per
  minute (`a593b4c:research/flag_timing_v2.py:719`, `a593b4c:models/v0/nowcast_tn.py:519`); [T-6 v2][t6v2]'s `path_accel` differences
  per-minute moves (`a593b4c:models/v0/nowcast_t6_v2.py:367`). The units differ.
- **New-money share**: [rule features][rules]' `new_money_share_5` (`a593b4c:research/rule_features.py:409`) is [money
  flow][mflow]'s `win_flow_share_5` (`research/money_flow.py:208`) with a different base capture; both are in GBM
  v2's X. [T-6 v2][t6v2]'s `vol_new_share` (`a593b4c:models/v0/nowcast_t6_v2.py:418`) is [C1][c1]'s late composition by
  identity.
- **Board shape**: [rule features][rules]' `win_rank`, `fav_q` and `flat_quintile` read the observed board
  (`a593b4c:research/rule_features.py:265-269`); [board shape][shape]'s `board_rank`, `fav_share` and `entropy_norm` read
  projected shares, q = exp(`ln_q_proj`) normalised, which is what board shape calls the decision board
  (`a593b4c:research/board_shape.py:9`, `:136-138`, `:158`, `:162`), not the observed board. #462's `rank_t` and `entropy_t`
  read the observed board at t ([other study inputs][studyx]).
- **Board or page age** (four units and rules): [rule features][rules]' `*_board_age` in minutes by stamp
  (`a593b4c:research/rule_features.py:431`); [cross-pool lead][xlead]'s `*_board_age_s` in seconds by availability
  (`a593b4c:research/cross_pool_lead.py:386`); [late confirm][lconfirm]'s `*_age_min` by page clock
  (`a593b4c:research/late_confirm.py:147-150`); [flag timing][flag] v2's `age_s` (`a593b4c:research/flag_timing_v2.py:744`); and
  in the nowcasts [T-6 v2][t6v2]'s `xp_*_age` and `path_age`, [late panel][lpanel]'s `*_age_min` and
  [Team-Nave][tn]'s `age_s`.
- **Pool growth**: [rule features][rules]' `win_pool_growth_t6` on history captures (`a593b4c:research/rule_features.py:402`)
  against [late confirm][lconfirm]'s `pool_growth` on our logs (`a593b4c:research/late_confirm.py:134`); [T-6 v2][t6v2]'s
  `vol_*_growth`.
- **Cross-pool fits**: [cross-pool lead][xlead] repeats [cross-pool disagreement][xpool]'s Harville fits exactly,
  only on available boards.
- **Jockey and trainer form**: [market form][mform]'s A/E over 30 to 365 days, prior 10
  (`research/market_form.py:293`); [same-day][sameday]'s `jockey_ae_today`, today only, prior 1
  (`a593b4c:research/same_day_mining.py:336`); [ability][ability]'s shrunk quarterly jockey and trainer effects; #129's
  `jockey_rate` / `trainer_rate`, win rates over 365 days shrunk 20 rides toward the window's rate, with no market
  reference ([handicap factors][hcap], `handicap/factors.py:496`).
- **Carried weight**: [market form][mform] subtracts the race's modal weight (`research/market_form.py:305`);
  [draw][draw] the field mean (`a593b4c:research/draw_mining.py:191`); [p_speed][speed] centres on the fit runs' mean
  (`a593b4c:models/speed_horse.py:382`); #129's `wt_carried_change` is today's weight less the last start's
  ([handicap factors][hcap], `handicap/factors.py:491`).
- **Draw and track bias**: [draw][draw]'s walk-forward `draw_bias`, shrunk won less q_final with prior 20
  (`a593b4c:research/draw_mining.py:199`); [same-day][sameday]'s `draw_bias_today` on finish scores with prior 5
  (`a593b4c:research/same_day_mining.py:352`); [p_speed][speed]'s same-day variant; #138's within-day posterior on a shrunk
  history prior, which #348 folds into one `bias` column ([track bias][tbias], `a593b4c:handicap/track_bias.py:462`,
  `a593b4c:studies/same_day_bias.py:90`); #129's `draw_bias`, wins against 1/n by draw third with prior 2, no market
  ([handicap factors][hcap], `handicap/factors.py:535`).
- **Workouts**: [layoff][layoff]'s `workouts_since_run`, hill only, with no window (`a593b4c:research/layoff_mining.py:272`);
  [debut][debut]'s `workouts_before`, hill only, over 180 days (`a593b4c:research/debut_mining.py:395`); #438's
  `workouts_jravan`, the best final furlong against a par and its trend over hill **and** wood workouts in 365 days
  (`studies/debut_members.py:984`), and its private `workouts_jrdb` on JRDB's CHA (`handicap/workouts.py:392`)
  ([debut members][dmem]); #229's own `workout_features` reads the same JRA-VAN times with no window
  (`handicap/workouts_jravan.py:405`).
- **Body weight**: [layoff][layoff]'s weight against the horse's expanding median (`a593b4c:research/layoff_mining.py:264`);
  #438's raw race-day weight and its printed change, gated at post - 60 ([debut members][dmem],
  `studies/debut_members.py:300`); #129's `body_wt_change`, the same store column read with no time gate ([handicap
  factors][hcap], `handicap/factors.py:490`).
- **Horse ability** (six versions): [rating][rating], [ability][ability]'s `u`, [interactions][ix]' `ix_base`,
  [p_speed][speed]'s `theta`, JRDB's IDM ([JRDB][jrdb]) and the frame's `mining_dm` / `mining_tm`. #129's speed figures
  (`speed_best` and the rest, [handicap factors][hcap]) are a seventh, on the same #96 model as p_speed; #438 reads
  [ability][ability]'s `u` again as a member input ([debut members][dmem]).
- **Sire and pedigree** (six versions): [draw][draw]'s `sire_going_bias`, [debut][debut]'s parent A/E, [lineage][lineage]'s
  prior, [ability][ability]'s `sire_id` effect, JRDB's `kka_sire_*` / `kka_damsire_*` ([JRDB][jrdb]) and #438's
  `pedigree_prior`, the shrunk logit of the share of the field the sire's offspring beat per surface and distance band
  ([debut members][dmem], `studies/debut_members.py:363`).
- **Career counts and JRDB copies**: JRDB's KKA counts overlap the CK career-count blocks (#904) and the frame's
  `jrdb_kka` ([JRDB][jrdb]); `kyi_idm` equals [debut][debut]'s private `jrdb_idm`, and `kyi_days_since_stabled`
  equals [layoff][layoff]'s private `jrdb_days_since_stabled` (`a593b4c:research/layoff_mining.py:224-229`).
- **Trainer change and distance aptitude**: #93's transfer step after two runs with the new trainer
  ([interactions][ix]) against [market form][mform]'s first run for a new trainer (`research/market_form.py:355`);
  #93's continuous distance against #95's, #438's and #129's four distance bands ([lineage][lineage], [debut
  members][dmem], [handicap factors][hcap]). #129's `jockey_change` is a third jockey-change flag beside [market
  form][mform]'s `jockey_changed`, read from the store's final card.
- **Misleading names**: [money flow][mflow]'s `_60` features and [absorption][absorb]'s `win_weight_move` are
  morning-to-T-k moves, because the history panel holds no capture between the morning and post - 60
  (`research/money_flow.py:203-205`, `a593b4c:research/absorption_mining.py:265`).

### 2. Missing values

Five rules are in use, often for the same kind of input.

- **The race leaves the fit.** The mining harness drops any race where one runner lacks the feature
  (`research/mining.py:246`, `:743-744`; [harness][harness]). [Absorption][absorb] keeps nulls, so it loses
  those races; [same-day][sameday] loses every day's first races, which have no readable result. [Board
  shape][shape], [move interaction][move], [late innovation][linnov] and [flag timing][flag] likewise keep only
  complete races or rows. A member missing one runner drops the race from the stack even under `absent="zero"`
  ([stack][stack]).
- **Filled with a neutral value, no flag.** Group B's mining families fill with the race mean, else 0
  (`a593b4c:research/layoff_mining.py:308`; [harness][harness]). [Market form][mform] gives a subject with no runs 1.0
  (`research/market_form.py:293`); [same-day][sameday] gives `jockey_ae_today` and `style_ae_today` 1.0 and
  `draw_bias_today` 0. [Cross-pool lead][xlead] sets every non-finite value to 0 before z-scoring
  (`a593b4c:research/cross_pool_lead.py:626`), so a race with no Quinella board reads as "the pools agree", against [rule
  features][rules]' "no window, no move" rule. [Competition][comp] fills `field_mean` / `field_max` with 0
  (`a593b4c:studies/competition.py:426`) where the model gives NaN. [C1][c1]'s velocities and [late panel][lpanel]'s ridge
  fill 0. [Move interaction][move] and [late innovation][linnov] fill a forecast feature with its training mean.
  Unknown entities get 0 in [ability][ability] and [lineage][lineage].
- **Absence read as "no event".** [Market form][mform]'s `jockey_changed`, `new_trainer` and `jockey_ae_delta` are 0
  for a debut; [money flow][mflow]'s `shortenings` is 0 with one capture (`research/money_flow.py:222`); [rule
  features][rules]' `win_updates_t11_t6` is 0 both without captures and without change
  (`a593b4c:research/rule_features.py:445`); [debut][debut]'s `workouts_before` is 0; [Team-Nave][tn]'s moves are 0 when a
  block repeats a board; in [late confirm][lconfirm] no update means the bet stands.
- **NaN kept for the model.** The GBM members route NaN through the trees ([GBM][gbm]); [rule features][rules]
  keep NaN by design; [late panel][lpanel]'s moves are NaN unless the page clock updated
  (`a593b4c:research/late_panel.py:347`).
- **An explicit missing flag**, the frame's NaN plus `has_<block>` rule, appears only in #1069's `<e>_missing`
  ([absorption][absorb], `a593b4c:research/absorption_interactions.py:147-151`, with NaN interactions then set to 0 at
  `:497`), [layoff][layoff]'s `no_run_found`, #438's debut members (a `<feature>:missing` column per fold when its
  training rows hold both known and missing values, the value itself at the training mean; [debut members][dmem],
  `studies/debut_members.py:566`), #129's handicap factors (a Boolean `<column>_missing` companion for every value
  column, nothing imputed in the table; [handicap factors][hcap], `handicap/factors.py:216`), [T-6 v1][t6v1]'s flag
  for `m` and [Team-Nave][tn]'s ridge flags.

Shrinkage priors are just as mixed: none in [same-day][sameday]'s `fav_ae_today`, 1 in its other ratios, 10 in
[market form][mform], [layoff][layoff] and [debut][debut], 20 in [draw][draw]'s bias cells, 5 in
`draw_bias_today`.

### 3. Scaling and era

- **Scaling.** The mining families write raw values and the harness z-scores per fold ([harness][harness]).
  [Cross-pool lead][xlead] z-scores per fold; [board shape][shape] is raw at ridge 100; [move interaction][move],
  [late innovation][linnov] and [flag timing][flag] are raw at ridge 1, so the penalty depends on each term's
  spread; flag timing v2 mixes seconds (`rho:age_s`) with per-minute velocity. [T-6 v1][t6v1]'s ridge is
  unstandardised while [Team-Nave][tn]'s and [late panel][lpanel]'s ridges standardise. At the stack, member logp
  is not standardised before the ridge ([stack][stack]).
- **Probability differences against log ratios.** The cross-pool gaps ([cross-pool disagreement][xpool], [cross-pool
  lead][xlead]) are differences of probabilities, so favourites dominate them, while every move is a log ratio.
  [Rule features][rules]' `late_change_5` moves raw ln odds, not normalised ln share.
- **Units that drift.** [Money flow][mflow]'s `*_yen` is raw yen across 23 years of pool growth, never logged.
  [JRDB][jrdb]'s grazing-farm letter (A = 1 .. Z = 26) and fitness-change code are read as ordinal without check.
- **Era.** The only era handling in mining is one slope, `era_pre_reform x ln q_final` (`research/mining.py:265`;
  [harness][harness]); the A/E and bias tables pool q_final across the 2014-06-07 takeout change ([market
  form][mform], [draw][draw], [debut][debut]). [T-6 v1][t6v1] carries a pre-2014 indicator; [T-6 v2][t6v2] an
  indicator, a year trend and recency half-lives; [Team-Nave][tn] none, but `select` searches half-lives; [C1][c1],
  v0 and [late panel][lpanel] none. The late families are post-2020, so the reform term is always dropped
  (#1100; [move interaction][move], [late innovation][linnov]). GBM v2's `effect_x_year` touches only the rule
  columns, and its `era_term` pair drops the flag and the year together ([GBM][gbm]). The level-1 members have no
  era term, and the stack's α x `era_pre_reform` never triggers on their post-2015 out-of-fold rows ([stack][stack]).
  [Money flow][mflow] and [T-6 v1][t6v1] recompute the era from the date rather than reading the spine's
  `era_pre_reform`.
- **History depth and decay.** [Market form][mform] starts in 1987, the board families in 2003, the late families in
  2020; [draw][draw]'s cells accumulate from 2003 and [debut][debut]'s parent cells from 1954 with no decay; only
  the trainer cells use a 365-day window.
- **Bands.** Field bands differ: ≤10 / 11-14 / 15-18 in [T-6 v1][t6v1], [Team-Nave][tn] and [late panel][lpanel]
  against `race_types.yaml`'s ≤8 / 9-12 / 13+. Odds bands differ between `nowcast_v0.yaml` and `race_types.yaml`.

### 4. Availability and timing

- **Stamp rule against availability.** The board mining families ([money flow][mflow], [cross-pool
  disagreement][xpool], [absorption][absorb], [same-day][sameday]'s boards), [draw][draw]'s `late_move` and [rule
  features][rules] read a capture when its stamp is at or before post - k, with no lag (rule 1). [Cross-pool
  lead][xlead] reads the latest board available strictly before the decision (`a593b4c:research/cross_pool_lead.py:386`);
  [late confirm][lconfirm] uses fetch time on our logs; [flag timing][flag] v1 uses `tn_late` rule 1 and v2 rule 2
  plus the placer's `executable` cut, as does [Team-Nave][tn]'s nowcast. The one shared rule,
  `board/availability.board_available` (#1141), is used by only those.
- **Post time.** [Rule features][rules] take each capture's own `min_to_post`; [cross-pool lead][xlead] the race's
  earliest capture.
- **Four race clocks at level 1.** Rating: midnight JST plus race_no minutes; interactions: `post_time_local`, else
  race_no; lineage: noon JST; speed: `post_utc`, with results at post + 30 ([level-1 members][rating]).
- **A member predicted at the off, used at T-11.** p_speed is predicted at the off but copied to `-t11` / `-t6` as if
  card-only, so it can read same-day results between T-11 and the off ([p_speed][speed]).
- **Timing by hand.** Only `race_types` calls `mask_at`. [Draw][draw] reads `card_going` without its availability
  column (`a593b4c:research/draw_mining.py:200`), safe only for k ≤ 60; [absorption][absorb] gates on
  `card_going_avail_utc`; [debut][debut] gates the owner on `runner_extra_avail_utc`
  (`a593b4c:research/debut_mining.py:706`) ([frame blocks][frame]).
- **Possible leaks to measure.** [Market form][mform]'s history reads the store's final `jockey_code` and
  `actual_wt_kg`, so a race-day change after T-k could leak. The level-1 members soft-max over the final starters
  ([level-1 members][rating]).
- **Two form histories and two stores.** [Market form][mform] and the live path read the jravan `runners` and `races`
  tables; [debut][debut] and [layoff][layoff] read the frame's `runs` block. [JRDB][jrdb] reads `jrdb_pre_race` from
  the store, not the frame's `jrdb_*` blocks; [debut][debut] reads DM/TM from the store's `mining_predictions`, not
  `mining_dm` / `mining_tm`.
- **The market term itself.** `ln_q_proj` comes from #798's day files through `predicted_final.project_board` in
  [market form][mform], and from the frame's `board_t<k>` through `money_flow._projected` elsewhere
  (`research/money_flow.py:361`).
- **Race-level features that a within-race model cannot fit**: [absorption][absorb]'s `late_scratch`,
  `field_8_to_7` and `going_change`; [same-day][sameday]'s favourite features; [draw][draw]'s `field_size`;
  [JRDB][jrdb]'s race pace forecast alone. [Competition][comp]'s `field_mean` is linear in the runner's own rating
  within a race.

### 5. What the data supports but no family builds

- **Pools and boards**: Quinella and bracket money flow ([money flow][mflow]); Wide, exacta and trio boards from
  Team-Nave (2020-09 on) and JRA-VAN's Wide ([cross-pool disagreement][xpool]); cross-pool lead on Team-Nave's
  minute Quinella and bracket boards ([cross-pool lead][xlead]); Place-board velocity and `n_snapshots_10m` from
  `tn_late` ([flag timing][flag]); late confirm on Team-Nave's T-3 and T-2 ([late confirm][lconfirm]); a Place fit
  that uses `place_hi`; a true 60-minute flow window.
- **Form and card**: A/E by surface, class or distance (`ae_table` has `by=`; [market form][mform]); the horse's own
  market-relative form; the announced body weight itself ([absorption][absorb]); wood workouts from 2021
  ([layoff][layoff]); DM/TM on years where stored versions exist ([debut][debut]); JRDB's rest reason (built, never
  mined; [layoff][layoff]); KKA as shrunk rates rather than raw counts ([JRDB][jrdb]); days since the last JRA run
  apart from any run; field size x draw.
- **Same day**: today's going and rail, track speed, pace bias and trainer record ([same-day][sameday]).
- **Level 1**: a new-entity indicator (apprentice jockey, first-crop sire); a debut prior to seed the rating; pre-2010
  history from JRA-VAN; rail and layout from `race_extras` (#911) for speed par cells; field strength x race
  covariates ([level-1 members][rating]). Built but unused: lineage's `relationship_matrix`, the `R_eff`
  comparability (E41, #754), `CarryOverPrior` (#640), interactions v3's `all_blocks`.
- **Frame blocks no feature reads**: `ck_horse` / `ck_jockey` / `ck_trainer`, the exclusions, `race_extra`,
  `race_extra_going`, most of `runner_extra`, the people masters, the notices, the mining blocks, every `jrdb_*`
  block, and the not-yet-built `wx_*`, `track_*`, `pairs_<cp>`, `log_*` and `board_eve` .. `board_t20` ([frame
  blocks][frame]).
- **The stack's refresh**: p refreshed after T-6 ([flag timing][flag]); a trajectory pack that fills on history,
  where `velocity_1` / `_3` are nearly always NaN at T-6 ([rule features][rules]).
- **Not wired, so GBM v2 cannot run**: the price ratios, unexpected move, d_hat and race-type codes are declared but
  NaN in `real_v2_frame` (#1125; [GBM][gbm]). [T-6 v2][t6v2]'s model view never had a fit row.

### 6. The live gap

- **Live features**: only [money flow][mflow] and [market form][mform], through
  `board/ensemble_live.member_inputs_live` (`board/ensemble_live.py:89` `COLUMNS`, `:253-262`). Our logs capture far
  more often than the JRA-VAN history, so the count and trend flow features are distributed differently live.
- **No live member fit**: the harness discards each fold's fit (`research/mining.py:704`), and `ensemble.fit_live` is
  never called with `member_fits` (`a593b4c:research/ensemble.py:963`), so the live stack never scores ([harness][harness],
  [the live side][live]). `ensemble_p` evaluates only the linear mining form; no GBM member is live.
- **The live market term differs from training**: the shadow feed uses the raw board's 1/O
  (`board/shadow_feed.py:639`) and the plans the v0-projected board (`board/plans_live.py:238`), while training used
  the fold nowcast's `ln_q_proj` ([the live side][live]).
- **Nowcasts**: only the v0 drift fit is live (`current.json` "nowcast"); `nowcast_t6_live`, `nowcast_tn_live` and
  `late_inputs_live` are display-only with no caller and no live fit; Team-Nave's `d6` is NaN live; the late panel's
  live labels are always "unknown" ([nowcasts][t6v1]).
- **#438's horse member** is wired to the shadow page but fed nothing: `board/server.py:210` calls `build_shadow`
  without `member_inputs`, and the feed shows no `p_member` without a JRDB workout value, so every DEBUT and MAIDEN
  race shows the "no JRDB" status ([debut members][dmem]).
- **Everything else** (layoff, draw, debut, JRDB, cross-pool, absorption, same-day, every group C feature, the six
  level-1 members, #129's handicap factors, #138's track bias and the other study inputs) has no live implementation.

[harness]: feature-catalogue/form-mining.md#the-mining-harness-researchminingpy-807-808
[layoff]: feature-catalogue/form-mining.md#layoff-and-fitness-japan-mining-layoff-v1-member-layoff_v1-828
[draw]: feature-catalogue/form-mining.md#draw-weight-and-field-size-against-the-late-move-japan-mining-draw-v1-superseded-by-japan-mining-draw-v2-member-draw_v1-830
[debut]: feature-catalogue/form-mining.md#debut-and-maiden-pack-japan-mining-debut-v1-member-debut_v1-827
[jrdb]: feature-catalogue/form-mining.md#jrdb-indices-against-the-crowd-japan-mining-jrdb-v1-and-japan-mining-jrdb-v2-members-jrdb_v1-no-file-and-jrdb_v2-823-1042
[mform]: feature-catalogue/board-mining.md#market-relative-form-japan-mining-market-form-v1-811
[mflow]: feature-catalogue/board-mining.md#money-flow-against-the-stock-japan-mining-money-flow-v1-810
[xpool]: feature-catalogue/board-mining.md#cross-pool-disagreement-japan-mining-cross-pool-v1-821
[absorb]: feature-catalogue/board-mining.md#announcement-absorption-japan-mining-absorption-v1-829-interactions-japan-absorption-interactions-v1-1069
[sameday]: feature-catalogue/board-mining.md#same-day-crowd-state-japan-mining-same-day-v1-824
[rules]: feature-catalogue/late-board.md#rule-and-late-path-inputs-for-gradient-boosting-v2-rule_featurespy-feeds-japan-ensemble-gbm-v2-1025
[gbm]: feature-catalogue/late-board.md#gradient-boosting-all-feature-members-japan-ensemble-gbm-v1-813-japan-ensemble-gbm-v2-1025
[shape]: feature-catalogue/late-board.md#board-shape-japan-board-shape-v1-japan-board-shape-p2-1072
[xlead]: feature-catalogue/late-board.md#cross-pool-lead-japan-cross-pool-lead-v1-1071
[move]: feature-catalogue/late-board.md#move-interaction-japan-move-interaction-v3-japan-move-interaction-p2-v1-v2-on-the-record-1068
[linnov]: feature-catalogue/late-board.md#late-innovation-japan-late-innovation-v1-1070
[lconfirm]: feature-catalogue/late-board.md#late-confirm-japan-late-confirm-v1-1073
[flag]: feature-catalogue/late-board.md#flag-timing-japan-flag-timing-v1-japan-flag-timing-v2-japan-flag-timing-v2-flat2-1134
[rating]: feature-catalogue/level-1-members.md#dynamic-horse-rating-japan-c2-rating-final-win-91
[ability]: feature-catalogue/level-1-members.md#c2-ability-japan-c2-ability-final-win-v2-92
[ix]: feature-catalogue/level-1-members.md#c2-interaction-blocks-japan-c2-interactions-final-win-v2-v3-adds-all_blocks-93-571
[comp]: feature-catalogue/level-1-members.md#competition-terms-japan-c2-competition-final-win-94-terms-531-study-751-export
[lineage]: feature-catalogue/level-1-members.md#lineage-prior-japan-c2-lineage-e37-netkeiba-v3-95-538-752-export
[speed]: feature-catalogue/level-1-members.md#p_speed-finish-speed-member-japan-c3-p-speed-final-win-96-97-305-328-347-753-export
[stack]: feature-catalogue/level-1-members.md#how-level-1-members-reach-the-c4-stack-researchmember_exportspy-1024-modelsstackingpy-modelsmetapy
[c1]: feature-catalogue/nowcasts-and-frame.md#c1-structural-nowcast-japan-c1-nowcast-final-shares-v2-85
[t6v1]: feature-catalogue/nowcasts-and-frame.md#t-6-v1-nowcast-japan-nowcast-t6-v1-1050
[t6v2]: feature-catalogue/nowcasts-and-frame.md#t-6-v2-nowcast-japan-nowcast-t6-v2-1091-six-input-packs
[tn]: feature-catalogue/nowcasts-and-frame.md#team-nave-late-nowcast-japan-nowcast-tn-v2-1135
[lpanel]: feature-catalogue/nowcasts-and-frame.md#late-panel-and-its-late-forecast-japan-late-panel-v1-1092
[frame]: feature-catalogue/nowcasts-and-frame.md#frame-blocks-read-directly-as-features
[live]: feature-catalogue/nowcasts-and-frame.md#the-live-side-boardensemble_livepy-boardsnapshotpy
[dmem]: feature-catalogue/studies-and-handicap.md#debut-and-maiden-members-japan-debut-maiden-members-v2-438
[hcap]: feature-catalogue/studies-and-handicap.md#handicap-factors-and-score-japan-handicap-speed-96-final-win-v2-129-219
[tbias]: feature-catalogue/studies-and-handicap.md#within-day-track-bias-japan-same-day-bias-final-win-138-348
[studyx]: feature-catalogue/studies-and-handicap.md#other-study-inputs-434-435-102-218-474-462-573
