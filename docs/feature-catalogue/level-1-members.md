# The level-1 members (C2 and C3) and how they reach the stack

Part of the [feature catalogue](../feature-catalogue.md). The cross-family section there compares these features with the other parts.

The six families in this part are the "level-1" members of the original C2/C3 plan (epic #73). Each is a model, not a
hand-built feature. Each reads race results and the race card from the store and never reads a price at level 1
(D10). Each is fitted per D9 walk-forward quarter, and each writes a per-runner out-of-fold export under
`$HORSETRACK_DATA_DIR/features/japan/` (race_id, horse_id, race_date, oof_fold and the model's output columns).
`a593b4c:research/member_exports.py` (#1024) turns those exports into stack members `<stem>-t11` and `<stem>-t6`.
For each family this part lists what the model reads and derives, then the member output as one row.

Two facts apply to the whole group:

- **None of these members is in any C4 stack.** `stack_c4_v1`, `stack_c4_v2`, `stack_c4_v3` and the debut/maiden
  segment stack list only the mining, board and GBM members. `export_level1` has never been run (there is no
  `level1-manifest.json` and no level-1 file under `features/japan/members/`). So far the only consumer of these
  members is #98's meld (`a593b4c:studies/meld.py`), which melds rating, ability and the six interaction members.
- **None has a live implementation.** Nothing under `board/` computes them. They are research-only.

All six also share these rules unless a family says otherwise:

- **Era:** none. Level 1 reads results from 2010, so pre-2014 results count, but no price and no era term. The era
  term exists only at the stack (see the closing section).
- **Live:** no.
- **Known when:** before the race. Each reads only earlier races' results, and each quarter's fit uses only that
  fold's training rows (D9, 1-week embargo).
- **Final field:** every member's within-race softmax runs over the race's final, non-scratched starters. A runner
  scratched after the decision time is therefore missing from the field the member saw.

---

## Dynamic horse rating (japan-c2-rating-final-win, #91)

This is a forward-filtered Bradley-Terry rating of every JRA horse. It uses Weng and Lin's online update, the rule
behind OpenSkill. Each horse's ability is a Gaussian that may drift between runs, gets a fixed variance jump after a
long layoff, and is updated pairwise from each finishing order. The rating becomes a within-race win member. The
model is in `models/rating.py`. The run is `studies/rating.py`, which reads the netkeiba JRA store and writes the
export `features/japan/rating-7ec8931213c6.parquet` (public source, no JRDB or JRA-VAN).

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `race_utc` (the rating's clock) | `src/horsetrack/countries/japan/studies/rating.py:167` | store `races.race_date`, `race_no`, `status == run` | midnight JST of race_date plus race_no minutes. This is a stand-in that keeps a day's races in order. It is not a post time. | n/a (ordering key) | a race that is not `run` is dropped | n/a |
| `finish_pos` (as the rating reads it) | `src/horsetrack/countries/japan/studies/rating.py:171` | store `runners.finish_pos`, `is_scratched` | scratched runners are removed. A starter with no placing (中, 失) gets the race's max placing + 1, so non-finishers tie for last. | result | non-finisher ranked tied last | n/a |
| `mu_before` | `src/horsetrack/countries/japan/models/rating.py:130` (update `:145-159`) | the two rows above | Weng-Lin Bradley-Terry full-pair update in race_utc order. Prior N(0, 1) at the first run (`prior_mean` 0, `prior_var` 1, `perf_var` 1). The variance grows by `drift_var_per_day` × days off, plus `spell_var` 0.25 when the layoff is over 90 days (`studies/rating.py:89`). The drift is chosen per fold from {0, 1e-4, 3e-4, 1e-3, 3e-3} (`:90`) by inner-fold winner log loss (`select`, `:192`). | strictly before the race (filtered, never smoothed) | first run: the prior (mu 0), with no debut flag | latent utility |
| `sigma_before` | `src/horsetrack/countries/japan/models/rating.py:138` | as above | sqrt of the pre-race variance | as above | first run: 1 | latent SD |
| `mu_after`, `sigma_after` | `src/horsetrack/countries/japan/models/rating.py:139-140` | as above | the state after the race | after the race: outcome-side, never read by the member | — | — |
| **member `rating` (logp)** | `src/horsetrack/countries/japan/models/rating.py:169-173` | `mu_before`, `sigma_before` | u = (mu_before − the race's mean mu_before) / sqrt(scale² + sigma_before²), then log-softmax within the race. The scale is chosen per fold from {0.5, 0.75, 1, 1.5, 2, 3} (`studies/rating.py:91`). An uncertain horse is pulled toward the field mean. | card-only: the same value at T-11 and T-6 | none (every starter has a state) | centred within the race, divided by the uncertainty |

The export holds every priced starter from 2014-06-07. Rows are out of fold from 2020-Q1 only. Earlier rows have no
`oof_fold` and are dropped by `member_exports`.

| | |
|---|---|
| duplicates | Horse ability is built five other ways. (1) #92's `u` uses this rating as a feature. (2) #93's `ix_base`. (3) #97's speed `theta` is time-based, not order-based. (4) JRDB IDM in `a593b4c:research/jrdb_mining.py`. (5) The frame's `mining_dm`/`mining_tm` (JRA-VAN DM/TM indices). The layoff is coded as a fixed variance jump after 90 days. `a593b4c:research/layoff_mining.py` instead uses days since the last run, and #97 uses per-day drift. |
| evidence | `docs/experiments/rating-japan.md`, "What this rules out". The member is distinct from the market: it correlates well below E38's bound. Its stage-2 weight beside ln q is negative, meaning the market over-weights what it measures. It does not beat D4's calibrated market. The random walk adds nothing: every fold picks the grid's lower edge, drift 0. `docs/experiments/meld-japan.md`: it beats the market-only stage-2 meta only with a negative weight, which corrects calibration and is not an edge. Private: `$HORSETRACK_DATA_DIR/reports/rating-japan-7ec8931213c6.md`; `janitor-review-2026-12-05/what-failed.md` lists it as failed at the final price. |

### Open questions for the owner

1. The drift is 0 on every fold, so the "dynamic" rating is a static rating with a layoff jump. Should we drop the
   drift grid, widen it, or fit `spell_var`, `spell_days` and `perf_var`? All three are fixed constants today.
2. Non-finishers rank tied last here. #92/#93 keep a non-finisher in every choice set but never choose it. Which
   rule should every model use?
3. A horse's first run sits at the prior (mu 0, sigma 1) with no debut indicator. The lineage prior (#95) was
   built to give a debut its starting mean, but it feeds #92, not this rating. Should it seed the rating too?
4. The burn-in starts at 2010-01-05 on the netkeiba store, so a horse that raced before 2010 starts 2010 at the
   prior. `read_results(source="jravan", start=...)` can read the longer JRA-VAN history. Should the rating be
   rebuilt from it? That would make the member licensed (D21).
5. Out-of-fold rows start only at 2020-Q1. If the member is ever stacked under `absent="drop"`, it removes every
   pre-2020 race from the stack's training. Is it worth stacking at all, given the negative weight?

---

## C2 ability (japan-c2-ability-final-win-v2, #92)

This is a discounted top-3 Plackett-Luce model of the finishing order:
u = β · rating + shrunk jockey, trainer and sire effects. Each entity's prior variance is set by empirical Bayes
(MacKay's fixed point). It is fitted per quarter on all earlier rows, and each fold's discounts (1, w2, w3) are
chosen on inner folds. The model is in `models/ability.py` and the run in `studies/ability.py`. The sire comes from
the JRA-VAN pedigree, so every figure is withheld (D21). The export is
`features/japan/ability-japan-12b1eed01095-9a3f58d49fb3.parquet`.

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `rating` (input) | `src/horsetrack/countries/japan/studies/ability.py:503` | #91's member, recomputed over the level-1 starters | #91's logp at the (drift, scale) that #91's rule picks on the fold's inner folds (`select_pairs`, `:538`). Unpenalised coefficient. | before the race | none | log-probability |
| `jockey_key`, `trainer_key` effects | design `src/horsetrack/countries/japan/models/ability.py:209-224` | store `runners.jockey_key`, `trainer_key` | one effect per level, N(0, τ_e²), τ_e by empirical Bayes on the quarter's training rows (`_empirical_bayes`, `:432`) | fitted before the test quarter (refitted quarterly) | missing or unseen id: effect 0, and its prior variance added to `se_u` (`:277`) | utility scale, shrunk toward 0 |
| `sire_id` effect | `src/horsetrack/countries/japan/studies/ability.py:333-338`, merge `:357` | JRA-VAN `horse_pedigree.sire_id` (static) | as for jockey and trainer | static | as above | as above |
| discounts (w2, w3) | `src/horsetrack/countries/japan/models/ability.py:69`; `studies/ability.py:556` | — | chosen per fold from w2, w3 ∈ {0, .25, .5, .75, 1}, w3 ≤ w2, by inner-fold winner log loss | — | — | hyperparameter |
| `u` | `src/horsetrack/countries/japan/models/ability.py:269` | above | X·β + Σ γ_e[level] | before the race | — | utility |
| `se_u` | `src/horsetrack/countries/japan/models/ability.py:273-281` | Laplace covariance | sqrt(d′Σd) | — | unseen level adds τ_e² | SD of u |
| **member `p_ability`** | `src/horsetrack/countries/japan/models/ability.py:285`; export `studies/ability.py:1095` | `u` | softmax of u within the race's starters | card-only | — | probability (stem: ln, then renormalised) |
| `ln_jockey_rate`, `ln_trainer_rate`, `ln_sire_rate` (E34 comparator, not exported) | `src/horsetrack/countries/japan/studies/ability.py:414-416` | store runners + sire | ln[(wins + 20·p0) / (runs + 20)] over the race days in [day − 365, day − 1]. p0 is the field's win rate in that window (`handicap/factors.py:87-88`). | strictly before race day | unknown key: p0 (so ln p0, not 0). A window with no runs at all: 0. | log rate |
| `prior_starts_jockey/_trainer/_sire` | `src/horsetrack/countries/japan/studies/ability.py:417` | as above | starts on every earlier race day since 2010 | strictly before race day | unknown key: 0 | count. Used only to flag E34's "thin" races (< 30 starts). |

| | |
|---|---|
| duplicates | Jockey and trainer effects are also built as: `research/market_form.py`'s A/E against q_final (30, 90, 365 days, shrunk); #129's connection rates (`handicap/factors.py`, the same formula as the E34 comparator); `a593b4c:research/same_day_mining.py`'s jockey wins today. The sire effect is also built as: #95's `g_sire` (netkeiba names, by surface × band); `a593b4c:research/debut_mining.py`'s sire, dam and damsire debut A/E; `a593b4c:research/draw_mining.py`'s sire-line going bias. `ix_base` (#93) is this model without the sire. |
| evidence | Withheld (D21): `$HORSETRACK_DATA_DIR/reports/ability-japan-12b1eed01095-9a3f58d49fb3.md` (v2) and the private registry. `janitor-review-2026-12-05/what-failed.md` lists ability as "no verdict recorded in the repo". |

### Open questions for the owner

1. The JRA-VAN sire makes every ability figure withheld, while #95 uses netkeiba sire names for the same idea.
   Should ability switch to the netkeiba sire so that it, and competition built on it, become public?
2. An unseen jockey, trainer or sire is treated as average (effect 0). Apprentices and first-crop sires are not
   average. Should we add a "new entity" indicator, or a prior mean by entity type?
3. The horse enters only through the rating feature. There is no horse effect and no horse-by-condition term
   (#93 adds those). Is "rating + connections" the intended level-1 shape?
4. Entity effects are refitted once a quarter, so a jockey's form moves only quarterly. Should a time-decayed
   effect, like market_form's windows, replace this?
5. `se_u` is exported but only the meld's E41 precision weighting reads it. The stack ignores it. Keep it?
6. The E34 rate features code an unknown entity as ln p0 but an empty window as 0. Harmless for E34, but it would
   matter if they were reused.

---

## C2 interaction blocks (japan-c2-interactions-final-win-v2; v3 adds all_blocks, #93, #571)

These are #92's model without the sire (the "base"), plus one block of interaction terms per member. Each block is
fitted with the same discounted Plackett-Luce likelihood and the same empirical-Bayes prior variances. The model is
in `a593b4c:models/interactions.py` and the run in `a593b4c:studies/interactions.py`. The source is the netkeiba JRA store only,
so the figures are public. The export is `features/japan/interactions-japan-2dde55836222-28bea4f0bfa3.parquet` (v2).

The base is `AbilityModel(k=3)` with fixed discounts (1, 0.5, 0.25) (`a593b4c:studies/interactions.py:166`), feature
`rating` (#91 at the fold's pair) and entities `jockey_key`, `trainer_key` (`:170`). The members' blocks are at
`a593b4c:studies/interactions.py:176-195`.

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `race_utc` (post time) | `a593b4c:src/horsetrack/countries/japan/studies/interactions.py:458-468` | store `races.post_time_local`, `race_date`, `race_no` | post time in JST converted to UTC. Without a post time: race_no minutes after midnight. | n/a | fallback stand-in | n/a |
| `debut` / `debut_flag` | `a593b4c:src/horsetrack/countries/japan/studies/interactions.py:486-488` | the level-1 frame (JRA starters from 2010) | 1 / "debut" on the horse's first start in the frame, else 0 / None | at the race | none. The flag is "no cell" off a debut. | indicator |
| `transfer` | `a593b4c:src/horsetrack/countries/japan/studies/interactions.py:489-492`; rule `a593b4c:models/interactions.py:247-286` | `trainer_key` per run | on from the run where a new trainer has had the horse for 2 consecutive runs (`STABLE_RUNS`, `:167`), and on every later run with that trainer. A one-off spell never turns it on. | at the race (card trainer) | missing trainer: off, and no change | indicator |
| structured aptitude covariates [1, z, z², dirt] | `a593b4c:src/horsetrack/countries/japan/models/interactions.py:333-336`, z standardised in `_structured_term` `:349-365` | `races.distance_m`, `surface` | per horse a_h + b_h·z + c_h·z² + e_h·1{dirt}, with z = (d − mean) / sd over the training rows. Each coefficient has its own N(0, τ_k²). | card | missing distance: z = 0 (the mean distance) | standardised distance |
| low-rank U_r·W_c terms | `a593b4c:src/horsetrack/countries/japan/models/interactions.py:368-378` | (trainer, venue) and (horse, venue) | rank one. W is centred and scaled to unit RMS over the training columns. U ~ N(0, τ²). | card | unseen column: 0 | unit-RMS contrast |
| variance-component cells | `a593b4c:src/horsetrack/countries/japan/models/interactions.py` (`VARIANCE_COMPONENT`) | (horse, jockey), (trainer, venue), (trainer, debut_flag) | one N(0, τ²) effect per cell seen in training | quarterly fit | missing key: no cell (0) | utility |
| `n_prior` (cell size) | `a593b4c:src/horsetrack/countries/japan/models/interactions.py:197-217` | the cells above | runs of the cell with a strictly earlier race_utc | strictly before | missing key: 0 | count. Descriptive only (the cell-size table). |
| **members `u_base`, `u_horse_x_jockey`, `u_trainer_x_track`, `u_horse_aptitude`, `u_trainer_debut`, `u_transfer_step`** (v3: `u_all_blocks`) | `a593b4c:src/horsetrack/countries/japan/studies/interactions.py:1714` | the fits above | u of each member. The stems `ix_<block>_v1` take log-softmax within the race. | card-only | — | utility |

| | |
|---|---|
| duplicates | `trainer_debut` overlaps `a593b4c:research/debut_mining.py`'s trainer debut A/E. `transfer` overlaps `research/market_form.py`'s "first run for a new trainer" (different rule: first run versus a stable change of 2+ runs). `horse_aptitude` overlaps JRDB KKA's records by condition and the frame's `ck_horse` career counts. Here distance is a continuous quadratic, but #95 and #438 use the b4 bands. The `debut` flag uses the same rule as #95's `debut` segment but differs from `debut_mining`'s debut (first run in any jurisdiction, from the frame's `runs` block). |
| evidence | `docs/experiments/interactions-japan.md`, "What this rules out". Horse × jockey, the declared negative control, is ruled out above a small spread. Trainer × track has a small standalone gain and is priced. trainer_debut, horse_aptitude and transfer_step each gain standalone. At the final price no block member adds, with tight upper bounds. The base adds to the market-only meta only with a negative weight. `docs/experiments/meld-japan.md`: the six members are near copies of one another. The v3 `all_blocks` member is pre-registered but not run (`what-failed.md`: "pending"). |

### Open questions for the owner

1. The `debut` flag means first JRA start since 2010. A horse coming from NAR or abroad is a "debut", and a horse
   active before 2010 is a "debut" on its first 2010 run. Should it use the frame's `runs` block, as `debut_mining`
   does?
2. The six members are near copies at the final price. Should we keep only `ix_base` and `all_blocks` as stack
   stems?
3. Horse × jockey is the negative control by design (booking endogeneity). It still becomes a stem through `IX`.
   Should it ever be a stack member?
4. Distance aptitude is a global quadratic in standardised metres. Should it use b4 bands, to match lineage and
   debut?
5. v3 (`all_blocks`) has never been run, and `member_exports.LEVEL1` would not export it (`IX` lacks it). Run it?
6. `STABLE_RUNS = 2` and the fixed discounts (1, 0.5, 0.25) are untuned constants. Keep them?

---

## Competition terms (japan-c2-competition-final-win, #94 terms, #531 study, #751 export)

These add field-strength terms to #92's pooled ability model: the mean and max rating of the other runners, and
field mean × own rating. Each variant is the ability model with its terms as extra features. The model is in
`a593b4c:models/competition.py` and the run in `a593b4c:studies/competition.py`. They are built on #92's base, so they inherit the
JRA-VAN sire and are withheld (D21). **No export exists on disk**: the run predates #751's export code, and there is
no `competition-japan-*.parquet` under `features/japan/`.

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `field_mean` | `a593b4c:src/horsetrack/countries/japan/models/competition.py:88` | #91's `mu_before` at the fold's drift (`a593b4c:studies/competition.py:426`) | the mean of mu_before over the race's other runners | before the race (final starters) | model: NaN for a lone runner. The study fills it with 0 (`a593b4c:studies/competition.py:426`). | raw rating units |
| `field_max` | `a593b4c:src/horsetrack/countries/japan/models/competition.py:90-95` | as above | the max over the others (the second best for the top runner) | as above | as above | raw |
| `field_x_rating` | `a593b4c:src/horsetrack/countries/japan/models/competition.py:104` | as above | field_mean × own mu_before | as above | 0 where field_mean is undefined | raw product |
| `race_comparability` (R_eff) | `a593b4c:src/horsetrack/countries/japan/models/competition.py:186-199`; graph `:153-173` | starters of races in the 365 days before the fold's first day (`a593b4c:studies/competition.py:104`) | mean effective resistance over the race's runner pairs, on the graph of horses who met (weight 1/(n−1) per pair) | strictly before the fold (00:00 JST) | +inf if a pair is unconnected; NaN for one runner | resistance. A diagnostic only (REFF buckets). Not a model input. |
| **members `u_field_mean`, `u_field_max`, `u_field_x_rating`, `u_field_all`** (+ `se_u_*`) | `a593b4c:src/horsetrack/countries/japan/studies/competition.py:451-465` | #92's model + terms | u per variant. The stem `competition_v1` is `u_field_all`, log-softmaxed. | card-only | — | utility |

| | |
|---|---|
| duplicates | `a593b4c:research/board_shape.py` (favourite share, entropy, top-two gap) is the market's version of field strength. The rating member already centres mu on the race mean. Within a race, field_mean_i = (Σmu − mu_i)/(n − 1), a linear function of the runner's own rating (see question 1). |
| evidence | Withheld (D21): `$HORSETRACK_DATA_DIR/reports/competition-japan-476eebce5491-9a3f58d49fb3.md`. `docs/experiments/competition-japan.md` states no direction. `what-failed.md`: "no verdict recorded in the repo". |

### Open questions for the owner

1. In a within-race (conditional-logit) model, race constants cancel. `field_mean` is then perfectly collinear
   with the runner's own rating, and `field_x_rating` is a quadratic in it. Only `field_max` (top runner versus
   the rest) adds anything new. Should we rebuild the terms as interactions with race-level covariates (field size,
   class), or drop them?
2. The model docstring says field_mean and field_max are NaN for a lone runner, but the study fills them with 0. Is
   0 (the rating's prior mean) intended?
3. R_eff was built for E41's precision weighting (#754), which was never run. Keep it or retire it?
4. A rerun is needed to produce the export. Should the base be the netkeiba-sire ability, so the figures are public?

---

## Lineage prior (japan-c2-lineage-e37-netkeiba-v3, #95, #538, #752 export)

This is a sire × surface × distance-band prior on the ability utility scale: g(sire, cell) + damsire_weight ×
g(damsire, cell), fitted by top-3 Plackett-Luce on progeny runs before each quarter. It is fed to #92's model as an
unpenalised feature for horses with fewer than 30 prior starts. The model is in `a593b4c:models/lineage.py` and the run in
`a593b4c:studies/lineage.py`. It uses the netkeiba pedigree, by normalised names, and refuses JRDB UKC columns, so its
figures are public. The export is `features/japan/lineage-japan-f5c6a8bf139f-130112341e22.parquet`.

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `surface`, `dist_band` | `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:519-528` | store `races.surface`, `distance_m` | turf or dirt, else None. Band b4: ≤1400, ≤1800, ≤2200 m, longer (`studies/debut_members.distance_band`, `:136`). | card | jump: None | label |
| `race_utc` (lineage clock) | `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:529` | race_date | 12:00 JST on the race day | n/a | — | n/a |
| pedigree keys | `netkeiba_pedigree`, `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:331` | netkeiba `horse_pedigree.sire_name_norm`, `dam_name_norm`, `dam_sire_name_norm` | names used as ids | static | blank name: None | — |
| `g_sire`, cell deviations d[s, c] | `LineagePrior.fit`, `a593b4c:src/horsetrack/countries/japan/models/lineage.py:240-277` | progeny runs strictly before the quarter's start | u = g(sire, cell) + w·g(damsire, cell), with g = g_sire + d. τ_sire by empirical Bayes; τ_cell fixed at 0.1 or 0.3 (`a593b4c:studies/lineage.py:133`). A fit needs at least 50 sires (`:122`). | before the quarter (up to a quarter stale) | stallion with no progeny run: 0. Cell without a parameter: g_sire (`a593b4c:models/lineage.py:313-316`). | utility |
| `n_runs`, `n_horses` per sire cell | `a593b4c:src/horsetrack/countries/japan/models/lineage.py:197` | as above | progeny runs and distinct progeny before t | strictly before | — | count. Descriptive. |
| `relationship_matrix` (Wright's A) | `a593b4c:src/horsetrack/countries/japan/models/lineage.py:123` | pedigree | tabular additive relationship over ancestors | static | unknown parent counts 0 | built, not used by the prior |
| **feature `lineage`** | `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:286-295`; `prior_mean` `a593b4c:models/lineage.py:318-327` | the above | the prior mean at the horse's (surface, band), with no trainer term, for a horse with fewer than 30 prior starts in the frame (`prior_starts`, `:268`). Otherwise 0. Rows before the first quarter: 0. Variants: τ_cell ∈ {0.1, 0.3} × damsire_weight ∈ {0, 0.25} (`:133-134`). | before the quarter | 30+ starts and unknown sire both give 0, with no indicator. Jump rows get g_sire. | utility, unpenalised coefficient |
| `debut`, `first_surface`, `first_distance` | `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:209-225` | the horse's earlier runs in the frame | no earlier run / none on this surface / none in this band | strictly before | missing surface or band: never "first" | flags (scoring segments) |
| **members `u_ability_netkeiba`, `u_lineage_t<τ>_d<w>`** (+ `se_u_*`) | `a593b4c:src/horsetrack/countries/japan/studies/lineage.py:762-771` | #92's model (netkeiba sire) + `lineage` | u per variant | card-only | — | utility |

| | |
|---|---|
| duplicates | The sire effect is also #92's `sire_id` effect (JRA-VAN id, all runs, no cell). Others: `a593b4c:research/debut_mining.py`'s sire, dam and damsire debut A/E by surface and distance band; `a593b4c:research/draw_mining.py`'s sire-line going bias; JRDB `jrdb_horse_pedigree` (UKC). The b4 bands are shared with #438 and consistent; #93 uses continuous distance. |
| evidence | `docs/experiments/lineage-japan.md`, "What this rules out". Standalone, the null is ruled out for every variant and segment; the gain is largest on debuts and at τ_cell 0.3 with the damsire at ¼. At the final price a gain is ruled out, and the pooled stage-2 weight is negative. This matches 08's expectation that the market prices pedigree. |

### Open questions for the owner

1. `a593b4c:research/member_exports.py` still marks lineage "not landed" (`NOT_LANDED`, `LEVEL1["lineage_v1"]` with no column), but
   the export exists. Which variant should `lineage_v1` be?
2. The prior is refitted once a quarter, so a sire's newest crops reach it up to three months late. Refit monthly?
3. A horse with 30+ starts and a horse with an unknown sire both get 0. Should there be an indicator?
4. Jump runs fall back to the sire's overall effect (g_sire). Exclude jump runs, as #97 does?
5. `prior_starts` counts JRA runs in the frame from 2010 only, so it is left-censored and misses NAR runs. Use the
   frame's `runs` block?
6. Pedigree ids are normalised names. Have name collisions been checked against JRA-VAN ids?

---

## p_speed: finish-speed member (japan-c3-p-speed-final-win, #96, #97, #305, #328, #347, #753 export)

The race-level model (#96) predicts each race's top-3 finish time as par(cell) + day variant. Same-day results
published before t move the variant. The horse-level model (#97) adds a per-horse random-walk speed θ, a style ×
pace term and a weight term. The result is an expected time `mu_s` per runner, turned into a win probability by
Plackett-Luce or Henery. The models are in `models/speed.py`, `a593b4c:models/speed_runs.py`, `a593b4c:models/speed_horse.py` and
`a593b4c:models/speed_prior.py`; the runs are `studies/speed_run.py` (#305), `a593b4c:studies/speed_prior_run.py` (#328) and `a593b4c:studies/p_speed.py` (#347,
#753). The source is the netkeiba JRA store, so the figures are public. Jump races are excluded. **No export exists
on disk**: the run predates #753's export code, and there is no `p-speed-japan-*.parquet` under `features/japan/`.

| feature | where | source | formula | known when | missing | scaling |
|---|---|---|---|---|---|---|
| `top3_time_s` (race target) | `src/horsetrack/countries/japan/studies/speed_run.py:173` | store `runners.finish_pos`, `finish_time_s` | the mean over 1st, 2nd, and the 3rd-placed runners as one slot at their mean, using timed runners only | result (post + 30 min) | race with no timed placed runner: dropped | seconds |
| par keys `track, surface, distance, layout, rail, class_level` | `src/horsetrack/countries/japan/studies/speed_run.py:134-141` | `races.venue, surface, distance_m, course_config, rail_setting, race_class` | categorical cell | card | null: "unknown" (rail is unknown on every race, layout on most, per `speed-japan.md`) | category |
| `result_available_utc` | `a593b4c:src/horsetrack/countries/japan/models/speed_runs.py:149`; lag `studies/speed_run.py:116` | post time | post_utc + 30 min (an owner rule; its truth is an assumption in the ledger) | — | no post time: race dropped | — |
| `par(cell)` | `src/horsetrack/countries/japan/models/speed.py:382` (fit `:242`) | training races | ML par per cell under a Student-t error (5 df, `a593b4c:studies/p_speed.py:115`) | fitted on the fold's training races | unseen cell: race not predicted (counted) | seconds |
| day variant v(day, track, surface) | `src/horsetrack/countries/japan/models/speed.py:401-410` | that day's group results | posterior mean from residuals of races published strictly before t; prior N(0, τ²) | at t: same-day results published before t | nothing published: the prior | seconds |
| `expected_top3_time` | `src/horsetrack/countries/japan/models/speed.py:439-445` | the two rows above | par + variant mean + γ·pace_r | at t | — | seconds |
| `style` | `a593b4c:src/horsetrack/countries/japan/models/speed_runs.py:234` (`_styles`, `:196`) | `runners.running_positions`, `field_size` | #129's first-corner rule: the most frequent style over the newest 5 starts with a first-corner position, ties to the more forward style | starts published strictly before t | none: null (no style slope) | category |
| `early_pos_mean3` | `a593b4c:src/horsetrack/countries/japan/models/speed_runs.py:235` (`_early`, `:209`; per start `:165`) | as above | the mean over the newest 3 starts of (first-corner position − 1)/(field size − 1) | as above | none: NaN | 0-1 |
| `weight_kg` | `a593b4c:src/horsetrack/countries/japan/models/speed_runs.py:150` | `runners.actual_wt_kg` | weight carried | card | missing: race not predicted (counted) | kg, centred at the fit runs' mean (`a593b4c:models/speed_horse.py:382`) |
| `pace_r` | `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py:167-178` | `early_pos_mean3` of the card | the race's mean non-null early_pos_mean3 less the fit runs' mean (`:381`) | at t | no value in the race: 0 (no pace term) | centred |
| θ_i(t) | Kalman filter in `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py` (`_forward`, `:240`); drift `:659` | the horse's timed runs vs their baselines | random walk: variance + drift × days (drift ∈ {0, 0.004} s²/day, `a593b4c:studies/p_speed.py:102`), prior N(m0, s0²) | runs published strictly before t | no run: the population prior | seconds |
| `mu_s` | `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py:661-667` | the rows above | E[top3] + m0 + θ̃ + (b[style] − γ)·pace_r + w·(weight − w_ref) | at t | — | seconds |
| `sd_s` | `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py:673` | the rows above | sqrt(Var θ + k(σ² + V_card)) | at t | — | seconds |
| `p_speed` | `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py:752-775`; scale `a593b4c:studies/p_speed.py:386`, fitted on earlier folds up to train_end (`:405`) | `mu_s` | PL: softmax(−(mu − min)/scale), with scale = 1 / the conditional-logit coefficient. Henery: P(fastest) for normal times. | at t | — | probability |
| **member `logp_<method>:drift=<d>:t_df=none`** | `a593b4c:src/horsetrack/countries/japan/studies/p_speed.py:632`, `:646` | `p_speed` | ln p_speed per normal grid point. The stem `p_speed_v1` uses `logp_pl:drift=0.004:t_df=none`. | **predicted at the off** (`DECISION_MIN = 0`, `:116`) | — | log-probability |
| carry-over variant prior (`CarryOverPrior`) | `a593b4c:src/horsetrack/countries/japan/models/speed_prior.py:62` | earlier days, or the same day's other surface | previous_day (half-life decay) / other_surface (weight) / both | before t | — | not used by p_speed's export |
| `same_day_bias` | `a593b4c:src/horsetrack/countries/japan/models/speed_horse.py:778` | the day's published results | draw-third and style mean of (nf − pos)/(nf − 1) − 0.5, unshrunk | before t | none: 0 | not used by the member. E32 (`a593b4c:studies/same_day_bias.py`) uses `handicap/track_bias` instead. |

| | |
|---|---|
| duplicates | Same-day track state is also built as: `a593b4c:research/same_day_mining.py` (draw and style bias, market calibration by style); `a593b4c:handicap/track_bias.py` (#138, E32); `speed_horse.same_day_bias`. Style and early position are #129's code, reused (the same formula). `a593b4c:research/draw_mining.py`'s running-style bias and JRDB's pace forecast are other versions. Weight is also `research/market_form.py`'s weight against the race standard and `draw_mining`'s weight against the field. θ overlaps #91's rating (results), JRDB IDM, and the frame's `mining_dm`/`mining_tm` (JRA-VAN time indices). See also the handicap speed study (#219). |
| evidence | `docs/experiments/speed-japan.md`: the race-level same-day variant clearly improves the top-3 time forecast. Its "Carry-over" section: the previous-day prior helps on a day's first races, and the other-surface prior alone hurts. `docs/experiments/p-speed-japan.md`, "What this rules out": at the final price a gain is ruled out above a small bound (normal error); standalone it is far behind the market; the pooled weight is negative. The Student-t points are underpowered (#651, pending). `docs/ledger.md` row E39 (#347). |

### Open questions for the owner

1. p_speed is predicted at the off. `member_exports` copies it to `-t11` and `-t6`, so those copies can read
   same-day results published between T-11/T-6 and the off: a small look-ahead. Rebuild it at the decision time
   before stacking?
2. The carry-over prior works at the race level but is not in the member (#640). Add it?
3. Rail is always unknown and layout mostly unknown. Fill them from JRA-VAN `race_extras` (#911), which makes the
   member licensed, or drop them as par keys?
4. Draw is carried on the card but has no term, and `same_day_bias` is unused. Drop them, or add a draw term?
5. Which grid point is the member: PL or Henery, drift 0 or 0.004? `member_exports` picked PL at 0.004 with no
   recorded reason.
6. The 30-minute result rule is still an assumption. Logged result times exist from 2026-11-21. Should those days
   check it?

---

## How level-1 members reach the C4 stack (`a593b4c:research/member_exports.py` #1024, `models/stacking.py`, `models/meta.py`)

These are features of the stack, not new raw features.

**Export to members** (`a593b4c:research/member_exports.py`):

- `LEVEL1` maps stem → (export, column, transform) (`a593b4c:src/horsetrack/countries/japan/research/member_exports.py:58-68`):
  - `rating_v1` ← `logp`
  - `ability_v1` ← ln `p_ability`
  - `ix_<block>_v1` ← `u_<block>`
  - `competition_v1` ← `u_field_all`
  - `lineage_v1` ← none ("not landed", which is stale)
  - `p_speed_v1` ← `logp_pl:drift=0.004:t_df=none`
- Each value is log-softmaxed within the race, with p = exp(logp) (`:136`, using `research/mining.py:689`).
  Ability's p is logged first (`:89-94`).
- Each row is copied to both checkpoints, `<stem>-t11` and `<stem>-t6` (`:52`, `:139`). The member is treated as
  card-only.
- `member_fold` is the row's `oof_fold`. `member_train_end` is that quarter's train_end, recomputed by
  `quarter_folds` (`:75-86`): D9's quarters over the exports' days with min_train 1. It is not read from the study
  that made the export.
- Drops, counted in the manifest (`:108-127`): no `oof_fold`; an unknown fold; in-sample (train_end on or after the
  race day); and **every row of a race where any row has a non-finite value**.
- Holdout days are removed by `split_off` (`:198`).
- On disk today: no manifest and no level-1 member file. The competition and p_speed exports are absent, and the
  lineage export is present but unread.

**Join** (`models/stacking.py:92-150`):

- One `logp` column per member `<stem>-t<k>`.
- `absent="drop"` keeps a race only if every runner has every member.
- `absent="zero"` (`:123-126`, #1026): a member that covers no runner of a race gives every runner logp 0. That is
  a race constant, which the within-race softmax ignores, and its provenance row is labelled `ABSENT`. A member
  that covers only part of a race still drops the race.
- The provenance checks (`:246-306`) refuse any member prediction trained on or after the row's race day, or
  trained after the scoring fold's train_end. A fold also needs D9's 5 seasons of joined training rows
  (`studies/meta.py:115`).

**Meta-model** (`models/meta.py`):

- Two forms: stage2, u = Σ α_k·m_k + β·ln q; offset, u = ln q + Σ α_k(z)·m_k (`:6-7`, design `:98-110`).
- q is normalised within the race (`:162`). The ridge applies to member terms only, never to the market (`:164`).
  An optional (ln q)² term is available.
- Segment interactions add m_k × z_j terms.
- The C4 ensemble uses the offset form with `era_pre_reform` as its only segment column, and only when the
  training rows hold both eras (`a593b4c:research/ensemble.py:524-533`). It fits at `ln_q_final` and predicts at
  `ln_q_proj`.

**Which members the stacks take:**

- `ensemble.V2_GROUPS` (`a593b4c:src/horsetrack/countries/japan/research/ensemble.py:154-168`): board_flow, board_crosspool,
  board_absorption, draw, form_ae, debut, layoff, jrdb_v1, same_day and the eight gbm v1 variants.
- `stack_v3.V3_GROUPS` (`a593b4c:research/stack_v3.py:75`): v2's set with jrdb_v2 in place of jrdb_v1.
- The debut/maiden segment (`a593b4c:research/ensemble.py:179-191`): v2's set plus comparables_v1.
- **No level-1 stem appears in any of them.**

| stack feature | where | formula | missing | scaling | era |
|---|---|---|---|---|---|
| member logp `<stem>-t<k>` | `src/horsetrack/countries/japan/models/stacking.py:120-126` | log-softmax of the member within the race | drop the race, or logp 0 under "zero" (no indicator column) | none. The ridge penalises each member on its own logp spread. | α_k × `era_pre_reform` when both eras are in training |
| `ln_q_final` (fit) / `ln_q_proj` (predict) | `src/horsetrack/countries/japan/models/meta.py:162` | ln of q normalised within the race | — | log | — |
| `ln_q_final^2` | `src/horsetrack/countries/japan/models/meta.py:69` | optional quadratic bend | — | — | — |

### Open questions for the owner

1. The public reports of rating, interactions, lineage and p_speed rule out a gain at the final price (ability's and competition's results are withheld), and none of the six is stacked. Should we run
   `export_level1` and add them to a stack family (as a test of whether the offset stack uses them differently),
   or retire them as a group?
2. Out-of-fold coverage starts at different dates: rating from 2020-Q1, ability, interactions and lineage from
   2015-Q1, p_speed from 2019-Q4. Under "drop" the join shortens training to the latest start. Under "zero" one
   shared α is fitted over covered and uncovered races with no coverage flag. Which rule?
3. The members' logp are not standardised before the ridge, so a flat member (rating) and a peaked one (ix) are
   shrunk differently at the same ridge. Standardise per fold?
4. `member_train_end` is recomputed rather than taken from the source study's folds. Should we check that they
   agree, or carry the study's own train_end in each export?
5. Is the copy to both checkpoints right for every stem? It is right for the card-only members, but not for p_speed
   (see p_speed, question 1).
6. A member missing one runner (for example a late addition) drops the whole race, even under "zero". Is that the
   intended rule?
