# Feature spec (Japan)

The owner's decisions from the feature grill of 2026-12-05 (epic #1185, ticket #1209), written as the rules every
rebuilt feature follows and one definition per concept. It replaces the per-family definitions catalogued in
`docs/feature-catalogue.md`: where the catalogue lists several versions of one idea ("Across families"), this file
names the one that is built. Model form, selection and staking are decided later with the owner; this file covers
features only. No licensed figure appears here (D21).

## 1. Ground rules

### 1.1 Availability
- One rule for every feature: `board/availability.board_available` (#1141). A board, card field or table row
  counts at decision time d only when its stamp plus the source's calibrated lag is at or before d. No feature
  reads by stamp alone, by `min_to_post` alone or by a label minute.
- Every card field read on race day (going, body weight, scratches, jockey changes) is read with its own
  availability column, never the store's final value.

### 1.2 Missing values: keep the reason, then choose the fill by test
There is no blanket rule. Every feature keeps NaN in the store plus a reason, and the fill is chosen per family by
a preliminary study.

The reasons (each feature declares which can apply):

| Reason | Example | Default before the study |
|---|---|---|
| Structurally undefined | a true debut has no previous run, layoff or weight change | linear: neutral after centring plus `no_prior_start`; trees: NaN plus the flag; valid counts stay 0 |
| History absent or incomplete | NAR transfer, unmatched horse, truncated history | impute plus flag, with history depth; kept apart from a true debut |
| Not published by the source | JRDB did not print the runner; one index missing | `jrdb_printed` and per-item flags; training median plus flag (linear), NaN (trees) |
| Source not yet existing | Team-Nave before 2020-09-26; wood workouts before their start | NaN with the source coverage recorded; zero contribution in linear models; never synthesised |
| Not yet available at d | no eligible board, weight not announced | the earlier eligible board with its age; otherwise NaN plus reason |
| Observed absence of an event | no workout in a fully observed window, no jockey change | the meaningful 0, plus exposure; an unobserved window is not a zero |
| Build or join failure | missing file, malformed field, unmatched key | repaired upstream; otherwise flagged and reported as a coverage defect |

Race-wide flags (a whole race missing a source, weather, era) cancel in a within-race model: they act only through
interactions with runner features (for example `missing_board x ln q`) or by routing races.

**The preliminary study** (wave 1), run from the raw store, never from an already filled frame:
1. A coverage panel per family: missingness by year, checkpoint, class, source and market band; whole-race vs
   partial-field absence; history depth and board age.
2. One decision time first (T-10), a pre-registered set of development quarters spanning the 2014 reform, the
   Team-Nave start and recent years; every runner of each eligible race kept; races and days never split across
   partitions; the 7-day embargo kept.
3. A short menu per family: training-fold mean plus flag, median plus flag, race mean plus flag (training-median
   fallback), the natural neutral plus flag where meaningful, native NaN for the GBM. One family at a time against
   a fixed base, then the assembled policy jointly. A model-based imputer or a segment model only where the cheap
   options leave a material gap.
4. Baselines: market only (`p = q`), a fitted market calibration, market plus the missingness flags, market plus
   the family's values and flags; trained and validated at the same as-of market offset.
5. Every learned transform (imputation, clipping, scaling, category pooling, penalty) is fitted inside each inner
   split; the chosen pipeline is refitted on the outer training data only.
6. Primary metric: mean winner log loss per race (dead heats averaged), paired against the market, with
   meeting-clustered intervals, quarter-by-quarter results, calibration by band and coverage; scored on races with
   and without missing values. No method may gain by dropping races.
7. The menu and the penalty grid are frozen before any scored read (`freeze_family`); every variant is a registry
   record; within uncertainty the simpler treatment wins.

**From wave 3 on** (the owner's decisions of 2026-12-07, #1278; waves 1 and 2, #1215 and #1240, stand as
recorded). The families overlap heavily (the solo gains over the market sum well above the joint's), the
calibration baseline gains on its own, and across all eight wave 1+2 families the fills differed only negligibly.
So:
- A concept declares the training-fold mean plus flag (`Fill.FOLD_MEAN`) from the start.
- The per-family fill menu (step 3) runs only as a check, under #1215's frozen choice rule (step 7). It never
  changes a declared fill: when the rule picks another fill, the report says so and a proposed follow-up goes to
  the owner.
- A family is scored by its marginal gain on top of the assembled policy of the earlier waves plus a free
  coefficient on ln q (b x ln q, the calibration baseline), not against the bare market: base + family against the
  base, paired and meeting-clustered, per quarter and overall, with and without missing values. Then all families
  jointly against the base and against the market (`studies/missing_values_wave3.py`).

**Eligible races** (the owner's decision of 2026-12-07, #1292; `missing_values_run.drop_ineligible`, used by
wave 1, wave 2 and the T-3 study). A runner is a row when it holds a Win share at the decision. A race is dropped
when (a) fewer than two of its runners hold one, none at all included (`under_two_prices`, checked first), or
(b) two or more do and no winner is among them (`winner_unpriced`). (b) depends on the result, so it biases returns
upward (52 of 80,409 races in #1240); it is kept knowingly. Every missing-value study report lists the dropped
races by reason, (a) and (b) separately, with the count per quarter.

### 1.3 Scale
| Quantity | Treatment |
|---|---|
| Win market | q_i = (1/O_i) / sum_j (1/O_j) over the eligible field at d, then ln q. The offset's coefficient is fixed at 1 and never standardised. |
| Shares, gaps, moves | log ratios of the same event's probabilities: ln share, ln(q_a / q_b). Place marginals and implied Win shares are different quantities and are never mixed in one ratio. |
| Signed differences | kept in their units or `asinh` (flows, weight changes, residuals); negative pool increments are investigated, not clipped. |
| Money | log yen (`log1p` where 0 is meaningful) or a share of the pool; race pool size acts only through interactions. |
| Counts | raw when small and bounded; `log1p` or shrunk rates plus exposure when long-tailed. |
| Categorical codes | one-hot or native categorical unless an order is established; JRDB letter and code fields are never read as 1..26. |
| Heavy tails | training-quantile clipping as an alternative for unstable ratios and money; invalid values kept distinguishable from extreme ones. |
| Standardisation | per training fold, in the model step, for linear models; rare binary flags get an explicit penalty convention; the GBM uses the same features unscaled. |

### 1.4 Era
- Features stay era-free. The 2014-06-07 takeout reform enters the model as `era x ln q` (a plain era flag
  cancels within a race), with `era x feature` terms only where a test justifies them.
- Before any large model: a basic conditional logit compares training from 2003 against training from
  2014-06-07, scored on the same later races.

### 1.5 Shared definitions
- **Debut**: the horse's first run in any jurisdiction (JRA-VAN form from 1954, NAR and overseas included). A NAR
  or overseas horse's first JRA run is a separate flag, `first_jra_run`.
- **Shrinkage**: every rate is shrunk toward its population mean with a prior strength chosen by inner
  chronological CV per concept, and carries its exposure (starts in the cell).
- **History**: every history table weights past races by exponential decay, a half-life per concept chosen on
  early folds and then frozen. No hard windows except where a window is the feature (workouts in the last 14 days).
- **Rates and A/E**: connection, pedigree and course tables store both the raw rate (win, top 3) and the A/E
  against the final price (actual over market-expected).

## 2. Concepts

### 2.1 Market (the odds checkpoint grid, #1199; amended 2026-12-06)
**One odds source: what our logger sees.** Owner, 2026-12-06: "We will never be pulling live data from the sources
except our logger. So for odds we need to update to match just the odds we are pulling live, not have multiple
sources of odds." Live odds come only from our logger (the JRA official pages, every pool). History is built to
emulate it:
- **One official-board stream.** JRA-VAN (2003 on: Win, Place, Quinella, Bracket Quinella), Team-Nave (2020-09-26
  on: every pool but Trifecta, minute boards T-15 to T-1) and our own logs are carriers of the same official JRA
  boards, keyed by (race, pool, combination, official stamp). Carrier provenance stays outside the features: no
  source flag. An overlap check (complete boards by race, pool and stamp) proves the carriers agree before they are
  merged; conflicts are investigated, never settled by carrier preference. (Amended by the owner's decision
  2026-12-08, #1325: after investigation, a stamp the carriers price differently takes Team-Nave's board.)
- **Availability = official stamp + the logger's first-seen delay**, a versioned lag model calibrated on our logs
  by official stamp (not by price matching), per pool where the evidence supports it. Logged days use the actual
  fetch times.
- **Selection at a fixed decision time**: at each grid point the latest *coherent pool board* available by that
  time (one stamp per pool, its combinations together; never stitched from older stamps); each pool keeps its own
  stamp and age. On logged days a checkpoint at time t holds, per stamp, the latest capture fetched by
  min(t, d), so it is the same at every decision and newer prices show only in later checkpoints (#1288,
  owner's decision 2026-12-08; in history, differing Team-Nave polls of a stamp give its last poll, #1325).

Checkpoints: `open`, `eve`, `morning` (latest board at or before 09:00 JST), every 5 minutes T-60 to T-5, then T-4
to T-1. **Every checkpoint holds the last known board (as-of) and its age; no feature is NaN because a carrier
was coarse.** A value is missing only when no board at all exists before the checkpoint (or the pool did not exist
yet, `source_not_yet_existing`), and the missing-value study (#1215) sets its fill.

**Two tiers by cadence.**
- *Coarse tier*, trained on 2003 on: levels, ranks, cross-pool gaps and phase moves on the grid points open, eve,
  morning, T-60 .. T-10 (and the as-of value at later points), computed live on the same grid from the logger.
- *Late tier*, the minute-sensitive features (velocity, acceleration, update counts) between T-15 and the decision:
  defined in every era on the boards actually available, with the elapsed minutes between them as a companion
  feature, so pre-2020 rows carry the coarser value (e.g. the T-11 to T-6 boards) rather than NaN; minute detail
  from 2020-09-26 (Team-Nave) and 2023 (JRA-VAN). Windows stay inside T-15, where minute coverage exists.

Per runner, at decision time d, Win and Place:
- **Level**: ln share at every grid point up to d (as-of).
- **Moves**: the ln share change between consecutive grid points; phase moves open to morning, morning to T-60,
  T-60 to T-20, T-20 to T-10, T-10 to T-5, T-5 to d; the late share of the total move (the part of open to d after
  T-20).
- **Velocity and acceleration** (odds only, no money weighting): ln share change per minute between the latest
  distinct boards available, over windows inside T-15 (5 and 10 minutes before d); each window point takes the
  board available by that point's own time (owner, 2026-12-06), all at or before d; acceleration as a second
  difference per minute; the minutes between the boards used and the distinct-update count alongside. With no
  pool money visible live, the direction of money is read from shares: Win versus Place share velocity, and the
  velocity of each cross-pool gap.
- **Cross-pool**: from Place (both ends of its range), Quinella, Bracket Quinella (and Wide, Exacta, Trio from
  2020-09-26, `source_not_yet_existing` before), the implied win strength (Harville-type fit) and
  `ln(implied share / Win share)`; the change of each gap between grid points (which pool leads).
- **No money features.** JRA's pages show pool totals only after sales close, so pool totals, growth, new-money
  shares and money ratios cannot be seen live and are not built for any model (owner, 2026-12-06).

**Parity**, two tests: (1) exact replay of logged days (2026-11-28 on, holdout days excluded) through the history
path and the live builder, comparing selected stamps, prices, ages, values and reasons at T-10 and T-3; (2) the
historical emulation (carriers + lag model) against what the logger actually saw on separate days, reported by pool
and decision (an empirical check, not exact equality).

### 2.2 Horse ability and form
- **Ability**: the external figures as inputs (JRDB's IDM and indices; JRA-VAN mining DM/TM only where a version
  existed by race time) and one in-house speed figure from finish times adjusted for course, distance, going and
  pace, on JRA-VAN form. The other in-house ability versions are retired.
- **History source**: the frame's `runs` block (JRA-VAN, all jurisdictions) with a JRA flag per past run.
- **Recent form**: last 3 to 5 runs' finish, beaten margin (lengths and seconds), field size and price, with
  decayed averages; the speed figure per run, best of the last 3 and its trend; running style (corner positions,
  last-3F rank, a style class) and the race's projected pace from the field's styles; market-relative form (how the
  horse ran against its own price), decayed.
- **Changes since the last run**: class, distance (metres and bands), surface, course and direction; jockey and
  trainer (and to a better or worse one by A/E), apprentice allowance; carried weight, body weight, equipment;
  days since the last run (continuous, spline), runs since a layoff, second and third up.

### 2.3 Connections
- Jockey and trainer decayed rates and A/E, split by surface and distance band, by venue/course, and by situation
  (debut runners, after a layoff, first run after a transfer, class drop; jockey on favourites vs longshots).
- The jockey-trainer pair, shrunk toward the product of their separate rates.
- **Trainer by run number**: the trainer's record by the horse's run index with the trainer (first run, second,
  third), first-up after a layoff and second and third up, so trainers who win first time out are told apart from
  those who build a horse up.
- No same-day features (owner, 2026-12-05).

### 2.4 Fitness
- **Workouts** (JRA-VAN `workouts` block #1197, JRDB CHA): count in the last 14, 28 and 56 days, days since the
  last workout; final-furlong and overall times against a course-and-condition par (hill and wood), best, latest
  and trend; JRDB's training evaluations as their own inputs; the pattern relative to the trainer's usual
  preparation. Coverage separate from observed counts (#1206).
- **Body weight**: only once announced (its availability stamp): the weight, the change from the last run, the
  deviation from the horse's own decayed normal and its spread, `first_weigh_in` for debuts; NaN with a reason
  before the announcement.

### 2.5 Course
- **Draw**: decayed A/E by course cell (venue x surface x distance x layout and rail where known) and draw relative
  to field size, CV-shrunk, with exposure; draw x running style.
- **Going and weather** (#1191's `wx_*`): the announced going (available at d) x the horse's and its sire's going
  record; rain in the last 3 and 24 hours, wind relative to the home straight, temperature, each crossed with runner
  traits; day of year (cyclic) x age and sex. The weather comes from the hourly table (`weather.parquet`, a value
  available 120 minutes after its hour) and the 10-minute table (`weather_10min.parquet`, #1282, from JMA's etrn
  history pages): a 10-minute value counts 20 minutes after its interval ends, the owner's rule of 2026-12-07
  (`ten_minute_lag_min` in `config/jma.yaml`, versioned with the table; `docs/specs/weather.md`).

### 2.6 Pedigree and attributes
- Sire and dam-sire decayed, shrunk rates and A/E by surface, distance band and going, with exposure, the sire line
  when the sire is thin; sire and dam offspring on debut and in their first 3 runs; the dam's produce record;
  breeder record and sale price relative to the sale.
- Age in months, sex, career starts, wins, class reached, log earnings; owner and stable size and record; origin
  (bred in Japan or imported, NAR or overseas history).

### 2.7 JRDB
- Main indices (IDM, jockey, trainer, information and overall indices, pace forecasts, marks) as numbers; letter and
  code fields one-hot; KKA counts as shrunk rates plus exposure; `jrdb_printed` and per-item flags; JOA from
  2003-10-04 (#984).
- Market-relative versions: ln(JRDB base odds / board odds), index rank against price rank within the race.
- Before trusting history: a sample of the year packs compared with the day files fetched in real time since #718.

### 2.8 Race context, debuts, field-relative
- Race facts (field size, class, distance, surface, prize, handicap) are stored once per race and used only crossed
  with runner features (field size x draw, class x form, handicap x carried weight) and to route races in
  evaluation.
- One race model for every race: debut runners get their own features (pedigree precocity, workouts, trainer debut
  record, sale price, JRDB) and `is_debut` interactions, so a mixed maiden field stays one softmax. A separate
  debut-race model is a later tested candidate.
- For the main ability figures and form summaries: within-race rank, gap to the field's best and within-race z.

## 3. The feature store
- One package, `features/`, above the frame (which stays raw): one module per concept, every feature declared in a
  registry with its formula, inputs, availability rule, possible missing reasons, transform, era note and live
  builder.
- Built per decision time into versioned Parquet (year x decision time) with a manifest; models read only the store.
- The same code builds the live row from the live boards (our logs resampled to the grid); a parity test compares
  the live builder with the history builder on logged days.
- Decision times: **T-3** (the placer) and **T-10** (to measure what the late minutes add), and **BET** (owner
  decision 2026-12-07, #1290), the betting-time decision d = post - 66 s (`bet_offset_s` in
  `config/decision.yaml`: the placer submits around post - 1.1 min, 即PAT closes at post - 1), reading the latest
  board available at d under `board_available` and the availability-first selection (#1258): in history usually
  the Team-Nave T-2 board (from 2020-09-26), before that the JRA-VAN T-6/T-5 board carried with its age. The
  store keeps each pool's board age at d and the time since its last distinct update (`<p>_update_gap_s`). T-10
  and T-3 stay.

## 4. Build waves
1. **Wave 1**: the store scaffold; market grid features; JRDB curated (with the year-pack check); form and the
   in-house speed figure; the missing-value study; the pre-2014 training-span test.
2. **Wave 2**: connections (with trainer by run number), workouts, body weight, pedigree.
3. **Wave 3**: course and draw, weather, attributes, field-relative.
