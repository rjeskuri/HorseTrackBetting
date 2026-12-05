# Feature store

Code: `src/horsetrack/countries/japan/features/` (#1211, epic #1185). The rules every feature follows
are the feature spec's, [docs/feature-spec.md](../feature-spec.md): 1.1 (availability), 1.2 (missing
values and their reasons), 1.5 (shared definitions such as the debut) and 3 (the store). The store
sits above the master frame ([frame.md](frame.md)), which stays raw: a concept reads frame blocks or
store tables, and models read only the store. Its values derive from JRA-VAN and JRDB (D21), so
every file lives under the data dir and never in the repository.

## The registry

`registry.py` declares every feature before it is built.

- `Feature(name, concept, formula, inputs, availability, reasons, transform, era_note)` is one
  declaration:
  - `name`: lower_snake_case, never a frame key (`race_id`, `horse_id`), the store's `race_date`
    or a name ending in `__reason`;
  - `formula`: the definition in words;
  - `inputs`: the frame blocks (`frame:<block>`) or store tables (`store:<source>/<table>`) read;
  - `availability`: the rule in words, `board/availability.board_available` for a board (spec 1.1)
    and the block's rule otherwise (the frame's `rules.py`);
  - `reasons`: the `Reason`s that can apply, a non-empty set;
  - `transform`, `era_note`: the transform applied (or `none`) and the era caveat.

  A feature without an availability rule or a reason set, or with any blank field, raises
  ValueError when it is built, so it can never be registered.
- `Concept(name, features, history, live)` is one concept module's entry: its features,
  `history(year, decision, spine)` (the history builder: the year's spine rows in, holdout days
  already dropped, and one row per spine row out) and `live(inputs, decision)` (the live builder, or
  None when the concept has none). A concept owns its features: a feature whose `concept` names
  another concept, a concept without features and a feature name repeated within a concept are
  refused.
- `Registry.register(concept)` refuses a concept or feature name already registered (ValueError,
  and nothing of the concept is registered); `concept(name)` and `feature(name)` raise KeyError for
  an unknown name; `concepts()` lists the names. `default_registry()` holds every concept built.

### Reasons (spec 1.2)

A `<feature>__reason` column and the manifest hold a `Reason`'s `.value`.

| `Reason` | `.value` | Spec 1.2 row |
|---|---|---|
| `STRUCTURALLY_UNDEFINED` | `structurally_undefined` | Structurally undefined (a true debut has no previous run) |
| `HISTORY_ABSENT` | `history_absent` | History absent or incomplete (NAR transfer, unmatched horse, truncated history) |
| `NOT_PUBLISHED` | `not_published` | Not published by the source |
| `SOURCE_NOT_YET_EXISTING` | `source_not_yet_existing` | Source not yet existing |
| `NOT_YET_AVAILABLE` | `not_yet_available` | Not yet available at d |
| `OBSERVED_ABSENCE` | `observed_absence` | Observed absence of an event |
| `BUILD_FAILURE` | `build_failure` | Build or join failure |

The store keeps the missing value and its reason; the fill is chosen per family by the spec's
preliminary study, never in the store.

## Decision times

`store.DECISIONS` is `("T-3", "T-10")` (spec 3): T-3 for the placer, T-10 to measure what the late
minutes add. A row's decision time is its spine `post_utc` minus 3 or 10 minutes
(`store.decision_utc`, NaT without a post time). Any other decision is a ValueError.

## The build

`store.build_concept(concept, decision, year, *, registry=None)` (None: `default_registry()`), or
`horsetrack japan features build --concept <c> --decision T-3|T-10 [--year YYYY ...]` (no `--year`:
every year with a frame spine file; a bad decision or an unknown concept exits 2 before anything is
read or written):

1. The store dir, `$HORSETRACK_DATA_DIR/features/japan/store` (`store_dir()`), is resolved and
   refused inside the repository (`paths.DataDirInsideRepo`, as `frame_dir()`) before anything is
   read or written.
2. The frame spine of `year` (`runners/spine/<YYYY>.parquet`) is read with its holdout days dropped
   in the scan and handed to the concept's history builder.
3. The output is checked: exactly the keys and, per declared feature, its value column and its
   `<feature>__reason` column; exactly the spine's rows; a reason on every missing value and on no
   present value; every reason one the feature declares. Anything else is a ValueError and nothing
   is written for that year.
4. `<store dir>/<concept>/<decision>/<YYYY>.parquet` is written (zstd, through a tmp file and
   `os.replace`, so the same inputs write the same bytes): `race_id`, `horse_id`, `race_date` (the
   spine's rows in its order; `race_date` lets a reader drop holdout days without the frame), then
   per feature its values (missing kept as null, never filled) and its reason column.
5. `<store dir>/<concept>/<decision>/manifest.json` gets the year's entry, keyed by the year as a
   string, every earlier year kept: `code_version` (`frame.build.code_version()`), `file`, `sha256`
   (the file's), `rows`, `reasons` (feature -> declared reason -> rows) and `inputs` (each file read,
   by its data-dir-relative path, with its build id: for a frame file the `sha256` its build record
   `_build/<block>-<YYYY>.json` gives, else the file's own). It holds no wall time.

## The read API

`read.read_features(concept, decision, *, years=None, columns=None, registry=None)` is how models
read features: the store's rows of a registered concept (`years` None: every built year) with
`race_id`, `horse_id` and, per feature asked (`columns`, None: all of the concept's), its value and
its `__reason` column. It reads only the store's files, never the frame or a raw table, and drops
every holdout day in the scan. A name that is not a registered concept (a frame block, a store
table, a stray folder in the store), a feature of another concept and a bad decision are refused
(KeyError or ValueError).

## Holdout days

The holdout rule is looked up at call time (`core.eval.holdout.development_filter`, which asks
`is_holdout_day` for every day), at every read:

- the build drops the spine's holdout days, so a holdout day's rows are never handed to a builder
  nor written;
- a builder that reads another block drops its holdout days in the scan too (`debut` drops a holdout
  day's runs, JRA or form, so they are never a prior run of a later row);
- the read API drops holdout days by `race_date` again, so a day held after the build is never
  returned;
- the parity harness refuses a holdout day.

## The parity harness

`parity.parity(concept, day, inputs, *, decision, registry=None)` runs the concept's live builder
`live(inputs, decision)` on a logged day's inputs (for a board concept, our logs resampled to the
grid) and compares it with the history store's rows of `day` (the built file of its year and
decision). The report's `status` is `parity` when the same rows hold the same value and reason for
every feature (a missing value equal to a missing value), `mismatch` otherwise (a row on one side
only included), and `no_live_builder` when the concept has none. `mismatches` maps each feature to
the `(race_id, horse_id)` where its value or reason differs; `only_live` and `only_history` name the
rows on one side only.

## The reference concept: `debut` (spec 1.5)

`debut.py` declares and builds `is_debut` and `first_jra_run` from the frame's long block `runs`
(JRA-VAN: JRA, NAR and overseas runs from 1954).

- A run is a `runs` row that is not scratched (`is_scratched`, as `research/debut_mining.py`).
  It is prior once known: its `avail_utc` (00:00 JST of the day after its race_date) at or before
  the decision time, so a run on the same day never is. A row without a post time is decided at
  00:00 JST of its race day, which selects the same runs, since a run becomes known on a day
  boundary.
- `is_debut` = 1 when the horse has no prior run in any jurisdiction, else 0.
- `first_jra_run` = 1 when the horse has a prior NAR or overseas run but no prior JRA run, else 0.
  A true debut is 0 (the #1211 ruling: the spec defines it as a NAR or overseas horse's first JRA
  run, a flag separate from `is_debut`, so the two are disjoint).
- A runner under JV-Data's unset horse_id (all zeros, which the runs block drops) has neither value:
  NaN with `history_absent`.
- The history and live builders are one function. The history builder hands it the year's spine;
  the live builder takes `{"card": <the day's runners in the spine's columns>}` and reads the runs
  known at the decision time from the frame. Both read the runs files up to the rows' last year,
  column-scoped and narrowed to the rows' horses in the scan.

## The JRDB concept: `jrdb` (spec 2.7, #1213)

`jrdb.py` builds JRDB's curated features from the frame blocks `jrdb_kyi`, `jrdb_cyb` and
`jrdb_kka` and the built `board_<cp>` blocks (#1199's grid and the legacy t11, t6), column-scoped.
JOA is its own concept (below); CHA (wave 2) and TYB (a label) are checked by the year-pack check
only.

- An item counts only where `jrdb_<fam>_avail_utc` is at or before the decision time. Reasons, first
  match: a field the year-pack check excluded `build_failure`; a race day before `COVERAGE[<fam>]`
  `source_not_yet_existing`; not printed `not_published`; printed after the decision
  `not_yet_available`; a blank item `not_published`.
- `INDICES` (numbers) and `CODES` (native categorical strings, 1.0 read as "1", never a number: spec
  1.3) are two explicit, disjoint lists; each feature takes its frame column's name. KYI's seven
  marks (`MARKS`, `jrdb_kyi_mark_*`) are in `INDICES`: numbers per spec 2.7, the mark code read as
  printed (a lower code a stronger mark), with no categorical copy.
- `KKA_GROUPS`: `jrdb_kka_<g>_starts` and the win and top-3 rates (k + M p) / (n + M), M = 10
  pseudo-starts, p the group's pooled rate over the KKA rows of earlier race days (shrunk by 100
  pseudo-starts toward 1/14 and 3/14), so no later day changes an earlier row.
- `jrdb_printed` (1 printed and available, 0 not printed), `jrdb_base_odds_log_ratio` (ln of KYI's
  base odds over the win odds of the board row with the latest avail at or before the decision),
  `jrdb_idm_rank_gap` and `jrdb_total_index_rank_gap` (index rank minus price rank in the race).
- No live builder yet: the frame holds no race-day JRDB rows.

## The JRDB JOA concept: `jrdb_joa` (spec 2.7, #1225)

`jrdb_joa.py` builds JOA's features from the frame block `jrdb_joa` and the built `board_<cp>`
blocks, column-scoped, with `jrdb`'s helpers: the same availability rule (`jrdb_joa_avail_utc`),
reasons, excluded-field list (it refuses to build without it) and code strings. Coverage starts on
`FIRST_DAY`, 2003-10-04 (#984).

- `INDICES` (numbers): the CID scores, `jrdb_joa_ls_index` and both BB marks with their rates. A
  printed 0 is a value; no order of the mark codes is assumed.
- `CODES` (native categorical strings): `jrdb_joa_ls_eval`, `jrdb_joa_em`; a blank stays missing.
- `jrdb_joa_printed`, `jrdb_joa_base_odds_log_ratio` (JOA's base win odds against the board, as for
  `jrdb`), `jrdb_joa_ls_index_rank_gap` and `jrdb_joa_cid_rank_gap` (index rank, higher value first,
  minus price rank in the race).
- The raw base odds, base place odds and horse name are not features.
- No live builder yet.

**The year-pack check** (`jrdb/yearpack.py`, `check()`): per family (KYI, CYB, KKA, TYB, CHA, JOA),
each race day held both as a year-pack member and as a day file fetched before 00:00 JST of the race
day is parsed from both archives and compared field by field on (race_key, horse_no); holdout days
are never opened, `raw/jrdb` only read. It writes a private report (`reports/jrdb/
yearpack_check.json`) and the excluded-field list (`jrdb/yearpack_excluded_fields.json`), both
through `write_report`. `jrdb` and `jrdb_joa` refuse to build without the list. On 2026-12-05 the
overlap is zero (packs to 2025, day files from 2026), so nothing is verified and nothing excluded.
JOA has no year pack (it comes by carrier, `docs/specs/jrdb-fetch.md`), so the check has no pack
member of it to compare.

## The in-house speed figure (spec 2.2, #1214)

`speed_figure.py`: `figures(runs, *, spec=SPEC)` gives one row per row of the frame's long block
`runs` (JRA-VAN form: JRA, NAR and overseas), in input order: `horse_id`, `race_id`, `race_date`,
`figure`, `figure_avail_utc` (the run's own `avail_utc`) and `figure_reason`. The method is the
plain-JSON `SPEC`, frozen under the registry family `japan-speed-figure-v1` (`FAMILY`) by the
validation before any scored read; a changed method is a new family.

- **Figure**: the run's adjusted par minus its `finish_time_s / (distance_m / 1000)`, in seconds
  per 1000 m; higher is faster, and two runners of a race differ by exactly their time difference
  per km.
- **Par**: one observation per race, its winning time per km (the `finish_pos` 1 runner; a race
  whose winner is not in the block, as most overseas fields, adds nothing). The fit for race day D
  is one weighted least squares over the races of days before D only, each weighted
  `0.5 ** ((D - d) / 365)` (no hard window): an intercept per cell (jurisdiction, venue, surface,
  distance_m), an additive offset per going key (jurisdiction, surface, going; `GOOD` the
  baseline), and one pace slope on the winner's early fraction (winning time minus the winner's
  last 3F, per km) centred on its cell's decayed mean. The offsets and the slope carry a ridge of 1
  effective race toward 0. A race without a winner's last 3F (every NAR run) has no pace term. The
  cell intercepts are eliminated per cell, so the fit keeps per-cell decayed sums and moves one race
  day at a time: the whole history is scored in one pass, and a day's figures are the same whatever
  days follow.
- **No figure** (NaN, never filled), with the reason form carries: scratched or jump
  (`structurally_undefined`); no time, a time outside 50 to 90 s/km, an unknown going, venue,
  surface or distance (`not_published`); a cell whose decayed weight is below 10 effective races on
  the run's day (`history_absent`).
- **Availability**: a run's figure uses races of earlier days and its own race's winner, all
  published by the run's `avail_utc` (00:00 JST of the next day).
- **Validation** (`speed_figure_validation.run_validation(*, ticket, years, decision="T-10",
  report_path, registry=None)`): freezes `SPEC`, then per JRA race of `years` (development days)
  the Spearman correlation of the runners' `figure_best3` (form at `decision`) with their finish
  order, better positive; a race with fewer than two runners with both is skipped. Mean with a
  normal 95% interval clustered by race day, overall and per year; one registry record; the report
  through `write_report(..., sources=("jravan",))`. The results are JRA-VAN-derived: private only
  (D21). The run of #1214 is described in
  [docs/experiments/speed-figure-japan.md](../experiments/speed-figure-japan.md).

## The form concept: `form` (spec 2.2, #1214)

`form.py` builds horse ability and recent form, the changes since the last run, and JRA-VAN's
mining DM/TM, every value a float64.

- **Past runs**: the non-scratched `runs` rows of the horse, any jurisdiction, each counted once
  its `avail_utc` (00:00 JST of the day after its race_date) is at or before the decision time, so no
  run of the race day counts and form is the same at T-3 and T-10 (only DM and TM can differ).
  Holdout days' runs are dropped in the scan. "Last k" counts them newest first. The speed figures
  are computed once per process over every runs file and kept while the files, the holdout days and
  `SPEC` are unchanged; each year's build records only the runs files up to its year (by
  walk-forward, later files change no value it reads).
- **Reasons** (spec 1.2): an unset horse_id has every history feature `history_absent`, a true
  debut `structurally_undefined` (as is a k-th last run the horse does not have); a JRA-only
  feature is `history_absent` for a horse without a known JRA run; an item a run lacks
  `not_published`; a card or runner_extra value whose stamp is after the decision time
  `not_yet_available`.
- **Constants**: `HALF_LIFE_DAYS` 180 (every decayed average weighs a run 0.5 ** (days before the
  race / 180)); `LAYOFF_DAYS` 90; `CLASS_LEVELS` DEBUT = MAIDEN 0, C1 1, C2 2, C3 3, L = OP 4, G3 5,
  G2 6, G1 7; `STYLE_CUTS` (0.15, 0.4, 0.7); `SMILE_BOUNDS` (1300, 1899, 2100, 2700) m;
  `HANDEDNESS` (JRA venues and the active NAR venues; Niigata's 1000 m straight is its own
  direction).
- **DM and TM in the history build**: the frame's mining rows carry their record's creation stamp
  (rule C of #406, no fallback), and in the backfilled history that stamp is after the post, so
  the history build has DM and TM `not_yet_available` at both decision times (2026-12-05 build).
  They take values only where a row was created before the decision, as on days logged live.

| Feature | Definition | Missing |
|---|---|---|
| `last{k}_finish_pct` (k 1..5) | (finish_pos - 1) / (field_size - 1) of the k-th last run | no finish `not_published`; a field of one `structurally_undefined` |
| `last{k}_margin_lengths` | beaten lengths (`lbw_lengths`) | `not_published` |
| `last{k}_margin_s` | finish time minus the race's winning time | either missing `not_published` |
| `last{k}_field_size` | starters | `not_published` |
| `last{k}_ln_odds` | ln of the final JRA win odds | NAR or overseas run, no odds `not_published` |
| `last{k}_figure` | the run's speed figure | the figure's reason |
| `last{k}_is_jra` | 1 JRA, 0 NAR or overseas | - |
| `form_finish_pct_decayed`, `form_margin_s_decayed` | decayed mean over every known run with the item | none with it `not_published` |
| `form_figure_decayed` | decayed mean of the figures | none `history_absent` |
| `figure_best3` | best figure of the last 3 runs with one | none `history_absent` |
| `figure_trend` | least-squares slope of the last 5 figures over run order (oldest 0) | fewer than two `history_absent` |
| `style_early_pct` | mean first-call position (pos - 1) / (field_size - 1) over the last 5 runs with corners | none `not_published` |
| `style_class` | `style_early_pct` cut at `STYLE_CUTS`: 0 front, 1 prominent, 2 midfield, 3 rear | as `style_early_pct` |
| `style_last3f_rank_pct` | mean within-race last-3F rank (rank - 1) / (n - 1) over the last 5 runs with one (JRA) | no JRA run `history_absent`, else `not_published` |
| `form_vs_market_decayed` | decayed mean over JRA runs of (win_fav_rank - finish_pos) / (field_size - 1) | no JRA run `history_absent`, else `not_published` |
| `days_since_last_run` | days since the last known run (spline basis in the model step) | - |
| `runs_since_layoff`, `second_up`, `third_up` | runs since the last gap of 90+ days (all runs without one); flags for 1 and 2 | - |
| `class_change` | card class level minus the last run's | a class off the ladder (every NAR run) `not_published` |
| `distance_change_m`, `distance_band_change` | card distance minus the last run's; 1 when the SMILE band differs | `not_published` / `not_yet_available` |
| `surface_change`, `venue_change`, `direction_change` | 1 when the card's surface, the spine's venue, the course's direction differ from the last run's | an unknown direction `not_published` |
| `jockey_change`, `trainer_change` | 1 when the card's code differs from the last run's (plain flags) | `not_published` / `not_yet_available` |
| `carried_weight_change_kg` | card `actual_wt_kg` minus the last run's (any jurisdiction) | `not_published` / `not_yet_available` |
| `apprentice_change`, `blinkers_change` | 1 when runner_extra's code differs from the last JRA run's | no JRA run `history_absent`; no row `not_published` |
| `race_projected_pace` | share of front runners (`style_class` 0) among the race's runners with a style | all true debuts `structurally_undefined`, else none styled `history_absent` |
| `mining_dm_value`, `mining_dm_rank`, `mining_tm_value`, `mining_tm_rank` | JRA-VAN DM / TM where the row was created by the decision time | created later `not_yet_available`; no row `not_published` |

The Missing column adds to the reasons every history feature has (an unset horse_id
`history_absent`, a true debut `structurally_undefined`); `-` means those only. The mining features
are not history features and carry only their own two reasons. Each feature's full text, inputs,
availability and era note are its `Feature` declaration in `form.py`.

Rulings of #1214: the jockey and trainer changes are plain flags (the change to a better or worse
one by A/E waits for wave 2's connections concept, spec 2.3); body weight and its change belong to
the fitness concept (spec 2.4); `race_projected_pace` divides by the runners with a style only;
`runs_since_layoff` counts every prior run when the horse never had a layoff; a NAR run's class is
unknown; the carried-weight change is against the last run of any jurisdiction, the equipment
changes against the last JRA run; days since the last run is stored raw, its spline basis built in
the model step.

## The market concept: `market` (spec 2.1, #1212)

`market.py` builds the market features on the odds checkpoint grid (`frame.checkpoints.GRID`), 248
features, every value a float64. Inputs: `board_<cp>` (JRA-VAN Win, Place and pool totals) at every
grid point, `tn_late_<cp>` (Team-Nave Win and Place, t15 to t1, from 2020), `pairs/pairs_board`
(JRA-VAN Quinella and Bracket Quinella, read a month at a time), the card's `bracket` and the
store table `teamnave_odds/<KIND>` (WIDE, UMATAN, SANFUKU, a race day at a time, out at stamp +
Team-Nave's lag). Odds are read as stored (`board_<cp>`'s float32 widened, never rounded).

- **Times**: d = post - 3 or 10 min; a grid point's time is post - k min (t<k>), 00:00 JST (eve),
  09:00 JST (morning) or its board's own stamp (open). Points after d, and every feature that needs
  one, are `not_yet_available`; "d" in a name is the last point up to d (t3 at T-3, t10 at T-10).
- **The board used at a point**: the freshest race stamp among both sources' boards at the points
  up to it that are out by d; a stamp tie goes to JRA-VAN; Place comes from Win's board. Money
  resolves among JRA-VAN boards only (Team-Nave has no totals). Quinella and Bracket Quinella take
  the freshest `pairs_board` board the same way; Wide, Exacta and Trio the latest priced Team-Nave
  snapshot stamped by a Team-Nave grid point up to the point and out by d.
- **Reasons**: no board `not_yet_available`; a runner the board does not price (scratched or
  unpriced) or a null pool total `not_published`; a zero denominator, too few distinct stamps, no
  new money, a field too small to rank `structurally_undefined`; a Team-Nave pool before
  2020-09-26 (by race date) `source_not_yet_existing`.
- **The Harville fit** (`_fit`): the maximum-likelihood strengths of a pool's normalised implied
  probabilities (Fisher scoring, no shrinkage), exact when the pool is priced by Harville. Place
  ranks the first 3 for 8+ priced runners, the first 2 for 5 to 7, none for 4 or fewer. A bracket
  identifies only its horses' total, so the fit moves one strength per bracket and splits it among
  its horses as their Win shares split it. A fit that runs to the boundary (a strength reaching 1,
  as when a Place favourite's normalised implied share reaches 1/k) or does not converge is
  `structurally_undefined`.

| Feature | Definition |
|---|---|
| `{win,place}_ln_share_<cp>` | ln q on the board used, q = (1/O) / sum (1/O) over the priced, unscratched runners (Place: `place_lo`) |
| `{win,place}_move_<a>_<b>` | level(b) - level(a), consecutive points; 0 when one board holds both |
| `{win,place}_phase_<a>_<b>` | the same over open-morning, morning-t60, t60-t20, t20-t10, t10-t5, t5-d |
| `{win,place}_late_share` | (level(d) - level(t20)) / (level(d) - level(open)) |
| `{win,place}_velocity_<W>m`, `_accel_<W>m` | per minute on the distinct stamps used at the points in [d - W, d], W 5, 10, 20: newest minus oldest; 2 (v2 - v1) / (s3 - s1) on the newest three |
| `{win,place}_updates_<W>m`, `_board_age_s` | the distinct stamps counted; d minus the stamp used at d (s) |
| `tn_source_<cp>` | 1 when the board used at cp (t15, t10, t5..t1) is Team-Nave's |
| `xp_<pool>_ln_implied_d`, `_gap_t15`, `_gap_d`, `_gap_change` | pools place_lo, place_hi, quinella, bracket, wide, exacta, trio: ln of the fitted strength at d; ln(implied / Win share) at t15 and d; gap_d - gap_t15 |
| `money_<pool>_log1p_<cp>` | log1p of the race's win, place, quinella, bracket pool (yen) |
| `money_<pool>_growth_<a>_<b>` | its difference over the six phases, negative increments kept |
| `win_new_money_ratio_<a>_<b>` | ((q_b W_b - q_a W_a) / (W_b - W_a)) / q_a, (t60, t20) and (t20, d), q and W on one JRA-VAN board |
| `money_<pool>_win_ln_ratio_d` | ln(pool / Win pool) at d, place, quinella, bracket |

The live builder (`live({"card": <spine rows plus "bracket">, "logs": <our logs>}, decision)`)
resamples our logs to the grid with the frame's own rule (`DayCheckpoints`), a row out at the first
fetch of its stamp and its odds widened from float32 as `board_<cp>` stores them, and runs the
history's function; it has no Team-Nave input, so a day whose history holds Team-Nave boards or
snapshots differs there. `coverage_report(decision, path=, years=)` writes the present and missing
counts per year and feature through `write_report` (a private report). Each feature's full text,
inputs, availability and era note are its `Feature` declaration.

Rulings of #1212 (beyond those its tests pin): Quinella and Bracket Quinella stay JRA-VAN only
(Team-Nave's UMAFUKU and WAKU have no grid block and no parity check yet); Place ranks two places
for 5 to 7 priced runners and none for 4 or fewer; a scratched or unpriced runner and a null pool
total are `not_published`; Wide uses its low end.

## Adding a concept

1. Write `countries/japan/features/<concept>.py`: each `Feature` declared in full, a history
   builder returning exactly the keys, the values and the reason columns for the spine rows it is
   handed, and a live builder (or None), each reading its inputs column-scoped with holdout days
   dropped in the scan (`store.development_days`) and recording any frame file it reads with
   `frame.spec.add_input`, so the manifest names its build id.
2. Register it in `registry.default_registry()`.
3. Build it for both decision times (`horsetrack japan features build`), check `parity` on logged
   days, and index the module in [golden.md](../golden.md).
