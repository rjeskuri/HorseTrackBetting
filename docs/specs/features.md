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

`store.DECISIONS` is `("T-3", "T-10", "BET")` (spec 3): T-3 for the placer, T-10 to measure what
the late minutes add, and BET (#1290, owner 2026-12-07), the betting-time decision: the placer
submits around post - 1.1 min and 即PAT closes at post - 1. A row's decision time is its spine
`post_utc` minus 3 minutes, 10 minutes or, at BET, `bet_offset_s` of
`countries/japan/config/decision.yaml` (66 s) (`store.decision_offset`, `store.decision_utc`, NaT
without a post time). Any other decision is a ValueError. `registry.DECISIONS` holds the same set
(a `fill_by_decision` may name BET; `fill_at("BET")` falls back to `fill`). Every concept builds its
own store at BET; a decision-identical family (no race-day field) holds there what it holds at T-3.

## The build

`store.build_concept(concept, decision, year, *, registry=None)` (None: `default_registry()`), or
`horsetrack japan features build --concept <c> --decision T-3|T-10|BET [--year YYYY ...]` (no `--year`:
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

`market.py` builds the market features on the odds checkpoint grid (`frame.checkpoints.GRID`), 200
features, every value a float64, from one stream of official boards keyed by (race, pool, stamp).
Its carriers: the grid blocks `board_<cp>` (JRA-VAN Win and Place) and `pairs/pairs_board`
(Quinella, Bracket Quinella), the store table `teamnave_odds/<KIND>` (TAN, FUKU, WIDE, UMATAN,
SANFUKU, a race day at a time) and our compacted logs `processed/jra/odds_timeseries/<day>`; plus
the card's `bracket` and the logger lag model `reports/logger-board-lag.json`. Odds are never
rounded; every price is compared and used at float32 precision. No feature reads a pool total.

- **Times**: d = post - 3 or 10 min, or post - 66 s at BET (#1290); a grid point's time is post - k
  min (t<k>), 00:00 JST of the race date (eve), 09:00 JST (morning), or the pool's first board
  (open), each point holding the board out by its own time. Points after d, and every feature that
  needs one, are `not_yet_available` (at BET: t1). "d" in a feature is the board out by the instant
  d itself: t3 at T-3, t10 at T-10; at BET usually the Team-Nave T-3 board (from 2020-09-26; #1300's late lag puts T-2 out after d), before
  that JRA-VAN's last pre-close board (about T-6) with its age.
- **Availability**: a carried board is out at its stamp + its pool's lag in the logger lag model
  for the time-to-post band of its stamp (#1300: pre_t20, t20_t6, t6_t2, t2_close; a pool without
  bands, or an old-format file, one lag for every band; no other lag file is read); a logged board (stamp: the page clock to the minute) at its first
  fetch. A stamp without fetch times is settled Team-Nave first (#1325, owner's decision
  2026-12-08): where both carriers hold it, Team-Nave's board stands, taken whole (no price filled
  in from JRA-VAN); Team-Nave's board is its highest-`seq` poll that prices anything; JRA-VAN's
  stands only where Team-Nave holds no board of the stamp. A stamp is quarantined, and the latest
  older board stands in, only where that Team-Nave poll prices a combination two ways, or where
  Team-Nave holds no board and JRA-VAN's registrations price a combination differently. Example:
  the Win stamp T-4 is registered by JRA-VAN at 2.5, 3.5, 5.0 and polled by Team-Nave at 2.2, 3.6,
  5.0 and then 2.8, 2.9, 4.4; the board is 2.8, 2.9, 4.4. A race whose log rows
  carry fetch times is built from its logs alone, in history and live alike; other races from the
  carriers. A logged race's captures of one stamp are never quarantined against each other
  (#1288, owner's decision 2026-12-08): a board used at an instant u (a grid point, the instant d,
  a window's board at s or at its out time, a cross-pool pairing instant) holds the stamp's latest
  capture fetched by min(u, d) (`fetched_utc`, else `snapshot_utc`; by fetch time, never file
  order), whatever rows the builder is handed, so a capture fetched after d changes nothing at d
  and a checkpoint is the same at every decision. Only one capture pricing a combination two ways
  quarantines its stamp. Example: the t10 Win board, stamped T-11, is first fetched at T-10:15 and
  re-fetched at T-9:30 at other prices; t10 holds the T-10:15 capture at the T-10 and T-3
  decisions alike, and the re-fetch shows only at the points after T-9:30 where that stamp is
  still the latest out. A board stamped T-10 but first fetched at T-8:15 is never t10.
- **The board at a point**: each pool's latest-stamped board out by the point's own time, taken
  whole; a runner it lacks is `not_published`.
- **Velocity on distinct boards**: windows W of 5 and 10 min, s = max(d - W, T-15); the boards used
  are the pool's distinct boards that are its as-of board at some instant of [s, d] (a logged
  stamp counts once, at its latest capture by s for the oldest, by d for the newest, at its first
  fetch between; #1288). Fewer than 2
  (3 for accel) is `structurally_undefined`, none out by d `not_yet_available`.
- **Reasons**: no board `not_yet_available`; a runner the board does not price (scratched or
  unpriced) `not_published`; a zero denominator, too few boards, a field too small to rank,
  Bracket Quinella in a race of 8 or fewer runners `structurally_undefined`; Wide, Exacta and Trio
  before 2020-09-26 (by race date) `source_not_yet_existing`. #1291: the late tier (the moves from
  t5, t4, t3 and t2, `<p>_phase_t5_d`, `win_move_t5_t3`, `win_rank_change_t5_d`, the windows'
  velocity, acceleration, updates and elapsed, `xp_<pool>_gap_change_t5`) is
  `source_not_yet_existing` before 2020-09-26 (by race date) at every decision, ahead of every
  other reason; the board age and update gap stay defined.
- **The Harville fit** (`_fit`): the maximum-likelihood strengths of a pool's normalised implied
  probabilities (Fisher scoring, no shrinkage), exact when the pool is priced by Harville. Place
  ranks the first 3 for 8+ priced runners, the first 2 for 5 to 7, none for 4 or fewer. A bracket
  identifies only its horses' total, so the fit moves one strength per bracket and splits it among
  its horses as their Win shares split it. A fit that runs to the boundary (a strength reaching 1,
  as when a Place favourite's normalised implied share reaches 1/k) or does not converge is
  `structurally_undefined`.

| Feature | Definition |
|---|---|
| `{win,place}_ln_share_<cp>` | ln q on the board at cp, q = (1/O) / sum (1/O) over the priced, unscratched runners (Place: `place_lo`) |
| `{win,place}_rank_<cp>` | 1 + the number of runners with a strictly larger share at cp |
| `{win,place}_move_<a>_<b>` | level(b) - level(a), consecutive points; 0 when one board holds both |
| `{win,place}_phase_<a>_<b>` | the same over open-morning, morning-t60, t60-t20, t20-t10, t10-t5, t5-d |
| `{win,place}_late_share` | (level(d) - level(t20)) / (level(d) - level(open)) |
| `win_move_t5_t3`, `win_rank_change_t5_d` | #1291: level(t3) - level(t5); the Win rank on the board out by the instant d minus `win_rank_t5` (positive: drifting) |
| `{win,place}_velocity_<W>m`, `_elapsed_<W>m` | (level on the newest update - level on the oldest) / the minutes between their stamps; those minutes. #1291: the window uses the pool's distinct updates only (a board repeating the prices of the board before it by stamp is carried, not observed inactivity; a carried board out by s stands for the update it repeats) |
| `{win,place}_accel_<W>m`, `_updates_<W>m` | 2 (v2 - v1) / (s3 - s1) on the newest three updates; the number of updates used |
| `{win,place}_board_age_s` | d minus the stamp of the board at d (s) |
| `{win,place}_update_gap_s` | #1290: d minus the stamp of the pool's last distinct update out by d (s): the newest board out by d whose prices differ from the pool's board before it by stamp (the first board is an update); a re-stamped board with unchanged prices keeps the age small and the gap growing |
| `xp_<pool>_ln_implied_d`, `_gap_d`, `_gap_t15`, `_gap_change` | pools place_lo, place_hi, quinella, bracket, wide, exacta, trio: ln of the fitted strength at d; ln(implied / Win share) at d and t15, every pool alike (Team-Nave's table holds Wide, Exacta and Trio boards from the day before; none out by t15 `not_yet_available`); gap_d - gap_t15 |
| `xp_<pool>_gap_change_t5` | #1291: gap_d - the gap at t5 (the pool's board and the Win board each out by t5); a point after d `not_yet_available` |
| `xp_<pool>_gap_velocity_<W>m`, `_gap_elapsed_<W>m` | the gap on the newest and oldest pool boards of the window (every board, carried ones included), each against the Win board as-of at its instant (s for the board out by s, else its out time), over the minutes between the two pool boards' stamps; those minutes |

The live builder (`live({"card": <spine rows plus "bracket">, "logs": <our logs>}, decision)`) runs
the history's per-day function on the day's logs, so a logged race replays exactly.
`coverage_report(decision, path=, years=)` writes the present and missing counts per year and
feature, and `emulation_report(days, path=)` the carriers' board at d against the logs' per pool
and decision (same, conflict, older, newer, carrier_missing, logged_missing), both through
`write_report` (private reports; a holdout day is refused). Each feature's full text, inputs,
availability and era note are its `Feature` declaration.

Rulings of #1212 (beyond those its tests pin): Place ranks two places for 5 to 7 priced runners and
none for 4 or fewer; a scratched or unpriced runner is `not_published`; Wide uses its low end; a
pool board whose instant has no Win board out yet is not used for the gap velocity.

## The connections concept: `connections` (spec 2.3, #1236)

`connections.py` builds the jockey's and the trainer's records, decayed and shrunk with their
exposure, the jockey-trainer pair and the trainer by the horse's run number, every value a float64.

- **Rides**: the JRA rows of `runs`, not scratched, each counted once its `avail_utc` (00:00 JST of
  the day after its race_date) is at or before the decision time, so no ride of the race day counts
  and a value is the same at T-3 and T-10 unless the card is stamped between them. Holdout days'
  runs are dropped in the scan. NAR and overseas rows carry other bodies' codes for the people, part
  of their fields and no price: they count only as the horse's history (`SPEC["jurisdictions"]`).
  won = `finish_pos` 1, top3 = `finish_pos` <= 3, q = (1/O) / sum (1/O) over the race's starters
  with a final win price (spec 1.3); a JRA race without prices adds to the rates, not the A/E.
- **Decay and shrinkage**: a ride weighs w = 0.5 ** (days before the race / 730). A cell has
  `<cell>_starts` = sum w and, with k = 100 and its population's decayed means p (win), p3 (top 3),
  p' (win over priced rides) and qbar (mean q), pooled over every known ride of its kind (all
  people, the same weights): win = (sum w won + k p) / (starts + k), top3 alike with p3, ae =
  (sum' w won + k p') / (sum' w q + k qbar) over the priced rides. The pair is shrunk toward the
  product of the separate rates on the odds scale, logit(m) = logit(jockey_win) +
  logit(trainer_win) - logit(p) (top 3 alike), its A/E toward jockey_ae x trainer_ae / (p' / qbar).
- **The race's people**: the card's `jockey_code` and `trainer_code`, only where `has_card` is 1 and
  `card_avail_utc` is at or before the decision time; never the race's own `runs` row (its final
  codes). The people masters are not read (static current values).
- **Reasons** (spec 1.2): a card stamped after the decision time makes every feature of the runner
  `not_yet_available`; no card, or no code for a person, `not_published` for that person's
  features and the pair's, starts included (likewise a split whose card surface, distance or
  spine venue is missing); a known person without a ride in a cell has starts 0.0 and its rates
  `history_absent`; the run and campaign cells are `history_absent` for an unset horse_id, the
  campaign cell `structurally_undefined` for a true debut.
- **Constants**: `SPEC`, frozen as `japan-connections-v1` (hash
  `5834c5a66c024e757968e0f0827730fc71d8c49dad14329b32fd8a4e0bcf5610`): `half_life_days` 730 and
  `prior_starts` 100 for the whole concept, chosen over `grid` (half-lives 30, 60, 120, 180, 365,
  730, 1460, 2920 days x priors 1, 2, 5, 10, 20, 50, 100, 200, 500 starts) on the rides before
  `tuned_until` 2013-01-01; `jurisdictions` `["jra"]`; `price_bands` fav [1, 5), mid [5, 20), long
  [20, inf) of the final win odds (`PRICE_BANDS`); `objective` (below). `INDEX_CAP` 4; the SMILE
  bands, `LAYOFF_DAYS` and `CLASS_LEVELS` are form's.
- **Tuning** (`tune(runs, *, until, grid=None)`): chronological CV over calendar-year folds of the
  rides before `until` (the first year history only), each ride forecast from the rides of earlier
  days. The objective is the pooled mean Bernoulli log loss of four forecasts of each ride's win:
  the jockey's and the trainer's shrunk win rate, and q times their shrunk A/E (priced rides,
  clipped to [1e-6, 1 - 1e-6]); the lowest wins, the first in grid order on a tie. Win only: it is
  the outcome the spec's primary metric scores (winner log loss), and top 3 shares the same h and
  k. `run_tuning(*, ticket, report_path, until=None, grid=None, registry=None)` is the run on the
  real `runs`: one registry record per grid point (`P<ticket>`, variant `h<h>-k<k>`, metrics per
  fold), a `failed` record on a failure, the private report through `write_report(...,
  sources=("jravan",))`. `freeze_spec(registry=None)` freezes `SPEC`. `coverage_report(path)`
  writes the built store's rows, coverage and reasons by year and decision time (from the
  manifests) privately. The run of #1236 is described in
  [docs/experiments/connections-japan.md](../experiments/connections-japan.md).

| Cell (each with `_win`, `_top3`, `_ae`, `_starts`) | The rides | Follows |
|---|---|---|
| `jockey`, `trainer` | every ride of the card's person | the person |
| `jockey_surface_distance`, `trainer_surface_distance` | on the card's surface and SMILE band | the race |
| `jockey_venue`, `trainer_venue` | at the spine's venue | the race |
| `jockey_debut`, `trainer_debut` | a horse's first run in any jurisdiction | the person |
| `jockey_layoff`, `trainer_layoff` | first up after a layoff: the previous run (any jurisdiction) 90+ days before | the person |
| `jockey_transfer`, `trainer_transfer` | first run after a transfer: the previous run under another trainer_code | the person |
| `jockey_class_drop`, `trainer_class_drop` | a class level below the previous run's (a class off the ladder is no drop) | the person |
| `jockey_price_fav`, `_mid`, `_long` | the jockey's rides at final win odds in the band | the person |
| `jockey_trainer` | the card's jockey with the card's trainer, shrunk toward the product | the pair |
| `trainer_run_index` | at the runner's run index with the trainer (1 + earlier runs with it: 1, 2, 3, 4+) | the runner |
| `trainer_up_index` | at the runner's campaign index (1 + `runs_since_layoff`: 1 first up, 2, 3, 4+; none on a debut) | the runner |

The runner's own indices come from its known runs (any jurisdiction) and the card's trainer: a
true debut has run index 1 and no campaign index. Each feature's full text, inputs, availability
and era note are its `Feature` declaration in `connections.py`.

Rulings of #1236: starts are 0.0 (a value) with the rates `history_absent` for a known person
without a ride in the cell; the A/E counts wins only; one half-life and one prior for the whole
concept; the pair is shrunk toward the product on the odds scale relative to the population and
its A/E toward the product of the A/Es over the population's; the surface x distance, venue and run
number cells follow the race and runner, the situation and price-band cells are columns of the
person; the venue alone (no course split); SMILE distance bands; price bands on the final win
odds; situations from the horse's any-jurisdiction history, a NAR class never a drop; the campaign
index is 1 + form's `runs_since_layoff`; no people master is read; a card stamped after the
decision time makes every feature of the runner `not_yet_available`.

## The pedigree concept: `pedigree` (spec 2.6, #1239)

`pedigree.py` builds the sire's and the dam sire's aptitude, the precocity of the sire's and the
dam's offspring, the dam's produce record, the breeder's record and the sale price relative to its
sale, every value a float64.

- **Starts**: the non-scratched JRA rows of `runs`, each counted once its `avail_utc` (00:00 JST of
  the day after its race_date) is at or before the decision time, so no start of the race day counts;
  holdout days' runs are dropped in the scan. A start is a win at finish_pos 1 and a top 3 at
  finish_pos <= 3; its q = (1/win_odds) / the sum of 1/win_odds over its race's priced runners (none
  without a price). Its career position counts the horse's runs in any jurisdiction (holdout days
  dropped) in (race_date, race_id) order: the debut is position 0, the first 3 runs positions 0 to 2.
- **Who is related**: a horse's sire, dam, dam sire and the lineage ids of its sire and dam sire come
  from the frame's `pedigree` block, its birth date and breeder code from `horse_static`: the
  runner's own row for the runner, and for every other horse its latest development row with the
  block's flag set among the spine years up to the row's year (both blocks are static, known at any
  t). The blocks start in 2003, so a parent's table sees a pre-2003 start only of a horse with a
  spine row from 2003 on; the tables burn in over 2003 to about 2005.
- **Tables**: `sire` and `dam_sire` count the starts of the horses with the runner's sire / dam sire
  in the current race's cell: surface, distance band (the number of `DISTANCE_BOUNDS` the distance
  exceeds) and going group (`GOING_GROUPS`), the current race's from `card` and `card_going` (each
  once its stamp is known), a past start's from its own runs row. `sire_debut` and `sire_first3`
  count the sire's offspring's debut and first-3 starts in any cell; `dam_produce`, `dam_debut` and
  `dam_first3` the dam's earlier foals' (born before the runner) starts, debut starts and first-3
  starts; `breeder` the starts of the other horses with the runner's breeder code.
- **Leave-one-out**: no start of the runner itself ever counts in its own tables; the population
  rates include it.
- **Values**: a start weighs w = 0.5 ** (days before the race / `HALF_LIFE_DAYS`). With W, Y, T3 the
  weighted starts, wins and top 3s of the table, Yp and Ep the weighted wins and q of its priced
  starts, K = `PRIOR_STARTS`, and m_win, m_top3 the weighted rates of the table's population (every
  JRA start in the cell for `sire` and `dam_sire`, every debut or first-3 start for the precocity
  tables, every start for `dam_produce` and `breeder`) known at the decision time; a cell with
  fewer than `THIN_STARTS` starts (raw, the runner's own included) takes every JRA start instead,
  the global JRA rates (the population floor, #1296):
  `<table>_win_rate` = (Y + K m_win) / (W + K), `<table>_top3_rate` = (T3 + K m_top3) / (W + K),
  `<table>_ae` = (Yp + K m_win) / (Ep + K m_win), `<table>_starts` = the raw count. A table without a
  start reads (m_win, m_top3, 1.0) with exposure 0; a start without a price counts in the rates and
  the exposure, never in A/E.
- **The level rule** (`sire`, `dam_sire`): a parent with fewer than `THIN_STARTS` starts in the cell
  takes its line's win, top-3 and A/E values in that cell (every horse whose parent in the same role
  carries the parent's lineage id, the runner excluded); `<table>_starts` stays the parent's own
  count. A parent without a lineage id keeps its own values however thin. Most sires and dam sires
  carry no lineage id in the frame, so the rule is rare.
- **Sale**: `sale_price_rel` = ln(sale_price_yen / the median price of its sale): the runner's sale
  (sale_code, sale_date), counted once its sale_avail_utc is known; the median (numpy's, the mean of
  the middle two for an even count) over the distinct horses carrying that sale on a development sale
  row of a race day on or before the row's, the runner included.
- **Constants**: `HALF_LIFE_DAYS` 730, `PRIOR_STARTS` 20, `THIN_STARTS` 20, `FIRST_RUNS` 3,
  `DISTANCE_BOUNDS` (1300, 1899, 2100, 2700) m (form's bands), `GOING_GROUPS` GOOD alone and GOOD TO
  YIELDING, SOFT and HEAVY one group. The half-life, prior strength and level threshold are
  provisional: spec 1.5 has the half-life and the prior strength chosen by chronological CV, a later
  study.

| Feature | Definition | Missing |
|---|---|---|
| `sire_win_rate`, `sire_top3_rate`, `sire_ae`, `sire_starts` | the sire's other offspring's starts in the cell; the sire line below `THIN_STARTS` | no pedigree row or sire id, an unset horse_id `history_absent`; no going or card `not_published`; going or card not yet known `not_yet_available` |
| `dam_sire_win_rate`, `dam_sire_top3_rate`, `dam_sire_ae`, `dam_sire_starts` | the other horses with the dam sire, in the cell; the dam-sire line below `THIN_STARTS` | as `sire_*`, for the dam sire id |
| `sire_debut_*`, `sire_first3_*` | the sire's other offspring's debut / first-3 starts, any cell | no pedigree row or sire id, an unset horse_id `history_absent` |
| `dam_produce_*`, `dam_debut_*`, `dam_first3_*` | the dam's earlier foals' starts / debut starts / first-3 starts | no pedigree row, dam id or birth date, an unset horse_id `history_absent` |
| `breeder_*` | the other horses with the breeder code, every start | no horse_static row or breeder code, an unset horse_id `history_absent` |
| `sale_price_rel` | ln(price / its sale's median) | no sale on the row `observed_absence`; sale not yet known `not_yet_available`; no positive price `not_published`; an unset horse_id `history_absent` |

Each `*` is the four stats `win_rate`, `top3_rate`, `ae` and `starts`. Each feature's full text,
inputs, availability and era note are its `Feature` declaration in `pedigree.py`.

Rulings of #1239 (the tests pin them): two concepts, `pedigree` and `attributes`, each its own
module; the parent, dam and breeder tables count JRA starts only, the debut and first-3 positions
count runs in any jurisdiction; leave-one-out drops every start of the runner from its parent, dam
and breeder tables while the population means include them; the dam tables take earlier foals only,
the dam-sire table every horse with that dam sire; the cell is surface x distance band x two going
groups; the breeder comes from `horse_static.horse_breeder_code`; a horse without a sale is
`observed_absence`.

## The attributes concept: `attributes` (spec 2.6, #1239)

`attributes.py` builds age, sex, career, the owner's record and size, the stable's size and origin,
every value a float64.

- **Runs**: the non-scratched rows of `runs` in any jurisdiction, each counted once its `avail_utc`
  is at or before the decision time (no run of the race day); holdout days' runs are dropped in the
  scan. A JRA start is a run with jurisdiction "jra", its q as in `pedigree`.
- **Owner**: the owner the runner's own `runner_extra` row names (`runner_extra_owner_code`, once its
  stamp is known). The owner's starts are the JRA starts whose own runner_extra row names that owner,
  the runner's earlier starts included (the owner's record, not a leave-one-out table); weighted and
  shrunk as in `pedigree` with this module's `HALF_LIFE_DAYS` and `PRIOR_STARTS`, toward the weighted
  win rate of every JRA start known at the decision time. runner_extra starts in 2003, so an owner's
  record burns in over its first years.
- **Sizes**: `owner_size` and `stable_size` count the distinct horses with a JRA start for the owner
  / the card's trainer at most `SIZE_WINDOW_DAYS` days before the race date (unset horse_ids never
  counted). A start counts from its avail_utc until 00:00 JST of the day after race_date plus
  `SIZE_WINDOW_DAYS`, the same window for every decision time on the race's day.
- **Constants**: `HALF_LIFE_DAYS` 365, `PRIOR_STARTS` 20, `SIZE_WINDOW_DAYS` 365 (provisional, as in
  `pedigree`); `IMPORTED_CODES` {"2", "3"}, the produce import type codes (産駒持込区分) of a horse
  foaled abroad: 2 輸入内国産扱い and 3 輸入; 0 is domestic and 1 (持込) a horse imported in foal and
  foaled in Japan.

| Feature | Definition | Missing |
|---|---|---|
| `age_months` | completed calendar months from horse_static's birth date to the race date | no birth date (no horse_static row), an unset horse_id `history_absent` |
| `sex_female`, `sex_gelding` | 1 when the card's printed sex code is M / G (never horse_static's current sex) | no card row or sex `not_published`; card not yet known `not_yet_available` |
| `career_starts`, `career_wins` | the horse's runs and wins in any jurisdiction (0 for a debut) | an unset horse_id `history_absent` |
| `career_class_reached` | the highest `form.CLASS_LEVELS` level of its JRA starts | no run `structurally_undefined`; only NAR or overseas runs, an unset horse_id `history_absent`; no JRA class on the ladder `not_published` |
| `career_win_prize_log` | log1p of the winner's prize (runs.prize, yen) over its JRA wins; 0.0 without a JRA win | only NAR or overseas runs, an unset horse_id `history_absent` |
| `owner_win_rate`, `owner_ae`, `owner_starts` | the owner's shrunk win rate, A/E against the final price, and starts | no runner_extra row or owner code `not_published`; row not yet known `not_yet_available` |
| `owner_size` | distinct horses with an owner's start in the window | as `owner_win_rate` |
| `stable_size` | distinct horses with a JRA start for the card's trainer in the window, 0 without one | no card trainer `not_published`; card not yet known `not_yet_available` |
| `origin_imported` | 1 when horse_static's import type code is in `IMPORTED_CODES` | null code `not_published`; no horse_static row, an unset horse_id `history_absent` |
| `origin_nar_history`, `origin_overseas_history` | 1 when the horse has a known NAR / overseas run | an unset horse_id `history_absent` |

Rulings of #1239 (the tests pin them): earnings are the winner's prize of JRA wins; the stable is
its size only (the trainer's rates and A/E belong to the connections concept, #1236); the owner gets
a win rate, A/E, starts and size; sex is the card's printed code.

## The going concept: `going` (spec 2.5, #1276)

`going.py` crosses the announced going and the day of year with runner traits, every value a
float64, and declares `Fill.FOLD_MEAN` (the owner's wave-3 rule, 2026-12-07). No race-level column:
a race-level term cancels in the within-race model, so the going and the day of year enter only as
products with a runner trait. The weather features are #1283's.

- **Race terms**: `going_off` = 1 when `card_going.going` is in the off group of
  `pedigree.GOING_GROUPS` (GOOD TO YIELDING, SOFT, HEAVY), 0 for GOOD, counted only where
  `card_going_avail_utc` is at or before d (`not_published` without a published or known going,
  `not_yet_available` while its stamp is after d); the day of year theta = 2 pi (day of year - 1) /
  (days in the year) as sin and cos, never missing.
- **The horse's going record** (stored, as it is already selected by the announced going): the
  horse's own non-scratched JRA starts known at d (never a race of its own day; holdout days dropped)
  in the current race's (surface, going group) cell, the surface from `card`; weighted w = 0.5 **
  (days before / `HALF_LIFE_DAYS`) and shrunk with K = `PRIOR_STARTS` toward the weighted win rate of
  every JRA start in the cell known at d, as in `pedigree`. `horse_going_ae` = (Yp + K m_win) / (Ep +
  K m_win), 1.0 without a priced start; `horse_going_starts` the count (an unpriced start counts here).
- **Neighbour traits**: `sire_ae` (`pedigree`'s cell: surface x distance band x going group) and
  `age_months`, `sex_female`, `sex_gelding` (`attributes`), each its value and reason for the row at
  d, never rebuilt nor stored again. The history builder reads them from the neighbours' store files
  of the year and decision (build `pedigree` and `attributes` first: a missing file or row is an
  error naming the build; each file is a manifest input), the live builder runs the neighbours' live
  builders on the same card.
- **Constants**: `HALF_LIFE_DAYS` 365, `PRIOR_STARTS` 20, provisional as in `pedigree` (spec 1.5's
  CV study chooses them).

| Feature | Definition | Missing |
|---|---|---|
| `horse_going_ae`, `horse_going_starts` | the horse's shrunk A/E and starts in the (surface, going group) cell | the going's reason; no card surface `not_published`, card not yet known `not_yet_available`; an unset horse_id `history_absent` |
| `going_off_x_horse_going_ae`, `going_off_x_sire_ae` | `going_off` x the horse's record / pedigree's `sire_ae` | `going_off`'s reason, else the trait's |
| `doy_{sin,cos}_x_{age_months,sex_female,sex_gelding}` | sin / cos theta x attributes' trait | the trait's |

A product is NaN when a factor is, with the race term's reason when the race term is missing, else
the trait's. Each feature's full text, inputs, availability and era note are its `Feature`
declaration in `going.py`.

Rulings of #1276: the concept, module and store folder are `going`; the neighbour traits enter
through the store as `features:<concept>/<feature>` inputs.

## The course and draw concept: `course_draw` (spec 2.5, 2.8, #1275)

`course_draw.py` builds the runner's draw relative to its field and the draw's record in the course
cell, by third and by third and running style, every value a float64 and every column runner-level
(owner 2026-12-07: a race-level fact cancels within a race, so none stands alone). The concept
declares `Fill.FOLD_MEAN` from the start.

- **The row's race**: venue from the spine; surface, distance_m, course_config, rail_setting and
  draw (the gate) from the runner's own `card` row, counted only where has_card is 1 and
  card_avail_utc is at or before the decision time.
- **Gates on the card G** (owner 2026-12-07): the race's largest gate, scratched runners included,
  never field_size (the starters after scratches). For the row's race, over its spine rows, a row's
  gate its card row's draw, else its spine horse_no (JRA gates are numbered by saddle number); for a
  past start, the largest draw (else horse_no) over its race's runs rows, scratched rows included.
  The frame holds no entered count (登録頭数 is not parsed), so a gate left empty above the last
  card gate is not seen.
- **Starts**: the non-scratched JRA rows of `runs`, each counted once its `avail_utc` is at or before
  the decision time, holdout days' runs dropped in the scan, so no race counts in its own cells and
  no result of the row's day counts. A start's third comes from its runs row's draw and its race's G;
  win, top 3 and q as in `pedigree`. A scratched runner gives no start, style or result.
- **Thirds**: gate g on a card of G gates is inside when 3g <= G, middle when 3g <= 2G, else outside
  (8: 1-2 / 3-5 / 6-8; 12: 1-4 / 5-8 / 9-12; 16: 1-5 / 6-10 / 11-16; 18: 1-6 / 7-12 / 13-18), for
  the row's runner and every past start.
- **The course cell**: fine key (venue, surface, distance_m, course_config, rail_setting), coarse
  key the same without the rail. A past start's venue, surface, distance and layout come from its
  runs row, its rail from its race's `card` row (null without one); a null rail or layout is a key
  value of its own. **The level rule**: a fine cell with fewer than `THIN_RACES` distinct counted
  races reads the coarse cell, however thin. C is the counted starts of the cell used.
- **Style**: form's `style_class` (`form.STYLE_CUTS` over the mean first-call position of the
  horse's last `form.STYLE_RUNS` counted runs with corner positions, any jurisdiction); a past
  start's style is the same class from its horse's runs before that race day (none: the start is in
  no style table).
- **Values**: `draw_third` counts the starts of C in the runner's third, `draw_style` those of them
  whose style is the runner's. A start weighs w = 0.5 ** (days before the race / `HALF_LIFE_DAYS`);
  with W, Y, T3, Yp, Ep as in `pedigree`, K = `PRIOR_STARTS` and m_win, m_top3 the weighted rates
  of the target population: every start of C when C holds `THIN_RACES` or more distinct races,
  else (a thin coarse cell, owner 2026-12-07) every counted JRA start before d, any course (the
  global JRA rate, holdout days dropped, the same decay and leave-one-out); `pedigree._rates`
  keeps its own rule (#1296). `<t>_win_rate` = (Y + K m_win) / (W + K), `<t>_top3_rate` = (T3 + K
  m_top3) / (W + K), `<t>_ae` = (Yp + K m_win) / (Ep + K m_win), `<t>_starts` = the raw count. C
  empty (a course never run before d): the rates `history_absent`, the starts 0.
- **Constants**: `HALF_LIFE_DAYS` 730, `PRIOR_STARTS` 20, `THIN_RACES` 20, provisional as in
  `pedigree` (spec 1.5 has the half-life and the prior strength chosen by chronological CV, a later
  study).

| Feature | Definition | Missing |
|---|---|---|
| `draw_rel` | draw / G from the card, in (0, 1] | no card row or gate `not_published`; card not yet known `not_yet_available` |
| `draw_rel_x_field_size` | (draw_rel - 1/2) x G: gates from the middle of the card, 1 - G/2 to G/2 | as `draw_rel` |
| `draw_third_win_rate`, `draw_third_top3_rate`, `draw_third_ae`, `draw_third_starts` | the cell's starts in the runner's third | as `draw_rel`; C empty: the rates `history_absent`, starts 0 |
| `draw_style_*` | the cell's starts in the runner's third with the runner's style | as `draw_third_*`, then the style's: a true debut `structurally_undefined`, runs without corner positions `not_published`, an unset horse_id `history_absent` |

Each `*` is the four stats. Each feature's full text, inputs, availability and era note are its
`Feature` declaration in `course_draw.py`. rail_setting comes from the card block, which starts in
2003: before 2003 every start's rail is null, so rail cells burn in over 2003.

Rulings of #1275 (the tests pin them): one concept; the rail is the only level dropped by the
level rule; a past start's style is computed from its horse's runs before that race day; a runner
without a style has every `draw_style_*` missing, its exposure included.

## The field-relative concept: `field_relative` (spec 2.8, #1277)

`field_relative.py` places each runner's main figures against its field and crosses the race facts
with a runner trait (the owner on 2026-12-07: every column varies within a race; race-level facts
cancel in the within-race conditional logit). It declares `Fill.FOLD_MEAN` from the start.

- **Inputs**: read from the store's built concepts at the same decision time (the files
  `<store>/<concept>/<decision>/<YYYY>.parquet`, only the input columns, each recorded as a build
  input), never re-derived from the frame. `INPUTS`: `figure` = form `last1_figure`,
  `figure_decayed` = form `form_figure_decayed`, `finish_pct` = form `form_finish_pct_decayed`
  (lower is better), `idm` = jrdb `jrdb_kyi_idm`, `total_index` = jrdb `jrdb_kyi_total_index`,
  `jockey_ae` and `trainer_ae` = connections. Build those concepts at the decision first. The race
  facts come from the frame `card` block (`race_class`, `weight_type`, `actual_wt_kg`,
  `is_scratched`).
- **Holders**: a race's runners not scratched in the card whose input value is present at the
  decision. A scratched runner never enters another runner's rank, gap, z or count.

| Feature | Definition | Missing |
|---|---|---|
| `field_rank_<s>` | the holder's rank among the holders, 1 the best (highest; lowest for finish_pct), ties averaged, divided by the number of holders | the input missing: its own reason (`build_failure` without an input row); scratched `structurally_undefined` |
| `field_gap_<s>` | absolute distance to the best holder's value (0 for the best) | as `field_rank_<s>` |
| `field_z_<s>` | (value - holders' mean) / holders' population sd (ddof 0), in the input's own sign | as `field_rank_<s>`; one holder, or every holder equal, `structurally_undefined` |
| `class_x_figure_decayed` | `form.CLASS_LEVELS[race_class]` x `form_figure_decayed` | the figure missing: its reason; null or unlisted class `not_published`; card not yet known `not_yet_available`; scratched `structurally_undefined` |
| `handicap_x_carried_weight` | `actual_wt_kg` when `weight_type` is "handicap", else 0.0 | null weight_type (or a handicap without a weight) `not_published`; card not yet known `not_yet_available`; scratched `structurally_undefined` |
| `field_size_x_figure_rank` | the race's runners not scratched x `field_rank_figure_decayed` | that rank's reason |

`<s>` is each short name of `INPUTS`. In a linear within-race conditional logit the race mean
cancels, so `field_z_<s>` is nearly redundant with its input; rank and gap carry the non-linear
part, and the wave-3 study measures each on top of the assembled policy. No live builder yet: the
live row needs the input concepts' live rows first.

Rulings of #1277: z is `structurally_undefined` when every holder has the same value (sd 0), as with
one holder; a scratched runner's crossings are `structurally_undefined`, like its field features.

## Adding a concept

1. Write `countries/japan/features/<concept>.py`: each `Feature` declared in full, a history
   builder returning exactly the keys, the values and the reason columns for the spine rows it is
   handed, and a live builder (or None), each reading its inputs column-scoped with holdout days
   dropped in the scan (`store.development_days`) and recording any frame file it reads with
   `frame.spec.add_input`, so the manifest names its build id.
2. Register it in `registry.default_registry()`.
3. Build it for both decision times (`horsetrack japan features build`), check `parity` on logged
   days, and index the module in [golden.md](../golden.md).
