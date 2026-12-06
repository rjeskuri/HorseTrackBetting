# Master frame

Code: `src/horsetrack/countries/japan/frame/` (#893, epic #892). The frame is one table with one row
per JRA runner `(race_id, horse_id)` on every development race day from `FRAME_START`, 2003-10-04
(the first day of the JRA-VAN live-odds series). Each row holds every raw pre-race value we hold or
can fetch, and every post-race field of the race as a `y_` label. It is built a block and a year at
a time. Its sources include JRA-VAN and JRDB (D21), so every file lives under the data dir and never
in the repository.

## Layout

- `frame_dir()` is `$HORSETRACK_DATA_DIR/processed/japan/frame`, resolved and checked with
  `paths.outside_repo`. A frame dir that resolves into the repository (a symlink included) raises
  `DataDirInsideRepo`, and so does a build, before anything is read or written. Each output path is
  checked again before it is written.
- `<panel>/<block>/<YYYY>.parquet` is a block's rows of one year. YYYY is the race_date's year, and
  the panel is `runners`, `pairs` or `long`.
- `_build/<block>-<YYYY>.json` is that file's build record. It holds:
  - `rows`, the rows written, and `sha256`, the file's own digest;
  - `code_version`, `git rev-parse HEAD`, else `unknown`;
  - `inputs`, each input file by its data-dir-relative path with `{"sha256", "of"}`. `of` is
    `file`, or `footer` for a file over `build.WHOLE_FILE_SHA_MAX_BYTES` (1 GB, `10**9` bytes),
    whose Parquet footer (its last 8 + footer-length bytes) is hashed instead;
  - `counts`, the block's own counts, such as the spine's `null_horse_id`.

  The record holds no wall time.

## The spine

`blocks/spine.py`, the block `spine`, built by `build_spine(year)`, defines the frame's rows.

- It reads jravan `runners` and `races` through `spec.read_year`, which is
  `models.v0.store.read_store_table(..., source='jravan', touches_price=False)` over the year's days
  on or after FRAME_START. That reader drops holdout days. The jravan files hold one row group per
  day (#502), so no byte of a holdout day's row group is read.
- Its columns are `race_id, horse_id, race_date` (date32), `venue, race_no, horse_no` (int64),
  `post_utc` (timestamp[us, UTC]) and `era_pre_reform` (int8).
  - `post_utc` is the races rule's derived column in availability.yaml: race_date at
    post_time_local on the Asia/Tokyo clock, null without a valid "H:MM" time
    (`rules.derived_utc`).
  - `era_pre_reform` comes from `models.v0.store.with_era`: 1 before 2014-06-07, else 0 (D10 as
    amended, #805).
- Rows are sorted by race_id, horse_no (nulls last), horse_id.
- A runner with a null horse_id is dropped and counted (`counts.null_horse_id`, 0 when none). A
  repeated `(race_id, horse_id)` is a ValueError.
- The spine's rule is the runners' rule, `avail`: the card, known from 00:00 JST of race_date. It
  holds every row of the frame, so it carries no `has_` flag and no availability column. Its time
  is `avail_utc('runners', spine)`.

## The CK career-count blocks

`blocks/career.py` (#904) declares `ck_horse`, `ck_jockey` and `ck_trainer`: runners blocks with
the `career_counts` rule (`avail`, 00:00 JST of race_date), built every year. Each reads its
subject's rows of jravan `career_counts` (JV-Data CK, docs/specs/jravan.md "CK: career counts
(#407)") through `spec.read_year`, with a `where` on subject and race_date and only the columns it
needs, and pivots them onto the spine by (race_id, horse_id).

- The owner's answer of 2026-11-30: CK is point in time per entry from `career.CK_START`,
  2007-10-06, and is used as is from that date. Rows of earlier races are not read.
- `ck_<subject>_<period>_<slug>_<placing>` (int64) is one count: the horse's period is `career`,
  the jockey's and trainer's `this_year` and `career`; placing is first, second, third, fourth,
  fifth or unplaced. A count that is not a number stays null.
- `ck_jockey_id`, `ck_trainer_id` (string) are the rows' subject_id (before 2007-10-06, the
  runner's jockey_code or trainer_code where the backfill gives it totals); `ck_<subject>_source`
  (string) is `ck` (before 2007-10-06, on `ck_horse` `subtracted` or `own_runs`, on `ck_jockey`
  and `ck_trainer` `subtracted`, below).
- `ck_<subject>_avail_utc` is 00:00 Asia/Tokyo of race_date, and `has_ck_<subject>` is 1 where
  the table holds the runner's rows for that subject on a race from 2007-10-06, or where the
  backfills below give the runner totals. Where it is 0 every other column but the keys is null.

### The CK horse backfill, 2003-10-04 to 2007-10-05 (#918)

`frame/ck_backfill.py` fills `ck_horse` on the runners of race dates d from FRAME_START to
2007-10-05 (the owner, 2026-11-30: no forward reconstruction from the 1950s; before 2007-10-06
only today's current-value masters exist). The block reads, beyond the year it builds, each
window horse's career_counts rows on or after 2007-10-06 (a year at a time, only the horses not
yet anchored), the built `runs` of every year (`load_runs`, column-scoped, by horse) and the
race_extras トラックコード of their JRA races. A missing race_extras file gives null track codes.
The block refuses to build (a ValueError naming the years, no file of the block written) unless
`runs` is built, its build record `_build/runs-<YYYY>.json` and its file, for every year from the
earliest race date of a window runner with an anchor through the latest anchor year of those
runners' horses: a year not built would leave its results on and after d inside a subtracted
total. Without an anchored window runner nothing is required, and the own-runs counts read the
runs years that are built: a `runs` year with no row writes no record, so a missing earlier year
cannot be told from an empty one; it can only leave an own-runs count short, never put a later
result in it.

- With an anchor, the horse's first CK snapshot on or after 2007-10-06 at date A, each count is
  CK(A) minus the horse's results with race_date in [d, A); source `subtracted`. CK rows before
  2007-10-06 are never an anchor.
- Without one, the count of the horse's own results with race_date < d (jravan `runners` and
  `form_runners`, the `runs` block); source `own_runs`.
- With neither an anchor nor a run, has 0 and every count null.
- Neither total holds a result on or after d: CK is as of the card (00:00 JST), and the
  subtraction takes off every result from d on.
- `classify_conditions` maps each run to its CK conditions: 総合 counts every run (JRA, NAR,
  overseas); every other condition JRA runs only; a jump run counts in 障害, 障<going> and
  <venue>障; a flat run in <surface><direction> (トラックコード 10 and 29 straight, 11-16, 23, 25
  left, 17-22, 24, 26 right), <surface><going> (going codes 1-4), the distance band and
  <venue><surface>. A jump run's going is its race's ダート馬場状態コード where set, else the turf
  code (the races' `going`): the overlap check showed CK's 障<going> follows it. A run it cannot
  classify still counts; the conditions it might be in are null,
  and so is every total that needs one. Finish 1-5 are first to fifth, 6 on unplaced, a run with
  no place that started (競走中止, 失格) unplaced; a scratched run or one of an abandoned race counts
  nowhere.
- The build record counts `window_runners`, `window_subtracted`, `window_own_runs`,
  `window_without_source`, `negative_cells` (a subtracted count below zero, kept as computed),
  `jump_runs_on_turf_going` and
  the runs without a track code.
- The overlap check, `horsetrack japan frame ck-backfill-check [--first-year] [--last-year]
  [--buckets]` (`run_overlap_check`, a bucket of horses at a time): for every CK horse snapshot of
  the years named, `subtracted` compares it with the horse's next snapshot minus its results in
  between, and `own_runs` with the forward count of its runs before it; a cell with a null on
  either side is not compared. The mismatches per check, condition and year go to the private
  `reports/frame-ck-backfill.md` (write_report, D21), written when there are none too, with the
  jockey and trainer checks below.

### The CK jockey and trainer backfill, 2003-10-04 to 2007-10-05 (#919)

`ck_jockey` and `ck_trainer` take, on the runners of race dates d from FRAME_START to
2007-10-05, the subtraction of the horse backfill applied to the runner's jockey or trainer
(`ck_backfill.people_totals`, `people_block_totals`). The subject is the runner's jockey_code or
trainer_code in the jravan `runners`, and its results are the built `runs` carrying that code (a
trainer's two runners in one race are two results), read a year at a time from d's year through
the subject's anchor year, with race_extras' トラックコード. The same refusal holds: `runs` built
for every year from the earliest anchored window runner's race date through the latest anchor
year.

- With an anchor, the subject's first CK snapshot on or after 2007-10-06 at date A (its
  subject_id), `career` at d is CK(A)'s career minus the subject's results with race_date in
  [d, A), and `this_year` its results in [1 January of d's year, d); CK(A)'s own this_year is
  not used. Source `subtracted`, has 1, `ck_<subject>_id` the code.
- Without one (no CK row of the subject on or after 2007-10-06), or without a code, has 0 and
  every count null. The owner's answer for a retired subject, the KS/CH master total minus later
  rides, waits on a follow-up: the store keeps no master totals.
- The conditions are #918's on the people's slugs: JRA runs only; 芝, ダート and 障害 by surface, the
  distance bands of a flat run, and <venue><surface>.
- The build record counts `window_runners`, `window_subtracted`, `window_without_source`,
  `window_without_code` and `<subject>_negative_cells`.
- The overlap check (`people_overlap_check`, in `ck-backfill-check` after the horses, a bucket of
  subject_ids at a time) compares each jockey and trainer snapshot of the years named with the
  subject's next one minus its results in between, for both periods; a this_year cell whose next
  snapshot is in a later year has no derivation and is not compared. Each subject's mismatches
  per period, condition and year are a section of the same private report.
- The slugs come from `frame/ck_conditions.yaml` (`career.CONDITIONS_PATH`), one mapping per
  subject from the CK condition (the layout item's name without 着回数, such as 芝直) to an ASCII
  slug (`turf_straight`). Its keys are exactly the layout's conditions of each subject, and it is
  read on every `columns()` and build call. A block declares a count column for every mapped
  condition, held in the year or not. A row whose condition its subject's mapping lacks stops the
  build with a ValueError naming the condition, and no file of that block is written.
- Counts in the build record: `rows_read`, `rows_outside_spine` (CK rows of runners the spine lacks)
  and `runners_with_rows`.

## The card and result blocks

`blocks/card.py` (#896) puts the jravan `races` and `runners` on the spine's rows, read through
`spec.read_year(..., full_era=True)`; the runners read that carries `win_odds` is
`touches_price=True`. Values are the store rows' raw values, of the store's own arrow types, and
each column keeps its store name except `races.status`, written as `race_status`.

| Block | Rule | Columns | Time |
|---|---|---|---|
| `card` | avail | races: race_name, race_class, race_class_raw, weight_type, distance_m, surface, course_config, rail_setting, prize, post_time_local, season, field_size, race_status; runners: horse_name, brand_raw, bracket, draw, sex, age, jockey_key, jockey_code, jockey_name, trainer_key, trainer_code, trainer_name, actual_wt_kg, actual_wt_lb, rating, gear_raw, is_scratched | the later of the races and runners rules: 00:00 JST of race_date |
| `card_weights` | avail | horse_wt_kg, horse_wt_change_kg, declared_horse_wt_lb | the runners gate: post_utc - 60 min |
| `card_going` | avail | going, going_raw | the races gate: post_utc - 60 min |
| `y_result` | label | runners: y_finish_pos, y_placing_raw, y_placing_code, y_dead_heat, y_lbw_raw, y_lbw_lengths, y_running_positions, y_finish_time_s, y_last_3f_s, y_win_odds, y_win_fav_rank; races: y_race_finish_time_s, y_split_times_s, y_result_published_utc; `y_has_result` | none |

- The times are `rules.avail_utc` over the rules as loaded at build time; a gate's time is null
  without a post time.
- Names sit beside their codes as published for the race; none is filled from another race.
- The approximation tags come from `feature_boundary.approximations`: field_size, race_status and
  is_scratched carry `results-derived` (the accepted leak of docs/specs/as-of.md), the five gated
  columns `publication-proxy`.
- A block's `has_` flag (`y_has_result` for the labels) is 1 where the source supplied any of the
  block's values for the runner, else 0. The pre-race card versions of #401 are not used.

## The runs table

`blocks/runs.py`, the long block `runs` (#907), holds the raw run history the derivations read:
one row per run of a horse, from `first_year` 1954, the first race year of the jravan races. The
frame's rows stay the JRA runners from FRAME_START. NAR and overseas runs feed form only (D20).

- Its rows are every JRA run of the jravan `runners` with its `races` row, and every NAR or
  overseas run of the jravan form tables (`jravan.runners.FORM_RUNNERS` with
  `jravan.races.FORM_RACES`, #377). They are read through `spec.read_year(...,
  start=1954-01-01, full_era=True)`, which is `read_store_table(..., source='jravan')` over the
  whole race year, so no holdout day's row group is read. A year with only form runs is built too.
- The key is `(horse_id, race_date, race_id)` and the rows are sorted by it. A runner without a
  horse_id is dropped and counted (`null_horse_id`), and so is one whose horse_id is JV-Data's
  all-zero "unset" code (`unset_horse_id`: some overseas runners carry no registered horse). A
  run whose race is missing keeps null race attributes and is counted (`without_race`). A repeated
  key is a ValueError.
- Its columns, in the store's types:
  - keys: `horse_id, race_id, race_date, jurisdiction, venue, race_no`;
  - from the run's race: `distance_m, surface, course_config, going, race_class, race_class_raw,
    weight_type, prize, field_size, post_time_local, status`;
  - from the runner: `horse_no, bracket, draw, sex, age, jockey_code, jockey_name, trainer_code,
    trainer_name, actual_wt_kg, horse_wt_kg, horse_wt_change_kg, is_scratched, finish_pos,
    placing_code, dead_heat, lbw_lengths, running_positions, finish_time_s` (the runner's own
    time, not the race's winning time), `last_3f_s, win_odds, win_fav_rank`. A JRA run's
    `win_odds` is read in every era (a price read with `full_era`, D10 as amended). A form run's
    is null and never scanned, as in `jravan.horse_runs`;
  - `avail_utc` (timestamp[us, UTC]): availability.yaml's `horse_runs` rule, 00:00 Asia/Tokyo of
    the day after race_date (offset 1440 min), through `rules.avail_utc`.
- Each year is `long/runs/<YYYY>.parquet`, YYYY the race_date's year.

`load_runs(years=None, *, columns=None, horse_ids=None, before=None)` reads the built files into a
DataFrame (nullable integers and booleans):

- `years` names the years to read (None: every built year). A year without a file has no runs.
- `columns` names the columns, returned in that order (None: every declared column). Only they and
  the filters' columns are decoded.
- `horse_ids` keeps those horses' runs.
- `before`, an aware time, keeps only the runs with `avail_utc <= before`: no run unknown at
  `before` is returned.

## The final price block

`blocks/prices.py`, the label block `y_price` (#897), rule `label` (`block_rule('final_odds')`).

- It reads the jravan `final_odds` and `pool_votes` through `spec.read_year` with
  `touches_price=True, full_era=True` (D10 as amended, #805, so every year from 2003 builds), their
  WIN and PLACE slots and `__pool__` rows only. It reads the jravan `dividends`, which has no
  race_date, through `spec.read_dividends` (`jravan.dividends.read_dividends`, #908) over the
  spine's race days, kept to the spine's race ids; the file is written a row group per race day,
  so no byte of a holdout day's group is read. Rows are taken as the tables keep
  them, whatever their `data_kubun`.
- Per runner, matched on its horse_no as the WIN or PLACE combination: `y_final_win_odds`,
  `y_final_win_fav_rank`, `y_final_place_odds_lo`, `y_final_place_odds_hi`,
  `y_final_place_fav_rank`, `y_win_votes`, `y_place_votes`, `y_win_dividend`, `y_win_refund`,
  `y_place_dividend` and `y_place_refund`. A dividend is null on a refund row or without a paid
  row. A refund flag is true on a refund row, false on a paid row and null without a row. A runner
  without a horse_no matches nothing.
- Per race, on each runner row:
  - `y_pool_yen_<pool>`, for the eight pools, is the pool total in yen. It is final_odds'
    `__pool__` investment, else pool_votes' `__pool__` votes x 100, else null.
  - `y_div_<pool>_combinations` (list<string>), `_yen` (list<int64>) and `_refund` (list<bool>)
    are the race's dividends rows of the pool in table order. Dead heats give several entries, and
    refund rows are included with a null yen. The lists are null without a row of the pool.
- `y_has_price` (int8) is 1 when any of the three tables has a WIN or PLACE row of the runner.

## The horse static and pedigree blocks

`blocks/static.py` (#905), the blocks `horse_static` (`horse_*` columns) and `pedigree` (`ped_*`).
Both are `runners` blocks with the `static` rule: only a `has_<block>` flag, no `*_avail_utc`.
By the owner's answer 4 (2026-11-30), the static attributes of the `horses` current_value table
enter the frame and the as-of views are unchanged; the dictionary cites it on the `horses` columns.

- Sources are `processed/jravan/<table>.parquet`, read through `spec.read_static` (column-scoped,
  only the spine's horses or the pedigree's ancestor ids; the file reaches the build record). The
  joins are pyarrow index lookups, so the spine's order holds, and the frame carries Arrow-backed
  columns, so the written dtypes are the declared ones in any pandas. A null or repeated key in a
  source table is a ValueError.
- `horse_static` joins `produce` by horse_id: `horse_birth_date` (date32), `horse_sex`,
  `horse_colour`, `horse_import_type_code`, `horse_import_year` (int64), `horse_breeder_code`,
  `horse_origin`. `horse_colour`, `horse_origin` and `horse_import_type` come from `horses` for a
  horse `produce` has no row for (per row: a null `produce.colour` stays null). `has_horse_static`
  is 1 when `produce` or `horses` has the horse.
- `pedigree` joins `horse_pedigree` by horse_id: `ped_{sire,dam,dam_sire}_{id,name,name_norm}`;
  `breeding_horses` details `ped_<who>_{birth_year,origin,colour,import_year,name_en}` and
  `lineages` `ped_{sire,dam_sire}_{lineage_id,lineage_name}`, both on `breeding_id` = the
  pedigree row's `*_id` (never `breeding_horses.horse_id`; the dam's lineage is not joined). An
  unknown or null id leaves its details null. `has_pedigree` is 1 whenever a `horse_pedigree` row
  exists.
- Never read: `horses.name`, `horses.is_retired`, `horses.profile_scraped_utc`,
  `horse_pedigree.source_race_id`, `horse_pedigree.scraped_utc`.
- Counts: `rows_without_horse_static`, `rows_without_pedigree`.

## The sale block

`blocks/sale.py` (#914), the `runners` block `sale`, rule `block_rule('sales')` (`avail` since #916: `sales`
is a `column` rule on `available_utc`). Its source is
`processed/jravan/sales.parquet` (`jravan/sales.py`, one row per HOSN HS sale), read through
`spec.read_static` by the spine's horses, column-scoped.

- A sale counts for a runner when its `available_utc` (00:00 JST of the day after `sale_end`) is
  at or before 00:00 JST of the race date. Of the horse's counting sales, the latest by
  `available_utc` (a tie going to the later in `sales`' content order) gives `sale_price_yen`
  (int64), `sale_date` (date32, its `sale_end`), `sale_name`, `sale_code`, `sale_age` (int64, its
  `age_at_sale`) and `sale_avail_utc` (timestamp[us, UTC], its `available_utc`).
- `sale_count_before` (int64) is the number of counting sales, 0 for none; `has_sale` (int8) is 1
  when there is one, else 0 with every other `sale_` column null.
- `sale_price_yen` is nominal yen as sold; normalising across years or markets is a modeling-time
  derivation, not in the frame (the dictionary says so).
- Counts: `rows_without_sale`, `sales_without_available_utc`.

## The track-condition blocks

`blocks/track.py` (#921), the `runners` blocks `track_first` and `track_last` with the `avail`
rule of `track_condition` (`available_utc`). Each holds the chosen publication's `<block>_going`,
`_rail` (strings), `_cushion`, `_moisture_goal`, `_moisture_4c` (double), `<block>_avail_utc` (its
`available_utc`) and `has_<block>`; every other column is null where `has_` is 0.

- Source: `processed/jra/track_condition.parquet` (#228's backfill, one row per publication of a
  (venue, race_date, surface)), read through `spec.read_year`. The race's surface is the jravan
  `races.surface`, its venue the spine's. A publication matches a race when venue, race_date and
  surface are equal (a null or `jump` surface matches none). A missing file means no
  publications: `has_` 0 on every row, not an error. A publication with no `available_utc` is
  dropped and counted (`publications_without_available_utc`).
- `track_first`: the race date's first publication (smallest `available_utc`) for the race's venue
  and surface, whenever it came out; one after the race's post time is still carried, with its
  time, for `mask_at` to null.
- `track_last`: the latest publication with `available_utc <= post_utc` (a page at the post time
  counts; a race with no `post_utc` has none).
- A value the page does not print stays null, never 0: the dirt cushion and rail, a cushion or
  moisture not yet published. A race before JRA's first publication has `has_` 0.
- Counts: `rows_without_track_first`, `rows_without_track_last`.

## The race-extras blocks

`blocks/race_extra.py` (#911): the race's `processed/jravan/race_extras.parquet` row (the RA
items `races.py` does not map, docs/specs/jravan.md) on each of its runners, read through
`spec.read_year`, column-scoped, of the file's own types. A missing file is an error.

| Block | Columns | Rule |
|---|---|---|
| `race_extra` | the mapping's `card` columns under their race_extras names (`ra_*`) | `avail` (`block_rule('race_extras')`, #916): `race_extra_avail_utc` is 00:00 JST of race_date, null where the race has no row |
| `race_extra_going` | the `going` columns (`ra_weather_code`, `ra_turf_going_code`, `ra_dirt_going_code`) and `weather` | `avail`: the later of 00:00 JST of race_date and the race's `post_utc` - 60 min (the weather and going codes' gate), null where the race has no row |
| `y_race_extra` | each `result` column as `y_ra_*`, with `y_has_race_extra` | `label` |

`has_<block>` (`y_has_race_extra`) is 1 on a runner whose race has a race_extras row, else 0 with
every value null. Counts: `rows_without_race_extra`, `rows_without_race_extra_going`,
`rows_without_y_race_extra`.

## Conventions every block follows

- A block module in `frame/blocks/` declares `BLOCKS`, a tuple of
  `Block(name, panel, rule, sources, build, columns, key=('race_id', 'horse_id'), first_year=2003)`.
  - `build(year, spine)` returns the block's rows for that year as a pandas DataFrame.
  - `columns()` declares every column it writes, keys included, in the order it writes them.
  - A block that follows a table's availability rule sets `rule=block_rule(table)`.
- Each column is a `Column(name, kind, dtype, source, rule, approximations=(), note='')`.
  - `kind` is `key`, `feature`, `label`, `avail` or `has`.
  - `source` is `<source>/<table>.<column>` or a short text.
  - `rule` is the availability rule in words, with its origin.
  - A block following a `current_value` rule with `in_view` (the jockey and trainer masters) puts
    `rules.approximations(table)`, that is `(rules.ACCEPTED_LOOK_AHEAD,)` =
    `('accepted-look-ahead',)`, on its columns.
- A block reads its sources through `spec.read_year` (or `spec.read_static` for a table without a
  race_date, by key; `spec.read_dividends` for the dividends), so the files reach its build
  record, and records any count with `spec.count(name, n)`. A table without a race day read whole
  (jravan `course_notes`) goes through `spec.read_undated`, which records it the same way and
  refuses a table that has a `race_date`. A `where` on `spec.read_year` narrows the rows inside
  the scan.
- A `runners` block holds exactly the spine's rows, as the spine's keys in the spine's order.
- A `pairs` or `long` block declares its `key`, and may hold `y_` labels beside its features.
- Each block writes its own flags, by rule:

  | Rule | Flags |
  |---|---|
  | `avail` | `<block>_avail_utc` (timestamp[us, UTC]) and `has_<block>` (int8: 1 when the source supplied the runner, else 0) |
  | `static` | `has_<block>` only |
  | `pending` (no rule: `jrdb_tyb`) | both, the avail all null (except `jrdb_tyb`: its live fetch time, see "The JRDB blocks") |
  | `label` | `y_has_<block>` |

  Another exception: the `avail` block `sale` (#914) fills `sale_avail_utc` with the chosen sale's
  `available_utc` (non-null exactly when `has_sale` is 1), the ticket's meaning of the column.

- Every label column starts with `y_` and has kind `label`. A `y_` column is a label or a label
  block's `y_has_` flag (`Column` refuses any other).
- Missing values are null (NaN in floats), never a sentinel. Blocks hold raw values only.
- A block name is declared once over all the block modules, and so is a column name, unless it is
  a key of one of the blocks declaring it (a long block keyed by a spine feature, such as
  `captures` on `horse_no`, or carrying a spine key, such as its `horse_id`), or both blocks are
  `pairs` or `long` blocks, which are never joined to the runners frame or to each other (the
  `avail_utc` of `captures` and `pairs_board`). `registry()` raises a ValueError naming both
  modules otherwise.
- Each `long` block is a table of its own, so its column names are checked within that table only,
  never against the frame's (`runs` declares `distance_m` as `card` does, #907).
- A block may return a pyarrow Table instead of a DataFrame. It is written as it is, in its own
  types and without pandas metadata.

## Availability rules as block rules

`rules.py` reads `core.store.asof.load_availability('japan')` (`config/availability.yaml`, the
owner's rules). It restates none of them.

| availability kind | `block_rule` |
|---|---|
| `column`, `offset` | `avail` |
| `static` | `static` |
| `current_value` with `in_view` | `static`, tagged `accepted-look-ahead` |
| `label_only` | `label` |
| no entry | `pending` |
| `current_value` without `in_view` | ValueError: never in the frame |

`avail_utc(table, frame, columns=None)` gives when the rows of `table`, or its gated `columns`, are
known, as a UTC Series on the frame's index. It reckons the time as the as-of views do
(docs/specs/as-of.md):

- An offset rule on a date anchor: local midnight of the date in the rule's tz, plus the offset as a
  duration, in UTC.
- A column rule: the column, or its fallback where it is null.
- A gate anchored on `post_utc`: the spine's `post_utc` plus the gate's offset, never before the
  row's own time.
- A `via` time: never before the via table's row is known.
- A null anchor gives a null time. A label column is a ValueError.

## The build

`build.build_year(year, blocks=None)` builds one year.

1. It builds each named `long` block with `from_spine` false (`runs`, #907) whose
   `first_year <= year` from its own sources, with or without the spine (`build(year, None)`),
   before any block built from the spine, so `ck_horse` (#918) sees the year's runs built.
2. It builds the spine and writes it when a block built from the spine (`Block.from_spine`, true
   by default: every `runners` and `pairs` block, and a `long` block such as `captures`) or the
   spine itself is named and `year` is on or after the spine's first year, 2003, then each named
   block built from the spine whose `first_year <= year` from a copy of the spine.
3. It checks that a block returned exactly its declared columns in order, and that a runners block
   holds the spine's keys in the spine's order. Otherwise it raises a ValueError naming the block
   and writes no file of that block.
4. Each file is written with zstd and no pandas index, through a tmp file and `os.replace`. A
   failed swap leaves the earlier file whole and no tmp file. The same inputs give the same bytes.
5. A block's record lists the spine file it was aligned to among its inputs.
6. Each run of consecutive named blocks of one module is built inside `spec.sharing()` (#1199):
   those blocks may share a value they all compute (`spec.shared`, today the pair blocks'
   boards), computed once and freed when the run ends, so memory holds one module's year. A block
   that uses a shared value replays what computing it read and counted (`spec.replay`), so its
   record lists the same inputs and counts as when it is built alone, and its file holds the same
   bytes.

A year without a development race day writes no spine and no block built from it, and reports 0
spine rows. A `long` block built from its own sources with no row in the year writes nothing and
reports 0 rows.

`horsetrack japan frame build [--year YYYY ...] [--block NAME ...]` runs `build_year` and prints
`<year> <block>: <rows> rows` per year and block. With no `--year` it builds every year from the
named blocks' first `first_year` to the last race year of the jravan races, taken from the races
file's footer statistics. A block is built from its own `first_year` on. With no `--block` it builds
every block. The named blocks built from their own sources (`runs`) are built for every year
first, then the others year by year, since `ck_horse` reads later years' runs (#918). The build
reads one year at a time with column-scoped reads (the 16 GB Mac).

## The data dictionary and the check

`dictionary.py` (#895) holds the data dictionary.

- `dictionary(blocks=None)` returns one row per declared column of every block, with the fields
  `column, block, panel, kind, dtype, source, rule, approximations, note`. Blocks come in registry
  order and columns in declared order, so a key column has a row in each block.
- `resolve(columns, blocks=None)` maps each column to its block. A key maps to `spine`, and an
  undeclared column is a KeyError.

`horsetrack japan frame dictionary [--write-doc]` writes the private
`$HORSETRACK_DATA_DIR/reports/frame-dictionary.md` through `write_report` (sources jravan and
jrdb). The report holds the dictionary and each column's non-null share per year of the built files,
counted from the Parquet footers' null counts. With `--write-doc` it also writes
`docs/specs/frame-dictionary.md`, which holds only the declarations (names, kinds, dtypes, sources,
rules and notes) and no figure from the data. It is compact: one section per block, each rule and
note once as a keyed legend entry, and a block of more than 150 columns in its own file under
`docs/specs/frame-dictionary/` so no file passes the public-tree size cap. A JRDB block's column names may be committed, its
values never (D21).

`horsetrack japan frame check [--year YYYY ...]` runs `check.check_frame` and writes
`reports/frame-check.md` through `write_report`. It exits 1 on any failure, else 0, and 2 on an
error. It reads one file and a few columns at a time. A file fails when:

- it lacks a declared column of its block or holds an undeclared one, or its columns are out of
  declared order;
- it is a runners file whose keys are not the spine's of that year in the spine's order, or whose
  keys are null or repeated;
- a `race_date` is a holdout day (`is_holdout_day`);
- a `has` column holds anything but 0 and 1, or a `has_<block>` 0 row holds a value in a feature
  column of the block (`y_has_<block>`: a label column).

A built file of an undeclared block also fails, and so does a `--year` without a spine file. Each
block's sources (its build records' inputs) whose row groups may mix a holdout day with development
days, by the footers' race_date min and max, give a warning, never a failure.

## The capture panel

`blocks/captures.py`, the long block `captures` (#899; rule `avail`, key `race_id, horse_no,
stamp_utc`), holds every kept JRA-VAN history board from the eve to T-post_close_min, a row per
horse and capture, at its true time under #792's rule (docs/specs/board-at-t.md, "JRA-VAN
history: stamp plus lag"). It replaces #809's board panel and feeds the money-flow member (#810)
and the checkpoint blocks (#900).

- The lag is `board.snapshot.load_board_lag()` (`$HORSETRACK_DATA_DIR/reports/
  jravan-board-lag.json`, private, D21). A missing file is `BoardLagUnknown`, which stops the
  build before any day is read and writes no file of the block. The lag file is an input of the
  build record, so its sha256 is there.
- It reads `processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet` for each of the year's spine
  days, one day at a time, column-scoped (`race_id, pool, combination, snapshot_utc, post_utc,
  odds, odds_hi, investment, status_raw`). A holdout day's file (`is_holdout_day('japan', d)` on
  the file name's date) is never opened, even when the spine handed in names that day (counted
  `holdout_day`). A missing day file is counted (`missing_day_file`); each day file read is an
  input of the build record. Only the spine's races are kept.
- `frame/checkpoints.py` decides which captures are kept. A capture is the rows of a race sharing
  a `snapshot_utc`; the post is the row's `post_utc` and the race date the date in its race_id.
  - `kept_captures(day, lag=)` returns the day file's rows of the kept captures with a `kind`:
    `eve`, the race's latest capture stamped before 00:00 JST of its race date; `morning`, its
    first capture stamped at or after 07:00 JST (`PANEL_MORNING_JST`); `window`, every capture
    stamped from post - 60 min to post - post_close_min, both ends included. A capture keeps one
    kind, eve before morning before window. A row stamped fewer than post_close_min minutes before
    its post, or without a post, is never kept. The panel's 07:00 JST `morning` kind is not the
    09:00 JST `morning` checkpoint below (#1199): `board/ensemble_live.py` mirrors the kind and a
    fitted member reads it, so it stays.
  - The checkpoint grid (#1199), declared once in `checkpoints.py` and used by the board, pair
    and Team-Nave blocks: `GRID` = `open, eve, morning, t60, t55, t50, t45, t40, t35, t30, t25,
    t20, t15, t10, t5, t4, t3, t2, t1`; `LEGACY` = `t11, t6` (#900's, kept until nothing reads
    them; no new consumer uses them); `CHECKPOINTS = GRID + LEGACY`; `MINUTES` gives every t-name's
    minutes before the post. No other module writes its own list of these names or minutes.
  - `checkpoint_rows(day, checkpoint=, lag=)`, `checkpoint` one of `CHECKPOINTS` (any other name
    is a ValueError), returns one row per (race_id, pool, combination), `__pool__` totals
    included, in the day file's columns, each checkpoint computed from the day file alone:
    - `open`: the race's first board of each pool, every row of the pool at the earliest stamp of
      the race's rows of that pool with a post and stamped at or before post - post_close_min; a
      combination that capture lacks is not taken from a later one. Per pool, because a race's
      first capture is sometimes a QUINELLA-only stamp, which would leave WIN and PLACE without an
      open board;
    - `eve`: the eve capture's rows;
    - `morning`: the as-of board at 09:00 JST of the race date, the latest non-post-close row of
      each (pool, combination) stamped at or before 09:00 JST. A race with no race-day capture by
      then gets its eve rows (with their age); a race with no row by then has no morning board;
    - `t<k>`: the latest non-post-close row of the whole day file stamped at or before
      post - max(k, post_close_min) min, so at t11 and t6 the board it makes is
      `history_checkpoint`. JRA-VAN's history has no pre-close board after about T-6 to T-5 (the
      later captures are post-close), so `t5` to `t1` hold that board with its age: nothing is
      invented, and a race with no board before a checkpoint is missing there.

    A `__pool__` row without an investment is skipped, and at one stamp the later row wins, as on
    the board.
  - `checkpoint_utc(checkpoint, race_ids, posts, stamps)` is when a board at the checkpoint is
    read: post - k min at `t<k>`, 00:00 JST of the race date at `eve`, 09:00 JST at `morning`,
    the row's own stamp at `open`. A board's `age_s` at its checkpoint is that time - its stamp.
- Each row carries its own time, `avail_utc` (kind `avail`), and the block has no `has_` flag: a
  row exists only where the history has the capture.
- Its columns, per (race_id, horse_no, stamp_utc), from the capture's WIN and PLACE rows (a
  capture with neither, such as a Quinella-only stamp, adds no row):
  - `horse_id`, the spine's runner of that horse_no (null where the spine has none, counted
    `no_spine_runner`), and `kind`;
  - `stamp_utc`, `avail_utc` (stamp + lag_s), both timestamp[us, UTC], and `min_to_post`
    ((post - stamp) in minutes, float64);
  - `win_odds`, `place_lo`, `place_hi` (float32, null where unpriced or scratched) and
    `scratched` (true where the WIN or PLACE row's status_raw, stripped of padding, is `SCR`,
    `****` or `----`, `checkpoints.SCRATCH_TEXTS`, else false; `0000`, no votes, is no scratch;
    #1020);
  - `win_pool_yen`, `place_pool_yen`, `bracket_pool_yen`, `quinella_pool_yen`: the capture's
    `__pool__` investment of WIN, PLACE, BRACKET_QUINELLA and QUINELLA, null where it has none.
- `load_captures(years=None, *, columns=None, before=None)` reads `long/captures/<YYYY>.parquet`:
  every year built, or the named years (a year not built is a FileNotFoundError); only `columns`;
  and with `before` (an aware datetime) only the rows with `avail_utc <= before`, whether or not
  `avail_utc` is among the columns.

## The board checkpoint blocks

`blocks/board.py`, the runners blocks `board_<cp>` for each cp in `checkpoints.CHECKPOINTS` (the
grid `open, eve, morning, t60` ... `t10` every 5 minutes, `t5, t4, t3, t2, t1`, and the legacy
`t11, t6`: 21 blocks; #900, #1199, #1258; rule `avail`, `block_rule('odds_timeseries')`, every year
from 2003): each runner's WIN and PLACE board at that checkpoint.

**Rules** (`board.RULES`, `board.block(cp, rule=...)`, #1258). The registered blocks are rule 2's,
the latest coherent pool board available at the checkpoint's fixed decision time
(docs/feature-spec.md 2.1); rule 1 (#900, #1199) is kept for frozen studies and is what the rest
of this section describes after rule 2:

- **Rule 2's lag** is the logger lag model (#1257, family `japan-logger-lag-v1`), read first
  through `captures.pool_lags` (`board.snapshot.load_board_lag()`: `$HORSETRACK_DATA_DIR/reports/
  logger-board-lag.json` when it exists, an input of the build record), each pool's its own
  (`load_board_lag(pool=P)`: the file's `pools[P]`, else its top level), for WIN, PLACE,
  BRACKET_QUINELLA and QUINELLA. The JRA-VAN lag file is never read (unless the logger's is
  absent, when `load_board_lag()` falls back to it and the record names it).
- **Rule 2's board at cp** is `checkpoints.DayCheckpoints(day, rule=2, pool_lags=)`'s: at the
  checkpoint's decision time d (post - k min at `t<k>`, 00:00 JST of the race date at eve, 09:00
  JST at morning), never moved by the lag, each pool's board is its latest stamp out by d
  (stamp + the pool's `lag_s` <= d, inclusive) and not post-close (stamped at least the pool's
  `post_close_min` before the post), both filters before the choice, with a price (a page without
  one is passed over for the latest older priced one; the runners it names `SCR` stay scratched,
  their prices null), taken whole: a runner the board lacks has no price there, never one from an
  older stamp, and each pool total comes from its own pool's board (the Quinella and bracket
  pools, read for their totals alone, have boards of their totals). Open is each pool's first
  board, as rule 1. Only the WIN and PLACE rows and the four pool totals are read, at every
  checkpoint but open (the whole day file).
- **Rule 2's columns** are rule 1's and four more, all kind feature: `_win_avail_utc` (the Win
  stamp + the WIN `lag_s`), `_place_stamp_utc`, `_place_age_s` (d - the Place stamp, seconds; 0 at
  open) and `_place_avail_utc` (the Place stamp + the PLACE `lag_s`), null without that pool's
  board. `_stamp_utc` and `_age_s` (d - stamp) are the race's Win board's, every runner of the
  race alike (null for a race without a Win board; a runner the Win board lacks keeps them with a
  null `_win_odds`); `_win_odds` comes from the Win board, `_place_lo`/`_place_hi` from the Place
  board; `_scratched` is true where the runner's WIN or PLACE row is a scratch text or a page
  passed over names it `SCR`. `_avail_utc` (the mask's) is the latest availability among the
  boards used (Win, Place and the four pool totals), so at `t<k>`, eve and morning every
  availability is at or before d and the mask never hides a chosen board. `has_board_<cp>` is 1
  when the runner is on the Win or Place board (or named by a page passed over).

Rule 1:

- The board of a race at cp is `checkpoint_rows(day, checkpoint=cp, lag=)` on each of the year's
  day files, read as the capture panel reads them (`captures.read_days` under
  `captures.board_lag()`: one day at a time, column-scoped, no holdout day opened, the same
  counts and inputs). It does not read the panel, so a block builds on its own and in any order.
  Open is each pool's first board, eve the kept eve capture, morning the as-of board at 09:00 JST
  and `t<k>` the latest non-post-close row of each (pool, combination) stamped at or before
  post - max(k, post_close_min) min, whether or not the panel keeps that capture, so t11 and t6
  are `board.snapshot.history_checkpoint`. For every checkpoint but eve and open (capture rules,
  read on the whole day file) only the WIN and PLACE rows and the four pool totals are read.
- Its columns, per runner (the spine's horse_no):
  - `board_<cp>_stamp_utc` (timestamp[us, UTC]), the stamp of the runner's WIN row used (its
    PLACE row's without one), and `board_<cp>_age_s` (float64), the board's age at its checkpoint
    in seconds: `checkpoint_utc` - that stamp, so post - k min - stamp at `t<k>` (k itself, not
    max(k, post_close_min)), 00:00 JST of the race date - stamp at eve, 09:00 JST - stamp at
    morning and 0 at open. The legacy t11 and t6 take the same meaning (#1199; before, age_s was
    post - stamp), the meaning `tn_late_<cp>_age_s` and `pairs_board.age_s` have;
  - `board_<cp>_win_odds`, `_place_lo`, `_place_hi` (float32, null where unpriced or scratched)
    and `board_<cp>_scratched` (bool, true where the WIN or PLACE row used is `SCR` (our logs) or JRA-VAN's `****`
    (cancelled after sale) or `----` (before sale), padding stripped; `0000`, no votes, is no scratch);
  - `board_<cp>_win_pool_yen`, `_place_pool_yen`, `_bracket_pool_yen`, `_quinella_pool_yen`
    (float64): the race's `__pool__` investment of WIN, PLACE, BRACKET_QUINELLA and QUINELLA on
    that board, each the pool's own latest total, null where there is none;
  - `board_<cp>_avail_utc`, the latest stamp + lag_s among the race's WIN, PLACE and pool-total
    rows used: the race's board is in hand only once its latest row is, even for a runner whose
    own WIN row is older;
  - `has_board_<cp>` (int8): 1 when the runner has a WIN or PLACE row on the board, else 0 with
    every other column null (a runner on no capture, a race without rows, a day without a file).
    Counted `rows_without_board_<cp>`.

## The pair panel

`blocks/pairs.py` (#901, #1199, #1258) holds the Quinella and bracket boards at the checkpoints
`pairs.PAIR_CHECKPOINTS`, every name of `checkpoints.CHECKPOINTS` (the grid and the legacy t11
and t6, in that order; #1199 measured one year at the full grid and it fits: the subset `open,
eve, morning, t60, t30, t20, t15, t10, t5, t3, t1` plus the legacy names is the fallback the
ticket allows) (docs/specs/board-at-t.md, "Quinella and bracket (#795)"), read as `captures`
reads its days: the
lag file first, each spine day's `odds_timeseries` file one day at a time (only its WIN, PLACE,
QUINELLA and BRACKET_QUINELLA rows), never a holdout day's file (`holdout_day`), a missing one
counted (`missing_day_file`). Each checkpoint's rows are `checkpoints.checkpoint_rows` (one
`checkpoints.DayCheckpoints` per day serves every checkpoint: the day's groups and stamp order are
found once). Every year is built. The pair blocks named one after another in one build call share
the year's boards
(see "The build", step 6): each checkpoint's boards are computed once, so
`frame build --year Y --block pairs_board --block pairs_open ... --block pairs_t6` builds the 21
summaries from the panel's boards in about the panel's time.

**Rules** (`pairs.RULES`, `pairs.blocks(rule=...)`, #1258): the registered pair blocks are rule
2's, the same names and columns (the pair blocks of one rule share their boards); rule 1 (#901,
#1199) is kept for frozen studies and is what the rest of this section describes, rule 2's
differences listed here:

- **Rule 2's lag** is the logger lag model, as `board_<cp>` rule 2 (`captures.pool_lags`), each
  of QUINELLA, BRACKET_QUINELLA, WIN and PLACE its own `lag_s`; rule 1 reads
  `reports/jravan-board-lag.json`.
- **Rule 2's boards**: each pool's board, the four alike, is its own latest stamp out by the
  checkpoint's fixed decision time d (stamp + that pool's `lag_s` <= post - k min, 00:00 or 09:00
  JST) and not post-close, priced, taken whole (`checkpoints.checkpoint_rows` rule 2); open each
  pool's first board.
- **Rule 2's columns**: a `pairs_board` row's `stamp_utc` is its pool's board's, `avail_utc` that
  stamp + its pool's `lag_s`, `age_s` d - stamp_utc (0 at open); a QUINELLA pair naming a runner
  scratched on the race's WIN or PLACE board (or named `SCR` on a page passed over) has null odds.
  `pairs_<cp>_avail_utc` is the latest availability among the race's QUINELLA,
  BRACKET_QUINELLA, WIN and PLACE boards, so at or before post - k.

Rule 1:

- `pairs_board`, panel `pairs`, rule `avail`, key `race_id, pool, pair, checkpoint`: one row per
  QUINELLA and BRACKET_QUINELLA pair of a race at each checkpoint whose board has it.
  - `pair` is `a,b` with a < b (QUINELLA) or `x,y` with x <= y (BRACKET_QUINELLA, `1,1` a
    same-bracket pair). A combination that is not two positive numbers, or a QUINELLA naming one
    horse twice, is dropped (`unreadable_pair`).
  - `stamp_utc` (the row's stamp), `avail_utc` (stamp + lag_s), `age_s` (the board's age at its
    checkpoint, `checkpoint_utc` - stamp in seconds: ((post - k min) - stamp) at `t<k>`, 00:00
    JST of the race date - stamp at eve, 09:00 JST - stamp at morning, 0 at open; #1199, it was
    null at eve and morning), `odds` (null where unpriced, and for a QUINELLA pair naming a
    runner scratched on that board, its WIN or PLACE `status_raw`, stripped of padding, `SCR` (our
    logs) or JRA-VAN's `****` or `----` (cancelled after or before sale; `0000`, no votes, is no
    scratch); bracket pairs keep theirs) and `pool_yen` (the pool's `__pool__` investment on that
    board).
  - Labels by (race_id, pool, pair), the same on each checkpoint row: `y_final_odds`
    (final_odds), `y_final_votes` (pool_votes), `y_dividend` (dividends; null on a refund row or
    without a paid row) and `y_refund` (true on a refund row, false on a paid row, null without a
    row). final_odds and pool_votes are read through `read_year(..., touches_price=True,
    full_era=True)`, the dividends through `read_dividends` over the spine's days.
- `pairs_<cp>`, one `runners` block per pair checkpoint (rule `avail`), raw transforms of the
  race's board at cp:
  - `qn_<cp>_share`: the sum of 1/odds over the priced QUINELLA pairs holding the horse, over that
    sum over all the race's priced pairs (the shares sum to 2); `qn_<cp>_rank`: 1 for the largest
    share, ties taking the lowest rank (shares equal to 12 decimals tie), over the race's
    unscratched runners; `qn_<cp>_min_odds`: the shortest priced pair holding the horse.
  - `bq_<cp>_share` and `bq_<cp>_rank`: the same over the bracket pairs holding the horse's
    bracket (`runners.bracket`), a same-bracket pair counted once, so a bracket's horses tie.
  - A runner scratched on that board has null values. `has_pairs_<cp>` is 1 where the race has the
    board and the runner a horse_no (a scratched runner included), else 0 with null values, and
    `pairs_<cp>_avail_utc` is then the board's latest stamp (its pair, WIN and PLACE rows) +
    lag_s.

## The logged board blocks

`blocks/logs.py` (#902), the T-3 and T-2 boards from our own odds logs: each spine day's
`processed/jra/odds_timeseries/<YYYY-MM-DD>.parquet` (`logger.compact.DAY_SCHEMA`), read one day
at a time, column-scoped, kept to the rows a board reads (WIN, PLACE, QUINELLA_PLACE, QUINELLA and
BRACKET_QUINELLA prices and every pool's `__pool__` row), never opened for a holdout day
(`holdout_day`), a missing one counted (`missing_day_file`). Rule `avail`
(`block_rule('odds_timeseries')`: fetched_utc), first year 2026 (the logs start 2026-11).

**Rules** (`logs.RULES`, `logs.blocks(rule=...)`, #1258): the registered blocks (`log_t3`,
`log_t2`, `log_pairs`, the same names) are rule 2's, the live board at the fixed decision
d = post - k min; rule 1 (#902, #1256) is kept for frozen studies and is what the rest of this
section describes, rule 2's differences listed here:

- **Rule 2's board**: only rows fetched at or before d are read. Per pool, the board is
  `board.availability.board_available`'s at decision d, cutoff d to the minute, lag 0 (a row out
  at its fetch), as `board.snapshot.live_checkpoint_by_stamp` builds the live board at now = d:
  the latest official page (its page clock to the minute) whose first fetch is at or before d,
  priced (a page without a price passed over, its `SCR` runners staying scratched), and only that
  page's rows; its availability is that first fetch. A pool read for its total alone (FORECAST,
  TRIO, TIERCE) takes its latest total out by d.
- **Rule 2's columns** of `log_<cp>`: `stamp_utc` and `age_s` (d - stamp, seconds) are the race's
  WIN page's (null without one); `win_odds` from the WIN page, `place_lo`/`place_hi` from the PLACE
  page; and, as `board_<cp>` rule 2, `_win_avail_utc` (the WIN page's first fetch),
  `_place_stamp_utc`, `_place_age_s` and `_place_avail_utc` (the PLACE page's). `_avail_utc` is
  the latest availability of the WIN, PLACE and pool-total pages used, so at or before d.
- **Rule 2's `log_pairs`**: each pair's `stamp_utc` is its pool's page's, `avail_utc` that page's
  first fetch (at or before d), `age_s` d - stamp_utc.

Rule 1:

- The board of a race at `t<k>` (k 3 and 2) is `board.snapshot.live_checkpoint(rows, race_id,
  post_utc=post, k=k, now=post)`, post the spine's post_utc: among the rows fetched by the post
  whose page clock is at or before post - k min, the latest of each price by fetch time
  (docs/specs/board-at-t.md). The page clock is the row's `source_update_utc` (the JRA page's
  official as-of time, kept by compaction since #1256), else its snapshot_utc (the capture's time),
  so one official board polled twice is one board, picked, stamped and aged by its official time.
- Availability stays the fetch (#1256): each row the board reads is available at the first fetch of
  the official page it shows (the earliest fetched_utc by the post of the rows with its race,
  pool, combination and page clock), so a re-poll never moves it.
- `log_t3`, `log_t2`, runners blocks, per runner (the spine's horse_no):
  - `log_<cp>_stamp_utc` (timestamp[us, UTC]), the page clock of the runner's WIN row on the board
    (its PLACE row's without one; an SCR row counts), and `log_<cp>_age_s` (float64), post - that
    page clock in seconds;
  - `log_<cp>_win_odds`, `_place_lo`, `_place_hi` (float32, null where unpriced or scratched) and
    `log_<cp>_scratched` (bool, the runner is in the board's `scratched`);
  - `log_<cp>_<pool>_pool_yen` (float64) for WIN, PLACE, BRACKET_QUINELLA, QUINELLA,
    QUINELLA_PLACE, FORECAST, TRIO and TIERCE, the pool name lower-cased: the board's total of
    that pool (its own latest `__pool__` row), null where it has none (#802);
  - `log_<cp>_avail_utc`, the latest, over the race's rows the board read, of each row's first
    fetch of the official page it shows;
  - `has_log_<cp>` (int8): 1 when the runner has a WIN or PLACE row on the board, else 0 with
    every other column null (a race or day without a log, a log starting after the checkpoint, a
    runner the log never names). Counted `rows_without_log_<cp>`.
- `log_pairs`, panel `pairs`, key `race_id, pool, pair, checkpoint` (checkpoint `t3` or `t2`):
  the board's `quinella` (`a,b`, a < b) and `bracket` (`x,y`, x <= y) pairs, so a QUINELLA pair
  naming a runner scratched on the board has no row (#795). `stamp_utc` (the pair row's page
  clock), `avail_utc` (the race's board's, as `log_<cp>_avail_utc`), `age_s` (post - stamp_utc),
  `odds` and `pool_yen` (the board's total of the pair's pool); no labels, which live on
  `pairs_board`. `load_pairs` reads it beside `pairs_board`.

## The Team-Nave late-board blocks

`blocks/tn_late.py` (#1130, #1147, #1199, #1258), twelve runners blocks `tn_late_t<k>`, k in 15, 11, 10,
9, 8, 7, 6, 5, 4, 3, 2 and 1: each spine runner's Win (TAN) and Place (FUKU) board at post - k min,
from the store table `teamnave_odds` (docs/specs/store.md; Team-Nave is withheld, D21). Rule
`avail` (`boards.teamnave_boards` in `config/availability.yaml`), first year 2020 (the history
starts 2020-09-26), source `teamnave`.

The grid's names (#1199): `tn_late.KS` takes the grid t-checkpoints of at most 15 minutes from
`checkpoints.GRID` and `MINUTES` (t15, t10, t5, t4, t3, t2, t1), never from a literal of its own,
so `tn_late_<cp>` and `board_<cp>` name one checkpoint with one meaning (`_age_s` included), and
keeps the legacy k's 11, 9, 8, 7 and 6 registered. The Team-Nave pair blocks are a follow-up: the
UMAFUKU and WAKU tables are not built. `horsetrack japan teamnave grid-parity`
(`teamnave/grid_parity.py`, docs/specs/teamnave.md) compares `board_<cp>` with `tn_late_<cp>` on
that overlap.

**Rules** (`tn_late.RULES`, `tn_late.block(k, rule=...)`). The registered blocks are rule 3's
(#1258); rule 2 (#1147) and rule 1 (#1130 with #1141's interim pick) are kept so frozen builds stay
reproducible. Rule 1 is what the rest of this section describes, rule 2's and rule 3's differences
listed here:

- **Rule 3** is rule 2 at a fixed decision with the logger's lag: the decision is the cutoff,
  post - k min, never moved by a lag, and a row is out at its stamp + the logger lag model's
  `lag_s` of its pool (`captures.pool_lags`, `board.snapshot.load_board_lag(pool=)`: WIN for TAN,
  PLACE for FUKU; `reports/logger-board-lag.json`, an input of the build), never Team-Nave's own
  calibrated lag (its file is not read). Each pool's board is the one `board_available` names at
  decision = cutoff = post - k with that lag, so every board used is out by post - k:
  `_stamp_utc`, `_age_s`, `_win_avail_utc` (stamp + the WIN lag) are the Win board's,
  `_place_stamp_utc`, `_place_age_s`, `_place_avail_utc` (stamp + the PLACE lag) the Place
  board's, `_avail_utc` the later availability. Its columns and kinds are rule 2's; `_prev_*`
  and `_n_snapshots_10m` follow the new decision (the board named with the cutoff one minute
  before the Win stamp; the distinct priced Win boards out by post - k stamped in
  (post - k - 10 min, post - k]); `_post_close`, which rule 2's definition would never set (no
  board out by post - k is out at the post), is rule 1's flag on the logger's `post_close_min`:
  post - `_stamp_utc` is fewer than the named pool's `post_close_min` minutes, the board kept.

- **Rule 2's lag** is Team-Nave's own, calibrated on the logger overlap by
  `horsetrack japan teamnave parity` (docs/specs/teamnave.md) and read first through
  `teamnave.parity.load_lag()` (`$HORSETRACK_DATA_DIR/reports/teamnave-board-lag.json`, an input
  of the build record; without it `TeamNaveLagUnknown` before any Team-Nave file is opened). The
  JRA-VAN lag file is never read.
- **Rule 2's board at k**: each pool's board is the one `board.availability.board_available`
  names on the race's rows of that pool at the decision post - k + `lag_s`, cutoff post - k (a
  row out at stamp + `lag_s`; docs/specs/board-at-t.md): the latest priced board stamped by the
  cutoff, repeated polls of one stamp one board (its last poll's prices), a page without a price
  passed over, the runners a passed-over page names scratched staying scratched (`_scratched`,
  their odds null). Win and Place are named apart; Place never moves a Win column.
- **Rule 2's columns** are rule 1's and `_win_avail_utc` (the Win board's stamp + `lag_s`),
  `_place_stamp_utc`, `_place_age_s` ((post - k) - the Place stamp, seconds) and
  `_place_avail_utc` (the Place stamp + `lag_s`), null without that pool's board. `_stamp_utc`,
  `_age_s`, `_prev_*`, `_n_snapshots_10m` and `_post_close` are Win's (the Place board's stamp
  and age for a race with no Win board); `_avail_utc` (the mask's) is the later of the two
  availabilities. `_prev_stamp_utc` and `_prev_win_odds` are the board `board_available` names at
  the same decision with the cutoff one minute before the Win stamp (another stamp, never another
  poll); `_n_snapshots_10m` counts the distinct priced Win boards out by the decision stamped in
  (post - k - 10 min, post - k]; `_post_close` is "the named board is out (stamp + `lag_s`) at or
  after the post", the board kept.

Rule 1:

- **Reads**: the lag file first (`captures.board_lag()`, `board.snapshot.load_board_lag()` of
  `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`, an input of the build; without it
  `BoardLagUnknown` and nothing is written). Then each development spine day on its own through
  `spec.read_year` (`read_store_table` of `teamnave_odds/<KIND>/<YYYY>`, source `teamnave`),
  column-scoped and narrowed in the scan to that day's timed rows (`stamp_utc` not null), so a
  `PRE-LAST-ODDS` or `LAST-ODDS` label snapshot is never read. A holdout day the spine names is
  never asked for (`is_holdout_day` at the call; counted `holdout_day`), and the store read drops
  holdout days again, their row groups unread. A kind's missing year file is counted
  (`missing_table_file`) and gives no board.
- **The board at k**: a snapshot is a (race_id, seq) of one kind, ordered by (stamp_utc, seq).
  Each pool's board is its latest snapshot stamped at or before post - k (post the spine's
  `post_utc`), Win and Place picked independently, so their stamps may differ. Never a later
  stamp, a label snapshot or another k's board. A runner is its row's `combination` as horse_no.
  #1141 (interim, replaced by rule 2): the stamp is picked by the one availability rule
  (`board.availability.pick_board`, docs/specs/board-at-t.md), stamps floored to the minute, out
  at stamp + the JRA-VAN lag file's `lag_s` by the decision post - k + `lag_s`; the last snapshot
  of that stamp is the board, whatever its prices.
- **Columns** of `tn_late_t<k>` after the keys, per runner:
  - `_stamp_utc` (timestamp[us, UTC]): the race's picked Win snapshot's stamp (the Place one's for
    a race with no Win board at k); `_age_s` (float64): (post - k min) - `_stamp_utc` in seconds;
  - `_win_odds`, `_place_lo`, `_place_hi` (float64; Place's `odds` and `odds_hi`): null where the
    runner is scratched or unpriced; `_scratched` (bool): its Win or Place row used is scratched;
  - `_prev_stamp_utc`, `_prev_win_odds`: the race's timed Win snapshot just before the picked one,
    its stamp and the runner's odds on it (null without one, or where the runner is scratched or
    unpriced on it);
  - `_n_snapshots_10m` (int32): the race's timed Win snapshots stamped in (post - k - 10 min,
    post - k], open at the older end; 0 is a value;
  - `_post_close` (bool): post - `_stamp_utc` is fewer than the lag file's `post_close_min`
    minutes. The board is kept and flagged, never dropped (unlike the JRA-VAN history boards,
    decision 3a), so a model can choose;
  - `tn_late_t<k>_avail_utc`: the latest of the race's picked Win and Place stamps + `lag_s`, so
    `mask_at` shows the board only once both pools' boards are in hand;
  - `has_tn_late_t<k>` (int8): 1 where the runner has a row on the picked Win or Place board, else
    0 with every other column null (a race or runner without a board at k). Counted
    `rows_without_tn_late_t<k>`.
- **Vendor gaps**: a race in a `final_only` or `partial` gap of `config/teamnave.yaml`
  (`teamnave.gaps.vendor_gap`) is missing at every k, has_ 0 and every value null, whatever timed
  rows the table holds for it: a gap is missing data, never "no change" (counted
  `vendor_gap_races`). A race without a post time has no board (`no_post_time_races`).

## The weather blocks

`blocks/weather.py`, the blocks `wx_t180`, `wx_t60` and `wx_t0` (#906), built from every year of the
frame.

- Each JRA venue maps to one AMeDAS station (`jma/stations.yaml`, `jma.stations.station_for_venue`),
  chosen among the stations of `$HORSETRACK_DATA_DIR/processed/jra/weather.parquet`, with the other
  candidates as `alternates`, and aligned with #89's station map: KYO takes Kyotanabe (0598) and KOK
  Yahata (0780, 八幡, Kitakyushu, 12.2 km from Kokura; not Yawata in Kyoto).
- Block `wx_t<k>` takes the station's latest observation with `obs_utc <= post_utc - k minutes` (the
  boundary counts) and `obs_utc >= post_utc - k minutes - 6 h`: the module constant `TOLERANCE`, 6 h,
  is the oldest observation a block takes, so a January race still reads December but a race after
  the table's last hour, or in a station outage, gets none (in the file, ages never exceed 3.9 h).
  The rows past it are counted (`wx_t<k>_no_observation_in_tolerance`). Its columns are
  `wx_t<k>_obs_utc`, `_temp_c`, `_precip_mm`, `_wind_ms`, `_wind_dir_deg`, `_sunshine_h`,
  `wx_t<k>_avail_utc` (that row's `available_utc`) and `has_wx_t<k>`.
- `has_wx_t<k>` is 1 when a row was found, even with null values, and 0 when the station has no row
  at or before the anchor and within the tolerance, the venue has no station or the race has no post time; every other
  column is then null.
- availability.yaml has no weather entry, so the blocks declare `rule='avail'` and take the time
  from the row. The weather file is read through `spec.read_file`: column-scoped, filtered to the
  year's stations and to `obs_utc` up to the year's last anchor, and listed among the build
  record's inputs.

## The JRDB blocks

`blocks/jrdb.py` (#903) reads `processed/jra/jrdb_pre_race`, `jrdb_workouts` and `jrdb_post_race`
through `spec.read_year(..., source='jra')` and joins each to the spine on `(race_id, horse_no)`
(a JRDB row's horse_id is not the spine's); since #910 also `jrdb_races`, joined on `race_id`
(the race's row on each of its runners, an undrawn one too), and `jrdb_meetings`, joined on the
spine's `(race_date, venue)`; since #924 the odds tables `jrdb_quinella_odds`, `jrdb_wide_odds`
and `jrdb_exacta_odds`, joined on `race_id`. One block per family:

| Block | Columns | Rule and avail |
|---|---|---|
| `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`, `jrdb_kka` | the table's `kyi_*`, `cyb_*`, `joa_*`, `kka_*` renamed `jrdb_kyi_*` etc. | `avail`, the jrdb_pre_race rule (`rules.avail_utc`): 00:00 JST of race_date |
| `jrdb_bac`, `jrdb_kab` | `jrdb_races`' `bac_*`, `jrdb_meetings`' `kab_*` renamed `jrdb_bac_*`, `jrdb_kab_*` | `block_rule(<table>)` at module load: `avail` since #916 (race_date 00:00 JST, the other JRDB files' rule, KAB included), so `rules.avail_utc`; a table without a rule would be `pending`, the avail all null |
| `jrdb_oz` (#924) | jrdb_pre_race's `oz_*` (OZ's head count, win and place odds) renamed `jrdb_oz_*` | `block_rule("jrdb_pre_race")`: `avail`, 00:00 JST of race_date |
| `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds` (#924) | every non-key column of the table of the same name (`oz_quinella_odds_<NN>_<MM>`, `ow_wide_odds_..`, `ou_exacta_odds_..`) renamed `jrdb_<column>` | `block_rule(<table>)` at module load: `pending`, the avail all null, while availability.yaml has no rule for the table (the owner's, #988) |
| `jrdb_tyb` | `tyb_*` renamed `jrdb_tyb_*`, `jrdb_tyb_fetched_utc` included | `pending`; `jrdb_tyb_avail_utc` is the fetch time where strictly before the spine's `post_utc`, else null (a year pack, a late fetch, no fetch or post time; the owner's answer on #892) |
| `jrdb_cha` | `jrdb_workouts`' workout columns renamed `jrdb_cha_*` | `avail`: `handicap.workouts.published_at(race_date)`, (D-1) 20:00 JST |
| `y_jrdb_sed`, `y_jrdb_skb` | `sed_*`, `skb_*` renamed `y_jrdb_sed_*`, `y_jrdb_skb_*`, with `y_has_jrdb_sed`, `y_has_jrdb_skb` | `label` |

- The value columns follow the source file's schema at run time (its footer). Without the file a
  block declares its keys and flags only, so `registry()` loads, and building it raises.
- `has_` is 1 where the family printed the runner: the row is there and the family's columns
  (`tyb_fetched_utc` aside) are not all null. Else 0, with null values and a null avail.
- Every year is built; before JRDB's rows begin the flags are 0 throughout (the deliveries
  from 1999 match through the jravan store before the jra store's 2010 start, #909).
- The #924 blocks (`jrdb_oz`, `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds`) are
  built for every frame year, 2003-2026, like the spine. Their sources begin with JRDB's
  deliveries: OZ and OW from 2001, OU from 2002; a runner of a race day before its source's
  first delivery, or of a day its source lacks (OU has none for the frame's first race days, to
  2003-10-25), has `has_` 0. The three odds blocks stay pending, every avail null, until the
  owner's availability rule for their tables (#988).
- A repeated `(race_id, horse_no)` in a source year is a ValueError. JRDB is private (D21).

## The JRA-VAN workouts block (#1197)

`blocks/workouts.py` declares `jv_workouts`, a runners block from 2003 with source jravan and
rule `avail`, from the jravan `workouts` table (#229, `handicap/workouts_jravan.py`, 2003 on; its
`race_date` is the workout date). It keeps raw facts only; `jrdb_cha` (the JRDB workouts, above)
is a separate block and both are kept.

- A workout counts for a runner when its publication, (workout_date + 1 day) 00:00 JST
  (`handicap.workouts_jravan.published_at`, the owner on #229), is at or before 00:00 JST of the
  race date: a workout of the day before counts, one of race day or later never does.
- The history is read through `spec.read_year` for the race year and the previous calendar year
  (holdout days dropped, their row groups unread), for the spine's horses and the carried columns
  only. A January race sees December, the frame's first race day its late-September 2003
  workouts; a workout before 1 January of the previous year is never seen.
- `jv_workouts_<k>_*`, k = 1..3, newest first by (workout_date, workout_time): `date` (date32),
  `days_before` (int64, race_date - workout_date), `time`, `centre`, `course` (string), `furlongs`
  (int64), `split_first_s`, `split_mid_s`, `final_furlong_s` (float64), as stored (a null stays
  null); a slot past the horse's counting workouts is all null. `effort` and `partner` are empty
  in every year and not carried.
- `jv_workouts_n_14d`, `jv_workouts_n_28d` (int64) count the counting workouts with
  1 <= days_before <= 14 and <= 28, 0 when none.
- `jv_workouts_avail_utc` is 00:00 JST of race_date on every row, the latest publication a
  counting workout can have. `has_workouts` (int8) is 1 when the horse has a counting workout,
  else 0 with every slot null and both counts 0; it is not named `has_jv_workouts`, whose check
  would require the counts null.
- Coverage (#1206), apart from the observed counts and slots: `jv_workouts_covered_<centre>_<course>`
  (int8), centre `miho` or `ritto`, course `hill` (HC 坂路) or `wood` (WC ウッド), is 1 when the
  source covers that centre-course at the race date, else 0. Its coverage start is the earliest
  stored workout_date of that centre and course anywhere in the source (every year, any horse,
  holdout days dropped, only `centre`, `course` and `workout_date` read), derived from the data at
  build time and scanned once per process; no start date is written in code or docs (D21). A race
  is covered when the start is before race_date (the first workout counts the day after); a
  centre-course with no rows is 0.
- `jv_workouts_missing` (string, #1206) is null when `has_workouts` is 1, else the first of:
  `no_horse_id` (the runner has no horse_id), `not_covered` (no centre-course covered at the race
  date), `before_window` (the horse has a stored workout dated before 1 January of the previous
  year, outside the read window; found by one horse_id read of the earlier years, for the runners
  without a counting workout), `no_workout` (covered, and nothing stored before the race).
- The read window stays the race year and the previous calendar year (#1206's Ruling): history
  before it is marked `before_window` rather than read into the slots; the 14/28-day counts are
  always inside the window.

## Loading and masking

`load.py` and `mask.py` (#894). Each takes `blocks=`, the whole block set (name -> `Block`, the
spine included), in place of `registry()`.

`load_frame(years=None, *, groups=None, columns=None, fill=None, blocks=None)` reads the `runners`
panel.

- Rows: the spine's rows of each year, years ascending, in the spine file's order, with a
  RangeIndex. `years=None` is every year with a file under `runners/spine/`.
- Columns: the spine's always, first and in order. Then each block read, in the mapping's order,
  with its non-key columns in declared order. A block is read when `groups` names it (all its
  columns) or `columns` names one of its columns (those, with its `has` and `avail` columns, found
  by `Column.kind`, so a label block's `y_has_` flag comes along). With neither, every `runners`
  block is read.
- Reads: only the asked years' files of the spine and the asked blocks are opened, and of each only
  the keys and the columns to return (pyarrow `columns=`). A block's keys must equal the spine's in
  order, else a ValueError. Dtypes are the stored ones as pyarrow's `to_pandas` gives them (an
  integer column holding a null becomes float64).
- A year before a block's `first_year` has no file of it: its columns are null there and its `has`
  flags 0.
- `fill` replaces nulls in the read blocks' numeric `feature` columns only. Keys, the spine's
  columns, `avail`, `has`, `y_` and string columns keep their nulls.
- Errors: an unknown group or column is a KeyError naming it. A missing file is a
  FileNotFoundError naming `horsetrack japan frame build --year Y --block B`; every file is checked
  before any is read.

`load_pairs(years=None, *, pools=None, checkpoints=None, columns=None, blocks=None)` reads every
`pairs` block's files. They are filtered on `pool` (`QUINELLA`, `BRACKET_QUINELLA`) and
`checkpoint` (the pair panel's grid, `frame.checkpoints.CHECKPOINTS`, with the log blocks'
checkpoints, both taken from their modules), concatenated with their columns unioned, and sorted by key with a RangeIndex. `columns` keeps the blocks declaring one
of them, each with its keys, those columns and its `has` and `avail` columns. An unknown pool or
checkpoint is a ValueError, and so is a block set without a `pairs` block.

`mask_at(frame, t, *, fill=None, keep_labels=True, blocks=None)` returns a copy of `frame` as known
at `t`.

- `t` is an aware datetime in any zone, or a Series of aware times on the frame's index, one per
  row. A naive t is a TypeError.
- A `runners` block is present when any of its non-key columns is in the frame; a `pairs` or `long`
  block never is. Per present block, by rule:

  | Rule | At t |
  |---|---|
  | `avail` | where `<block>_avail_utc` is null or after the row's t, the `feature` columns become null (or `fill`, for a numeric one) and `has_<block>` 0; an avail equal to t is known |
  | `pending` | masked in every row, whatever its avail holds |
  | `static`, `label` | unchanged |

- The spine's columns, every key and every `avail` column are kept. A block's `y_` labels are not
  masked by its rule.
- `keep_labels=False` nulls every `y_` column, a label block's `y_has_` flag included.
- A column no block declares, other than the spine's, is `UnknownFrameColumn`, a KeyError naming
  it. An `avail` block present without its `<block>_avail_utc` is a KeyError.

`decision_times(frame, minutes_before_post)` is each row's `post_utc` minus that many minutes, a
UTC Series on the frame's index. A row without a post time gets NaT, at which `mask_at` masks
every `avail` block of that row.

## Adding a block

1. Add one module under `src/horsetrack/countries/japan/frame/blocks/` with a `BLOCKS` tuple. No
   other file changes: `registry()` finds every module on the package's `__path__` on each call,
   imports them in name order and keeps that order (module name, then the tuple's order).
2. Read through `spec.read_year` (or another reader that keeps holdout days unread), build the rows
   for `build(year, spine)` and write the flags of the block's rule.
3. Declare every column with its kind, dtype, source and rule, and test the block on synthetic
   stores (`tests/countries/japan/frame/frame_synth.py`).

## The notice blocks (#915)

`blocks/notices.py` holds three `runners` blocks on the jravan tables of docs/specs/jravan.md
(TK, YS and CS). Each has `rule=block_rule(<table>)`: `avail` since #916, so it writes
`<block>_avail_utc` and `has_<block>`; the avail is
`rules.avail_utc` of the row, and a `static` block writes no avail column. Each carries every
column of its table but those the spine holds, as `<block>_<column>` with the table's type, in
the table's order; a runner without a row has every feature null and `has_<block>` 0.

| Block | Table | A runner's row | Not carried (the spine's) |
|---|---|---|---|
| `special_reg` | `special_registrations` | its (race_id, horse_id): a horse nominated for another race, or not at all, has none | `jurisdiction, race_id, race_date, venue, race_no, horse_id` |
| `schedule` | `schedule` | its meeting day (race_id without the race number = meeting_id), the same for the day's runners | `jurisdiction, meeting_id, race_date, venue` |
| `course_note` | `course_notes` | its course's version with the latest `renovated_on` on or before race_date | `jurisdiction, venue` |

The course of a race is the jravan races' `(venue, distance_m, surface, course_config)`; a note
matches when its venue and distance_m are the race's and its track_code gives the race's surface
and course_config through the races builder's mapping (`jravan.races.SURFACES`, `INNER_TRACKS`,
`OUTER_TRACKS`). A version applies from its renovation date on, never before. Two versions
renovated on the same day that both match go to the later track_code, counted in
`counts.course_note_ties`. Each block counts the runners it matched (`counts.rows_matched`).

## The runner extra blocks (#912)

`blocks/runner_extras.py` holds two `runners` blocks on the jravan `runner_extras` table (the SE
items the runners builder skips, docs/specs/jravan.md). A runner's row is the table's row of its
(race_id, horse_id); a runner without one has every value null and its flag 0. Each block carries
the table's columns of one kind of the mapping `jravan/runner_extras.yaml`, in the table's order
(so the owner's and jockeys' names sit beside their codes), with the table's types, lists
included, and counts the runners it matched (`counts.rows_matched`).

| Block | Rule | Columns | Flags |
|---|---|---|---|
| `runner_extra` | `block_rule('runner_extras')`: `avail` since #916 | the `card` items, as `runner_extra_<column>` | `runner_extra_avail_utc` (`rules.avail_utc` of the row), `has_runner_extra` |
| `y_runner_extra` | label | the `result` items, as `y_runner_extra_<column>` | `y_has_runner_extra` |

## The people blocks (#913)

`blocks/people.py` holds five `runners` blocks on the jravan `horse_extras`, `owners` and
`breeders` (`jravan/people.py`) and `jockeys` and `trainers` (`jravan/masters.py`) tables. Each
block's rule is `block_rule(<its table>)` and each value column declares
`approximations(<its table>)`. A runner whose key finds no row of the table has every value null
and `has_<block>` 0; each block counts the runners it matched (`counts.rows_matched`).

| Block | Table, joined by | Rule | Columns |
|---|---|---|---|
| `horse_extra` | `horse_extras` by horse_id | `static` (#916; untagged) | `horse_extra_breeder_code`, `horse_extra_breeder_name` (UM's name), `horse_extra_origin` |
| `owner_master` | `owners` by the runner's `runner_extras.owner_code` | `static`: `current_value` with `in_view` (#916), tagged `accepted-look-ahead` | `owner_master_code`, `owner_master_name_full`, `owner_master_name` |
| `breeder_master` | `breeders` by the horse's `horse_extras.breeder_code` | as `owner_master` | `breeder_master_code`, `breeder_master_name_full`, `breeder_master_name` |
| `jockey_master`, `trainer_master` | `jockeys`, `trainers` by the runner's `runner_extras.jockey_code`, `trainer_code` | `static`: `current_value` with `in_view` (#376), tagged `accepted-look-ahead` | `<block>_name`, `_name_short`, `_birth_date`, `_licence_issued` |

A `pending` block would write `<block>_avail_utc`, all null; a `static` one none. `horse_extra` keeps
to the epic's static horse fields: the table's breed code, registration date and name meaning stay
out of the frame. Never joined, by the DoD (no current-value master field but the names under the
accepted look-ahead): a master's `affiliation`, `licence_revoked`, `is_retired`,
`apprentice_code`, a jockey's stable (`jockeys.trainer_code`), `owners.silks` and
`breeders.prefecture`; their per-race values come from `runner_extra`.

## Blocks by task

Every task of epic #892, one row each. `open` means the task sets it; `-` means the task adds no
block. Every block named here is in `blocks.registry()` except the one a row marks not built. The
epic's owner answers of 2026-11-30 bind over a task's body: JRDB KAB is `avail` (00:00 JST of
race_date, like the other JRDB files), and TYB is available from `tyb_fetched_utc` where our fetch
got it live, its year packs masked until #715 measures the lag. #916 gives the new tables their
owner rules (docs/specs/as-of.md, Rules per table), and the blocks of #910 to #915 follow them.

| Block | Panel | Source | Rule | Task |
|---|---|---|---|---|
| `spine` | runners | jravan (runners, races) | avail (card; no flags) | #893 Build the master frame's spine and year-by-year block build |
| - | - | - | - | #894 Add load_frame and mask_at to the master frame |
| - | - | - | - | #895 Add the frame's data dictionary and the frame check command |
| `card`, `card_weights`, `card_going`, `y_result` | runners | jravan (races, runners) | avail; `y_result` label | #896 Add the card and race-result blocks to the frame |
| `y_price` | runners | jravan (final_odds, pool_votes, dividends) | label | #897 Add the final odds, votes and dividends label block to the frame |
| - | - | - | - | #898 Refuse y_ labels and unruled frame columns at the model boundary |
| `captures` | long | jravan (odds_timeseries day files) | avail | #899 Build the board capture panel from the JRA-VAN history |
| `board_<cp>` (eve, morning, t60, t30, t20, t11, t6) | runners | jravan (odds_timeseries day files, read as `captures` reads them) | avail | #900 Add the WIN and PLACE board checkpoint blocks to the frame |
| `pairs_board`; `pairs_<cp>` | pairs; runners | jravan (odds_timeseries, final_odds, pool_votes, dividends) | avail (`pairs_board` with `y_` labels) | #901 Add the Quinella and bracket pair panel and per-horse summaries |
| `log_t3`, `log_t2`; `log_pairs` | runners; pairs | jra (our odds logs, processed/jra/odds_timeseries day files) | avail | #902 Add the T-3 and T-2 blocks from our own odds logs |
| `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`, `jrdb_cha`; `jrdb_tyb`; `y_jrdb_sed`, `y_jrdb_skb` | runners | jrdb (jrdb_pre_race, jrdb_workouts, jrdb_post_race) | avail; `jrdb_tyb` pending with its live-fetch avail; label | #903 Add the JRDB pre-race, workout and post-race blocks to the frame |
| `ck_horse`, `ck_jockey`, `ck_trainer` | runners | jravan (career_counts) | avail | #904 Add the CK career-count blocks from 2007-10-06 |
| `horse_static`, `pedigree` | runners | jravan (produce, breeding_horses, lineages, horses, horse_pedigree) | static (`has_` flags only) | #905 Add the horse static and pedigree block to the frame |
| `wx_t180`, `wx_t60`, `wx_t0` | runners | jma | avail | #906 Add the weather block with one AMeDAS station per venue |
| `runs` | long | jravan (runners, races, form_runners, form_races) | avail | #907 Add the form-history runs table and load_runs |
| - | - | - | - | #908 Write the frame's remaining sources a row group per race day |
| - | - | - | - | #909 Match JRDB deliveries to the jravan store for 1999 to 2009 |
| `jrdb_kka`, `jrdb_bac`, `jrdb_kab` | runners | jrdb (jrdb_pre_race, jrdb_races, jrdb_meetings) | avail | #910 Parse JRDB KKA, BAC and KAB into tables and frame blocks |
| `race_extra`, `race_extra_going`, `y_race_extra` | runners | jravan (race_extras, RA) | avail; label | #911 Map the RA fields the jravan races builder skips, with a block |
| `runner_extra`, `y_runner_extra` | runners | jravan (SE: runner_extras) | avail; label | #912 Map the SE fields the jravan runners builder skips, with a block |
| `horse_extra`, `owner_master`, `breeder_master`, `jockey_master`, `trainer_master` | runners | jravan (UM, HY, BN, BR, KS, CH; via runner_extras) | static (`owner_master`, `breeder_master`, `jockey_master`, `trainer_master`: accepted look-ahead) | #913 Map the UM, BN and BR master fields with breeder and owner names |
| `sale` | runners | jravan (HOSN HS) | avail | #914 Map HOSN sale prices with a latest-sale-before-the-race block |
| `special_reg`, `schedule`, `course_note` | runners (`special_reg`); open | jravan (TOKU TK, YSCH YS, COMM CS) | avail | #915 Map TOKU, YSCH and COMM records into tables and frame blocks |
| - | - | - | the rules of docs/specs/as-of.md | #916 Add the owner's availability rules for the frame's new tables |
| `mining_dm`, `mining_tm`, `exclusions` | runners (`exclusions` as race lists repeated per runner) | jravan (MING DM/TM, RACE JG) | avail | #917 Add the DM/TM mining and JG exclusion blocks to the frame |
| - (fills `ck_horse`) | - | - | - | #918 Fill CK horse totals for 2003-10-04 to 2007-10-05 by subtraction |
| - (fills `ck_jockey`, `ck_trainer`) | - | - | - | #919 Fill CK jockey and trainer totals for 2003 to 2007 by subtraction |
| not built: `jrdb_comment_<kind>` waits on #715's table | open | jrdb | avail (#715's rule) | #920 Add the JRDB comment block once #715's table lands |
| `track_first`, `track_last` (year files built, no values until #228's backfill writes the table) | runners | jra (track_condition, #228) | avail | #921 Add the track-condition block |
| - | - | - | - | #922 Survey JRDB's member file types against what we hold |
| - | - | - | - | #923 Add a JRDB history backfill command and fetch the missing types |
| `jrdb_oz`; `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds` | runners | jrdb (jrdb_pre_race; jrdb_quinella_odds, jrdb_wide_odds, jrdb_exacta_odds from OZ, OW, OU) | avail; pending until the owner's rule (#988) | #924 Parse the backfilled JRDB file types into tables and blocks |
| - | - | - | - | #925 Parse the cached JMA pages into the weather table (#89 ingest) |
| - | - | - | - | #926 Backfill JMA hourly weather to 2003-10 through core.ingest |
| - | - | - | - | #927 Survey sources none of JRA-VAN, JRDB, JMA or JRA carry |
| - | - | - | - | #928 Describe the master frame in architecture, modeling and model card |
| `jv_workouts` | runners | jravan (workouts, #229) | avail | #1197 Frame block for JRA-VAN workouts |
