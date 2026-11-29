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

## The final price block

`blocks/prices.py`, the label block `y_price` (#897), rule `label` (`block_rule('final_odds')`).

- It reads the jravan `final_odds` and `pool_votes` through `spec.read_year` with
  `touches_price=True, full_era=True` (D10 as amended, #805, so every year from 2003 builds), their
  WIN and PLACE slots and `__pool__` rows only. It reads the jravan `dividends`, which has no
  race_date, through `spec.read_static` by the spine's race ids. Rows are taken as the tables keep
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
  race_date), so the files reach its build record, and records any count with
  `spec.count(name, n)`.
- A `runners` block holds exactly the spine's rows, as the spine's keys in the spine's order.
- A `pairs` or `long` block declares its `key`, and may hold `y_` labels beside its features.
- Each block writes its own flags, by rule:

  | Rule | Flags |
  |---|---|
  | `avail` | `<block>_avail_utc` (timestamp[us, UTC]) and `has_<block>` (int8: 1 when the source supplied the runner, else 0) |
  | `static` | `has_<block>` only |
  | `pending` (no owner rule yet) | both, the avail all null |
  | `label` | `y_has_<block>` |

- Every label column starts with `y_` and has kind `label`. A `y_` column is a label or a label
  block's `y_has_` flag (`Column` refuses any other).
- Missing values are null (NaN in floats), never a sentinel. Blocks hold raw values only.
- A block name, or a column name other than a key, is declared once over all the block modules.
  `registry()` raises a ValueError naming both modules otherwise.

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

1. It builds the spine and writes it, with every block named.
2. It builds each named block whose `first_year <= year` from a copy of the spine.
3. It checks that a block returned exactly its declared columns in order, and that a runners block
   holds the spine's keys in the spine's order. Otherwise it raises a ValueError naming the block
   and writes no file of that block.
4. Each file is written with zstd and no pandas index, through a tmp file and `os.replace`. A
   failed swap leaves the earlier file whole and no tmp file. The same inputs give the same bytes.
5. A block's record lists the spine file it was aligned to among its inputs.

A year without a development race day writes nothing and reports 0 spine rows.

`horsetrack japan frame build [--year YYYY ...] [--block NAME ...]` runs `build_year` and prints
`<year> <block>: <rows> rows` per year and block. With no `--year` it builds every year from the
named blocks' first `first_year` to the last race year of the jravan races, taken from the races
file's footer statistics. A block is built from its own `first_year` on. With no `--block` it builds
every block. The build reads one year at a time with column-scoped reads (the 16 GB Mac).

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
`checkpoint` (`eve`, `morning`, `t60`, `t30`, `t20`, `t11`, `t6`, `t3`, `t2`), concatenated with
their columns unioned, and sorted by key with a RangeIndex. `columns` keeps the blocks declaring one
of them, each with its keys, those columns and its `has` and `avail` columns. An unknown pool or
checkpoint is a ValueError, and so is a block set without a `pairs` block.

`mask_at(frame, t, *, fill=None, keep_labels=True, blocks=None)` returns a copy of `frame` as known
at `t`.

- `t` is an aware datetime in any zone, or a Series of aware times on the frame's index, one per
  row. A naive t is a TypeError.
- A block is present when any of its non-key columns is in the frame. Per present block, by rule:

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

## Planned blocks

Every task of epic #892, one row each. `open` means the task sets it; `-` means the task adds no
block. The epic's owner answers of 2026-11-30 bind over a task's body: JRDB KAB is `avail` (00:00
JST of race_date, like the other JRDB files), and TYB is available from `tyb_fetched_utc` where our
fetch got it live, its year packs masked until #715 measures the lag. #916 gives the new tables
their owner rules, and the `pending` blocks of #910 to #915 follow those rules once it lands.

| Block | Panel | Source | Rule | Task |
|---|---|---|---|---|
| `spine` | runners | jravan (runners, races) | avail (card; no flags) | #893 Build the master frame's spine and year-by-year block build |
| - | - | - | - | #894 Add load_frame and mask_at to the master frame |
| - | - | - | - | #895 Add the frame's data dictionary and the frame check command |
| `card`, `card_weights`, `card_going`, `y_result` | runners | jravan (races, runners) | avail; `y_result` label | #896 Add the card and race-result blocks to the frame |
| `y_price` | runners | jravan (final_odds, pool_votes, dividends) | label | #897 Add the final odds, votes and dividends label block to the frame |
| - | - | - | - | #898 Refuse y_ labels and unruled frame columns at the model boundary |
| `captures` | long | jravan (odds_timeseries day files) | avail | #899 Build the board capture panel from the JRA-VAN history |
| `board_<cp>` (eve, morning, t60, t30, t20, t11, t6) | runners | jravan (via `captures`) | avail | #900 Add the WIN and PLACE board checkpoint blocks to the frame |
| `pairs_board`; `pairs_<cp>` | pairs; runners | jravan (odds_timeseries, final_odds, pool_votes, dividends) | avail (`pairs_board` with `y_` labels) | #901 Add the Quinella and bracket pair panel and per-horse summaries |
| `log_t3`, `log_t2`; `log_pairs` | runners; pairs | our odds logs | avail | #902 Add the T-3 and T-2 blocks from our own odds logs |
| `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`, `jrdb_cha`; `jrdb_tyb`; `y_jrdb_sed`, `y_jrdb_skb` | runners | jrdb | avail; tyb per the owner's answer; label | #903 Add the JRDB pre-race, workout and post-race blocks to the frame |
| `ck_horse`, `ck_jockey`, `ck_trainer` | runners | jravan (career_counts) | avail | #904 Add the CK career-count blocks from 2007-10-06 |
| `horse_static`, `pedigree` | runners | jravan (produce, breeding_horses, lineages, horses, horse_pedigree) | static (`has_` flags only) | #905 Add the horse static and pedigree block to the frame |
| `wx_t180`, `wx_t60`, `wx_t0` | open | jma | avail | #906 Add the weather block with one AMeDAS station per venue |
| `runs` | long | jravan (runners, races, form_runners, form_races) | avail | #907 Add the form-history runs table and load_runs |
| - | - | - | - | #908 Write the frame's remaining sources a row group per race day |
| - | - | - | - | #909 Match JRDB deliveries to the jravan store for 1999 to 2009 |
| `jrdb_kka`, `jrdb_bac`, `jrdb_kab` | runners (kab open) | jrdb | avail (kka, kab); bac pending | #910 Parse JRDB KKA, BAC and KAB into tables and frame blocks |
| `race_extra`, `race_extra_going`, `y_race_extra` | open | jravan (RA) | pending; label | #911 Map the RA fields the jravan races builder skips, with a block |
| `runner_extra`, `y_runner_extra` | open | jravan (SE) | pending; label | #912 Map the SE fields the jravan runners builder skips, with a block |
| `horse_extra`, `owner_master`, `breeder_master` | open | jravan (UM, HY, BN, BR, KS, CH) | pending until #916 (`horse_extra` static) | #913 Map the UM, BN and BR master fields with breeder and owner names |
| `sale` | runners | jravan (HOSN HS) | pending | #914 Map HOSN sale prices with a latest-sale-before-the-race block |
| `special_reg`, `schedule`, `course_note` | runners (`special_reg`); open | jravan (TOKU TK, YSCH YS, COMM CS) | pending | #915 Map TOKU, YSCH and COMM records into tables and frame blocks |
| - | - | - | - | #916 Add the owner's availability rules for the frame's new tables |
| `mining_dm`, `mining_tm`, `exclusions` | runners (mining); open | jravan (MING DM/TM, RACE JG) | avail | #917 Add the DM/TM mining and JG exclusion blocks to the frame |
| - (fills `ck_horse`) | - | - | - | #918 Fill CK horse totals for 2003-10-04 to 2007-10-05 by subtraction |
| - (fills `ck_jockey`, `ck_trainer`) | - | - | - | #919 Fill CK jockey and trainer totals for 2003 to 2007 by subtraction |
| `jrdb_comment_<kind>` | open | jrdb | avail (#715's rule) | #920 Add the JRDB comment block once #715's table lands |
| `track_first`, `track_last` | open | jra (track_condition, #228) | avail | #921 Add the track-condition block once #228's backfill lands |
| - | - | - | - | #922 Survey JRDB's member file types against what we hold |
| - | - | - | - | #923 Add a JRDB history backfill command and fetch the missing types |
| one block per confirmed JRDB family | open | jrdb | pending until the owner's rule | #924 Parse the backfilled JRDB file types into tables and blocks |
| - | - | - | - | #925 Parse the cached JMA pages into the weather table (#89 ingest) |
| - | - | - | - | #926 Backfill JMA hourly weather to 2003-10 through core.ingest |
| - | - | - | - | #927 Survey sources none of JRA-VAN, JRDB, JMA or JRA carry |
| - | - | - | - | #928 Describe the master frame in architecture, modeling and model card |
