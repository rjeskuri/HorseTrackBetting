# Store: tables, keys and read access

Code: `src/horsetrack/core/store/schemas.py` (the column contracts), `tables.py` (read access)
and `build.py` (the build that writes the tables).
The store is jurisdiction-agnostic: the source is always an argument, never a constant, and every
table carries a `jurisdiction` column. The table and column set starts from HKTrack's normalised
tables; anything one source alone needs is an optional column, null for the other sources.

## Layout

One Parquet file per table and source:
`$HORSETRACK_DATA_DIR/processed/<source>/<table>.parquet`
(`core.paths.processed_dir(source) / f"{table}.parquet"`), where `<source>` is the data-source key
(`jra`, `nar`, `hkjc`, `jravan`; the last is the JRA-VAN DataLab export, see "The jravan source"
below). The data directory is resolved on every call. A file of any other name in
that folder is not a store table.

## Column kinds

| kind | Arrow type | pandas dtype from `read_table` |
| --- | --- | --- |
| `int` | int64 | `Int64` (nullable) |
| `float` | float64 | `float64` (NaN for missing) |
| `str` | string | `object` holding `str` (None for missing) |
| `bool` | bool | `boolean` (nullable) |
| `date` | date32 | `object` holding `datetime.date` (the local race date) |
| `utc` | timestamp[us, UTC] | `datetime64[us, UTC]` |
| `int_list` | list<int32> | `object` holding numpy arrays |
| `float_list` | list<float64> | `object` holding numpy arrays |

Missing values are null, never sentinel numbers. Where parsing can lose information the page's
text is kept next to the parsed value (`*_raw`). Timestamps are UTC and only appear in `*_utc`
columns that come from the pages' fetch times (or, for `races.result_published_utc` and
`races.result_unpublished_utc`, the odds logger's poll times; for `track_condition.published_utc`
and `available_utc`, the publication time the page prints).

## Tables

Each table's full column list and order is `schemas.TABLES[name].columns`; this section gives the
grain, the key and the meaning. The sort key is the order rows are stored in.

| table | grain | sort key |
| --- | --- | --- |
| `meetings` | one race meeting | `race_date, venue` |
| `races` | one race | `race_id` |
| `runners` | one declared runner in a race (the modelling grain) | `race_id, horse_no, horse_id` |
| `dividends` | one paying combination of a pool | `race_id` (page order kept within a race) |
| `sectionals` | one runner's section of a race | `race_id, horse_no, section_no` |
| `incidents` | one incident text about a runner | `race_id` |
| `running_comments` | one runner's running comment | `race_id, horse_no` |
| `horses` | one horse, static attributes | `horse_id` |
| `horse_runs` | one run on a horse's form table | `horse_id, race_date, race_index` |
| `horse_pedigree` | one horse's pedigree | `horse_id` |
| `jrdb_horse_pedigree` | one horse's pedigree, JRDB UKC over netkeiba (jra, written by the JRDB build, #752) | `horse_id` |
| `jrdb_pre_race` | one JRDB pre-race row matched to a runner | `race_id, horse_no` |
| `jrdb_post_race` | one JRDB post-race row matched to a runner | `race_id, horse_no` |
| `jrdb_races` | one JRDB BAC race programme row matched to a race (#910) | `race_id` |
| `jrdb_meetings` | one JRDB KAB meeting row matched to a venue's race day (#910) | `race_date, venue` |
| `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds` | one JRDB OZ, OW, OU race's pair odds matched to a race (#924) | `race_id` |
| `track_condition` | one JRA publication of a venue's going for a race date and surface | `race_date, venue, surface, published_utc` |
| `win_sales` | one publication of a race's Win pool sales | `race_id, published_utc` |
| `weather` | one JMA AMeDAS station's hourly observation (#831) | `station_id, obs_utc` |

- **meetings**: `meeting_id, race_date, venue, season, day_night, surface_mix, status` (`run` or
  `abandoned`).
- **races**: `race_id, race_index, race_name, race_class, rating_hi, rating_lo, distance_m, surface`
  (`turf`, `dirt`, `awt`, `jump`; jump races are kept and flagged so), `course_config, going, prize,
  post_time_local, field_size, finish_time_s, split_times_s` (cumulative leader times), `status`.
  Denormalised meeting keys: `meeting_id, race_date, venue, race_no, season`. Optional:
  `weight_type, race_class_raw, going_raw, source_race_key` (the key of the results page the race
  came from, for sources whose other race pages use it), `rail_setting` (JRA's turf rail position,
  `A`, `B`, `C` or `D`, from the going page's 使用コース; null when not published and for every
  non-turf race, never a guess; filled by `jra.going.attach_rail_setting`, not by the results
  parsers), `result_published_utc` (when the race's official result was first seen published,
  ticket #225; null for history without a logged time), `result_unpublished_utc` (its lower bound,
  the last logger poll that did not show the result; null when unknown: a late sighting, shown on a
  run's first poll, or no logged time). All seven are `schemas.OPTIONAL_COLUMNS['races']`:
  `scripts/check_store_rebuild.py` accepts one that a copied table lacks and the rebuild holds all
  null (HKTrack's copy has neither `rail_setting` nor the two `result_*_utc` columns).
- **runners**: the meeting keys as on races, then `horse_id, horse_no, horse_name, brand_raw`,
  jockey and trainer `*_key, *_code, *_name`, `actual_wt_lb, declared_horse_wt_lb, draw,
  placing_raw, finish_pos` (null when not placed), `placing_code, dead_heat, lbw_raw, lbw_lengths`
  (0 for the winner), `running_positions, finish_time_s, win_odds` (final, decimal including the
  stake), `is_scratched`, and `rating, gear_raw` (the rating and gear at that run, where a source
  prints them). Optional: `bracket, actual_wt_kg, horse_wt_kg, horse_wt_change_kg, last_3f_s,
  win_fav_rank, sex, age` (`schemas.OPTIONAL_COLUMNS`; `scripts/check_store_rebuild.py` accepts
  one that a copied table lacks and the rebuild holds all null). A source that weighs in kg keeps
  the exact values in the kg columns; how it fills the lb columns is that source's own rule,
  stated in its adapter.
- **dividends**: `race_id, pool` (a normalised pool code), `combination` (`"4"`, `"4,7"`,
  `"4,7,9"`), `dividend` (per the source's unit stake, from its config), `is_refund`.
- **sectionals**: `race_id, horse_id, horse_no, section_no, section_pos, section_margin_lengths,
  section_time_s, section_margin_raw, sub_split_times_s`.
- **incidents**: `race_id, horse_id` (null when unmatched), `horse_no, text`.
- **running_comments**: `race_id, horse_id, horse_no, gear_raw, comment`.
- **horses**: `horse_id, name, origin, colour, sex, import_type, sire, dam, dam_sire, is_retired,
  profile_scraped_utc`. Static attributes only: anything time-varying on a profile page is as of the
  scrape and is not a feature.
- **horse_runs**: a horse's form table, `horse_id, race_date, race_index, venue, surface,
  course_config, distance_m, going, race_class, draw, rating, trainer_name, jockey_name, lbw_raw,
  win_odds, actual_wt_lb, running_positions, finish_time_s, declared_horse_wt_lb, gear_raw,
  placing_raw, race_id`.
- **horse_pedigree**: written only for sources with pedigree pages. `sire_name, dam_name,
  dam_sire_name` as printed, their `*_norm` forms (NFKC and casefold), `sire_id, dam_id,
  dam_sire_id` (null where the page does not link them), `source_race_id, scraped_utc`. For jra
  it is netkeiba's alone: `horsetrack japan jrdb build` never writes it (#752; E37 reads it, D21).
- **jrdb_horse_pedigree** (jra, #752; `schemas.BESIDE_TABLES`, its columns the JRDB build's):
  written by `horsetrack japan jrdb build` when JRDB UKC is delivered: UKC's rows, plus the
  netkeiba `horse_pedigree` rows for horses UKC lacks, in `jrdb.pedigree.OUTPUT_COLUMNS` (the
  netkeiba-only columns dropped; see `countries/japan/jrdb/tables.py`), keyed by `horse_id`. A
  build layers the netkeiba table as it is then, never an earlier merge.
- **jrdb_pre_race**, **jrdb_post_race**: JRDB rows matched to the store's races and runners: the
  jra store's, and the jravan store's (`processed_dir("jravan")`, #909) for every race the jra
  store lacks, so the 1999-2009 deliveries match; both read with holdout days dropped, and
  `reports/jrdb-build.json` counts each table's rows per store and year (`matched_by_store`). Declared
  here: the key columns `race_id, race_date, horse_no, horse_id, race_key, jrdb_horse_id,
  matched_by`. The per-family data columns (`<family>_<column>`, from each family's spec under
  `<data dir>/jrdb/specs`) are written by `horsetrack japan jrdb build`
  (`countries/japan/jrdb/tables.py`), which also writes `jurisdiction`; a family not delivered
  still has its columns, all null. `jrdb_pre_race` also has `tyb_fetched_utc` (#603), a UTC
  timestamp: when the row's TYB archive was fetched, read from the downloader's
  `raw/jrdb/manifest.json` (`fetched_utc` of the entry whose `file` is the archive; a year pack's
  members share the pack's time; a `.txt` with no entry of its own takes that of the `.zip` of the
  same stem beside it, which `jrdb fetch` unpacked it from). Null when the manifest, the entry or its time is missing or
  unparseable; never the file's mtime. `jrdb_pre_race`'s families are KYI, CYB, JOA, TYB, KKA
  (#910; KKA prints no JRDB id, so its runners are matched by number) and OZ (#924: a race
  record exploded to one row per horse number up to its head count, `oz_runners`,
  `oz_win_odds`, `oz_place_odds`, matched by number).
- **jrdb_quinella_odds**, **jrdb_wide_odds**, **jrdb_exacta_odds** (#924): the pair slots of JRDB
  OZ, OW and OU, one row per race matched to the stores as `jrdb_races` is: `jurisdiction,
  race_id, race_date, race_key`, then each pair slot as printed, `<fam>_<stem>_<NN>_<MM>` (the
  spec names the slots; the build derives their count from the names). No head count. Written a
  row group per race day; a family not delivered gives an empty table with its columns. No
  availability rule yet (#988).
- **jrdb_races**, **jrdb_meetings** (#910): JRDB BAC (the race programme, from 1999) and KAB (the
  meeting, from 1999) records matched to the same stores, holdout days dropped; a record the
  stores do not hold is dropped, and a race printed in two deliveries keeps the later delivery's
  (a meeting, the later per printed date). `jrdb_races`: `jurisdiction, race_id, race_date` (the store's), `race_key` (as
  printed), then every BAC column as `bac_<column>` (BAC's own date is `bac_race_date`); found by
  race key as the runner tables are. `jrdb_meetings`: `jurisdiction, meeting_id`
  (`jra:<race_date>:<venue>`), `race_date, venue` (the store race's), `meeting_key` (as printed:
  venue, year, kai, hex nichi), then every KAB column as `kab_<column>`; found by the meeting key
  against the store races' source race keys (`jrdb.join.match_meetings`): the store race day of
  the key on KAB's printed date (`kab_race_date`), since a meeting postponed partway through keeps
  its key on two race days, else (blank, or no store race day of the key) the key's first store
  race day; two records landing on one (race_date, venue) keep the one printing that day, else
  the later delivery's. Written by `horsetrack
  japan jrdb build` beside the runner tables, a row group per race day; a family not delivered
  gives an empty table with its columns. Both have no availability rule yet (their frame blocks
  are `pending`).
- **track_condition** (#90): JRA's going measurements as published, `venue, race_date, surface`
  (`turf`, `dirt`), `going` (the code, as on races), `rail` (the turf course in use, `A` to `D`;
  null on dirt and when not printed), `cushion` (turf only), `moisture_goal, moisture_4c` (%),
  `published_utc` (the 発表 time printed on the page or the yearly record, not a fetch time),
  `available_utc` (= `published_utc`), `ingested_utc` (the fetch). A meeting republishes its page,
  so a key has one row per publication; `jra.track_condition.as_of` (or the as-of views) takes the
  latest at t. A value not printed is null, never 0. Parsed by `countries/japan/jra/
  track_condition.py`; the store build does not write it. #228's `jra/going_measurements.py`
  (`horsetrack japan going-backfill`, `going-live`) merges the archive PDFs (from 2018-07-27)
  and the live tabs and fragments into it, one meeting at a time: each measurement counts from its
  clock + 30 min (clock-less 2018-2024 columns: 10:00 Tokyo race day, 18:00 Tokyo Friday), a
  pre-race-day measurement belongs to the next race day, archive rows have no going, and a key's
  rows are cumulative (each row holds the latest of every value published by its time).
- **win_sales** (ticket #278): written only for sources with `win_sales` pages (JRA's: JRADB
  単勝・複勝 pages fetched by `horsetrack japan fetch-win-sales`, `jra.win_sales_fetch`, forward
  only). `race_id, race_date, venue, race_no` from the page's own date line and race number,
  `win_tickets` (the 単勝 row of the page's 発売票数 block), `win_sales_yen` (tickets x the unit
  stake, 100 yen), `is_final` (the page says 最終オッズ), `published_utc` (a live page's clock,
  dated like `official_pages.source_update_utc`; a page without a clock: its printed post time +
  30 min, or `fetched_utc` when it prints none; the owner's answer on #278), `fetched_utc` (the
  manifest's). A page without a whole-number Win figure adds no row. As-of rule: `column` on
  `published_utc` (`docs/specs/as-of.md`).
- **weather** (#831): JMA's AMeDAS hourly observations of the stations of
  `countries/japan/jma/stations.yaml`, `jurisdiction` (`jra`), `station_id` (leading zeros kept),
  `obs_utc` (the observation time), `temp_c, precip_mm, wind_ms, wind_dir_deg, sunshine_h` (null when
  missing, never NaN), `available_utc` (= `obs_utc` + `publication_lag_min` of `config/jma.yaml`),
  `ingested_utc` (the page's download time). Built at `processed/jra/weather.parquet` by
  `horsetrack japan weather build` (`countries/japan/jma/weather.py`, #925, spec
  `docs/specs/weather.md`); the store build does not write it. As-of rule: `column` on
  `available_utc`, no fallback (`docs/specs/as-of.md`); `jma.weather.read_weather_asof` reads one
  venue's station at t.

Withdrawals and placing codes differ by site: each source adapter maps its own codes before rows
reach the store, and documents the mapping.

## Read access

- `tables.read_table(source, name, columns=None, *, filters=None, development=None) ->
  pandas.DataFrame`: the declared columns (or the requested subset), in declared or requested
  order whatever the file's order, cast to their declared types. A name that is not in
  `schemas.TABLES` (case-sensitive) raises `ValueError`, as does a column the table does not
  declare. A missing file raises `FileNotFoundError` naming the table and the source. `filters=`,
  a `pyarrow.dataset` expression (it may name columns not read), is applied by the Parquet scan
  (`pyarrow.parquet.read_table(..., filters=...)`), so an excluded row never reaches the frame.
  `development=<country>` reads only that country's development rows, through
  `core.eval.holdout.read_development` (below), so a holdout row never reaches the frame; with
  both, `filters` is passed as that read's `where`, narrowing the development scan.
- `tables.connect(source) -> duckdb.DuckDBPyConnection`: an in-memory DuckDB with one view per
  declared table whose file exists for that source, named after the table. File paths are quoted
  as SQL strings, so a data directory with a `'` in it works. The views apply no holdout
  predicate: development readers do not use them.

### Development reads and the holdout (#415)

The development readers take two routes over one open handle (`pyarrow.memory_map`) of the
table's file. The speed study's `studies/speed_run.read_inputs`, through
`tables.read_table(..., development=...)`, reads through
`core.eval.holdout.read_development(handle, country, ...)`, which scans the handle with
`pyarrow.parquet.read_table(..., pre_buffer=False)` (#510: each column chunk read on its own, so
no coalesced read spans a row group the scan skips). A study may also open its own handle
(`pyarrow.OSFile`, as `research.spread_scan` reads `final_odds`) and call `read_development` on
it. `countries/japan/models/v0/store.read_store_table` builds the same
predicate with `core.eval.holdout.file_development_filter` on the handle and scans a `ds.dataset`
of the file's path on a one-file read-only filesystem whose file is that handle (read by byte
range, never as a buffer of the whole file), so its read is a dataset scan with the predicate as
its filter, its rows in file order, and without pre-buffering (each column chunk read on its own,
so no coalesced read spans a row group the scan skips). Either way the predicate first narrows the
requested range to the file's own first and last race_date: from each row group's footer
statistics, or, for a row group written without them, by one Acero plan over those row groups
together (a scan of race_date, without pre-buffering, a projection and a min/max aggregate of
the in-range days with a null count), so the file is scanned once for its bounds and only the
two bounds and the count,
never a race_date column, reach Python. An open-ended read (`end=date.max`, as several callers
pass) so asks the holdout rule only about the days the file can hold, and a range outside the
file returns no row. The price-era guard of `read_store_table` checks the requested start,
before this narrowing. The predicate is then `development_filter(country, start, end)`: the
narrowed inclusive range minus the holdout days, built from the calendar and the committed
`holdout.yaml`, never from the rows. A null race_date is not a development row; `read_table`
(`dated=True` on `read_development`) refuses a table with one, `ValueError` before any row is
read (the null count comes from the footers or the same bounds scan), rather than dropping it,
so the speed study never runs on an incomplete field. Bounds and scan read one snapshot: a file
atomically replaced at its path (`os.replace`, as a rebuild does) during the read is read as it
was. No table or record batch the scan returns holds a holdout row. What is skipped on disk is
narrower: Parquet prunes a row group only from its min/max statistics, so a row group holding
both rows the scan needs and rows it excludes (a development and a holdout day, say 2026-12-02
and 2026-12-03) is still read and decoded, and its excluded rows are dropped by the scan's
filter before a table is built. A multi-day group after the holdout start is not necessarily
such a group: 2026-12-03 and 12-04 are both holdout days. The jravan builders write
`final_odds`, `pool_votes`, `races` and `runners` with one row group per race day (#502:
`jravan.records.write_days`, each group's race_date statistics one day with no null), so
`read_development`, `read_table(..., development=...)` and `read_store_table` there skip every
holdout day's group from the footer alone and read no byte of it (D14, #510); a store built
before #502 (a group per year) reads as described above until it is rebuilt. The core store
build (`core.store.build._write_tables`, "Build" below) writes the netkeiba `jra` store's
`meetings`, `races`, `runners` and `win_sales` the same way, a row group per run of one race day
in each table's sorted order (#510), so once rebuilt the same three readers skip every holdout
day's group there byte-for-byte; every model study reads that store (`read_store_table`'s
default source). A `jra` store built before #510 holds each table in one row group, so its
holdout rows are still decoded and dropped by the scan's filter until it is rebuilt.
#908 writes the frame's other sources the same way, a row group per race day: the JRDB tables
`jrdb_pre_race`, `jrdb_post_race`, `jrdb_races` and `jrdb_meetings` (`jrdb.tables`, the last two
#910; the odds tables too, #924) and `jrdb_workouts`
(`handicap.workouts`) in the `jra` store, and the jravan `career_counts` (a group per day, not
per month as before); so `read_store_table` there skips every holdout day's group too. The
jravan `dividends`, which has no race_date, is written a row group per race day of its race_id
order (each group's race_id statistics within one day), and its development read
`jravan.dividends.read_dividends(race_dates, columns=...)` reads only the groups whose race_id
statistics span a development day asked, so a holdout day's group is skipped from the footer as
well.
`horse_runs` (horse_id first), the jra store's `dividends` and the other undated tables keep
groups mixing days (follow-up #678). One group per day costs footer size and read
time (measured once for #510, pyarrow 25, on a synthetic jra store of 1,762 days: 741,183
runners, 57,036 races, 4,738 meetings): the runners footer grows from 20 KB to 7.0 MB, races
from 15 KB to 5.0 MB and meetings from 4 KB to 1.2 MB, and a price-era `read_store_table` of
four runner columns from about 50 ms to about 330 ms. Every store table
is Parquet; the other files under `$HORSETRACK_DATA_DIR` (the ingest manifest, JSONL logs, the
raw page cache) have no row-group statistics and are not development reads. `LockedHoldout.open`
remains the only way to holdout rows.

## Build

`build.build_tables(source, *, page_types=None, workers=None, limit=None) -> BuildSummary` turns
the ingest manifest and the raw page cache into the tables above (`core/store/build.py`, ported
from HKTrack). It does no HTTP and only ever reads the manifest (opened read-only, so a live
backfill can keep writing).

- **Input**: the manifest rows with status `fetched` or `abandoned` and a sha256
  (`build.read_manifest(source)`), in `(page_type, key)` order. A page whose raw file is missing,
  is not valid gzip or is not the body the manifest recorded is listed as unreadable.
- **Parsing**: a page is parsed again only when its sha256 or its parser version
  (`parse_worker.parser_version`) differs from the parse cache's (`interim_dir(source)/
  parse_cache.sqlite`). Failures are never cached. With `workers >= 2` and at least 64 stale pages
  the pages go to spawned worker processes; a worker that dies is a `RuntimeError`.
  `page_types` and `limit` (pages per type, newest keys first) restrict what a run parses, never
  what it assembles: the tables always hold every cached page that still matches the manifest, so
  a partial run never drops rows an earlier run parsed.
- **Page types feed tables** as `schemas.FED_BY` says (`fixture` and `results` feed `meetings`;
  `results` races, runners, dividends, incidents; `sectional` sectionals; `corunning`
  running_comments; `horse` horses and horse_runs; `pedigree_card` horse_pedigree; `win_sales`
  win_sales). Any other
  page type, or one whose adapter has no parser version, is skipped and counted.
- **Assembly**: pages whose parser flags a key mismatch are dropped, with every page sharing that
  key. Two pages claiming one race: the smaller page key wins; one horse: the latest
  `profile_scraped_utc` wins; the loser's rows leave every table its page type feeds. Races and
  runners get `meeting_id, race_date, venue, race_no` from the race id and a `season` label
  (`YYYY/YY`) starting in the month of the adapter's optional `season_start_month()` hook
  (default 1). Races take `result_published_utc` from the adapter's optional
  `result_published_utc()` hook (race_id -> aware datetime, stored as that instant in UTC; JRA's
  reads the odds logger's `<VENUE>.results.json` sidecars, `docs/specs/odds-log.md`): a race it
  does not name is null, a race_id no page holds adds no row, and an adapter without the hook gets
  an all-null column. `result_unpublished_utc` comes the same way, independently, from the
  optional `result_unpublished_utc()` hook (JRA's: the bounded races of the same sidecars only).
  Meetings start from the calendar pages (the newer page wins) and are upgraded by
  the results: `run`, `abandoned`, or `scheduled` without results. Runners take `rating` and
  `gear_raw` from `horse_runs` on `(horse_id, race_date)`, withdrawals excluded and one run per
  key. `horse_pedigree` keeps one row per horse, each column's first non-null value, newest
  card first. `win_sales` keeps one row per `(race_id, published_utc)`, the latest `fetched_utc`
  (`schemas.LATEST_FETCH`): a publication fetched twice is one row. A bad cell becomes null, never a broken build.
- **Output**: the nine tables fed by `fixture` .. `horse` on every build, `horse_pedigree` and
  `win_sales` only when the manifest holds their pages (`schemas.SOURCE_TABLES`), never the JRDB
  tables; each
  written to a tmp file and moved into place. A table whose declared sort leads with its day
  (`race_id` or `race_date`) and that has a `race_date` column (`meetings`, `races`, `runners`,
  `win_sales`) is written a row group per maximal run of one race day in its sorted row order
  (#510: no re-sort, so a day whose rows came in several runs would span several groups; rows
  without a day sit in groups of their own); each group's race_date statistics record its one
  day with no null. `horse_runs` (horse_id first) and the tables without a day keep the
  writer's default row groups (follow-up #678). `processed_dir(source)/_build.json` holds the
  summary's fields (page counts, failures, rows per table, enrichment stats, `snapshot_id`: sha1
  over the included pages' `(page_type, key, sha256)`) plus `built_utc`; a report goes to
  `reports_dir()/store-build-<source>.md`.
- **Byte-stable**: two builds of the same inputs write identical Parquet bytes; `_build.json`
  differs only in `built_utc` and `seconds`.

## The WIN5 history (ticket #135)

`processed_dir("jra")/win5.parquet`, one row per WIN5 day (sort key `race_date`), written by
`horsetrack japan win5-history` (`countries/japan/research/win5_backfill.py`) from netkeiba's
per-day WIN5 pages through `core.ingest` (raw pages under `raw/jra/win5_year` and
`raw/jra/win5_day`), outside the store build. Columns: `race_date, pool_yen` (sales),
`carryover_in_yen` (from the previous WIN5; 0 when none), `carryover_out_yen` (to the next; 0 when
none), `winning_tickets` (over every winning combination), `dividend_yen` (per 100 yen, the
largest over the combinations; null when nobody hit), `payout_yen` (the yen paid: dividend x
tickets summed over the combinations; 0 when nobody hit), `winning_combinations` (more than 1 on a
dead-heat day; 0 when nobody hit), `hit`, `pool_ev` (`(pool * 0.70 + carryover_in) / pool`). Read
with `research.win5.read_history()`. `research.win5.payout_mismatches(table)` names the days whose
`payout_yen + carryover_out_yen` is not `pool * (1 - takeout) + carryover_in_yen` at the day's own
WIN5 takeout (boosts applied) within 10 yen per winning ticket; days before 2014-06-07 are skipped.
Holdout days are in the table; no analysis reads them (`score_study` drops them).

The command appends (#325): it reads the table already there, adds the days of the run that are new
(`research.win5.append_history`; a day whose figures differ from the table's stops the run, the
table untouched) and writes it back, so each run on a new WIN5 day grows the sample. Holdout days
(`is_holdout_day`) are not fetched or added. It prints `added_days`, the days per carryover bin of
`config/win5_study.yaml` (`bin_<lo>_<hi>=<n>`, `research.win5.bin_counts`, the scorer's own
binning) and `holdout_days`; the sample is only grown here, a re-score is a new pre-registered
family.

A year list (`raw/jra/win5_year`) counts as final only when its cached copy was fetched after the
year ended (1 January JST of the next year); an earlier copy, and the current year's, is fetched
again. `research.win5.carryover_chain_breaks(table)` names the days that break the carryover chain
(a no-winner day with no carryover out, or a carryover in that is not the previous row's carryover
out; a capped winner's carryover out is not a break); the command prints their count as
`carryover_breaks=<n>` and lists them, and does not change its exit code for them.

## The jravan source

`processed/jravan/` holds the store's tables for the JRA-VAN DataLab export (the JV-Data files under
`raw/jravan/`, #196), written by the commands `horsetrack japan jravan ...`
(`countries/japan/jravan/`, epic #359). It is not written by `build.build_tables`: there is no
manifest and no page cache, the parsers read the export's records directly, and `build_tables`
does not accept the key. The tables, their columns, the mapping from JV-Data and the builds'
rules are in [docs/specs/jravan.md](jravan.md); this section says only how they sit beside the
store's.

- **Shared tables** are in `schemas.TABLES` with the declared columns, so `read_table`,
  `connect` and `models/v0/store.read_store_table(..., source="jravan")` serve them like another
  source's: `meetings`, `races`, `runners`, `dividends`, `horses`, `horse_pedigree`. JRA venues
  only (JV-Data venue codes 01-10). Where JV-Data has no value the column is null, never a guess
  (e.g. `rating`, `gear_raw` and `brand_raw` on runners).
- **Form tables** (#377): `form_races` and `form_runners` hold the NAR and overseas races and
  runners of the export in the `races` and `runners` schemas, `jurisdiction` `nar` or `overseas`
  and ids `<jurisdiction>:<YYYY-MM-DD>:<JV-Data venue code>:<NN>`. Horse form only: the jravan
  `horse_runs` reads them (`win_odds` null) and no betting reader names them (D20).
- **Jravan-only tables** are outside `schemas.TABLES`: `final_odds`, `pool_votes` (final odds and
  pool votes per combination), `jockeys`, `trainers` (the masters), `breeding_horses`, `produce`
  and `lineages` (bloodlines), and `workouts` (the HC and WC workouts, #229). Each is a Parquet file in `processed/jravan/` whose schema is
  its builder module's, so `read_table` and `connect` refuse or ignore them; a reader opens the
  file itself.
- **`processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet`**: the time-series odds, one file per
  race day in the odds log's own schema (`logger.compact.SCHEMA`, `docs/specs/odds-log.md`), so
  the readers of the logger's days read these too.
- **Availability**: every table above has a rule in `availability.yaml` (`countries/japan/config/
  availability.yaml`, docs/specs/as-of.md), the shared ones by their own entries and the
  jravan-only ones by the owner's request on #376: `final_odds` and `pool_votes` are `label_only`,
  `jockeys` and `trainers` are `current_value` with `in_view`, `breeding_horses`, `produce` and
  `lineages` are `static`. `workouts` has no entry: its readers (`handicap/workouts_jravan.py`)
  apply their own publication rule (#229). A table without an entry is refused by the as-of views, so no
  jravan-only table is readable at t by accident. The dump of unmapped families
  (`interim/jravan/records/`) is not a store table and has no rule.
- **Guards**: the holdout (D14) and D10 apply to a jravan read as to any other: `read_store_table`
  drops holdout days and refuses a price read before 2014-06-07 (D10) whatever the source. D10 was amended
  2026-11-29 (#804, owner decision 3d, full era term; `docs/problem-statement.md`): since #805 a read with
  `full_era=True` may start before 2014-06-07 (holdout days still dropped), `price_era` and `with_era` give the
  era term (`era_pre_reform`), and pre-2014 returns are measured at their own takeout
  (`takeout.payout_rate`, from `research/pre_reform_takeout.py`'s rates). The default read still refuses, so
  every family frozen under the original D10 reads exactly as frozen.

## The Team-Nave odds history (ticket #1129)

`teamnave_odds` is Team-Nave's GAMBLE-OS odds history for the JRA races from 2020-09-26, built by
`horsetrack japan teamnave build` (`countries/japan/teamnave/tables.py`) from the raw replies the
fetch keeps (`docs/specs/teamnave.md`). Like the jravan-only tables it is outside
`schemas.TABLES` and outside `build.build_tables`: `read_table` and `connect` do not serve it, a
reader opens its files itself, and it has no rule in `availability.yaml` yet, so the as-of views
refuse it. It is its own table, not merged with the jravan or logger odds (the owner's scope of
2026-12-04; a frame block is #1130).

- **Layout**: one Parquet file per kind and year,
  `processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet`, `<KIND>` the Team-Nave kind (`TAN`,
  `FUKU`, `UMAFUKU`, `WAKU`, `WIDE`, `UMATAN`, `SANFUKU`; `SANTAN` not pulled, #1131), the year
  the race day's. Each file is rewritten whole by a build, atomically.
- **Grain**: one row per race x kind x snapshot x combination, a day's races in race id order and
  each reply's rows in its own order.
- **Columns**: `race_id` (the store's, `jra:<YYYY-MM-DD>:<venue>:<NN>`), `race_date` (date32, the
  local race day), `kind`, `seq` (int32, the snapshot's 0-based index in the reply; Place's and
  Wide's min and max lists are parallel), `stamp_label` (the snapshot's `rlsdttm` as served: the
  JST board stamp `YYYYMMDDHHMM`, `PRE-LAST-ODDS` or `LAST-ODDS`), `stamp_utc` (timestamp[us,
  UTC], the stamp in UTC; null for the two labels), `combination` (horse or bracket numbers
  unpadded and comma-joined in the reply's order: `"3"`, `"1,2"`, Exacta's `"2,1"`, `"1,2,3"`),
  `odds` (float64; Place's and Wide's minimum), `odds_hi` (float64; Place's and Wide's maximum,
  null for every other kind), `scratched` (bool), `is_holdout_day` (bool).
- **Missing values**: an unpriced combination (a zero price however spelt: `"0"`, `"0.0"`, `"00"`)
  has null odds, a scratched one (`取消`) null odds and `scratched` true; a combination the reply
  leaves blank (`""`) has no row, and a pool not sold (a reply with no combination) no row at all.
- **Holdout days**: downloaded (the owner's decision of 2026-12-04: a download, not an opening)
  and flagged: `is_holdout_day` is `core.eval.holdout.is_holdout_day("japan", race_date)` at
  build. The files are written one row group per race day, so
  `core.eval.holdout.read_development` skips a holdout day's group from the footer, unread; every
  reader keeps holdout rows out unless a `LockedHoldout.open` is on record.
- **Vendor gaps**: the days and races the vendor documents without a full history
  (`config/teamnave.yaml`, `teamnave.gaps.vendor_gap`) hold what it served (often only
  `LAST-ODDS`); no row is made up for them, and a gap is missing data, never "no change".
- **Withheld**: `teamnave` is in `WITHHELD_SOURCES`; the table and every report built on it stay
  under `$HORSETRACK_DATA_DIR`.

## Not here yet

Upcoming race cards and the odds snapshots (`docs/specs/odds-log.md`) are outside this spec.
The one reader of the cards here is `horsetrack japan jrdb build` (#186): it joins JRDB rows to
every `processed_dir("jra")/upcoming/<meeting>/` holding both `races.parquet` and
`racecard_runners.parquet` as well as to history, so not-yet-run races reach `jrdb_pre_race`.

The post-build reconciliation checks live in `core/store/checks.py` (`run_checks(source, config=...)`,
ported from HKTrack with its tolerances); the report goes to `reports_dir()/store-check-<source>.md`.
