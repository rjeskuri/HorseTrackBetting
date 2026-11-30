# JRA-VAN DataLab (JV-Data)

Code: `src/horsetrack/countries/japan/jravan/`. Source key: `jravan` (the store's source, the
registry source, `paths.raw_dir('jravan')`). Epic #359.

## Where the data and the specification live

Both are licensed (D21) and stay under `$HORSETRACK_DATA_DIR`, never in git, a ticket or a PR;
outputs built on them carry counts, dates and rates only and go through `write_report`. This
spec states rules, schemas and commands: what a run on the export found, as a figure or in words
(that something holds for every record, or for none), is withheld (D21), in the private reports
each run's section names.

- The export (#196): `raw/jravan/`, with its `README.md` and `manifest.json`.
  `stored/<DATASPEC>/<RT>/<YYYY>.jvd` (or `all.jvd`) and
  `timeseries/0B41|0B42/<YYYY>/<YYYYMMDD>.jvd` (0B41 holds O1 records, 0B42 O2). One record per
  CRLF line, cp932, the first 2 bytes the record type. `probe/`, `stored_shift/` and `_incoming/`
  are not part of the export.
- The JV-Data 4.9.0.1 specification workbook: `specs/jravan/JV-Data4901.xlsx`, placed by the
  owner. It is a precondition, not an owner step: `horsetrack japan jravan check` fails, naming the
  path, when it is absent.

## What is built

Every command below is `horsetrack japan jravan <command>`, reads `raw/jravan/` and, apart from
`check`, `dump`, `reconcile` and `card-versions`, writes the `jravan` source's tables under
`processed/jravan/` (how they sit beside the store's: docs/specs/store.md, "The jravan source").
None of it runs on its own: there is no scheduler, no manifest and no fetcher, and a rebuild is a
command run by hand. The same inputs give the same bytes.

| command | module | writes | table kind | availability rule (docs/specs/as-of.md) |
|---|---|---|---|---|
| `check` | `check.py` | nothing | the workbook against the export | n/a |
| `races` | `races.py` | `races`, `meetings` | store tables | those of `races`, `meetings` |
| `race-extras` | `race_extras.py` | `race_extras` | jravan-only | `offset` on `race_date`, 00:00 JST (#916); `ra_weather_code`, `ra_turf_going_code`, `ra_dirt_going_code` and `weather` gated to `post_utc - 60 min` of their race (read from `races` by `race_id`); the result items `label_columns`. The frame's `race_extra` and `race_extra_going` blocks are `avail` (#911) |
| `runners` | `runners.py` | `runners`; fills `races.finish_time_s` | store table | that of `runners` |
| `runner-extras` | `runner_extras.py` | `runner_extras` | jravan-only | `offset` on `race_date`, 00:00 JST, the card's rule (#916); the result items `label_columns`. The frame's `runner_extra` block is `avail` (#912) |
| `dividends` | `dividends.py` | `dividends` | store table | that of `dividends` |
| `final-odds` | `odds.py` | `final_odds` | jravan-only | `label_only` |
| `votes` | `votes.py` | `pool_votes` | jravan-only | `label_only` |
| `career-counts` | `career_counts.py` | `career_counts` | jravan-only | `offset` on `race_date`, `offset_min: 0` (#407); versions made after the race date dropped |
| `timeseries` | `timeseries.py` | `odds_timeseries/<YYYY-MM-DD>.parquet` | the odds log's schema | that of `odds_timeseries` |
| `masters` | `masters.py` | `horses`, `horse_pedigree`; `jockeys`, `trainers` | store tables; jravan-only | `horses` refused, `horse_pedigree` `static`; `current_value` with `in_view` |
| `people` | `people.py` | `horse_extras`, `owners`, `breeders` | jravan-only | `horse_extras` `static`; `owners` and `breeders` `current_value` with `in_view`, the jockey and trainer masters' rule, their look-ahead accepted (#916). The frame's `horse_extra`, `owner_master` and `breeder_master` blocks are `static` (#913) |
| `bloodlines` | `bloodlines.py` | `breeding_horses`, `produce`, `lineages` | jravan-only | `static` |
| `sales` | `sales.py` | `sales` | jravan-only | `column` on `available_utc` (00:00 JST of the day after `sale_end`), each row from then (#916). The frame's `sale` block is `avail` (#914) |
| `exclusions` | `exclusions.py` | `exclusions` | jravan-only | `offset` on `race_date`, 00:00 JST (#405) |
| `mining` | `mining.py` | `mining_predictions` | jravan-only | `column` on `created_utc` (the owner's rule C, #406) |
| `workouts` | `handicap/workouts_jravan.py` | `workouts` | jravan-only | none: its readers apply the module's own publication rule (#229), and the as-of views refuse it |
| `dump` | `dump.py` | `interim/jravan/records/` | not tables | none |
| `reconcile` | `reconcile.py` | `reports/jravan-reconcile.md` | not a table | n/a |
| `card-versions` | `card_versions.py` | `reports/jravan-card-versions.json` only | not a table | n/a |

Order: `races` before `runners` (which rewrites the races file's `finish_time_s`); `races` and
`dividends` before `timeseries`, whose `post_utc`, `minutes_to_post`, `dividend` and `is_refund`
are null without them. The helper modules
are `spec.py` (the workbook), `records.py` (decoding and the output helpers) and `keys.py` (race
keys and times). Every command's report goes through `write_report` and carries counts only.
The jravan-only tables are outside `schemas.TABLES`: `read_table` refuses them, and a reader opens
their Parquet file itself.

## Layouts (#361)

`horsetrack.countries.japan.jravan.spec` reads the workbook at run time, so the repository holds
no field offset, length, repeat count, description or code-table text:

- `spec_path()`: `<data dir>/specs/jravan/JV-Data4901.xlsx`, resolved on every call. Every reader
  raises `FileNotFoundError` naming it when the file is missing.
- `record_types(path=None) -> dict[str, int]`: record type ID to record length in bytes (CRLF
  included), for every section, without validating the layouts.
- `record_spec(record_type, path=None) -> RecordSpec`: the section's `Item`s (name, 1-based
  start, bytes of one occurrence, repeat, key flag, initial value, description, sub-items; a
  sub-item's start is relative to its group). It validates only its own section, so a section no
  parser uses (the real-time records) never stops a read: the items cover bytes 1 to the length
  (a repeated item spans repeat x length), each group's sub-items cover its width, with no gap or
  overlap, and the last item is the 2-byte record separator; otherwise a `ValueError` naming the
  record type and the item. An unknown type is a `LookupError`.
- `code_table(key, path=None) -> CodeTable`: by 4-digit number (`'2010'`) or name; `values` maps
  each code to its first content column, `extra` to the other columns in order.

The workbook is read with `zipfile` and `xml.etree` (shared strings without their phonetic runs,
inline strings, numbers as their cached values), the sheets `フォーマット` and `コード表` found by
name through `xl/workbook.xml` and its rels, and cached per (path, size, mtime_ns). Names lose
their phonetic text, every half- and full-width space and a surrounding `< >`. On the format sheet
a section runs from a `レコード長` title row to the next; rows whose column B is not an item number
and that are not sub-items (the header, labels, notes, blanks) are skipped, and a sub-item with no
position follows on from the one before it. The record type ID is the two characters quoted at the
start of item 1's description. On the code sheet a table runs from a `NNNN．name` title row to the
next; a code longer than the table's width is a note, not a code.

`horsetrack japan jravan check` loads the workbook, then for every `stored/<DATASPEC>/<RT>` folder
and `timeseries/0B41` and `0B42` (when present) checks that the layout validates and that its
length equals the byte width of the first record of the folder's first `.jvd` file. It prints one
line per folder (`stored/RACE/RA: ok, <n> files`, or the failure with both widths) and a summary,
and exits 1 on any failure, a missing workbook or a missing export. It reads only each first line
and prints no record content.

## Decoding (#362)

`horsetrack.countries.japan.jravan.records` turns a record type's bytes into named byte arrays,
so each family maps fields instead of slicing bytes:

- `decode(data, spec) -> dict[str, ndarray]`: the records become one uint8 matrix and every leaf
  item a fixed-width view of its columns, an `S<length>` array. Keys are a top-level item's name
  (`開催年`) or `group/sub` (`単勝オッズ/オッズ`); a name that occurs again at the same level is
  `name#2`, `name#3` (inside a group too). Shapes are (n,), (n, repeat) or
  (n, repeat, sub-repeat), a repeat of 1 adding no axis. Items named `予備` (at any level) and
  the record separator (the layout's last item) are left out. Records split on LF (a CR before it
  is dropped), empty lines are skipped, and the last record may lack its separator. A record that
  is not `spec.length - 2` bytes is a `RecordLengthError` (a `ValueError` with `record_type`,
  `record` (1-based), `length` and `expected`); one of the right width that does not start with
  the record type is a `RecordTypeError` (a `ValueError` with `record_type`, `record` and
  `found`). `leaf_axes(spec)` gives each key, in layout order, with its number of repeat axes.
- `iter_file(path, spec, *, chunk_records=20_000)`: the same dicts, lazily, for at most
  `chunk_records` records each and at most `CHUNK_BYTES` (`16 MiB`) of records, so a multi-GB H6
  or CK file streams in constant memory (about 300 MB above the interpreter on a 2.4 GB synthetic
  file of 100 KB records). Record numbers in errors count the whole file.
- `text(raw)` (cp932, half- and full-width spaces trimmed at both ends, blank is None),
  `integer(raw)` (digits with an optional sign and space padding as float64, anything else such
  as `----`, `****`, blank or `12A4` is NaN) and `scaled(raw, places)` (`integer` with implied
  decimals: `b'0123'`, 1 is 12.3). Each converts every distinct value once and keeps the input's
  shape.
- `latest_versions(frame, key, *, created='データ作成年月日', kubun='データ区分')`: one row per
  key, the latest creation date (a tie goes to the later row); a key whose kept row is a deletion
  (`kubun` `'0'`) is dropped. Kept rows stay in input order with their index labels.
- Row groups by day (#502): `day_slices(table)` cuts a table into one zero-copy slice per
  `race_date`, days ascending, the rows without a day last, each day's rows in table order (a
  table whose days do not already ascend is first stably sorted by `race_date`);
  `write_days(writer, table)` writes each slice as its own row group, so its race_date statistics
  record that one day. `final_odds`, `pool_votes`, `races`, `runners` and `career_counts` (#908)
  are written so, and `read_store_table` skips a holdout day's group from the footer
  (docs/specs/store.md). Both take `days=`, a date32 per row standing in for `race_date` in a
  table without one (`dividends`, its race ids' days, #908).
- Output helpers every family uses: `write_parquet(table, path, *, by_day=False, days=None)`
  writes through a tmp file in the same folder and `os.replace` (zstd, no wall-clock metadata, so
  the same table gives the same bytes; with `by_day`, as `races` and `runners` ask, or `days`, as
  `dividends` does, through `write_days`, else the writer's default row groups); `BuildReport(name, counts, by_year, unmapped, failures)` with `to_json()` (sorted keys,
  counts and codes only, no record content); `write_build_report(report)` writes
  `<reports dir>/jravan-<name>.json` through `core.eval.reports.write_report` with
  `sources=('jravan',)`, which refuses a path inside the repository.

`horsetrack.countries.japan.jravan.keys` maps race keys and times to the store's:

- `race_id(year, mmdd, venue_code, race_no)`: the jra store's id, `jra:2026-11-28:KYO:11`
  (`jra.netkeiba.common.store_race_id`), the venue's short code looked up by number in
  `config/jra.yaml`; `meeting_id(year, mmdd, venue_code)`: `jra:2026-11-28:KYO`. None for a venue
  outside JRA, an invalid date or race number.
- `source_race_key(year, venue_code, kai, nichi, race_no)`: the 12-digit netkeiba race id
  (`202608050711`) the jra store keeps in `races.source_race_key`; None for a non-JRA venue or a
  malformed part.
- `jurisdiction(venue_code)`: `'jra'` for 01-10, `'nar'` for any other two-digit number,
  `'overseas'` for any other non-blank code, None for `'00'` or blank.
- `form_race_id(year, mmdd, venue_code, race_no)` (#377): `<jurisdiction>:<YYYY-MM-DD>:<code>:<NN>`
  for a NAR or overseas venue, the code as JV-Data writes it (`overseas:2025-10-05:A4:09`);
  `form_meeting_id` the same without the race. Race number `00`, which JV-Data writes for some
  overseas races, is a race of its own (`overseas:2025-10-05:A4:00`); `race_id` keeps refusing it.
  None for a JRA venue, one without a jurisdiction, an invalid date or a race number that is not
  two digits.
- `announced_utc(year, race_mmdd, mmddhhmm)`: a JST minute (UTC+9, no DST) as an aware UTC
  datetime; a month after the race's month is in the year before (a December announcement for a
  January race). None for `00000000`, blank or an invalid time.
- `post_time_local(hhmm)`: `'HH:MM'`, zero-padded, JST wall clock (the netkeiba results parser
  keeps the page's text, which may read `9:50`); None for `0000`, blank or an invalid time.

## RA: races and meetings (#364)

`horsetrack.countries.japan.jravan.races`; `horsetrack japan jravan races [--year YYYY ...]`.

- `build_races(*, years=None, raw=None, out=None)` reads `stored/RACE/RA/<YYYY>.jvd` one year at
  a time (only the items it maps), keeps one version per race (`records.latest_versions` on the
  layout's key items), keeps the JRA venues (01-10) and writes `processed/jravan/races.parquet`
  (sorted by `race_id`, one row group per race day) and `meetings.parquet` (by `race_date`,
  `venue`) in the store's columns and types. The same inputs give the same bytes. The report, `<reports dir>/jravan-races.json`,
  holds per year `records`, `versions_dropped`, `deletions`, `races_written`, `non_jra_nar`,
  `non_jra_overseas`, `non_jra_unknown`, `unmapped` (a count) and `form_without_id` (the kept NAR
  and overseas races with no form id, so in no table), and `unmapped` as store column
  (`race_class`, `weight_type`, `surface`, `going`) -> code -> count over the races written.
- Columns use the jra store's vocabulary (`jra/netkeiba/parse_results.py`): ids and keys from
  `keys.py`; `season` the calendar-year label; `race_class` from the youngest-age condition code,
  then the grade for an open or unknown class (jump grades as their flat code); `surface` and
  `course_config` from the track code; `going` from the going code of the race's own surface
  (turf for a jump race); `prize` the winner's prize in yen; `split_times_s` cumulative leader
  times (blank and zero laps dropped); `status` `abandoned` for data kubun 9, else `run`;
  `rail_setting` the course letter A-D of a turf race, else null. `race_index`, `rating_*`,
  `finish_time_s` and the `result_*_utc` columns are null. Each mapping's code values are
  constants in `races.py`; a code a mapping lacks is null and counted. A blank or all-zero
  code is JV-Data's "unset": null (its `*_raw` column too), counted only on a race that was run.
- NAR and overseas races (#377), kept the same way, go to `processed/jravan/form_races.parquet`
  in the `races` schema (no meetings): `jurisdiction` `nar` or `overseas`, ids from
  `keys.form_race_id` (`nar:2025-06-01:30:01`), `venue` the JV-Data code. Horse form only; their
  codes stay out of the report's `unmapped`, and a venue without a jurisdiction is written nowhere.
  A build with no NAR or overseas race writes no `form_races.parquet` (and removes an earlier one);
  the same holds for `form_runners.parquet`.
- Meetings: one row per `meeting_id`, `run` when any race ran, else `abandoned`; `day_night` and
  `surface_mix` null.

The run on the export: `horsetrack japan jravan races`, run 2026-11-26. Every count, span, share
and rate of it is withheld (D21), in two files under `$HORSETRACK_DATA_DIR/reports/`. The build
report `jravan-races.json` holds the counts listed above, per year and in total (the total also
`years`, the year files read), and the unmapped codes per column with their counts.
`jravan-spec-figures.md` holds the removed text: the per-year table, the races and meetings
written and the abandoned ones, the race-id uniqueness and the surface coverage, the unmapped
codes per column with their years and counts, the races with a course letter outside A-D, and the
races without a post time. Not counted (`rail_setting` is not a counted column): a turf course
letter other than A-D, such as `A1` or `A2`, gives a null `rail_setting`, and a race without a
post time a null `post_time_local`.

## Race extras: the RA items races does not map (#911)

`horsetrack.countries.japan.jravan.race_extras`; `horsetrack japan jravan race-extras [--year
YYYY ...]`. Every RA item but the record type ID is a column of `races` or of `race_extras`.

- `race_extras.yaml` (committed) maps each RA item, keyed as `records.decode` keys it (the item
  name, `group/sub`, `name#k`), to an ASCII `column` (`ra_` + a name), a `kind` and a `dtype`.
  The kinds: `card` (names, codes, conditions by age, prizes, the registered horses, the values
  before a change), `going` (天候コード, 芝馬場状態コード, ダート馬場状態コード) and `result` (入線頭数,
  障害マイルタイム, the front and back 3F and 4F, the コーナー通過順位 sub-items, レコード更新区分).
  The items `races.py` maps with a loss are listed too, so their raw values sit beside the mapped
  ones: グレードコード, 重量種別コード (an unknown code gives a null `weight_type`), 競走条件コード最若年条件
  (`000` gives a null `race_class_raw`), トラックコード, コース区分 (`ra_course_code`: `rail_setting`
  keeps only a turf race's A-D, so a jump race's letter is here alone), 本賞金 (`prize` keeps the
  winner's), 発走時刻 (`ra_post_time`: an invalid time gives a null `post_time_local`) and the two
  going codes. The rest of `races.ITEMS` maps without a loss: 競走名本題 trimmed, 距離 and 出走頭数
  as integers, ラップタイム as cumulative splits (only the unused zero laps dropped).
  `extras_from_records` and `build_race_extras` refuse,
  naming it, an item that neither `races.ITEMS` nor the mapping holds.
- Values are raw: a `string` item is its text as printed (trimmed, blank null), an `int64` item
  its digits in the layout's own unit (prizes in 100 yen, furlong splits in tenths of a second),
  a `list<...>` item its occurrences in layout order (a blank occurrence null). A going code that
  is blank or all zeros is JV-Data's unset: null.
- `weather` translates 天候コード: `1` FINE, `2` CLOUDY, `3` RAIN, `4` LIGHT RAIN, `5` SNOW, `6`
  LIGHT SNOW (#402). An unset code gives null in both columns; a code outside the table keeps its
  raw value with `weather` null and is counted in the report's `unmapped`.
- `build_race_extras(*, years=None, raw=None, out=None)` reads `stored/RACE/RA/<YYYY>.jvd` one
  year at a time (the key items and the mapped items only), keeps the races `build_races` keeps
  (latest version, JRA venues, a race id) and writes `processed/jravan/race_extras.parquet`:
  `race_id`, `race_date`, the mapping's columns in file order, then `weather`, sorted by
  `race_id`, one row group per race day, the same bytes for the same inputs. It never writes
  `races.parquet`. The report, `<reports dir>/jravan-race_extras.json`, holds per year `records`,
  `versions_dropped`, `deletions`, `non_jra` and `races_written`, and the weather codes outside
  the table with their counts.

## SE: runners (#365)

`horsetrack.countries.japan.jravan.runners`; `horsetrack japan jravan runners [--year YYYY ...]`.

- `build_runners(*, years=None, raw=None, out=None)` reads `stored/RACE/SE/<YYYY>.jvd` one year
  at a time (only the items it maps), keeps one version per runner (`records.latest_versions` on
  the layout's key items: the race key, 馬番 and 血統登録番号), keeps the JRA venues (01-10) and
  writes `processed/jravan/runners.parquet` in the store's columns and types, sorted by
  (`race_id`, `horse_no`, `horse_id`), one row group per race day. It then sets `finish_time_s`
  in `<out>/races.parquet` to the time of each race's `finish_pos` 1 runner (the lower horse
  number on a dead heat, null for a race without one) and rewrites that file whole, every other
  column and its row group per race day unchanged; a missing races
  file is a `FileNotFoundError` before anything is read (build the races first). The same inputs
  give the same bytes, and a second fill changes nothing. The report,
  `<reports dir>/jravan-runners.json`, holds per year `records`, `versions_dropped`, `deletions`,
  `runners_written`, `non_jra_nar`, `non_jra_overseas`, `non_jra_unknown`, `unmapped` (a count)
  and `form_without_id` (the kept NAR and overseas runners whose race got no form id), in
  `counts` the totals and `races_timed`, and `unmapped` as field (`placing`, `sex`,
  `dead_heat`, `margin`) -> code -> count over the runners written.
- Columns use the jra store's vocabulary (`jra/netkeiba/parse_results.py`, whose placing codes,
  scratched codes, margin names, beaten-lengths sum and pound conversion the mapping reuses): the
  race keys and `season` as on the jravan races; `horse_id` the top-level 血統登録番号 as printed;
  `draw` = `horse_no`; `jockey_key` / `trainer_key` `jockey:<code>` / `trainer:<code>` from the
  codes, the names the short names; `actual_wt_lb` and `declared_horse_wt_lb` `round(kg *
  2.20462)`; `horse_wt_kg` null when not weighed (999) or zero, `horse_wt_change_kg` signed by
  増減符号, null for 999 or blank. 異常区分コード gives `placing_code` WV (取消), WX (発走除外,
  競走除外), PU (競走中止) and DISQ (失格) with no `finish_pos` and `placing_raw` `取`, `除`, `中`
  or `失`; a demotion keeps the official place with `placing_raw` `<n>(降)`; a remount after a fall
  is a plain place. 同着区分 gives `dead_heat` and `placing_code` DH on a placed runner;
  `is_scratched` is true for WV and WX. `lbw_raw` is 着差コード as printed (blank or all zero
  null); `lbw_lengths` the running sum down the placed order (by place, then horse number), 0 for
  the winner and null from a blank or unreadable margin on. `running_positions` the four corner
  positions without the unused ones; `finish_time_s`, `last_3f_s` (999 and zero null), `win_odds`
  and `win_fav_rank` (zero null) in store units; `sex` H, M, G; `age` as printed. `brand_raw`,
  `rating` and `gear_raw` are null. Each mapping's code values are constants in `runners.py`; a
  code a mapping lacks is null and counted.
- Abandoned races (RA data kubun 9, `races.status` `abandoned`) are kept, and so are their
  runners, written without a place. A runner that was never drawn is printed with 馬番 99; its
  `horse_no` and `draw` are null (#394), only for 99, so no number is shared and `(race_id,
  horse_no)` is unique where `horse_no` is set (`check_unique_horse_no` already skips nulls). The
  table's sort key (`race_id`, `horse_no`, `horse_id`) puts the unnumbered runners last in their
  race, by horse id. A reader keyed on `(race_id, horse_no)` drops or counts those rows apart
  (`reconcile` counts them as `runners.<source>_unnumbered`); `horse_runs` keeps them as runs
  with a null `draw`. A `runners.parquet` built before #394 still holds 99 there: rebuild it
  (`horsetrack japan jravan runners`, full range, with every year's SE file present; see the
  `reconcile` section) before relying on the null.
- NAR and overseas runners (#377) go to `processed/jravan/form_runners.parquet` in the `runners`
  schema under their races' form ids, and their winners' times to `form_races.parquet` when it is
  there. Horse form only: the jravan `horse_runs` adds them with `win_odds` null (the price is
  never scanned), and no betting reader names them.

The run on the export: `horsetrack japan jravan runners`, run 2026-11-26. Every count, span,
share, rate, wall time and peak memory of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-runners.json` holds the counts listed
above, per year and in total (the total also `years` and `races_timed`), and the unmapped codes
per field with their counts. `jravan-spec-figures.md` holds the removed text: the per-year table,
the wall time and peak memory, the join of the runners to `races`, the unmapped codes, the runners
per placing code, the run races with and without the winner's time, the races whose starter count
differs from their field size, the placed runners without beaten lengths and the demoted ones
among them, and the runners of abandoned races without a draw.

## Runner extras: the SE items runners skips (#912)

`horsetrack.countries.japan.jravan.runner_extras`; `horsetrack japan jravan runner-extras
[--year YYYY ...]` writes the jravan-only table `processed/jravan/runner_extras.parquet`: the SE
items the runners builder does not map, so that every SE item is a column of `runners` or of
`runner_extras`. It is not in `schemas.TABLES`; its availability rule is #916's in
`config/availability.yaml` (the card's rule, 00:00 JST of the race date, the result items label
columns; the table "What is built" above). Its frame blocks are `runner_extra` and
`y_runner_extra` (docs/specs/frame.md).

- The mapping is the committed `jravan/runner_extras.yaml`: each SE item, by its `records.decode`
  key (`1着馬(相手馬)情報/血統登録番号` for a group's sub-item), to an ASCII `column`, a `kind`
  (`card`, known before the race, or `result`), a `type` and its `unset` values. Besides every
  item `runners.py` skips (レコード種別ID, the constant record type, aside) it carries, as
  printed, the items runners turns into its own vocabulary that the ticket names (異常区分コード,
  the four corner positions, 後3ハロンタイム) and the jockey's and trainer's codes and short
  names, so that each name sits beside its code. An item filled only in result versions is a
  result; the SE mining items are results too (the pre-race forecast, with its publication time,
  is the DM table of `mining`, #406).
- `build_runner_extras(*, years=None, raw=None, out=None)` reads `stored/RACE/SE/<YYYY>.jvd` one
  year at a time and keeps, as `build_runners` does, one version per runner
  (`records.latest_versions` on the layout's key items; a deletion writes nothing) and the JRA
  venues (01-10). It never touches `runners.parquet`. Holdout days are kept in the file, as in
  `runners`, and dropped by every reader (`spec.read_year`). A mapped item the layout lacks, or
  whose `list` disagrees with the layout's repeat, is a `ValueError` before any SE file is read.
- Columns: `race_id` (`keys.race_id`), `race_date`, `horse_no` (null for 馬番 99, as in
  `runners`), `horse_id` (the top-level 血統登録番号), then one column per mapping entry in the
  file's order. Sorted by (`race_id`, `horse_no`, `horse_id`), one row group per race day; the
  same inputs give the same bytes.
- Values are the run's own record, never a master's: owner, jockey and trainer codes keep their
  leading zeros, and the names are the race's own. `text` is cp932 trimmed of half- and full-width
  spaces, blank null; `int` the number; `tenths` and `hundredths` the integer over 10 or 100
  (kg, seconds); `hundred_yen` the prize in yen (the item is in units of 100 yen); `mssff` the
  mining forecast time M SS ff in seconds. The `unset` values are null: zero for 変更前負担重量,
  入線順位, the corner positions, the mining time and rank; 0 and 999 for 後3F and 後4F; 9999 for
  タイム差; an all-zero 血統登録番号 in 1着馬(相手馬)情報. 1着馬(相手馬)情報 is two list columns,
  `rival_horse_ids` and `rival_horse_names`, one entry per occurrence in order, an unset one null.
- The report, `<reports dir>/jravan-runner-extras.json`, holds per year and in total `records`,
  `versions_dropped`, `deletions`, `non_jra` and `rows`.

The run on the export: `horsetrack japan jravan runner-extras`, run 2026-11-30. Its counts, wall
time and peak memory are withheld (D21), in the build report `jravan-runner-extras.json` and in
`jravan-spec-figures.md` under `$HORSETRACK_DATA_DIR/reports/`, which also holds the comparison
of the table's keys with `runners.parquet` and a year's frame block build.

## HR: payouts (#366)

`horsetrack.countries.japan.jravan.dividends` writes the store's `dividends` table for `jravan`
(`processed/jravan/dividends.parquet`) in the jra store's shape, so the reconciliation compares
row for row:

- `build_dividends(*, years=None, raw=None, out=None) -> BuildReport` reads
  `<raw>/stored/RACE/HR/<YYYY>.jvd` (`raw` the export root, default `raw/jravan`; `years` None
  reads every year file, a named year without a file is a `FileNotFoundError`), keeps JRA venues
  (競馬場コード 01-10) and one version per race (`latest_versions` on 開催年, 開催月日,
  競馬場コード, 開催回, 開催日目, レース番号), and writes `<out>/dividends.parquet` (default
  `processed/jravan`) through `write_parquet`, stable-sorted by `race_id`, one row group per race
  day of the race ids (`days`, #908: each group's race_id statistics within one day).
- `read_dividends(race_dates, *, columns) -> pa.Table` (#908, D14): the rows whose race id's day
  is one of `race_dates` and a development day (`is_holdout_day`, looked up at call time),
  exactly `columns`, in file order; no development day asked gives an empty table. Only the row
  groups whose race_id statistics span one of those days are read, through one
  `pyarrow.memory_map` handle without pre-buffering, so a holdout day's group has no byte read;
  the rows read are then kept to those days (a file with groups mixing days reads the same rows).
- `dividends_from_records(cols)` maps decoded HR arrays to rows. Each paid combination is one row:
  `jurisdiction` `jra`, `race_id` (`keys.race_id`), `pool` (`WIN`, `PLACE`, `BRACKET_QUINELLA`,
  `QUINELLA`, `QUINELLA_PLACE`, `FORECAST`, `TRIO`, `TIERCE`, from the groups 単勝払戻,
  複勝払戻, 枠連払戻, 馬連払戻, ワイド払戻, 馬単払戻, 3連複払戻, 3連単払戻), `combination`
  (the group's 馬番 or 組番 split into its 1, 2 or 3 equal-width legs, joined with `,`, leading
  zeros dropped; FORECAST and TIERCE in finishing order, the others ascending), `dividend` (払戻金,
  yen per 100 as printed) and `is_refund` false. Within a race the pools come in that order, then
  the record's slot order (dead heats give several slots), then the pool's refund rows (below).
  人気順 is not used.
- A slot is a row only when every leg and the payout are positive integers: blank slots, zeros
  (an unsold pool prints zeros and a blank payout) and zero or blank payouts write nothing, so a
  pool not yet sold in a year has no rows, never zeros.

The pool flags, each `1` when set, per pool (単勝 複勝 枠連 馬連 ワイド 馬単 3連複 3連単):

- 不成立フラグ (not established): the pool was not formed (no valid sales or no result to pay
  on). The pool writes no row; its slots hold zeros or the amount paid back.
- 特払フラグ (special payout): no ticket on the winning combination was sold, so every ticket is
  paid a fixed amount back. The pool writes no row.
- 返還フラグ (refund): some tickets were refunded, typically a horse scratched after sales opened.
  It writes no row of its own; the pool's paid combinations are still rows.
- 返還馬番情報 (one `1` per refunded horse number), 返還枠番情報 and 返還同枠情報 (brackets) write
  refund rows (#443): in each horse-number pool (WIN, PLACE, QUINELLA, QUINELLA_PLACE, FORECAST,
  TRIO, TIERCE) every combination over the horse numbers 1..登録頭数 holding a refunded horse is a
  row with `is_refund` true and a null `dividend`, in the paid rows' text (FORECAST and TIERCE
  every ordered permutation); in BRACKET_QUINELLA every bracket pair holding a 返還枠番 bracket,
  and b,b for each 返還同枠 bracket. They follow the pool's paid rows and are written whatever the
  pool's 返還フラグ; a pool flagged 不成立 or 特払 writes none, and a combination that also paid
  stays its paid row only.

`horsetrack japan jravan dividends [--year YYYY ...]` runs the build and writes
`reports/jravan-dividends.json` through `write_build_report`: per 開催年 (`by_year`) and in total
(`counts`), over the kept JRA records, `not_established`, `special_payout` and `refund` (races x
pools flagged), `refunded_horses` (horse numbers set), `races` (records kept) and `rows`.

The build on the export: `horsetrack japan jravan dividends`, run 2026-11-26. Every count, span,
share, rate and wall time of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-dividends.json` holds the counts listed
above, per 開催年 and in total: the flag counts, `refunded_horses`, `races` and `rows`, with no
breakdown by pool. `jravan-spec-figures.md` holds the removed text: the year files and the span,
the wall time, the records (their venues, versions, データ区分 and deletions), races and rows, the
flag counts and their years, and the rows, races and first year (its start of sale) of each pool.

## O1-O6: final odds (#367)

`horsetrack.countries.japan.jravan.odds` writes `processed/jravan/final_odds.parquet`: the final
price of every combination of every sold pool, the pool's own baseline for Place, Wide and the
exotics (D5, C5). It is a jravan-only table, not in `schemas.TABLES`.

- `build_final_odds(*, years=None, raw=None, out=None) -> BuildReport` reads
  `<raw>/stored/RACE/<O1..O6>/<YYYY>.jvd` one year at a time (`years` None reads every year file
  of every type; a type with no file for a year, named or not, adds nothing), streaming each file
  with `records.iter_file` in chunks of at most `2_000` records (fewer for O5 and O6, capped at
  `CHUNK_BYTES`). It keeps JRA venues (競馬場コード 01-10) and one version per race and record
  type (`latest_versions` on 開催年, 開催月日, 競馬場コード, 開催回, 開催日目, レース番号; a race whose
  latest record of a type is a deletion has no rows of that type). Each year is sorted by
  `race_id, pool, combination` (plain string order, so a pool row sorts after its slots) and
  written as one row group per race day (`records.write_days`, #502) through a `ParquetWriter`
  (zstd) into a tmp file, then `os.replace`;
  the same inputs give the same bytes. A year file holding a race of another year is a
  `ValueError`.
- `odds_rows(record_type, cols)` maps decoded O1-O6 arrays to long rows (the 0B41/0B42
  time series, #369, reuses it for O1 and O2): one per record and filled slot of each sold pool,
  plus one pool row per sold pool.

| column | type | from |
|---|---|---|
| `jurisdiction` | string | `jra` |
| `race_id`, `race_date`, `venue`, `race_no` | string, date32, string, int64 | `keys.race_id(開催年, 開催月日, 競馬場コード, レース番号)` and its parts |
| `pool` | string | the record type and group (below) |
| `combination` | string | the group's 馬番 or 組番; `__pool__` on a pool row |
| `odds` | float64 | オッズ, or 最低オッズ for PLACE and QUINELLA_PLACE, one implied decimal place (stake included) |
| `odds_hi` | float64 | 最高オッズ for PLACE and QUINELLA_PLACE, else null |
| `fav_rank` | int64 | 人気順, null when not a positive integer (`--`, `**`, blank) |
| `investment` | float64 | on a pool row, the pool's 票数合計 x 100 (yen); null on slot rows |
| `status_raw` | string | the low price's text as printed when `odds` is null, else null |
| `published_utc` | timestamp[us, UTC] | `keys.announced_utc(開催年, 開催月日, 発表月日時分)` |
| `data_kubun` | string | データ区分 of the kept record |

Pools, per record type and sale flag: O1 発売フラグ単勝 `WIN`, 発売フラグ複勝 `PLACE`, 発売フラグ枠連
`BRACKET_QUINELLA` (複勝着払キー unused); O2 `QUINELLA`; O3 `QUINELLA_PLACE`; O4 `FORECAST`; O5
`TRIO`; O6 `TIERCE`. A pool is sold when its flag is `7`. Flags `0` (not sold), `1` (cancelled
before sale) and `3` (cancelled after sale, the tickets refunded) write no row, pool row
included: none of them has a final price that pays.

- The combination: the number item split into its 1, 2 or 3 equal-width legs (a bracket one
  digit, a horse two), leading zeros dropped, joined with `,`; FORECAST and TIERCE in the printed
  order, the others ascending (`0704` is `4,7` on O2 and `7,4` on O4, `070401` is `7,4,1` on O6).
  A slot whose number is blank, or not all positive integers, writes no row.
- A price that is not a positive number (`0000` no votes, `----` cancelled before sale, `****`
  cancelled after sale, blank) is null with its text in `status_raw`, untrimmed. The low and high
  ends of a ranged price are read independently: a bad low with a valid high keeps `odds_hi`, and
  `status_raw` carries the low's text. A capped price (`9999`, 999.9 or more; lower caps before
  2004-08-13) is kept as the cap.
- A sold pool with a blank vote total still has its pool row, with null `investment`.
- `published_utc`: `keys.announced_utc` of 発表月日時分, null for `00000000`, blank or an invalid
  time (the workbook sets 発表月日時分 for intermediate odds only); how often the stored export
  sets it is withheld (D21), in `jravan-spec-figures.md`. The time series (#369) reads the same
  field as `snapshot_utc`.
- `data_kubun` is the kept record's データ区分 as printed (`5` 確定, Monday; `9` race cancelled);
  which values the export carries, and on how many records and races, is withheld (D21), in
  `jravan-spec-figures.md`.

Availability rule `label_only` (the owner's request on #376, 2026-11-26; docs/specs/as-of.md):
`final_odds` is a label or a conditioner, never a feature at t, so `read_asof` and `asof_join`
on a view of the table raise `LabelOnlyTable` and `read_label` returns it whole.

`horsetrack japan jravan final-odds [--year YYYY ...]` runs the build and writes
`reports/jravan-final-odds.json` through `write_build_report`, counts only: `records` (kept JRA
records over the six types), `rows` and rows per pool, in total (`counts`) and per race year
(`by_year`, the years that have rows).

The build on the export: `horsetrack japan jravan final-odds`, run 2026-11-26. Every count, span,
share, rate, wall time, peak memory and on-disk size of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-final-odds.json` holds the counts listed
above: `records`, `rows` and the rows per pool (slots and pool rows together), in total and per
race year with rows, with no breakdown by record type. `jravan-spec-figures.md` holds the removed
text: each record type's first year and the export's end, the records, the rows, row groups and
file size, the wall time and peak memory, and the rows and first year of each pool.

## H1 and H6: pool votes (#368)

`horsetrack.countries.japan.jravan.votes` writes `processed/jravan/pool_votes.parquet`: the final
votes on every combination of every sold pool, and each pool's total and refunds, for pool sizes
and own-stake impact (C5, C6, #283). It is not in `schemas.TABLES`, so `read_table` refuses it;
its availability rule is `label_only` (the owner's request on #376, 2026-11-26): the as-of views
raise `LabelOnlyTable` and `read_label` returns it whole.

- `build_pool_votes(*, years=None, raw=None, out=None, chunk_records=500) -> BuildReport` reads
  `<raw>/stored/RACE/H1/<YYYY>.jvd` and `H6/<YYYY>.jvd` (`raw` the export root, default
  `raw/jravan`; `years` None reads every year file of either folder, a year without an H6 file
  reads H1 alone; a named year with neither file is a `FileNotFoundError`). Each file is
  streamed twice through `records.iter_file`, `chunk_records` records at a time: the first pass
  reads the version keys and keeps one version per race (`latest_versions` on 開催年, 開催月日,
  競馬場コード, 開催回, 開催日目, レース番号; a race whose latest record of a type is a deletion
  has no rows of that type), the second turns the kept records of JRA venues into rows, so no
  more than one chunk is decoded at a time. Each year's rows, H1 and H6 together, are sorted by
  `race_id, pool, combination` (plain string order) and written as exactly one row group per race
  day (`records.write_days`, #502) through a `ParquetWriter` (zstd) into a tmp file, then
  `os.replace`; the same inputs give the same bytes, whatever the chunk size.
- `votes_rows(record_type, cols)` maps decoded H1 or H6 arrays to rows (`POOL_VOTES_SCHEMA`):
  `jurisdiction` `jra`, `race_id` (`keys.race_id`), `race_date`, `venue` and `race_no` from the
  race id, `pool` and `combination`, `votes`, `refund_votes`, `fav_rank` (int64) and
  `data_kubun` (データ区分 of the record kept: 2 前日売最終, 4 確定, 5 確定(月曜), 9 レース中止).
- Pools, from the votes groups: H1 単勝票数 `WIN`, 複勝票数 `PLACE`, 枠連票数 `BRACKET_QUINELLA`,
  馬連票数 `QUINELLA`, ワイド票数 `QUINELLA_PLACE`, 馬単票数 `FORECAST`, 3連複票数 `TRIO`; H6
  3連単票数 `TIERCE`. A pool is sold when its 発売フラグ is `7`; a pool flagged `0` (not sold) or
  `1` (cancelled before sale) writes no row.
- A combination row per registered slot of a sold pool: the slot's 馬番 or 組番 is digits only and
  every one of its 1, 2 or 3 equal-width legs is positive (blank slots, zeros and partly blank
  combinations write nothing). `combination` is the legs joined with `,`, leading zeros dropped
  (the form of `docs/specs/odds-log.md`): FORECAST and TIERCE in finishing order, the others
  ascending (`1,1` is a same-bracket pair). `votes` is 票数 (100-yen tickets, as printed),
  `fav_rank` 人気順 (`--`, `**` and blank are null), `refund_votes` null. A registered slot with
  zero votes is a row.
- A `__pool__` row per sold pool: `votes` its 票数合計 (refunded votes included), `refund_votes`
  its 返還票数合計 (null when blank), `fav_rank` null. A count or rank that is not a number is
  null. 登録頭数, 出走頭数, 複勝着払キー and the refunded horse and bracket items write no row.

`horsetrack japan jravan votes [--year YYYY ...]` runs the build and writes
`reports/jravan-votes.json` through `write_build_report`: per year (`by_year`) and in total
(`counts`), `records` (H1 and H6 records read), `versions_dropped`, `deletions`, `non_jra`, `kept`,
`races` (with a row), `rows`, and per pool `combinations_<POOL>`, `pools_<POOL>` and
`refunds_<POOL>` (pool rows with refunded votes).

The build on the export: `horsetrack japan jravan votes`, run 2026-11-26. Every count, span,
share, rate, wall time, peak memory and on-disk size of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-votes.json` holds the counts listed
above, per year and in total, with no breakdown by record type or データ区分.
`jravan-spec-figures.md` holds the removed text: the span and the year files of each type, the wall
time, peak memory, file size and row groups, the records (their venues, versions and deletions),
races and rows, データ区分 by race, the abandoned races per type and the combination votes they
print, the combination rows with a null `votes`, with zero votes and with a null `fav_rank`, and
per pool the combination rows, the sold pools (`__pool__` rows), those with refunds and the first
year sold.

## The 0B41/0B42 time series (#369)

`horsetrack.countries.japan.jravan.timeseries` writes the export's time-series odds into the
odds log's own table, `processed/jravan/odds_timeseries/<YYYY-MM-DD>.parquet`, one file per race
day in exactly `logger.compact.SCHEMA` (docs/specs/odds-log.md), so the readers of the logger's
days (#102, #85, #358) read years of boards the logger never saw.

- Layout: `raw/jravan/timeseries/0B41/<YYYY>/<YYYYMMDD>.jvd` holds the race day's O1 records (WIN,
  PLACE, BRACKET_QUINELLA), `0B42/...` its O2 records (QUINELLA); either may be missing. The day
  file is the file name's race day, so the evening-before boards are in the race day's file.
  The folder holds the day files and `_build.json` only.
- `build_day(race_date, *, raw=None, out=None) -> BuildReport` streams the two files
  (`records.iter_file`), decodes each record with the O1-O6 mapping (`odds.odds_rows`, above) and
  writes `<out>/odds_timeseries/<date>.parquet` (`out` default `processed/jravan`) through
  `write_parquet`. `build_all(*, years=None, raw=None, out=None)` runs every day of the years
  that have a 0B41 or 0B42 file, one day at a time in one process. A day that fails (a cut
  record, a record of another race day, a dividend key twice) is in `failures` and the others are
  written; a previous file of a failed day is left as it was.
- The skip rule: `_build.json` records, per day, both inputs' size and mtime, the workbook's
  sha256, `PARSER_VERSION` and a sha256 of the day's races and dividends rows (the joined
  columns). A day whose record matches and whose file exists is not rebuilt; a changed input,
  workbook, parser version or joined row rebuilds it, and so does a missing day file.

| column | from |
|---|---|
| `race_id`, `venue`, `race_no`, `pool`, `combination` | `odds_rows`; pool rows `__pool__` |
| `snapshot_utc` | the record's 発表月日時分 (JST) as UTC, `keys.announced_utc` (a month after the race's month is the year before) |
| `fetched_utc` | null: the record layout has no fetch time |
| `post_utc` | `races.post_time_local` (JST, on the race date) from `processed/jravan/races.parquet`; null without a race row or a post time |
| `minutes_to_post` | (`post_utc` - `snapshot_utc`) in minutes, negative after the scheduled post |
| `odds`, `odds_hi`, `investment`, `status_raw` | `odds_rows` (investment: the pool row's 票数合計 x 100 yen) |
| `is_final_capture` | the latest `snapshot_utc` per (race_id, pool, combination), pool rows included |
| `dividend`, `is_refund` | left join on (race_id, pool, combination) to `processed/jravan/dividends.parquet`; null without a match or without the table |

The same (race_id, pool, combination, snapshot_utc) twice is one row, the later record's (O1
records before O2, each file in record order). Rows are sorted on (race_id, pool, combination,
snapshot_utc), unique after that dedupe, so the same inputs give the same bytes whatever their
record order. A record without an announcement time (`00000000`, blank or invalid) writes no row
and is counted (`no_snapshot_records`).

The snapshot-time rule: `snapshot_utc` is the minute JRA-VAN stamps as announced (発表), written
as it is. Under the shipped `odds_timeseries` rule (`fetched_utc`, fallback `snapshot_utc`,
docs/specs/as-of.md) the board at t from a jravan day holds the snapshots announced at or before
t. The build still writes the stamp as it is and adds no lag. Whether a 発表 minute is a fair
availability time for a bettor was open until the owner's decision 3a (2026-11-29, #792): a
JRA-VAN board is in hand only at its stamp plus the availability lag measured on our logged days
(#791, `horsetrack japan board-lag run`), and the captures stamped inside the post-close window
(the T-1/T-0 captures) are on no decision board. Both values are JRA-VAN-derived and
stay in the private lag file `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json` (D21). New
readers apply them through `board.snapshot`'s `jravan_lag` and name the history checkpoints T-11
and T-6 (docs/specs/board-at-t.md, "JRA-VAN history: stamp plus lag"); frozen studies keep the
reads their specs name.

The measurement (#791): `horsetrack japan board-lag run` (`countries/japan/research/board_lag.py`,
family `japan-board-lag-v1`, frozen before any read) matches each JRA-VAN WIN board on the logged
development days to the first of our captures of the race with the same WIN prices on every
runner, and writes the private report and `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`
(`lag_s`, `post_close_min`, `statistic`, `days`, `family_id`, `run_id`). The figures are
withheld (D21). The lag is an upper bound limited by the logger's cadence.

データ区分 on a time-series record: 1 (中間, intermediate), 2 (前日売最終, the day-before close),
3 (最終) and 4 (確定); which of them the export carries, and how often, is withheld (D21), in
`jravan-spec-figures.md` (the build report counts the records per データ区分). The 確定 board is
announced after the race, so `is_final_capture` can mark a post-race row (`minutes_to_post` < 0;
how many do is withheld (D21)); a reader that wants the last board before the off filters on
`snapshot_utc`, not on `is_final_capture`.

`horsetrack japan jravan timeseries [--year YYYY ...] [--day YYYY-MM-DD ...]` runs the build and
writes `reports/jravan-timeseries.json` through `write_build_report`, counts only, even when a day
fails (then it exits 1): days written, unchanged and failed, records per データ区分, rows and rows
per pool, repeated rows, races and races without a post time, and per year the days, races,
records, rows and snapshots per race (median, min, max).

The build on the export: `horsetrack japan jravan timeseries`, run 2026-11-26. Every count, span,
share, rate, wall time, peak memory and on-disk size of it is withheld (D21), and so is whether a
day failed, a race lacks a post time or the rerun rewrote a day, in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-timeseries.json`, of the run that last
wrote it, holds the counts listed above, in total (`counts`, also the non-JRA and no-snapshot
records and the rows with a dividend) and per year (`by_year`), and lists each failed day with its
error in `failures`. `jravan-spec-figures.md` holds the removed text: the first and last race day,
the race days, the day failures, records, rows per pool, races, the post-time coverage and the
repeated rows dropped, the wall time, peak memory and size on disk, the rerun, the shares per
データ区分, the post-race final captures, and the table of snapshots per race by year (distinct
announcement minutes over both families: median, min, max).

D14: the export was taken before the 2026-11-28 holdout start (the time series' first and last
race day are withheld (D21), in `jravan-spec-figures.md`); readers drop holdout days by file name
before reading. D10: pre-2014-06-07 days are kept; whether a model reads them is the model's business.

## UM, KS, CH: horse, jockey and trainer masters (#370)

`horsetrack.countries.japan.jravan.masters`; `horsetrack japan jravan masters`.

The masters are one current snapshot: the export of 2026-11-25/26, not a history (its latest
データ作成年月日 is withheld (D21), in `jravan-spec-figures.md`). Anything time-varying in them (a
horse's or a person's retirement, the east/west affiliation, a jockey's stable and apprentice
code, licence dates) is the state at export time, not a value at t (docs/specs/as-of.md, Known
traps).

- `build_masters(*, raw=None, out=None)` reads `<raw>/stored/DIFN/{UM,KS,CH}/all.jvd` chunk by
  chunk (only the items it maps; 3代血統情報 cut to its first five occurrences), keeps one version
  per key (`records.latest_versions` on 血統登録番号, 騎手コード, 調教師コード; a key whose latest
  record is a deletion, データ区分 0, has no row; UM データ区分 9, a deregistration, is kept) and
  writes `horses.parquet` and `horse_pedigree.parquet` (`schemas.TABLES`), `jockeys.parquet`
  (`JOCKEYS_SCHEMA`) and `trainers.parquet` (`TRAINERS_SCHEMA`), sorted by key; the same inputs
  give the same bytes. The report, `<reports dir>/jravan-masters.json`, holds per record type
  `records`, `versions_dropped` and `deletions`, the rows written per table, and `unmapped` as
  field (`colour`, `sex`, `mark`, `retired`, `affiliation`, `date`) -> code -> count (an impossible
  date counts under `invalid`, never by value).
- `horses`: `horse_id` 血統登録番号 as printed, `name` 馬名, `origin` 産地名; `colour` and
  `import_type` are the meanings of 毛色コード and 馬記号コード in code tables 2203 and 2204, read
  from the workbook at run time (null for the unset `00`, a blank and a code the table lacks;
  `import_type` is null for a horse without a mark); `sex` H, M, G from 性別コード; `sire`, `dam`,
  `dam_sire` the names of 3代血統情報 occurrences 1, 2 and 5; `is_retired` 競走馬抹消区分;
  `jurisdiction` `jra`; `profile_scraped_utc` null. Under the shipped rules `horses` is
  `current_value`: never in a view.
- `horse_pedigree`: the same three names, their `*_name_norm` (NFKC then casefold, as the netkeiba
  pedigree card) and `sire_id`, `dam_id`, `dam_sire_id` (繁殖登録番号, null when blank or all
  zeros); `source_race_id` and `scraped_utc` null. `static`: every horse in every view.
- `jockeys` and `trainers` (jravan-only, not in `schemas.TABLES`): `jurisdiction` `jra`, the code,
  `jockey_key` / `trainer_key` (`jockey:<code>` / `trainer:<code>`, as on runners), `name`,
  `name_short`, `birth_date`, `licence_issued`, `licence_revoked` (date32, null when blank or all
  zeros), `is_retired`, `affiliation` (`miho`, `ritto`, `nar`, `overseas` from the east/west code,
  code table 2301); jockeys also carry `trainer_code` (所属調教師コード, null for `00000`, a
  freelance jockey) and `apprentice_code` as printed. Availability rule `current_value` with
  `in_view` (the owner's request on #376, 2026-11-26): every master row is in every view at any
  t, as exported, with the look-ahead docs/specs/as-of.md documents; `read_label` refuses them.

The run on the export: `horsetrack japan jravan masters`, run 2026-11-26. Every count, span, share,
rate, wall time and peak memory of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-masters.json` holds the counts listed
above: per record type `records`, `versions_dropped` and `deletions`, the rows written per table,
and the unmapped codes per field with their counts; it has no breakdown by year or データ区分.
`jravan-spec-figures.md` holds the removed text: the per-type table, the wall time and peak
memory, the latest データ作成年月日, the unmapped codes, the kept UM versions by データ区分, the
horses by sex, colour, retirement, mark and 産地名, the pedigree names and breeding ids missing
per ancestor, the retired jockeys and trainers, the jockeys with a stable and their trainer codes,
and the joins of the jravan runners to `horses`, `jockeys` and `trainers`.

## UM static items, HY, BN and BR: horse extras, owners and breeders (#913)

`horsetrack.countries.japan.jravan.people`; `horsetrack japan jravan people`.

Three jravan-only tables (not in `schemas.TABLES`; their availability rules are #916's: `horse_extras`
`static`, `owners` and `breeders` `current_value` with `in_view`) beside the
masters of #370, from the same snapshot export. UM's current items are never read: 馬主コード and
馬主名, 競走馬抹消区分 and 競走馬抹消年月日, 東西所属コード, 調教師コード and 調教師名略称,
招待地域名, the prize totals and the placing counts (a runner's owner and trainer at the race are
in `runner_extras`, #912).

- `build_people(*, raw=None, out=None) -> BuildReport` reads `<raw>/stored/DIFN/{UM,BN,BR}/all.jvd`
  and `<raw>/stored/HOYU/HY/all.jvd` (`raw` the export root, default `raw/jravan`; a missing file
  is a `FileNotFoundError`) chunk by chunk, only the items it maps, with the layouts
  `spec.record_spec('UM'|'HY'|'BN'|'BR')`; keeps one version per key (`records.latest_versions` on
  血統登録番号, 馬主コード, 生産者コード; a key whose latest record is a deletion, データ区分 0, has no
  row; UM データ区分 9, a deregistration, is an ordinary version) and writes the three tables in
  `out` (default `processed/jravan`) through `records.write_parquet`, each sorted by its key, the
  same records giving the same bytes in any order; no other table there is touched.
- Text is `records.text` (cp932, trimmed of half- and full-width spaces, blank null), so codes keep
  their leading zeros. BN's and BR's 本年･累計成績情報 (the year and career totals) are not kept.

| table | column | type | from |
|---|---|---|---|
| `horse_extras` | `horse_id` | string | UM 血統登録番号; one row per UM horse |
| | `horse_mark_code` | string | 馬記号コード, as printed |
| | `breed_code` | string | 品種コード |
| | `registered_date` | date32 | 競走馬登録年月日 (null when blank or all zeros; an impossible date null and counted) |
| | `breeder_code`, `breeder_name` | string | 生産者コード, 生産者名(法人格無) |
| | `origin` | string | 産地名 |
| | `name_meaning` | string | HY 馬名の意味由来 of the same 血統登録番号 (null without a kept HY record; an HY horse with no UM row adds no row) |
| `owners` | `owner_code` | string | BN 馬主コード |
| | `owner_name_full`, `owner_name` | string | 馬主名(法人格有), 馬主名(法人格無) |
| | `silks` | string | 服色標示 (the registered silks, current) |
| `breeders` | `breeder_code` | string | BR 生産者コード (the code UM's 生産者コード carries) |
| | `breeder_name_full`, `breeder_name` | string | 生産者名(法人格有), 生産者名(法人格無) |
| | `prefecture` | string | 生産者住所自治省名 (current) |

The owner and breeder masters, like KS and CH, are the export's current values: a name is the name
at export time. The frame's `owner_master` and `breeder_master` blocks carry the codes and names
only, tagged `accepted-look-ahead` once #916 gives the tables `current_value` with `in_view`;
`silks` and `prefecture` stay out of the frame (docs/specs/frame.md, "The people blocks").

The report, `<reports dir>/jravan-people.json`, holds counts only: per record type (UM, HY, BN, BR)
`records`, `versions_dropped` and `deletions`, the rows written per table,
`name_meanings_matched` and `invalid_dates`. No figure of the build on the export is in the
repository (D21).

## HN, SK, BT: bloodlines (#371)

`horsetrack.countries.japan.jravan.bloodlines` writes `processed/jravan/breeding_horses.parquet`,
`produce.parquet` and `lineages.parquet`. None is in `schemas.TABLES`, so `read_table` refuses
them; their availability rule is `static` (the owner's request on #376, 2026-11-26: pedigree is
known at any t), so every row is in every view at any t and `read_label` refuses them.

- `build_bloodlines(*, raw=None, out=None) -> BuildReport` reads `<raw>/stored/BLDN/HN/all.jvd`,
  `SK/all.jvd` and `BT/all.jvd` (`raw` the export root, default `raw/jravan`; a missing file is a
  `FileNotFoundError`) through `records.iter_file`, keeps one version per key
  (`latest_versions` on 繁殖登録番号 for HN and BT, 血統登録番号 for SK; a key whose latest record
  is a deletion has no row) and writes each table sorted by its key (plain string order) through
  `records.write_parquet`; the same inputs give the same bytes.
- `breeding_horses_from_records`, `produce_from_records` and `lineages_from_records` map decoded
  HN, SK and BT arrays to rows (one per record), exported schemas `BREEDING_HORSES_SCHEMA`,
  `PRODUCE_SCHEMA` and `LINEAGES_SCHEMA`.
- Values: text is `records.text` (trimmed at both ends, blank null). An id (a breeding id, a
  血統登録番号, 生産者コード) is the trimmed text as printed (leading zeros kept), null when blank
  or all zeros. A year is an int64, null when blank or zero; a date `YYYYMMDD`, null when blank or
  `00000000`. `sex` is 性別コード `1` H, `2` M, `3` G, anything else null. `colour` is the first
  content column of code table 2203 for 毛色コード, read from the workbook at run time (the
  meanings stay in the licensed workbook), null for the unset `00`, a blank code or a code the
  table lacks. 品種コード and 馬名半角ｶﾅ are not used.

`breeding_horses` (HN, key 繁殖登録番号):

| column | type | from |
|---|---|---|
| `breeding_id` | string | 繁殖登録番号 |
| `horse_id` | string | 血統登録番号 (null for a horse without one) |
| `name`, `name_en` | string | 馬名, 馬名欧字 |
| `birth_year` | int64 | 生年 |
| `sex` | string | 性別コード |
| `colour` | string | 毛色コード |
| `import_type_code` | string | 繁殖馬持込区分 as printed (`0` stays `0`) |
| `import_year` | int64 | 輸入年 |
| `origin` | string | 産地名 |
| `sire_breeding_id`, `dam_breeding_id` | string | 父馬繁殖登録番号, 母馬繁殖登録番号 |

`produce` (SK, key 血統登録番号):

| column | type | from |
|---|---|---|
| `horse_id` | string | 血統登録番号 |
| `birth_date` | date32 | 生年月日 |
| `sex`, `colour` | string | 性別コード, 毛色コード, as on HN |
| `import_type_code` | string | 産駒持込区分 as printed |
| `import_year` | int64 | 輸入年 |
| `breeder_code` | string | 生産者コード |
| `origin` | string | 産地名 |
| `pedigree_breeding_ids` | list<string> | 3代血統繁殖登録番号, the 14 repeats in the record's order, each null in place (always 14 long) |

`lineages` (BT, key 繁殖登録番号):

| column | type | from |
|---|---|---|
| `breeding_id` | string | 繁殖登録番号 |
| `lineage_id` | string | 系統ID |
| `lineage_name` | string | 系統名 |
| `lineage_description` | string | 系統説明 |

`horsetrack japan jravan bloodlines` runs the build and writes `reports/jravan-bloodlines.json`
through `write_build_report`, counts only: per record type `<RT>_records`,
`<RT>_versions_dropped` and `<RT>_deletions`; the rows written (`breeding_horses`, `produce`,
`lineages`); `sire_ids` (non-null `sire_breeding_id`) and `sire_ids_resolved` (equal to a written
`breeding_id`); `pedigree_ids` (non-null pedigree values, repeats counted) and
`pedigree_ids_resolved`; `lineages_resolved` (lineages rows whose `breeding_id` is a written
breeding id).

The build on the export: `horsetrack japan jravan bloodlines`, run 2026-11-26. Every count, span,
share, rate, wall time and peak memory of it is withheld (D21), in two files under
`$HORSETRACK_DATA_DIR/reports/`. The build report `jravan-bloodlines.json` holds every count
listed above; `jravan-spec-figures.md` holds the removed text: the wall time and peak memory, the
per-type table (records, versions dropped, deletions, rows written), and the sire ids, pedigree
ids and lineages with their resolution.

## HS: market sale prices (#914)

`horsetrack.countries.japan.jravan.sales` writes `processed/jravan/sales.parquet`, one row per
sale of a horse at a market (HOSN HS records): a horse sold more than once has a row per sale.
The table is not in `schemas.TABLES`; its availability rule is #916's (`column` on
`available_utc`), so the frame's `sale` block (docs/specs/frame.md) is `avail`.

- `build_sales(*, raw=None, out=None) -> BuildReport` reads `<raw>/stored/HOSN/HS/all.jvd` (`raw`
  the export root, default `raw/jravan`; a missing file is a `FileNotFoundError`) with the layout
  `spec.record_spec('HS')` from the workbook at run time, keeps one version per sale
  (`latest_versions` on the layout's key items 血統登録番号, 主催者・市場コード and
  市場の開催期間(開始日); a sale whose latest record is a deletion has no row) and writes the table
  sorted by its content (every column, in schema order) through `records.write_parquet`: the same
  records give the same bytes whatever their order in the file. Exported schema `SALES_SCHEMA`.
- Values: text is `records.text` (trimmed of half- and full-width spaces, blank null). The price
  is the integer as printed: the layout gives 取引価格 in yen (単位 円), so it is not scaled, and it
  is the nominal price; normalising it across years or markets is a modeling-time derivation.

| column | type | from |
|---|---|---|
| `horse_id` | string | 血統登録番号 (null when blank or all zeros) |
| `sale_code` | string | 主催者・市場コード, as printed |
| `sale_name` | string | 主催者名称 and 市場の名称, trimmed, joined by one space (either alone when the other is blank) |
| `sale_start`, `sale_end` | date32 | 市場の開催期間(開始日), (終了日), `YYYYMMDD` (null when blank, zeros or not a date) |
| `age_at_sale` | int64 | 取引時の競走馬の年齢 (0, a foal's sale, stays 0) |
| `price_yen` | int64 | 取引価格, yen (null when not a number) |
| `available_utc` | timestamp[us, UTC] | midnight Asia/Tokyo of the day after `sale_end`, as UTC (null without `sale_end`) |

`horsetrack japan jravan sales` runs the build and writes `reports/jravan-sales.json` through
`write_build_report`, counts only: `records`, `versions_dropped`, `deletions`, `sales` (rows
written), `horses` (distinct horse ids) and `null_horse_id`, `null_sale_end`, `null_price_yen`,
`null_age_at_sale`. No figure of the build on the export is in the repository (D21).

## DM and TM: data-mining predictions (#406)

`horsetrack.countries.japan.jravan.mining`; `horsetrack japan jravan mining [--year YYYY ...]`
writes `processed/jravan/mining_predictions.parquet`: JV-Data's time-type (DM) and match-type
(TM) data-mining predictions per runner, candidate C4 members. It is not in `schemas.TABLES`, so
`read_table` refuses it. Its availability rule is the owner's rule C (his answer on #406,
2026-11-28): `kind: column` on `created_utc`, no fallback and no label columns, so `read_asof`
and `asof_join` show a row at t once its kept record's `created_utc <= t`, and a record created
after the post is never in a view before that race. `created_utc` is
the kept record's creation stamp, not a known publication time; which versions the export holds
is withheld (D21).

- `build_mining_predictions(*, years=None, raw=None, out=None, chunk_records=500) -> BuildReport`
  reads `<raw>/stored/MING/DM/<YYYY>.jvd` and `TM/<YYYY>.jvd` (`years` None reads every year file
  of either folder; a year with only one of the two files reads that one alone; a named year with
  neither file is a `FileNotFoundError`). Before anything is written, and so leaving a table
  already there as it was: `years` None with no `<YYYY>.jvd` in either folder (or no folder) is a
  `FileNotFoundError`, and the command exits non-zero; an `out` that resolves inside the repository
  is a `paths.DataDirInsideRepo` (`paths.outside_repo`). Each record's type is checked and its race date read from its 開催年 and
  開催月日 bytes alone: a record on a holdout day is read no further and counted only in
  `holdout_skipped` (D14). Each file is then streamed twice, as for `votes`: the first pass keeps
  one version per race and record type (`latest_versions` on 開催年, 開催月日, 競馬場コード,
  開催回, 開催日目, レース番号; the latest by データ作成年月日 then データ作成時分, a tie to the
  later record; a race whose latest record is a deletion has no rows of that kind), the second
  turns the kept records of JRA venues into rows. Each year's rows are sorted by `race_id, kind,
  horse_no` and written as one row group; the same inputs give the same bytes.
- `mining_rows(record_type, cols)` maps decoded DM or TM arrays to rows
  (`MINING_PREDICTIONS_SCHEMA`), every version kept: one per slot of マイニング予想 whose 馬番 is a
  positive integer. `jurisdiction` `jra`, `race_id` (`keys.race_id`), `race_date`, `venue`,
  `race_no`, `horse_no`, `kind` (`DM` or `TM`), `value` (DM 予想走破タイム in seconds, MMSSff; TM
  予測スコア, tenths), `error_plus_s` and `error_minus_s` (DM 予想誤差(信頼度)＋ and －, hundredths
  of a second; null on TM), each null when blank or not a number; an all-zero DM time is unset too
  (null value and rank, its errors as printed), a zero TM score is a value; `rank` per race and kind over
  the rows with a value (DM ascending, TM descending, ties sharing the lowest rank, null without a
  value); `data_kubun`; `created_utc` (データ作成年月日 + データ作成時分, JST, as UTC; null when
  either is invalid).
- Every version (#826, owner decision 4): the same build also writes
  `processed/jravan/mining_prediction_versions.parquet` (`MINING_PREDICTIONS_SCHEMA`, one row
  group per year, through its own tmp file and refused with the table). It keeps every version of
  every JRA race and kind outside the holdout: one per (race_id, kind, created_utc), a null
  `created_utc` a version of its own, two records on one stamp the later; each version's rows as
  `mining_rows` gives them (its own ranks, `data_kubun`, `created_utc`). A version without a
  runner row (a deletion, データ区分 `0`, or no slot with a valid 馬番) is one row with a null
  `horse_no`, `value`, errors and `rank`. Rows are sorted by `race_id, kind, created_utc,
  horse_no` (nulls last); the same inputs give the same bytes whatever `chunk_records`.
  `mining_predictions.parquet` is unchanged: the latest version only, as above.
- `mining_at(race_id, kind, t, *, folder=None) -> DataFrame` reads that file (`folder` default
  `processed/jravan`) filtered to the race and kind, and returns the rows of the latest version
  whose `created_utc <= t` (rule C; a null stamp never qualifies), columns
  `MINING_PREDICTIONS_SCHEMA.names` by `horse_no`; empty when no version qualifies or the latest
  that does has no runner row (a deletion). A naive `t` or a kind other than DM or TM is a
  `ValueError`, a missing file a `FileNotFoundError`. The table's availability rule is unchanged.
- The report, `reports/jravan-mining.json` through `records.write_build_report`, holds counts
  only (`records`, `holdout_skipped`, `versions_dropped`, `deletions`, `non_jra`, `kept`, `rows`,
  `versions`, the versions written, in total and per year); its figures are withheld (D21).

## TK, YS and CS: special registrations, the schedule and course notes (#915)

`horsetrack.countries.japan.jravan.notices`; `horsetrack japan jravan notices` writes three
jravan-only tables to `processed/jravan/`: `special_registrations.parquet` (TK, 特別登録馬),
`schedule.parquet` (YS, 開催スケジュール) and `course_notes.parquet` (CS, コース情報). None is in
`schemas.TABLES`, and none has an availability rule yet: #916 gives them the owner's rules, and
`config/availability.yaml` is not changed here. The frame blocks that follow them are
`special_reg`, `schedule` and `course_note` (docs/specs/frame.md).

- `build_special_registrations`, `build_schedule`, `build_course_notes`, each
  `(*, raw=None, out=None) -> BuildReport`, read every `*.jvd` directly in
  `<raw>/stored/TOKU/TK`, `YSCH/YS` and `COMM/CS` (files in name order) with
  `spec.record_spec`. No file there is a `FileNotFoundError`, and an `out` inside the repository a
  `paths.DataDirInsideRepo`, both before anything is written. Each table is written through
  `records.write_parquet`, sorted, so the same inputs give the same bytes.
- A TK or YS record's type is checked and its race date read from its 開催年 and 開催月日 bytes
  alone: a record on a holdout day is read no further and counted only in `holdout_skipped`
  (D14, as for `mining`).
- Versions (`records.latest_versions`, the latest データ作成年月日, a tie to the later record; a
  key whose latest record is a deletion, データ区分 `0`, writes nothing):
  - TK: one version per race (開催年, 開催月日, 競馬場コード, 開催回, 開催日目, レース番号).
  - YS: one version per meeting day (the same without レース番号); データ区分 `9`, a cancelled
    day, is an ordinary version and is kept.
  - CS: one version per course version (競馬場コード, 距離, トラックコード, コース改修年月日):
    every renovation date of a course is its own row, and a reissue of a version replaces it.
- Only JRA venues (01-10) are kept: `jurisdiction` `jra`, `venue` the short code.
- `created_utc` is データ作成年月日 at 00:00 JST, as UTC; these layouts carry no
  データ作成時分. It is null when blank or not a valid date. It is the kept record's creation
  stamp, not a known publication time.
- Text is cp932, trimmed of half- and full-width spaces, blank as null.

Columns:

- `special_registrations`, one row per slot of 登録馬毎情報 with a 血統登録番号, sorted by
  `race_id, horse_id`: `jurisdiction`, `race_id` (`keys.race_id`), `race_date`, `venue`, `race_no`,
  `horse_id` (血統登録番号); the slot's `seq_no` (連番), `horse_name` (馬名), `horse_mark_code`,
  `sex_code`, `trainer_region_code` (調教師東西所属コード), `trainer_code`, `trainer_name`
  (調教師名略称), `weight_carried_kg` (負担重量, tenths of a kg), `exchange_code` (交流区分); the
  race's `special_race_no` (特別競走番号, as printed), `race_name` (競走名本題), `grade_code`,
  `distance_m`, `track_code`, `handicap_date` (ハンデ発表日, null when `00000000`),
  `registered_count` (登録頭数); `data_kubun`, `created_utc`.
- `schedule`, one row per meeting day, sorted by `meeting_id`: `jurisdiction`, `meeting_id`
  (`keys.meeting_id`), `race_date`, `venue`; for each slot k = 1..3 of 重賞案内,
  `graded_<k>_special_race_no`, `graded_<k>_race_name`, `graded_<k>_grade_code`,
  `graded_<k>_distance_m`, `graded_<k>_track_code`, all null for a slot whose 特別競走番号 is blank
  or all zeros; `data_kubun`, `created_utc`. A layout whose 重賞案内 does not repeat 3 times is a
  `ValueError`.
- `course_notes`, one row per course version, sorted by `venue, track_code, distance_m,
  renovated_on`: `jurisdiction`, `venue`, `distance_m` (距離), `track_code` (トラックコード),
  `renovated_on` (コース改修年月日), `text` (コース説明), `data_kubun`, `created_utc`.

The reports, `reports/jravan-special-registrations.json`, `jravan-schedule.json` and
`jravan-course-notes.json` through `records.write_build_report`, hold counts only (`records`,
`holdout_skipped` for TK and YS, `versions_dropped`, `deletions`, `non_jra`, `kept`, `rows`); their
figures are withheld (D21).

## The dump of unmapped families (#363)

`horsetrack japan jravan dump [--type RT ...] [--year YYYY ...]`
(`horsetrack.countries.japan.jravan.dump.run`) decodes every stored family that no ticket of this
epic maps into a store table, so nothing in the export goes unread and the coverage audit can see
what each family holds.

- What is read: `raw/jravan/stored/<DATASPEC>/<RT>/*.jvd`, the files directly in the folder, of
  every folder not in `MAPPED` (RACE RA, SE, HR, H1, H6, O1-O6; DIFN UM, KS, CH; BLDN HN, SK, BT;
  MING DM, TM).
  `--type` names record types instead, in every dataspec, mapped or not. `--year` keeps
  `<YYYY>.jvd` of those years; `all.jvd` is always read. `timeseries/` and the folders outside
  `stored/` are never dumped.
- The layout: `interim/jravan/records/<DATASPEC>/<RT>/<stem>.parquet` (zstd), one row per record
  and one column per `records.decode` key holding `records.text` (cp932, trimmed, blank is null): a
  plain leaf is `string`, a repeat `list<string>`, a nested repeat `list<list<string>>`, typed
  from the layout so even an all-null column keeps its type. `_file` is the path relative to
  `raw/jravan` and `_record` the 1-based record number (int64). Each `records.iter_file` chunk is a
  row group written through a `pyarrow.ParquetWriter` into a tmp file, then `os.replace`, so a
  multi-GB file (SNPN CK) streams in bounded memory.
- `interim/jravan/records/_dump.json` keeps, per file written, its size, mtime and the workbook's
  sha256; a file that matches and whose parquet exists is skipped, anything else is rewritten. Runs
  limited by `--type` or `--year` keep the other entries.
- A file that fails (a record of the wrong width or type, or a record type whose layout the
  workbook lacks or cannot validate) leaves no parquet and no tmp file, loses its manifest entry so
  the next run tries it again, and is a failure `{file, record, reason}` (`record` 1-based, null
  for a layout failure); the other files are written and the command exits 1.
- The report, `reports/jravan-dump.json` through `records.write_build_report`, holds counts only:
  `counts` the totals of the files written this run (`files`, `records`, `bytes` read, and
  `skipped`, `failed`), `unmapped["<DATASPEC>/<RT>"]` the same `files`, `records`, `bytes` and
  `seconds` per folder with a file written, and `failures`. An output folder inside the repository
  is refused before anything is written.

Dumps are not store tables: no reader in `core/store` serves them and they have no availability
rule (no as-of time), so no model or feature may read them until a ticket maps the family into a
table with one.

## Reconciliation with the netkeiba store (#373)

`horsetrack.countries.japan.jravan.reconcile`; `horsetrack japan jravan reconcile [--start
YYYY-MM-DD] [--end YYYY-MM-DD]` (default 2010-01-01 to 2026-11-23). It compares the `races`,
`runners` and `dividends` of `processed/jravan/` with those of `processed/jra/`, one calendar year
at a time, and changes neither store:

- Reads go through `read_store_table(..., source=..., touches_price=False)`, so holdout days are
  never returned; dividends are read only for the race ids those reads returned. No D10 cut
  applies, because the comparison is a data check that no model or fit uses.
- Races match by `race_id`, runners by (`race_id`, `horse_no`), dividends by (`race_id`, `pool`,
  `combination`). Over the matched rows it counts the equal fields (`RACE_FIELDS`,
  `RUNNER_FIELDS`; post times as minutes of the day, `finish_time_s` and `win_odds` at the
  tenth), the races whose Win odds all agree and those whose payouts all agree, and the rows whose
  key repeats within a store. One-store, repeated-key and unnumbered counts are broken down by the
  race's `status` in that store.
- A runner with a null `horse_no` (jravan's undrawn runners of abandoned races) has no key: it
  stays out of the runner merge and of `runners.<source>_duplicate`, and is counted as
  `runners.<source>_unnumbered`. A matched race with a repeated runner key in either store does
  not agree on Win odds, even when every value matches (a race whose runners cannot be keyed one
  to one is not counted as agreeing), and nor does one with an unnumbered runner in either store.
  `races.payouts_agree` is computed from the dividend rows only: a repeated runner key does not
  change it (the owner's choice, 2026-11-28), and the key still shows in
  `runners.<source>_duplicate`. The printed lines and the report legend say so.
- An existing `runners.parquet` keeps the abandoned races' undrawn runners at horse number 99, so
  `reconcile` run straight after this change still reports those duplicates. Run a full
  `horsetrack japan jravan runners` rebuild first; only then does `reconcile` reflect the null
  `horse_no`. Before it, check that the raw SE export has a year file for every year in the
  existing store: the command reads the year files present (or only the `--year` ones) and
  replaces `runners.parquet` in full, so a missing year loses its runners and its races' winner
  times in `races.parquet` (`finish_time_s` is reset from the rebuilt runners), with no error.
- The command prints the overall counts and rates; the detail by year, with up to 20 failing race
  ids per check, goes to `reports/jravan-reconcile.md` through `write_report`
  (`sources=('jravan', 'jra')`), which refuses the repository. Its figures come from a licensed
  source (D21) and are not in git.

## The model-input coverage audit (#374)

`horsetrack japan coverage [--write-doc]` (`countries/japan/research/coverage.py`) states, for
every input of the C0-C6 stack (docs/modeling.md) and the evaluation's own, which source and
table supplies it, over which dates and where the gaps are. The inputs, their supplies and the
tickets that cover each gap are `countries/japan/config/model_inputs.yaml`. A supply may be a
jravan table, a jravan-only table, the time-series day files or a dumped family
(`records/<DATASPEC>/<RT>`), and it is read column-scoped with holdout days dropped. The private
report goes to `reports/data-coverage.md`; `--write-doc` writes the committed
[docs/data-coverage.md](../data-coverage.md), where every JRA-VAN and JRDB supply shows
`withheld (D21)` and no figure.

## HC and WC: workouts (#229)

`horsetrack.countries.japan.handicap.workouts_jravan` (beside #137's JRDB `workouts`);
`horsetrack japan jravan workouts`. JRA-VAN's 坂路 (HC) and ウッド (WC) automatic workout times as a
second, first-party workout source with #137's columns:

- `build_workout_table(raw=None, out=None)` reads every `stored/SLOP/HC/<YYYY>.jvd` and
  `stored/WOOD/WC/<YYYY>.jvd` (a missing folder is no rows; neither is a `FileNotFoundError`),
  keeps one version per key (`records.latest_versions` on the layout's key items, across all the
  year files of a record type; a kept deletion has no row) and writes `workouts.parquet`, sorted
  by workout date, centre, course, time and horse, through `records.write_parquet`. An `out`
  inside the repository is `paths.DataDirInsideRepo`.
- Columns: `horse_id` (血統登録番号 as printed, the store's id; blank or all zeros null, the row
  kept), `workout_date` and `race_date` (both 調教年月日; `race_date` lets `read_store_table` scope
  and drop holdout days by workout date), `workout_time` (調教時刻, `HH:MM`), `centre` (トレセン区分
  0 `miho`, 1 `ritto`, else `other`), `course` (`hill` for HC, `wood` for WC), `furlongs` (the
  largest n whose n-furlong total is measured), `split_first_s` (that total), `split_mid_s` (the
  3-furlong total), `final_furlong_s` (the 200 m to 0 m lap). Times are tenths of a second; all
  zeros (no measure) or all nines (over the limit) is null. The totals are found by the distance
  in the item name, since one name is spelled differently from the others. `effort` and `partner`
  are null: the source has neither.
- As of t (owner decisions on #229, 2026-11-27): a workout counts from `published_at`, (workout
  date + 1 day) 00:00 Asia/Tokyo, strictly before t, and only for a race on a later day;
  データ作成年月日 is ignored, and the latest stored version is used at every t (accepted
  look-ahead, as for the masters). `workout_table` and `workout_features` are #137's with these
  rules: `days_since_hard` is always null, and no JRDB table or `HORSETRACK_JRDB_FEATURES` is read.
- The command writes the build counts to `reports/jravan-workouts.json` and the coverage per
  centre and course (first and last workout date, rows, horses; holdout days not read) to
  `reports/jravan-workouts-coverage.json`, both through `write_report`.

## Card versions (#401)

`horsetrack.countries.japan.jravan.card_versions`; `horsetrack japan jravan card-versions
[--as-of YYYY-MM-DD]` (default today in Tokyo). It builds no table: it states which versions of
the race card the export holds.

JV-Data publishes a race (RA) and each runner (SE) in versions told apart by データ区分, each
stamped with データ作成年月日: `1` entries (出走馬名表) and `2` the card (出馬表) before the race,
`3`-`6` flash results (速報成績) on race day, `7` the final result (成績); besides these, `9` an
abandoned race (レース中止), `A` a NAR race (地方競馬), `B` an overseas race (海外国際レース) and
`0` a deletion (削除). The builders keep each key's latest version (`records.latest_versions`).

- `census(*, raw=None, as_of)` reads `stored/<DATASPEC>/RA|SE/*.jvd` of every DATASPEC folder,
  streamed, and counts per record type the records per データ区分 and per race year, the keys
  (the layout's key items) holding more than one version with their codes in データ作成年月日
  order (a same-day tie by each version's last occurrence in read order: folders, then files,
  sorted), and the pre-race versions (`1`, `2`) of races run before
  `as_of`. A version is a key's (データ区分, データ作成年月日): a record repeating one already read
  (the same record in `stored/RACE` and `stored/DIFN`) counts once, the repeats as `duplicates`.
  Each record's two-byte record type is checked first, whatever its width or day: one that is not
  the folder's type (a file of another type misfiled there) stops the census (`RecordTypeError`).
  Its race date is read next, from its 開催年 and 開催月日 bytes alone: a record on a holdout day
  is read no further, whatever its width, and counted only as `holdout_skipped` (D14); one
  without a valid race date only as `undated`. The others are then checked: one of the wrong
  width, or too short to hold its date, stops the census (`RecordLengthError`). Either error
  names its file (`stored/<DATASPEC>/<RA|SE>/<file>`). Combos pool every folder, while the
  builders read `stored/RACE` one year file at a time: a combo's last version is the one
  `latest_versions` keeps only for the same records in the same order.
- `final_only`: true when no version `1`-`6` is held; null (inconclusive) when the record type
  has no record to count (no file, only empty files, every record skipped), never true. The
  command fails, writing no report, when RA or SE has no file under any `stored/<DATASPEC>/`
  (an incomplete copy of the export), and prints `inconclusive` for a null verdict.
- The report, `<reports dir>/jravan-card-versions.json` through `records.write_build_report`,
  holds counts, codes and years only; its figures are withheld (D21).

The run on the export: `horsetrack japan jravan card-versions`, run 2026-11-27. What it found is
withheld (D21), counts, codes and verdict alike, and so is whether the export holds any pre-race
version, in two files under `$HORSETRACK_DATA_DIR/reports/`. The report `jravan-card-versions.json`
holds the census listed above for RA and SE, `final_only` included. `jravan-spec-figures.md` holds
the removed text: the codes of データ区分 each record type holds, what the keys with more than one
version hold, a record-level case, and what the result means for the card columns. The
availability rule for `runners.is_scratched`, `races.field_size`, `races.status` and
`meetings.status` is in docs/specs/as-of.md ("Accepted leak: results-derived card columns").

Pre-race card versions can be kept by reading them before the race, each with the time it was
read; the race-day card log does so since #426:

- The JRA official 出馬表 on race day is the feed for it. `jra/official_card.py` parses a race's
  出馬表 page (JRADB `pw01dde`) into `races` and `racecard_runners` rows, the scratches as printed
  (`is_scratched`) and each runner row stamped `card_scraped_utc`, the page's fetch time. Since
  #426, `log-day` fetches each race's 出馬表 page at the `cards` grid points before the off
  (`jra/capture.py`, `capture_cards`) and appends the parsed rows with their fetch time to
  `<VENUE>.cards.jsonl.gz` (docs/specs/odds-log.md, "Card log (ticket #426)", which holds the
  owner's availability rule). No store table or as-of view reads them yet.
- JV-Link's regular (non-setup) RACE reads during race week deliver versions `1` and `2` while
  they are current. The export is a bulk read of the stored data (#196), and the Windows VM logs
  nothing between exports (no repository code runs there); keeping them would need a race-week
  reader on the VM and a folder of its own under `raw/jravan/`.

## CK: career counts (#407)

`horsetrack.countries.japan.jravan.career_counts` writes `processed/jravan/career_counts.parquet`
from JV-Data CK (出走別着度数): per runner of a race, its placings so far under each condition, and
its jockey's and trainer's this year and in total, as of that race. It is not in `schemas.TABLES`;
its availability rule is the owner's (answer B on #407, 2026-11-28): `offset` on `race_date`,
`offset_min: 0` in `config/availability.yaml`, so a view shows a race's rows from 00:00 JST of its
race date (the card's rule), and the build drops any key whose kept version was made after the
race date (a version made later could hold the race's own result), counting it in
`created_after_race`. The table carries `horse_id`, not `horse_no` (CK has no 馬番); a join to the jravan `runners` table is
on (`race_id`, `horse_id`).

- `build_career_counts(*, raw=None, out=None, chunk_records=20_000) -> BuildReport` reads
  `<raw>/stored/SNPN/CK/all.jvd` (one multi-GB file; no file is a `FileNotFoundError`) in two
  steps, in bounded memory. One pass streams it through `records.iter_lines`: each record's type is
  checked, then its race date is read from its 開催年 and 開催月日 bytes alone, and a record on a
  holdout day is read no further, whatever its width, and counted only as `holdout_skipped`. Every
  other record must be the layout's width (`RecordLengthError` with the file's record number); one
  without a valid race date (`undated`) or outside the JRA venues 01-10 (`non_jra`) is dropped, and
  the rest are spilled, undecoded, to one temporary file per race month beside the output (removed
  when the build ends). Each month is then decoded alone: one version per key
  (`records.latest_versions` on 開催年, 開催月日, 競馬場コード, 開催回, 開催日目, レース番号 and
  血統登録番号; a key whose latest version is a deletion has no rows and counts in `deletions`,
  whatever its date). A key whose kept version's データ作成年月日 is after its race date (開催年 +
  開催月日) has no rows either and counts in `created_after_race`; a version made on the race date
  is kept, and an earlier version never stands in for a later one. A blank or invalid
  データ作成年月日 on a kept version cannot be shown to be on or before the race date, so it is
  dropped and counted in `created_after_race` too. The kept records are sorted, and written one
  row group per race day (`write_days`, #908; a group per month before) through a `ParquetWriter`
  (zstd) into a tmp file, then `os.replace`. Rows are sorted
  by `race_id, horse_id, subject, period, condition` (plain string order); the same records, in any
  order and at any chunk size, give the same bytes.
- What bounds the build's memory: the streaming pass holds one chunk of `chunk_records` raw
  records (and that chunk split by month) at a time; each spill file holds one race month, and the
  decode reads, decodes and writes one month at a time (its raw bytes, decoded columns and Arrow
  table, released before the next), so the peak follows the largest race month and the chunk
  size, not the size of the CK file. The `ParquetWriter` keeps only the written row groups'
  metadata.
- `CAREER_COUNTS_SCHEMA`: `race_id` (`keys.race_id`), `race_date`, `horse_id` (血統登録番号; CK
  has no 馬番), `subject` (`horse`, `jockey`, `trainer`), `subject_id`, `period` (`career`,
  `this_year`), `condition`, and `first`, `second`, `third`, `fourth`, `fifth`, `unplaced` (int64,
  null when not a number).
- The rows come from the layout, never a list: a leaf whose name ends in `着回数` with six repeats
  is a placing-counts item (1st to 5th and out of the first five), its `condition` the name
  without `着回数` and a trailing `・` or `･` (`芝直・着回数` -> `芝直`). A top-level item is a
  `horse` row (`subject_id` 血統登録番号, `period` `career`); a sub-item of the group whose name
  holds `騎手` a `jockey` row (`subject_id` the top-level 騎手コード), of the one holding `調教師` a
  `trainer` row (調教師コード); the group's first occurrence is `this_year` (本年), the second
  `career` (累計). The owner's and breeder's groups and 脚質傾向 write no row.

`horsetrack japan jravan career-counts` runs the build and writes `reports/jravan-career_counts.json`
through `write_build_report`, counts only: `records`, `holdout_skipped`, `undated`, `non_jra`,
`versions_dropped`, `deletions`, `created_after_race`, `kept` (runners with rows) and `rows`, and
`rows` per race year; every record read counts once, `records = holdout_skipped + undated +
non_jra + versions_dropped + deletions + created_after_race + kept`.
The report holds no wall time or peak memory. The run's figures, its wall time and peak memory
included, are withheld (D21) and stay out of the repository.
