# Data audit: public summary

Built by `horsetrack japan data-audit --write-doc` (#1187). A table, source or frame block built on JRA-VAN, JRDB or Team-Nave shows withheld and no figure (D21); the full figures are in the private report. Holdout days are counted, never read.

## Flags

- Store tables no frame block reads (19 of 64): hkjc/dividends, hkjc/horse_runs, hkjc/horses, hkjc/incidents, hkjc/meetings, hkjc/races, hkjc/runners, hkjc/running_comments, hkjc/sectionals, jra/dividends, jra/horse_pedigree, jra/jrdb_horse_pedigree, jra/odds_timeseries.bak-2026-12-06, jra/races, jra/runners, jra/win5, jravan/horse_runs, jravan/meetings, jravan/mining_prediction_versions
- Tables no block reads with no reason (not retired, kept or Hong Kong) (2): jra/jrdb_horse_pedigree, jra/odds_timeseries.bak-2026-12-06
- Frame blocks declared but not built (0 of 108): none
- Sources pulled but not parsed (24): jra/official_card_racelist, jra/official_menu, jra/official_racelist, jra/official_results_racelist, jra/probe_228, jravan/_delta_843, jravan/probe, jrdb/HJC, jrdb/JRDB, jrdb/OT, jrdb/PACH, jrdb/PACI, jrdb/SEC, teamnave/probe, netkeiba/racecard, netkeiba/racelist, netkeiba/result_live, netkeiba/win5_probe, nar/netkeiba, nar/policy, nar, hktrack/entries, hktrack/hkjc, hktrack/racecard
- Raw types expected but missing (licensed sources' withheld) (0): none
- Store tables expected but missing (licensed sources' withheld) (0): none

## Tables no block reads, and why

- hkjc/dividends: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/horse_runs: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/horses: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/incidents: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/meetings: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/races: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/runners: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/running_comments: Hong Kong is paused: kept as ported, read by no block until it resumes
- hkjc/sectionals: Hong Kong is paused: kept as ported, read by no block until it resumes
- jra/dividends: kept: read by bets/settle.py, logger/compact.py and the studies; under D21 the only dividends whose figures may be public
- jra/horse_pedigree: kept: the jrdb build merges JRDB UKC over it into jrdb_horse_pedigree, and the lineage study reads it
- jra/jrdb_horse_pedigree: no reason given (flagged)
- jra/odds_timeseries.bak-2026-12-06: no reason given (flagged)
- jra/races: kept: read by bets/settle.py, the jrdb build join (jrdb/join.py, jrdb/tables.py) and many studies; under D21 the only results source whose figures may be public
- jra/runners: kept: read by bets/settle.py, the jrdb build join (jrdb/join.py, jrdb/tables.py) and many studies; under D21 the only results source whose figures may be public
- jra/win5: kept: the WIN5 history; JRA-VAN dividends carry no WIN5
- jravan/horse_runs: kept: built by `jravan horse-runs` from the jravan races and runners; the frame's runs block reads those tables and the form tables directly, so no module reads it today
- jravan/meetings: kept: the race days `jrdb backfill` fetches (jrdb/backfill.py)
- jravan/mining_prediction_versions: kept: every version of the JRA-VAN mining predictions, read by the debut mining study (the owner's rule C, jravan.mining.mining_at)
- jra/horse_runs: retired, not built: empty: netkeiba horse pages are not pulled or parsed for JRA, and no code reads the table; JRA-VAN supplies every run (jravan/horse_runs, the frame's runs block)
- jra/horses: retired, not built: empty: netkeiba horse pages are not pulled or parsed for JRA, and no code reads the table; JRA-VAN supplies the horse masters (jravan/horses)
- jra/incidents: retired, not built: empty: the JRA results parser writes no incident rows (scratches, falls and demotions are runner columns), and no code reads the table
- jra/meetings: retired, not built: a full duplicate of the JRA-VAN meetings table (jravan/meetings), and no code reads it; the jra races still carry each race day and venue
- jra/running_comments: retired, not built: empty: netkeiba co-running comment pages are not pulled or parsed for JRA, and no code reads the table
- jra/sectionals: retired, not built: empty: netkeiba sectional pages are not pulled or parsed for JRA, and no code reads the table

## Sources

### jra

- refresh: the odds logger on race days (LaunchAgent horsetrack.japan.logger, `horsetrack japan launchd`; `log-day`), the VM's copy pulled by `horsetrack japan pull-vm` (LaunchAgent horsetrack.pull-vm.<host>), the day files built by `horsetrack japan compact`
- raw types: jra, official_card_racelist, official_menu, official_odds, official_racelist, official_results_racelist, probe_228
- raw files: 34,798; last run 2026-12-06
- store tables: jra/odds_timeseries
- frame blocks: log_t3, log_t2, log_pairs
- missing raw types (expected, no file): none
- missing store tables (expected, not built): none

### jravan

- withheld (D21)
- refresh: JV-Link stored and time-series exports on the Windows VM, shipped by hand over SSH into raw/jravan/_incoming; `horsetrack japan jravan dump` into interim records, then the per-table commands (`jravan races`, `runners`, `timeseries`, ...)
- raw types: _delta_843, probe, records, stored, timeseries
- store tables: jravan/breeders, jravan/breeding_horses, jravan/career_counts, jravan/course_notes, jravan/dividends, jravan/exclusions, jravan/final_odds, jravan/form_races, jravan/form_runners, jravan/horse_extras, jravan/horse_pedigree, jravan/horse_runs, jravan/horses, jravan/jockeys, jravan/lineages, jravan/meetings, jravan/mining_prediction_versions, jravan/mining_predictions, jravan/odds_timeseries, jravan/owners, jravan/pool_votes, jravan/produce, jravan/race_extras, jravan/races, jravan/runner_extras, jravan/runners, jravan/sales, jravan/schedule, jravan/special_registrations, jravan/trainers, jravan/workouts
- frame blocks: breeder_master, pedigree, ck_horse, ck_jockey, ck_trainer, course_note, pairs_board, y_price, exclusions, runs, horse_extra, horse_static, jockey_master, mining_dm, mining_tm, board_open, board_eve, board_morning, board_t60, board_t55, board_t50, board_t45, board_t40, board_t35, board_t30, board_t25, board_t20, board_t15, board_t10, board_t5, board_t4, board_t3, board_t2, board_t1, board_t11, board_t6, captures, pairs_open, pairs_eve, pairs_morning, pairs_t60, pairs_t55, pairs_t50, pairs_t45, pairs_t40, pairs_t35, pairs_t30, pairs_t25, pairs_t20, pairs_t15, pairs_t10, pairs_t5, pairs_t4, pairs_t3, pairs_t2, pairs_t1, pairs_t11, pairs_t6, owner_master, race_extra, race_extra_going, y_race_extra, card, card_going, y_result, spine, track_first, track_last, trainer_master, runner_extra, y_runner_extra, card_weights, log_t3, log_t2, special_reg, schedule, sale, tn_late_t15, tn_late_t11, tn_late_t10, tn_late_t9, tn_late_t8, tn_late_t7, tn_late_t6, tn_late_t5, tn_late_t4, tn_late_t3, tn_late_t2, tn_late_t1, wx_t180, wx_t60, wx_t0, jv_workouts

### jrdb

- withheld (D21)
- refresh: nightly LaunchAgent horsetrack.japan.jrdb-fetch (`horsetrack japan jrdb fetch`), `jrdb backfill` by hand, the tables by `jrdb build`
- raw types: BAC, CHA, CYB, HJC, JOA, JRDB, KAB, KKA, KYI, OT, OU, OW, OZ, PACH, PACI, SEC, SED, SKB, TYB, UKC
- store tables: jra/jrdb_exacta_odds, jra/jrdb_horse_pedigree, jra/jrdb_meetings, jra/jrdb_post_race, jra/jrdb_pre_race, jra/jrdb_quinella_odds, jra/jrdb_races, jra/jrdb_wide_odds, jra/jrdb_workouts
- frame blocks: jrdb_exacta_odds, jrdb_kab, y_jrdb_sed, y_jrdb_skb, jrdb_kyi, jrdb_cyb, jrdb_joa, jrdb_tyb, jrdb_kka, jrdb_oz, jrdb_quinella_odds, jrdb_bac, jrdb_wide_odds, jrdb_cha

### teamnave

- withheld (D21)
- refresh: LaunchAgent horsetrack.japan.teamnave-fetch (`horsetrack japan teamnave install-agent`): `teamnave fetch --days new` and `teamnave build` twice a day
- raw types: odds, probe
- store tables: teamnave/teamnave_odds/FUKU, teamnave/teamnave_odds/SANFUKU, teamnave/teamnave_odds/TAN, teamnave/teamnave_odds/UMAFUKU, teamnave/teamnave_odds/UMATAN, teamnave/teamnave_odds/WAKU, teamnave/teamnave_odds/WIDE
- frame blocks: tn_late_t15, tn_late_t11, tn_late_t10, tn_late_t9, tn_late_t8, tn_late_t7, tn_late_t6, tn_late_t5, tn_late_t4, tn_late_t3, tn_late_t2, tn_late_t1

### netkeiba

- refresh: netkeiba pages through `horsetrack scrape` (core.ingest), the store by `horsetrack store build`; the pages before 2026-11-24 came with the HKTrack port
- raw types: fixture, pedigree_card, racecard, racelist, result_live, results, win5_day, win5_probe, win5_year
- raw files: 66,760; last run 2026-12-04
- store tables: jra/dividends, jra/horse_pedigree, jra/races, jra/runners, jra/win5
- frame blocks: none
- missing raw types (expected, no file): none
- missing store tables (expected, not built): none

### nar

- refresh: the NAR capture from nar.netkeiba.com (`countries/japan/nar`), run by hand
- raw types: netkeiba, policy
- raw files: 22; last run 2026-11-30
- store tables: none
- frame blocks: none
- missing raw types (expected, no file): none
- missing store tables (expected, not built): none

### jma

- refresh: `horsetrack japan weather fetch` by hand, then `horsetrack japan weather build`
- raw types: amedas_hourly
- raw files: 3,348; last run 2026-12-05
- store tables: jra/weather
- frame blocks: wx_t180, wx_t60, wx_t0
- missing raw types (expected, no file): none
- missing store tables (expected, not built): none

### hktrack

- refresh: none: the one-off port of HKTrack's data dir on 2026-11-24 (PORTED.json); Hong Kong is paused, its store rebuilt by `horsetrack store build`
- raw types: corunning, entries, fixture, hkjc, horse, racecard, results, sectional
- raw files: 49,446; last run 2026-11-21
- store tables: hkjc/dividends, hkjc/horse_runs, hkjc/horses, hkjc/incidents, hkjc/meetings, hkjc/races, hkjc/runners, hkjc/running_comments, hkjc/sectionals
- frame blocks: none
- missing raw types (expected, no file): none
- missing store tables (expected, not built): none

## Store tables

### hkjc/dividends

- 2010-01-01 to 2026-09-27; 208,011 rows; 1,443 race days; 13,562 races; 0 gap days
- 6 columns; read by: none

### hkjc/horse_runs

- 2002-06-09 to 2026-09-16; 182,147 rows; 1,962 race days; 17,014 races; 0 gap days
- 23 columns; read by: none

### hkjc/horses

- 2026-09-21 to 2026-09-22 (by profile_scraped_utc); 8,439 rows on 2 days; 0 gap days
- 12 columns; read by: none

### hkjc/incidents

- 2010-01-01 to 2026-09-27; 163,230 rows; 1,436 race days; 13,492 races; 0 gap days
- 5 columns; read by: none

### hkjc/meetings

- 2010-01-01 to 2026-09-27; 1,445 rows; 1,445 race days; 0 races; 0 gap days
- 8 columns; read by: none

### hkjc/races

- 2010-01-01 to 2026-09-27; 13,562 rows; 1,443 race days; 13,562 races; 0 gap days
- 22 columns; read by: none

### hkjc/runners

- 2010-01-01 to 2026-09-27; 170,090 rows; 1,443 race days; 13,557 races; 0 gap days
- 32 columns; read by: none

### hkjc/running_comments

- 2010-01-01 to 2026-09-16; 165,898 rows; 1,434 race days; 13,466 races; 0 gap days
- 6 columns; read by: none

### hkjc/sectionals

- 2010-01-01 to 2026-09-27; 611,059 rows; 1,436 race days; 13,488 races; 0 gap days
- 10 columns; read by: none

### jra/dividends

- 2010-01-05 to 2026-11-23; 699,150 rows; 1,831 race days; 58,406 races; 3 gap days
- 6 columns; read by: none

### jra/horse_pedigree

- 2026-11-19 to 2026-11-19 (by scraped_utc); 32,668 rows on 1 days; 0 gap days
- 13 columns; read by: none

### jra/jrdb_exacta_odds

- withheld (D21)

### jra/jrdb_horse_pedigree

- withheld (D21)

### jra/jrdb_meetings

- withheld (D21)

### jra/jrdb_post_race

- withheld (D21)

### jra/jrdb_pre_race

- withheld (D21)

### jra/jrdb_quinella_odds

- withheld (D21)

### jra/jrdb_races

- withheld (D21)

### jra/jrdb_wide_odds

- withheld (D21)

### jra/jrdb_workouts

- withheld (D21)

### jra/odds_timeseries

- 2026-11-21 to 2026-11-30; 3,448,234 rows; 4 race days; 60 races; 1 gap days
- 18 columns; read by: log_t3, log_t2, log_pairs

### jra/odds_timeseries.bak-2026-12-06

- 2026-11-21 to 2026-11-22; 675,366 rows; 2 race days; 24 races; 0 gap days
- 16 columns; read by: none

### jra/races

- 2010-01-05 to 2026-11-23; 58,406 rows; 1,831 race days; 58,406 races; 3 gap days
- 29 columns; read by: none

### jra/runners

- 2010-01-05 to 2026-11-23; 824,386 rows; 1,831 race days; 58,406 races; 3 gap days
- 40 columns; read by: none

### jra/weather

- 2003-10-01 to 2026-11-30 (by obs_utc); 2,436,756 rows on 8,461 days; 0 gap days
- 10 columns; read by: wx_t180, wx_t60, wx_t0

### jra/win5

- 2011-04-24 to 2026-11-23; 910 rows; 910 race days; 0 races; 784 gap days
- 10 columns; read by: none

### jravan/breeders

- withheld (D21)

### jravan/breeding_horses

- withheld (D21)

### jravan/career_counts

- withheld (D21)

### jravan/course_notes

- withheld (D21)

### jravan/dividends

- withheld (D21)

### jravan/exclusions

- withheld (D21)

### jravan/final_odds

- withheld (D21)

### jravan/form_races

- withheld (D21)

### jravan/form_runners

- withheld (D21)

### jravan/horse_extras

- withheld (D21)

### jravan/horse_pedigree

- withheld (D21)

### jravan/horse_runs

- withheld (D21)

### jravan/horses

- withheld (D21)

### jravan/jockeys

- withheld (D21)

### jravan/lineages

- withheld (D21)

### jravan/meetings

- withheld (D21)

### jravan/mining_prediction_versions

- withheld (D21)

### jravan/mining_predictions

- withheld (D21)

### jravan/odds_timeseries

- withheld (D21)

### jravan/owners

- withheld (D21)

### jravan/pool_votes

- withheld (D21)

### jravan/produce

- withheld (D21)

### jravan/race_extras

- withheld (D21)

### jravan/races

- withheld (D21)

### jravan/runner_extras

- withheld (D21)

### jravan/runners

- withheld (D21)

### jravan/sales

- withheld (D21)

### jravan/schedule

- withheld (D21)

### jravan/special_registrations

- withheld (D21)

### jravan/trainers

- withheld (D21)

### jravan/workouts

- withheld (D21)

### teamnave/teamnave_odds/FUKU

- withheld (D21)

### teamnave/teamnave_odds/SANFUKU

- withheld (D21)

### teamnave/teamnave_odds/TAN

- withheld (D21)

### teamnave/teamnave_odds/UMAFUKU

- withheld (D21)

### teamnave/teamnave_odds/UMATAN

- withheld (D21)

### teamnave/teamnave_odds/WAKU

- withheld (D21)

### teamnave/teamnave_odds/WIDE

- withheld (D21)

## Frame blocks

### board_open

- withheld (D21): reads a licensed table

### board_eve

- withheld (D21): reads a licensed table

### board_morning

- withheld (D21): reads a licensed table

### board_t60

- withheld (D21): reads a licensed table

### board_t55

- withheld (D21): reads a licensed table

### board_t50

- withheld (D21): reads a licensed table

### board_t45

- withheld (D21): reads a licensed table

### board_t40

- withheld (D21): reads a licensed table

### board_t35

- withheld (D21): reads a licensed table

### board_t30

- withheld (D21): reads a licensed table

### board_t25

- withheld (D21): reads a licensed table

### board_t20

- withheld (D21): reads a licensed table

### board_t15

- withheld (D21): reads a licensed table

### board_t10

- withheld (D21): reads a licensed table

### board_t5

- withheld (D21): reads a licensed table

### board_t4

- withheld (D21): reads a licensed table

### board_t3

- withheld (D21): reads a licensed table

### board_t2

- withheld (D21): reads a licensed table

### board_t1

- withheld (D21): reads a licensed table

### board_t11

- withheld (D21): reads a licensed table

### board_t6

- withheld (D21): reads a licensed table

### captures

- withheld (D21): reads a licensed table

### card

- withheld (D21): reads a licensed table

### card_weights

- withheld (D21): reads a licensed table

### card_going

- withheld (D21): reads a licensed table

### y_result

- withheld (D21): reads a licensed table

### ck_horse

- withheld (D21): reads a licensed table

### ck_jockey

- withheld (D21): reads a licensed table

### ck_trainer

- withheld (D21): reads a licensed table

### exclusions

- withheld (D21): reads a licensed table

### jrdb_kyi

- withheld (D21): reads a licensed table

### jrdb_cyb

- withheld (D21): reads a licensed table

### jrdb_joa

- withheld (D21): reads a licensed table

### jrdb_tyb

- withheld (D21): reads a licensed table

### jrdb_kka

- withheld (D21): reads a licensed table

### jrdb_cha

- withheld (D21): reads a licensed table

### y_jrdb_sed

- withheld (D21): reads a licensed table

### y_jrdb_skb

- withheld (D21): reads a licensed table

### jrdb_bac

- withheld (D21): reads a licensed table

### jrdb_kab

- withheld (D21): reads a licensed table

### jrdb_oz

- withheld (D21): reads a licensed table

### jrdb_quinella_odds

- withheld (D21): reads a licensed table

### jrdb_wide_odds

- withheld (D21): reads a licensed table

### jrdb_exacta_odds

- withheld (D21): reads a licensed table

### log_t3

- withheld (D21): reads a licensed table

### log_t2

- withheld (D21): reads a licensed table

### log_pairs

- panel pairs; reads jra/odds_timeseries
- built 2026 to 2026 (1 years), 7,196 rows

### mining_dm

- withheld (D21): reads a licensed table

### mining_tm

- withheld (D21): reads a licensed table

### special_reg

- withheld (D21): reads a licensed table

### schedule

- withheld (D21): reads a licensed table

### course_note

- withheld (D21): reads a licensed table

### pairs_board

- withheld (D21): reads a licensed table

### pairs_open

- withheld (D21): reads a licensed table

### pairs_eve

- withheld (D21): reads a licensed table

### pairs_morning

- withheld (D21): reads a licensed table

### pairs_t60

- withheld (D21): reads a licensed table

### pairs_t55

- withheld (D21): reads a licensed table

### pairs_t50

- withheld (D21): reads a licensed table

### pairs_t45

- withheld (D21): reads a licensed table

### pairs_t40

- withheld (D21): reads a licensed table

### pairs_t35

- withheld (D21): reads a licensed table

### pairs_t30

- withheld (D21): reads a licensed table

### pairs_t25

- withheld (D21): reads a licensed table

### pairs_t20

- withheld (D21): reads a licensed table

### pairs_t15

- withheld (D21): reads a licensed table

### pairs_t10

- withheld (D21): reads a licensed table

### pairs_t5

- withheld (D21): reads a licensed table

### pairs_t4

- withheld (D21): reads a licensed table

### pairs_t3

- withheld (D21): reads a licensed table

### pairs_t2

- withheld (D21): reads a licensed table

### pairs_t1

- withheld (D21): reads a licensed table

### pairs_t11

- withheld (D21): reads a licensed table

### pairs_t6

- withheld (D21): reads a licensed table

### horse_extra

- withheld (D21): reads a licensed table

### owner_master

- withheld (D21): reads a licensed table

### breeder_master

- withheld (D21): reads a licensed table

### jockey_master

- withheld (D21): reads a licensed table

### trainer_master

- withheld (D21): reads a licensed table

### y_price

- withheld (D21): reads a licensed table

### race_extra

- withheld (D21): reads a licensed table

### race_extra_going

- withheld (D21): reads a licensed table

### y_race_extra

- withheld (D21): reads a licensed table

### runner_extra

- withheld (D21): reads a licensed table

### y_runner_extra

- withheld (D21): reads a licensed table

### runs

- withheld (D21): reads a licensed table

### sale

- withheld (D21): reads a licensed table

### spine

- withheld (D21): reads a licensed table

### horse_static

- withheld (D21): reads a licensed table

### pedigree

- withheld (D21): reads a licensed table

### tn_late_t15

- withheld (D21): reads a licensed table

### tn_late_t11

- withheld (D21): reads a licensed table

### tn_late_t10

- withheld (D21): reads a licensed table

### tn_late_t9

- withheld (D21): reads a licensed table

### tn_late_t8

- withheld (D21): reads a licensed table

### tn_late_t7

- withheld (D21): reads a licensed table

### tn_late_t6

- withheld (D21): reads a licensed table

### tn_late_t5

- withheld (D21): reads a licensed table

### tn_late_t4

- withheld (D21): reads a licensed table

### tn_late_t3

- withheld (D21): reads a licensed table

### tn_late_t2

- withheld (D21): reads a licensed table

### tn_late_t1

- withheld (D21): reads a licensed table

### track_first

- withheld (D21): reads a licensed table

### track_last

- withheld (D21): reads a licensed table

### wx_t180

- withheld (D21): reads a licensed table

### wx_t60

- withheld (D21): reads a licensed table

### wx_t0

- withheld (D21): reads a licensed table

### jv_workouts

- withheld (D21): reads a licensed table
