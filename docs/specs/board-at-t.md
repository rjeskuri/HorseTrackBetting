# The board at a decision time

Code: `src/horsetrack/countries/japan/board/snapshot.py`. Input: rows of the odds snapshot log
(docs/specs/odds-log.md), as `odds_log.read_rows` returns them.

## Availability rule

- A row is available at its `fetched_utc`; when that key is absent or null (HKTrack logs), at its
  `snapshot_utc`. A row with neither readable is never used.
- `board_at(rows, race_id, t)` uses only rows of that race available at or before t. For each
  (pool, combination) it takes the latest such row; at the same instant the later row in the log
  wins. Nothing available after t is used, in any pool or in the totals.
- Pools read: WIN (`win[runner]`), PLACE (`place[runner] = (odds, odds_hi)`) and QUINELLA_PLACE
  (`wide[(a, b)] = (odds, odds_hi)` with a < b, read from `'a,b'` in either order, so `'2,1'` and
  `'1,2'` are one pair). `odds_hi` is None when the row has none.
- Quinella and bracket (#795), both empty by default: QUINELLA (`quinella[(a, b)] = odds`, a < b)
  and BRACKET_QUINELLA (`bracket[(x, y)] = odds`, x <= y, `'1,1'` a same-bracket pair), one price
  each, from logged and JRA-VAN history rows alike, by the same latest-row rule. Bracket pairs are
  keyed by bracket numbers (docs/specs/board-feed.md, "The bracket draw"). Other pools (FORECAST,
  TRIO, TIERCE) are not read.
- A runner whose latest WIN or PLACE row has `status_raw` `SCR` is in `scratched` and has no price
  in any pool, Wide and Quinella pairs included; a scratch never removes a bracket pair. Any row
  with null odds is unpriced.
- `totals[pool]` is the `investment` of the latest `__pool__` row of that pool that carries one.
- `capture_utc` is the oldest availability time among the price rows used: the rows that reach
  `win`, `place` or `wide`, plus the `SCR` rows that put a runner in `scratched`. Totals do not
  count, and neither does a row dropped for naming a scratched runner (a Wide pair the logger
  stopped refreshing after a scratch, or a stale priced PLACE row), so staleness is neither
  understated nor pinned to rows the board does not show. When no row is used, it is the oldest
  among all the latest price rows. Quinella and bracket rows never count (#795), so a pair the
  logger stopped refreshing leaves `capture_utc` as it was before the pairs were read.
- No price row (WIN, PLACE or Wide) of the race available by t gives None, even when pool totals
  or Quinella and bracket rows are.
- `starters` is the number of runners with a WIN price; `context()` gives venue and race number
  from the race id `jra:<date>:<VENUE>:<NN>`.

## JRA-VAN history: stamp plus lag

The owner's decision 3a (2026-11-29, #792): a JRA-VAN history row (`processed/jravan/
odds_timeseries/`, no `fetched_utc`) is in a bettor's hand only after its stamp plus the
availability lag, and the captures stamped just before the post (the T-1/T-0 captures) are
post-close. The rule is `boards.jravan_boards` in `config/availability.yaml`.

- `BoardLag(lag_s, post_close_min)`. `load_board_lag(path=None)` reads `lag_s` and
  `post_close_min` from the private lag file, `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json`
  by default (resolved at the call), which #791's `horsetrack japan board-lag run` writes. A
  missing file is `BoardLagUnknown`, naming that command; a value that is not a whole number of at
  least 0 is a ValueError. The values are JRA-VAN-derived and never appear in the repository
  (D21).
- `board_at(rows, race_id, t, post_utc=post, jravan_lag=lag)`: a row without a fetch time
  (`fetched_utc` null or absent) is available at `snapshot_utc + lag_s`, and a row stamped fewer
  than `post_close_min` minutes before `post_utc` (the keyword, not the row's own post) is on no
  board at any t; one stamped exactly `post_close_min` before is kept. Rows with a `fetched_utc`
  keep it and are never post-close. A lag without `post_utc` is a ValueError. Without
  `jravan_lag`, every read is the rule above, unchanged; frozen studies keep the reads their specs
  name and only new readers pass it.
- The named checkpoints are T-11 and T-6, to match the history (leaderboard selections
  `predicted_final@T-11` and `@T-6`; `@T-10`, `@T-5` and `@T-2` stay accepted for the rows on the
  record).
  - `history_checkpoint(rows, race_id, post_utc=, k=, lag=)`, k 11 or 6 (any other k is a
    ValueError): the latest non-post-close rows stamped at or before post - k min, which is
    `board_at` at post - k min + `lag_s`, so `at_utc` and `capture_utc` carry the lag. None when
    there is no such row.
  - `live_checkpoint(rows, race_id, post_utc=, k=, now=)`, a logged day's board: among the rows
    with a `fetched_utc` at or before `now` whose page clock (`source_update_utc`, else
    `snapshot_utc`) is at or before post - k min, the latest of each price by fetch time
    (`board_at` at `now` on those rows). Rows without a fetch time are left out. Kept as it is
    for the late-window studies; the live path reads `live_checkpoint_by_stamp`.
  - `live_checkpoint_by_stamp(rows, race_id, post_utc=, k=, now=)` (#1103), the live T-11 and
    T-6 board, by the history's definition. The stamp of a board is the minute it shows: a
    history row's `snapshot_utc` (JRA-VAN stamps whole minutes), a logged row's page clock
    (`source_update_utc`, else `snapshot_utc`) floored to the minute (`page_stamp`; the page
    prints HH時MM分). The board named T-k is the one stamped S = floor(post - k min), in history
    and live alike: among the race's rows with a `fetched_utc` at or before `now` and stamped at
    or before S, the latest of each price by fetch time, with `stamp_utc` S and `ready_utc` the
    first fetch of a WIN row stamped S, the moment a decision can be made on it. None until such
    a row is fetched, whatever older boards were, and for good when the page stamped S never
    appears (the page went from the minute before to a later one): never a fallback to an older
    board. JRA publishes a page 45 to 110 s after its stamp minute (docs/ledger.md), so the board
    available at the wall clock post - k carries an older stamp; the logger polls the Win/Place
    page after each minute mark from post - 12 to post - 4 (logger.yaml `stamp_polls`) so the
    stamped page is fetched soon after it appears.

## Final-state rule

- A row is final when `source_update_utc` is null and `最終オッズ` appears in `page_state` (rows
  from #21) or in `status_raw` (HKTrack rows).
- A capture is the set of rows of the race sharing one `snapshot_utc`. Its WIN rows are final when
  it has at least one priced WIN row and every priced WIN row is final; `SCR` rows do not count
  either way, and a capture with no priced WIN row is never final.
- `final_board` takes each pool's final capture (owner sign-off on #234, 2026-11-25), because
  HKTrack-format logs split a round into captures (WIN+PLACE, QUINELLA ~1 s on, Wide ~2 s on) and
  a pool can turn final a round after WIN. Log order does not matter.
  1. The anchor is the first capture by `snapshot_utc` whose WIN rows are final; none gives None.
  2. A capture is final for a pool when it holds at least one priced row of that pool and every
     priced row of that pool is final (`SCR` rows do not count): the WIN test applied per pool.
  3. The board starts from the anchor's rows, so WIN and the other pools' totals (QUINELLA's
     `__pool__`) are the anchor's. PLACE and QUINELLA_PLACE, each with its prices, `SCR` rows and
     `__pool__` total, are replaced by that pool's rows from its first final capture at or after
     the anchor, with no round bound; when there is none, from its latest final capture before the
     anchor; when the pool has no final capture at all, it is empty and has no total. A pool final
     in the anchor comes from the anchor. Quinella and bracket pairs (#795) are the anchor's, as
     their totals are.
  4. The rules above apply unchanged (scratched runners from WIN and PLACE rows; Wide pairs naming
     a scratched runner dropped). `at_utc` is the latest availability time among the rows taken,
     `capture_utc` the oldest among its price rows, and `final` is True.

  A one-capture round whose pools are all final (horsetrack's own logs) gives that capture's board
  alone, as before #234.
- `board_at(...).final` is True when the WIN rows it uses meet the same rule.

## Post times

`post_times_for(race_date, venue)` returns race number to aware UTC post time:

1. the `<VENUE>.races.json` sidecar beside the odds log (`odds_log.read_post_times`), when it
   holds any time;
2. else HKTrack's stored card,
   `$HORSETRACK_DATA_DIR/processed/jra/upcoming/jra_<date>_<VENUE>/races.parquet`, columns
   `race_no` and `post_time_local` (ISO with `+09:00`; a time without an offset is read as Japan
   time), read column-scoped;
3. else empty.

## Decision grid and buckets

- `config/decision.yaml` ships D2's grid (docs/problem-statement.md): `grid_min: [60, 30, 16, 5,
  2, 1]`, `primary_min: 2`. `load_decision_grid(path)` reads it, or another file.
- `bucket_for(minutes_to_post, grid)`: the smallest grid horizon at or above the minutes to post;
  the largest horizon for anything earlier; 0 at or after the post. Exactly 0 minutes to post is
  the post itself, when sales close, so it gives 0, not the smallest horizon.
