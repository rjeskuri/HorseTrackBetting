# Odds snapshot log and its sidecars

Code: `src/horsetrack/countries/japan/odds_log.py`. The format is HKTrack's, unchanged: logs copied
from HKTrack read exactly like logs written here.

## The log

Path: `$HORSETRACK_DATA_DIR/odds_snapshots/<source>/<YYYY-MM-DD>/<VENUE>.jsonl.gz`
(`core.paths.odds_snapshot_path(source, race_date, venue)`): `jra` for JRA, `nar` for NAR
(ticket #38, `log-day --sources nar`, venues of `nar.yaml`). `log-day` appends one health line per
venue to `logs/japan/health.log`, ending ` source=<jra|nar>` (`logger/health.py`); its
`pool_totals=n/m` counts the venue's pool boards carrying a pool total (see Pool totals below).

- One gzip member per capture, appended in one write and fsynced before `append_capture` returns.
  A capture with no rows writes nothing.
- Inside a member: one JSON object per line, compact separators, ASCII-escaped.
- Reading keeps whole, CRC-checked members only. A torn or damaged member costs that capture alone:
  reading resumes at the next member header (`1f 8b 08`).
- Rows are returned as logged: no keys added or dropped, no values coerced.

### Row keys

| key | type | notes |
| --- | --- | --- |
| `snapshot_utc` | ISO UTC text | when the capture was taken; orders the log for `latest_*` |
| `fetched_utc` | ISO UTC text or null | optional; when the page was fetched (absent in HKTrack logs) |
| `race_id` | text | `jra:<YYYY-MM-DD>:<VENUE>:<NN>`; NAR: `nar:<YYYY-MM-DD>:<VENUE>:<NN>` (venues of `nar.yaml`) |
| `source_race_key` | text | optional; NAR rows: the 12-digit netkeiba race id (`nar/pages.py`) |
| `pool` | text | `WIN`, `PLACE`, `QUINELLA`, ... |
| `combination` | text | runner or combination; `__pool__` on a pool-total row |
| `odds` | number or null | null for a scratched runner, and usually on a pool-total row |
| `odds_hi` | number or null | optional; the upper end of a ranged price (PLACE, QUINELLA_PLACE) |
| `status_raw` | text or null | the page's own text for the price (time text such as `14時00分現在`, `SCR`) |
| `page_state` | text or null | optional; the page's selling state (absent in HKTrack logs) |
| `source_update_utc` | ISO UTC text or null | the source's own "as of" time (the page clock); kept by `logger compact` (#1256) |
| `investment` | number or null | pool-total rows only: the money in the pool |
| `tickets` | integer | optional; JRA `WIN` and `PLACE` pool-total rows: the 発売票数 printed (#1107) |
| `carryover` | number or null | optional; WIN5 rows only (race_id `jra:<YYYY-MM-DD>:WIN5`): the carryover in yen |
| `legs` | list of text | optional; WIN5 rows only: the five designated races' race_ids, in leg order |

Tier-2 pools (ticket #130): `BRACKET_QUINELLA`, `FORECAST`, `TRIO`, `TIERCE` combinations are
numbers joined by `,`, FORECAST and TIERCE in finishing order, the others sorted ascending
(`1,1` is a same-bracket pair).

Ticket #800 fixed two gaps of the logs up to 2026-11-28: no `TIERCE` row at all, and
`BRACKET_QUINELLA` rows that were pool totals only (`__pool__`, from the 発売票数 table a final
board prints), never a bracket price. Both pages were fetched and kept, but `exotic_pages` read
them as laid out like the 馬連 page, which neither is:
- 枠連: one table per first bracket whose caption prints no text; the bracket is read off the
  caption's class `wakuN`. Each row is the second bracket and its price.
- 3連単: one block per first-place runner, one list item per second-place runner; the first two
  legs are read off the two numbered lines printed above each table (its caption names only the
  third place). Each row is the third-place runner and its price.
- On both pages a blank cell is a combination not sold (a one-runner bracket's own pair, a 3連単
  row repeating the second leg) and gives no row; 取消 / 除外 give no row; 票数なし (no ticket sold
  yet) gives a row with null `odds` and that text as `status_raw`. Pages in the 馬連 layout are
  read as before.
- 枠連 is a tier-1 page (#358): a 枠連 page that cannot be read (an error page, an empty body, a
  parser error; not a page of another meeting or race, which still raises `WrongMeeting`) gives no
  row and a warning naming the race and the page, and the capture goes on with the race's other
  pages and the meeting's other races.

Tier-2 and WIN5 rows share the venue's log with tier 1, so a day's log is far larger than its
tier-1 rows (an 18-runner 3連単 capture alone is 4,896 rows). Readers stream it with
`iter_members` (one decompressed member at a time) rather than `read_rows`:
- the live board (`board/feed.py`, docs/specs/board-feed.md) keeps tier-1 rows only, row by row;
- `logger compact` keeps every row, tier 2 and WIN5 included, one Parquet row per logged row, and
  holds the day column-wise (one Arrow table per member) rather than as one Python dict per row
  (its columns: the `logger/compact.py` docstring and the section below);
- `log-day`'s health line keeps one key per pool board (race_id, snapshot_utc, pool, whether a
  `__pool__` row), tier 1 and tier 2: the gap is timed on tier 1's, the pool totals counted on all.

Optional keys are left out of a row, not written as null, when the source does not give them.

### The compacted day keeps the page clock (ticket #1256)

`processed/jra/odds_timeseries/<YYYY-MM-DD>.parquet` carries `source_update_utc`, the page's
official as-of time, as logged (tz-aware UTC; null when the row has none, never filled from
`snapshot_utc` or `fetched_utc`). The poller fetches a page every ~20 s while JRA updates it about
once a minute, so one official board appears under several `snapshot_utc` values (captures) with
one `source_update_utc`. Readers that time a board by the page (the log blocks, `frame/blocks/
logs.py`) clock it by `source_update_utc`, else `snapshot_utc` (docs/specs/board-at-t.md), and
take its availability from the first fetch of that official board. The JRA-VAN series
(`jravan/timeseries.py`) shares the schema and writes the column null.

Re-compacted 2026-12-06 from the logs on disk (rows; rows with a non-null `source_update_utc`):
- 2026-11-21: 241,995; 128,728. 2026-11-22: 433,371; 324,850. Both days predate `fetched_utc`,
  so the log blocks never read them.
- 2026-11-28: 1,798,916; 1,562,462. 2026-11-30 (from the VM copy): 973,952; 843,999.
- On every day the null rows are the final-state rows (`is_final_state`) and the pool-total
  (`__pool__`) rows, plus the `SCR` rows on 2026-11-21 and 2026-11-22; no day lacks the field
  entirely. 2026-12-05 exists only as a VM copy and is
  not compacted yet; 2026-11-29 is a holdout day and is not compacted.

### Every pool every minute from T-20 (ticket #801)

The owner's decision 3c of 2026-11-29 (JRA only): with logger.yaml's `tier2.grain: true` tier 2
(`FORECAST`, `TRIO`, `TIERCE`) is planned to tier 1's grain: from post - `hot_races.within_min`
to the post each race's tier-2 pools are due every `hot_races.every_s` (60 s), before that every
`floor_s` (300 s) counted from each window's start, and in the day-before window every round, as
tier 1. Tier 1 keeps the round first (#387's grain
unchanged): tier 2 is planned by the same deadlines on its own captures, hot races first, in what
tier 1, the results polls and the post-time reads leave of the round, and is sent after tier 1, in
tier 1's waits for `min_poll_interval_s`, and before a tier-1 capture only when a hot tier-2 race
would otherwise be late and every tier-1 capture still starts by its deadline; tier 1's own plan
gives way only at 09:30 (from which the floor counts), with races due minutes later. In the 07:00
window and the night (rounds of `floor_s` or more) each capture starts at its period after the
previous one. Without `grain`: tier 2 once per D2 grid point (#130). The health line gives each
pool's largest gap inside T-20 (`pool_gap_t20_s`), the tier-2 captures there (`tier2_t20`) and the
cards captured on time (`cards=`), after `tier2_skipped`; the pool-total rows per capture are
#802's `pool_totals` (`logger/health.py`).

The rate and what it holds (the owner's answer on #801, 2026-11-30: "go with 2.5 req/s for the
logger"): logger.yaml's `venue_rates` runs every JRA day, one, two or three venues, at 2.5 requests
a second once its venues are known, replacing #387's 1.25 on three-venue days. The owner fixed it
after a live test from the logger VM (1,498 JRADB requests in 600 s at 2.49-2.51/s, every answer a
normal page, no 403/429, the breaker never opened); jra.yaml's host rate (1.0, read by other
tools), the circuit breaker (a 403/429 opens it), the jitter and the block ladder (`on_block`) are
unchanged. At that rate:
- tier 1's five pools hold #387's bounds, guaranteed: every hot race at least every
  `hot_races.every_s` (plus one request's spacing) from T-20, every other race at least every
  `floor_s` up to its T-15;
- tier 2's grain (every minute inside T-20, `floor_s` before) and the card points
  (`cards.within_s`) are best-effort, not guaranteed: the race-day simulation leaves single-race
  near misses (61-78 s tier-2 gaps at some rates from 2.35 to 2.70), and the health line measures
  them on every logged day (`pool_gap_t20_s`, `tier2_t20`, `cards=`);
- the live check on 2026-12-05 (that day's health line and breaker log) decides whether 2.5
  stays.

### Values on write

- Datetimes are written in UTC with `isoformat()` (`+00:00`), whatever zone they carry; a naive
  datetime is taken as UTC.
- Dates are written as ISO dates.
- Scalars with `.item()` (numpy) are written as their Python value; anything else as `str()`.

### Latest views

- `latest_prices(rows)`: `{(race_id, pool, combination): row}`, pool-total rows left out.
- `latest_totals(rows)`: `{(race_id, pool): row}`, pool-total rows with an `investment` only.
- Newest by `snapshot_utc` compared as instants; at the same instant the later row in the log wins.
  Rows without a readable `snapshot_utc` are never the latest.

### Pool totals (ticket #802)

A JRA `__pool__` row comes from the odds page's 発売票数 block: one row per pool the page prints,
`investment` = tickets x the unit stake (jra.yaml `unit_stake`, 100 yen). The block's last row,
総票数合計 (all pools together), is never a pool total. A cell that is no whole number of tickets
gives its pool no row and never costs the page's prices (`official_pages.votes_investment`).

Measured on the VM's raw pages of 2026-11-28 (`vm/<host>/raw/jra/official_odds/2026-11-28/`), the
JRADB odds pages print 発売票数 only once a race's sales have closed:

| page | pools | pages kept | printing 発売票数 | with a `__pool__` row logged |
| --- | --- | --- | --- | --- |
| 単勝・複勝 | WIN, PLACE | 7,807 | 879 | 879 of 879 |
| 枠連 | BRACKET_QUINELLA | 7,155 | 785 | 785 of 785 |
| 馬連 | QUINELLA | 7,807 | 880 | 880 of 880 |
| ワイド | QUINELLA_PLACE | 7,807 | 879 | 879 of 879 |
| 馬単, 3連複, 3連単 | FORECAST, TRIO, TIERCE | 105 each | 0 | none printed |

- Tier 1 (単勝・複勝, 枠連, 馬連, ワイド): no capture at or before the post printed it, the evening
  before's pre-sale captures included. It appears some 5 to 16 minutes after the post time (per
  race and page, the last capture without it 4.8 to 10.2 minutes after the post, the first with it
  7.5 to 15.7), and every later capture of that page prints it. 86 of the 94 race x page pairs
  printed it; the other 8 are race 12 at both venues, last captured 5 to 9 minutes after its post.
- Tier 2 (馬単, 3連複, 3連単): every page that day was captured by 0.2 minutes after the post, so
  none printed one; whether they print it after the close was not observed. The parser reads it
  when printed (synthetic pages in the real layout, `tests/countries/japan/test_exotic_pages.py`).
- So a live board before the close carries no pool total, and most of a day's boards have none.
  The health line's `pool_totals=n/m` shows the coverage: m the venue's pool boards (a distinct
  race_id, snapshot_utc and pool, tier 1 and tier 2; the WIN5 row is none), n those with a
  `__pool__` row. Coverage alone raises no ALERT. Over the VM's 2026-11-28 logs it reads
  `pool_totals=2156/16149` (KYO) and `pool_totals=2146/16074` (TOK). A source that prints the
  money before the close is follow-up #839 (proposed).

## Events file (ticket #1107)

Path: `events.jsonl` in the day's folder (`odds_snapshots/jra/<YYYY-MM-DD>/`), one per source and
race date, appended by log-day's final tier (`OddsLogStore.write_event`): one JSON object per line,
instants as ISO UTC text.

- `{"event": "final_board", "race_id", "stamp_utc", "fetched_utc", "post_utc"}`: the first fetch
  of the race's board stamped post − 2 (`stamp_utc`, its page clock; `fetched_utc`, the page's
  fetch), written to the odds log at once.
- `{"event": "final_board_missed", "race_id", "post_utc", "at_utc"}`: the board stamped post − 2
  was not seen by post − `final.until_s` (logger.yaml).

## Post-time sidecar

Path: `<VENUE>.races.json` beside the log, one per meeting.

```json
{
  "updated_utc": "2026-11-28T00:30:00+00:00",
  "post_times": {
    "1": "2026-11-28T01:05:00+00:00",
    "11": "2026-11-28T06:40:00+00:00"
  }
}
```

- `updated_utc`: when the post times were last taken from the source, ISO UTC.
- `post_times`: race number (as a JSON string key) to post time, ISO UTC.
- `write_post_times(path, post_times, updated_utc)` replaces the file as a whole: a temporary file,
  fsynced, then `os.replace`. A failed write leaves the previous sidecar and no temporary file.
- `read_post_times(path)` returns `{race_number: aware UTC datetime}`, empty when the file is missing.

## Results sidecar (ticket #225)

Path: `<VENUE>.results.json` beside the log, one per meeting, written by `log-day` when logger.yaml
has a `results` block.

```json
{
  "published_utc": {
    "1": "2026-11-28T01:14:00+00:00",
    "2": "2026-11-28T01:47:20+00:00"
  },
  "unpublished_utc": {
    "2": "2026-11-28T01:46:20+00:00"
  }
}
```

- `published_utc`: race number (as a JSON string key) to the first poll instant, ISO UTC, at which
  the meeting's レース結果 race list linked the race's result page.
- `unpublished_utc`: the race's lower bound, the instant the last successful poll of the same run
  before that one returned (it did not show the race), ISO UTC. Only bounded races appear: a race
  shown on a run's first successful poll (a restart, a late start, a wake from sleep, or a result
  out before the first post) is a late sighting and has no bound, so its `published_utc` says when
  it was seen, not when it came out. A failed poll shows nothing and is never a bound. The
  published time lies in `(unpublished_utc, published_utc]`; a bracket wider than the poll
  interval spans failed polls.
- `record_published(path, races, seen_utc, unpublished_utc=None)` adds each race not yet there at
  `seen_utc` with the bound `unpublished_utc` (None: a late sighting); a race already there keeps
  its first instant and its bound, whatever a later call or run says. Written as the post-time
  sidecar is (temporary file, fsync, `os.replace`), and only when a race is new. Returns the
  `published_utc` mapping after the write.
- `read_published(path)` returns `{race_number: aware UTC datetime}`, empty when the file is missing.
- `read_unpublished(path)` returns `{race_number: aware UTC datetime or None}`, one entry per race
  of `read_published`; a sidecar written before the bound (no `unpublished_utc` key) reads every
  race as None, and a missing file reads as empty.

## Card log (ticket #426)

Path: `<VENUE>.cards.jsonl.gz` beside the log, one per meeting, written by `log-day` (JRA only)
when logger.yaml has a `cards` block: each race's 出馬表 (JRADB pw01dde) once per grid point of
`cards.grid_min` (minutes before post, stretched as tier 2's), within each round's budget
(`logger/schedule.py`): after tier 1's hot races, the results polls and tier 2, before tier 1's
spare full-cycle refreshes of races that are not hot. A refresh left out for the cards waits for
the venue's next full cycle or for the race to turn hot; the hot-race captures, the tier-2
captures and the results polls are the same with the cards as without. With #387's deadline
planner (logger.yaml `hot_races.every_s` and `floor_s`, JRA's schedule) no tier-1 capture gives
way: the cards take only what tier 1, the results polls, the post-time reads and tier 2 leave of a
round, and only when they end before the next round starts, so every odds call is the same with
the cards as without.

With `cards.within_s` (ticket #801: 60) each grid point is due within within_s after the point,
exactly once in its stretch (best-effort at the day's rate, as tier 2's grain, and measured by the
health line's `cards=`; see "Every pool every minute from T-20" above): at the point itself
between rounds, and in a round from tier 2's share, up to `cards.reserve_share` of the round's
budget: a point the next round could not keep in its window takes any tier-2 refresh of a race
not hot, a point past its window (its one late try) any tier-2 refresh but a hot one due at once
(a point inside the hot window, T-10 or T-3, that one too), the others only the refreshes tier 2's
deadlines do not need; at 09:30 tier 1's races due minutes later give way too. A point is tried
twice at most in its window and late once when it never was; a failed capture is no venue's
failure. Tier 1 never gives way otherwise.

- Append-only, in the log's format: one gzip member per capture (`odds_log.append_capture`), read
  back with `iter_members`. A later capture never rewrites an earlier one, so every capture of a
  race stays, each with its own fetch time; the odds log is never written.
- A capture (`jra.capture.capture_cards`) reads the 出馬表 menu, the card race list, then the card
  page each asked race's row links (2 + races requests). A card page of another meeting or race is
  refused (WrongMeeting) and the capture writes nothing.
- One row per race and one per runner of each card read: `official_card.parse`'s `races` and
  `racecard_runners` rows (docs/specs/store.md), plus:

| key | type | notes |
| --- | --- | --- |
| `table` | text | `races` or `racecard_runners`: the store table the row's columns are |
| `fetched_utc` | ISO UTC text | when the row's card page was fetched (RawPage.fetched_utc) |
| `snapshot_utc` | ISO UTC text | when the capture started, shared by every row of the member |

- A runner row's `card_scraped_utc` equals its `fetched_utc`; `is_scratched` and the race row's
  `field_size` (runners not scratched) are as the page showed them at that fetch.
- Card pages themselves are not kept under `raw/` (`raw_pages` covers the odds pages only); the
  rows keep every field the parser reads.
- Availability at a decision time t is the owner's decision on #426 (2026-11-28), which closes
  #309's question; an owner decision, not an implementation ruling:
  - A card-log row is available at t once `fetched_utc <= t`. Each capture counts from its own
    fetch time, the latest capture at or before t wins, and there is no extra lag.
  - `runners.is_scratched` and `races.field_size` come from the latest capture at or before t.
    `races.status` and `meetings.status` stay on the accepted leak (docs/specs/as-of.md,
    "Accepted leak: results-derived card columns"), since the card does not show an abandonment
    reliably.
  - With no capture at or before t (a day before this logger, or a missed grid point), the two
    columns keep the accepted leak: the results-derived values under the `race_date` 00:00 JST
    rule. They are not marked unknown.
- No as-of view reads the card log yet: a follow-up ticket wires the rule above into the views,
  and until then the views carry the accepted leak for all four columns.
