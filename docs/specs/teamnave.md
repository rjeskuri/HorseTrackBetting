# The Team-Nave odds history

Code: `src/horsetrack/countries/japan/teamnave/` (#1129). It pulls Team-Nave's GAMBLE-OS odds
history (every board JRA published, as the vendor kept it) for every JRA race from 2020-09-26,
the first day the vendor serves the history for, into a raw cache under
`$HORSETRACK_DATA_DIR/raw/teamnave/`, and builds the store table `teamnave_odds` from it
([store.md](store.md), "The Team-Nave odds history"). Team-Nave is a paid licence: `teamnave` is in
`WITHHELD_SOURCES` until the owner answers the D21 question, so the cache, the table and every
report built on them stay under the data dir. This spec holds rules only, no Team-Nave value or
count.

The owner's scope of 2026-12-04 (the ticket's comments): every bet type but the trifecta, from
2020-09-26 to the latest race day of the store that is over, holdout days included, in a table of
its own; no frame block (#1130) and no merge with the jravan or logger tables. The trifecta
(SANTAN) is left to #1131.

## Commands

```
horsetrack japan teamnave fetch [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--kinds TAN,FUKU,...]
horsetrack japan teamnave status [--start YYYY-MM-DD] [--end YYYY-MM-DD]
horsetrack japan teamnave build
horsetrack japan teamnave coverage [--start YYYY-MM-DD] [--end YYYY-MM-DD]
horsetrack japan teamnave fetch --days new [--start YYYY-MM-DD] [--end YYYY-MM-DD]   (#1132)
horsetrack japan teamnave install-agent                                          (#1132)
horsetrack japan teamnave parity                                                 (#1132)
```

`fetch --days new`, `install-agent` and `parity` are in "Forward capture" below.

| option | meaning |
|---|---|
| `--start` | the first race day; default 2020-09-26 |
| `--end` | the last race day; default, and never later than, the last race day that is over: yesterday in JST |
| `--kinds` | comma-separated kinds; default all seven pulled kinds. An unknown kind, or SANTAN, exits 2 before the keychain is read or anything is written |

`fetch` pulls; `status` prints, per kind and year, the races `pulled` (a cached reply with rows),
`empty` (a cached reply without: the pool was not sold), `failed` (no reply cached, a failure
recorded), `pending` (neither) and `not_pulled` (SANTAN); `build` writes `teamnave_odds`;
`coverage` writes the private coverage report. `fetch` exits 1 when it stops early, with the
reason.

## The race list

`fetch.race_list(start, end, *, now)`: the JRA races of the jravan store
(`processed/jravan/races.parquet`) from `start` to `end`, both inclusive, whose race day is over:
before today in JST, today being `now()` (default `fetch.utc_now()`) in Asia/Tokyo. An `end` of
none, today or later reads through yesterday; an earlier `end` narrows. Today's races and a later
card's are never listed, by `fetch`, `status` or `coverage`: the API answers a race not yet run
with `ret` 0 and the boards so far, which the fetch would cache as pulled and, being resumable,
never ask for again. It reads only
`jurisdiction, race_id, race_date, venue, race_no, post_time_local`, never an outcome column,
since it includes holdout days: the owner decided on 2026-12-04 that the pull downloads them too
("a download, not a holdout opening"). The table flags their rows (`is_holdout_day`), and every
reader keeps them out unless a `LockedHoldout.open` is on record.

## Requests

- `POST https://api.gamble-os.net/systems/get-odds`, form-encoded: `tncid` (the CLUB id),
  `tncpw` (the password), `gkindcd=100`, `opdt` (the race day, `YYYYMMDD`), `rcs` (the JRA venue
  code: 01 SAP, 02 HAK, 03 FKS, 04 NII, 05 TOK, 06 NAK, 07 CKY, 08 KYO, 09 HSN, 10 KOK), `rno`
  (the race number, 2 digits), `kind` and `opt=ALL`.
- One race and one kind per request: the API answers anything else (an empty `rno`, `rcs` or
  `kind`, `kind=ALL`, two kinds) with an error.
- The kinds, in pull order: TAN (Win), FUKU (Place), UMAFUKU (Quinella), WAKU (Bracket quinella),
  WIDE, UMATAN (Exacta), SANFUKU (Trio). Each kind goes over every race before the next, whatever
  order `--kinds` names them in. SANTAN (Trifecta) is never requested here.
- Every request goes through `core.ingest.fetcher.Fetcher.request`: the pace (about 0.4 s from one
  request's start to the next), the retries and the circuit breaker (a stop on 401, 403 or 429,
  five failed requests in a row) are the `http` block of `countries/japan/config/teamnave.yaml`.
- One request at a time, from one run at a time: the licence allows one connection from one
  machine. A run holds an exclusive lock on `raw/teamnave/_fetch.lock`; a second run refuses at
  once, nothing sent.
- No request starts 06:00 <= t < 08:00 JST (the vendor's maintenance). The check sits under the
  Fetcher (`fetch.WindowGate`, the client's transport), so it sees each send after the Fetcher's
  spacing and retries; a send in the window waits until 08:00 and the run goes on.
- Free disk: before every request the free space on the data dir's disk is read; under 40 GB the
  run sends nothing more and says so.
- Resumable: a race and kind with a cache file is never asked for again, whoever wrote the file.

## The login

The keychain item of service `horsetrack-teamnave`: the account is the CLUB id, read from the
item's attributes (`/usr/bin/security find-generic-password -s horsetrack-teamnave`), and the
password from `-w`. Neither value is on any argv, in the environment, a file, a log, an exception
or a record: the POST body is built inside the one call that sends it, and a server message that
echoes the login is redacted before it is printed or recorded. No item: the run stops naming the
item, nothing sent. Add it with `security add-generic-password -s horsetrack-teamnave -a <CLUB id>
-w` (it prompts for the password).

## Replies

A reply is JSON `{"results": {<kind>: [<snapshot>, ...]}, "ret": 0, "msg": ""}`, `<kind>` the kind
in lower case; FUKU and WIDE send parallel `<kind>-min` and `<kind>-max` lists. Each snapshot is a
JSON string, an object of combination (`"03"`, `"01-02"`, `"1-2"` for brackets, `"01-02-03"`) to
price as text, and `rlsdttm`: JRA's board stamp `YYYYMMDDHHMM` in JST, or the label
`PRE-LAST-ODDS` or `LAST-ODDS`. A results value may also be one string, a bare object or a list of
objects (the vendor's known issue without `opt=ALL`); they read the same. A price whose value is
zero, however spelt (`"0"`, `"0.0"`, `"00"`: a board before the votes), is unpriced, its row and
stamp kept with null odds; `"取消"` scratched; `""` no combination (UMATAN's same-horse pairs,
SANTAN's impossible ones): no row.

- `ret` 0: cached as served, an empty reply too (a bracket quinella pool that was not sold,
  races of 8 runners or fewer, answers ret 0 with no combination).
- Any other reply (`ret` -205, the licence in use elsewhere or a malformed request; `ret` -991,
  invalid; a reply without `ret`, the bad-parameter reply) and a failed request are never cached:
  they are recorded as failed and asked for again by the next run. A `ret` -205 stops the run; so
  do five failures in a row.

## The raw cache

Shared with the owner's bridge pull of 2026-12-04, so the layout is fixed:
`raw/teamnave/odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`, the reply's bytes unchanged, zstd
level 19, written atomically (a temp file beside it, then `os.replace`). An entry of
`raw/teamnave/odds/` that is not a date (the bridge's `_errors.jsonl`, a `_quarantine/`) is never
a race day, and nothing under it is a reply. Failures go to `raw/teamnave/_failures.jsonl`, one
JSON line `{opdt, rcs, rno, kind, ret, msg, utc}` each (`msg` the server's message, or the
reply's `code` when it has no `ret`, or the HTTP status or error type of a failed request); the
bridge's `odds/_errors.jsonl` is read as a failure record too and never written.

## Vendor gaps

The vendor documents days and races without the full history (its help_attention page, read
2026-12-04): `final_only`, only the final odds, and `partial`, a hole in the history. They are in
`vendor_gaps` of `config/teamnave.yaml`, read by `teamnave.gaps.vendor_gap(race_date, venue,
race_no)`:

- final odds only: 2000-01-05 to 2020-09-21, 2022-06-18 to 2022-07-10, 2022-07-31, 2022-10-08,
  2023-05-07, 2023-12-28, 2024-02-10, 2025-07-26;
- partial: 2024-07-27 Niigata 12R; every race of 2024-10-20, 2024-11-03, 2024-11-17, 2024-11-24,
  2025-07-27, 2026-11-07 and 2026-11-08.

A gap is missing data, never "no change": the table holds what the vendor served and nothing is
made up for a gap.

## Coverage

`horsetrack japan teamnave coverage` writes `$HORSETRACK_DATA_DIR/reports/teamnave-coverage.md`
through `write_report` (sources `teamnave` and `jravan`, for the post times): the races pulled per
year and kind (`status` over the development races), and per year the development races with a
Win reply outside the vendor's gaps, the share of them with a Win snapshot stamped exactly at
post - 1, - 2, - 3 and - 4 minutes (the post from the race day and `post_time_local`, JST), and
the races with a Win reply in each kind of gap, kept out of the shares whole. The table is read
through `core.eval.holdout.read_development`, so no holdout day is read or reported.

## Forward capture

Code: `teamnave/forward.py` and `teamnave/parity.py` (#1132, epic #1136). No new live polling:
the forward pull reads Team-Nave's history after the day, and the logger is unchanged.

### The nightly pull

`horsetrack japan teamnave fetch --days new` (`forward.fetch_new`) pulls every race of
`fetch.race_list` from `--start` (default 2020-09-26) to `--end` whose race day is not yet in
`teamnave_odds` (any kind's file; the days come from each row group's `race_date` statistics, a
row group being one race day, so no row is read), every pulled kind, holdout days included and
flagged by `build`. A day already in the table gets no request, even for a kind it lacks; fill
one by hand with `fetch --start D --end D`. The races go through `fetch.run`, so through its lock
on `raw/teamnave/_fetch.lock`: while another Team-Nave fetch runs, `--days new` exits 1 with
nothing sent. It is the only Team-Nave client the agent starts.

- Today: `race_list(today_after=30 min)` lists today's races once every post of today is at least
  30 minutes past (a post that does not read keeps today out); before that, only the days before
  today, as #1129's rule.
- Settling: a day pulled before 09:00 JST the next day (its LAST-ODDS board can come late) is
  noted in `raw/teamnave/_early.json`. The first `--days new` at or after that time requests every
  race and kind of the day again (`fetch.run(refresh=True)`: a ret 0 reply replaces the cached one,
  a failure leaves it), and the day leaves the note once that run goes through (no stop) and
  fails nothing but ret -100 refusals. A rerun with every day settled and in the table sends
  nothing.
- Refused races: Team-Nave answers a race it does not hold (a meeting cancelled after its card
  reached the jravan races table) `ret -100 "Parameters error."` for every kind. In `--days new`
  a ret -100 reply to a race that is over is permanent: it is recorded in `_failures.jsonl` as any
  failure, but it never stops the run (it does not count toward the five failures in a row) and,
  once `_failures.jsonl` holds two such replies for a race x kind, each recorded at least 30
  minutes after the race's post (a post that does not read: on a later JST day), `--days new`
  asks for it no more (`forward.refused_for_good`): one retry at most after the first. A day only
  refused races ran stays out of the table without being asked for again, and a refused race does
  not keep a day in `_early.json`. Every other failure (HTTP 5xx, a timeout, ret -205) is
  transient: #1129's stops stay (ret -205 at once, five failures in a row) and the next run asks
  for it again, however many times it has failed. A plain `fetch` keeps #1129's rule: every
  failure, ret -100 included, is asked for again by the next run.

`horsetrack japan teamnave install-agent` (`forward.install`, run by the owner) writes
`~/Library/LaunchAgents/horsetrack.japan.teamnave-fetch.plist` and loads it with `launchctl
bootstrap gui/<uid>` (a loaded job booted out first). The job runs `teamnave fetch --days new &&
teamnave build` every day at 17:15 JST (about 30 minutes after the last JRA race) and at 09:00 JST
(the settle run), each converted to the Mac's local zone when installed; a day without racing
sends nothing. Its output goes to `logs/japan/teamnave-fetch.{out,err}.log` under the data dir.
The evening run lists today only if the jravan races table already holds today's card; else the
09:00 run takes the day.

### Pool coverage near the close

The live logger carries WIN, PLACE, QUINELLA and QUINELLA_PLACE (Wide) fully near the close,
FORECAST, TRIO and BRACKET_QUINELLA sparsely, and no Trifecta. For the pools the logger carries
sparsely or not at all, the forward Team-Nave pull is the source of record.

### The parity report

`horsetrack japan teamnave parity` (`parity.run`) compares the live logger with Team-Nave on
every logged day (`odds_snapshots/jra/<YYYY-MM-DD>/`) from 2026-11-21, writes
`$HORSETRACK_DATA_DIR/reports/teamnave-parity.md` through `write_report` (sources `teamnave`,
`jra`, `jravan`) and appends one registry record to family `japan-teamnave-parity-v1` (frozen
with `parity.family_spec()` before the first read; a failed run is appended as failed, then
raised). A holdout day is counted (`holdout_days`) and never read: no date, race or figure of it
in the report or the record. Post times: each meeting's `<VENUE>.races.json` sidecar, else the
jravan races table.

- Pools both sources carry: TAN = WIN, FUKU = PLACE, UMAFUKU = QUINELLA, WIDE = QUINELLA_PLACE.
- A board is one (race, pool, JRA stamp): Team-Nave's `stamp_utc` (rlsdttm; PRE-LAST-ODDS and
  LAST-ODDS have none and are no board) and the logger's `source_update_utc` (the final board has
  none and is no board). Its prices are its priced combinations (odds not null; no `__pool__`
  row) with `odds` and `odds_hi`; the logger's prices of a stamp are its first capture's.
- `parity.match_boards`: every board of either source once, `identical` (same prices), `different`,
  `teamnave_only` or `logged_only`, and `lag_s`, seconds from the stamp to the logger's first fetch
  of it (`fetched_utc`, else `snapshot_utc`).
- `parity.checkpoint_agreement`: for each race and pool both sources carry and k in 11, 6, 5, 4,
  3, 2, 1, each side's latest stamp at or before post - k (inclusive). `same` when they are the
  same stamp; when neither side has one, `same` is true (there is no board to act on either way).
  Otherwise `reason`:
  - `logger_miss`: Team-Nave's stamp is the later one (or the logger has none): the logger never
    had that board;
  - `late_publication`: the logger's is the later one and its first fetch came more than 120 s
    after its stamp: JRA's page showed the board late, so a poll on Team-Nave's cadence could pass
    it by;
  - `teamnave_cadence`: the logger's is the later one, fetched within 120 s: Team-Nave's 2-minute
    cadence holds no board at that stamp.
- `agree_share` per pool and k: the share of races whose boards at post - k are the same.
- `stamp_gap_min` per pool and k: the logger's chosen stamp less Team-Nave's, in minutes, over the
  races with a board on both sides, as a mean and a median. A positive value says Team-Nave's last
  board before the close is systematically older than the live one.
- The report also gives the match counts and `lag_s`'s median and 90th percentile per pool, the
  shares per day, and every race x pool x k whose boards differ, by race id and reason. The record's
  metrics are `agree_share_t<k>` and `stamp_gap_mean_min_t<k>` / `stamp_gap_median_min_t<k>`, one
  fold per pool.

### `as_teamnave`

`parity.as_teamnave(rows, teamnave=None)` thins a live board series (odds-log rows) to the stamps
Team-Nave has: a row stays, unchanged and in order, when its (race_id, pool, source_update_utc)
is a Team-Nave stamp of that race and pool (every kind Team-Nave carries: TAN, FUKU, UMAFUKU,
WAKU = BRACKET_QUINELLA, WIDE, UMATAN = FORECAST, SANFUKU = TRIO). A row without a stamp (the
final board) and a pool Team-Nave does not carry (TIERCE: SANTAN is not pulled, #1131) keep
nothing. `teamnave` None reads `teamnave_odds` for the rows' races through `read_development`.
A forward evaluation reports each feature on both cadences: the live rows and `as_teamnave` of
them.
