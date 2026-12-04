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
horsetrack japan teamnave fetch [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--kinds TAN,FUKU,...] [--retry-permanent]
horsetrack japan teamnave status [--start YYYY-MM-DD] [--end YYYY-MM-DD]
horsetrack japan teamnave build
horsetrack japan teamnave coverage [--start YYYY-MM-DD] [--end YYYY-MM-DD]
```

| option | meaning |
|---|---|
| `--start` | the first race day; default 2020-09-26 |
| `--end` | the last race day; default, and never later than, the last race day that is over: yesterday in JST |
| `--kinds` | comma-separated kinds; default all seven pulled kinds. An unknown kind, or SANTAN, exits 2 before the keychain is read or anything is written |
| `--retry-permanent` | `fetch` only: ask again for the races and kinds recorded as a permanent no-race (`ret` -100); abandoned races are never asked for, with it or without |

`fetch` pulls; `status` prints, per kind and year, the races `pulled` (a cached reply with rows),
`empty` (a cached reply without: the pool was not sold), `failed` (no reply cached, a failure
recorded), `pending` (neither), `abandoned` (each pulled kind of a race jravan marks abandoned),
`no_race` (no reply cached, a permanent no-race recorded) and `not_pulled` (SANTAN); vendor gaps
are not a status, they are in the coverage report's shares table; `build` writes `teamnave_odds`;
`coverage` writes the private coverage report. `fetch` exits 1 when it stops early, with the
reason.

## The race list

`fetch.race_list(start, end, *, now, include_abandoned=False)`: the JRA races of the jravan store
(`processed/jravan/races.parquet`) from `start` to `end`, both inclusive, whose race day is over:
before today in JST, today being `now()` (default `fetch.utc_now()`) in Asia/Tokyo. An `end` of
none, today or later reads through yesterday; an earlier `end` narrows. Today's races and a later
card's are never listed, by `fetch`, `status` or `coverage`: the API answers a race not yet run
with `ret` 0 and the boards so far, which the fetch would cache as pulled and, being resumable,
never ask for again. A race whose `status` is `abandoned` (69 since 2020-09-26 when #1137 was
filed) is left out unless `include_abandoned` (#1137): the API answers it `ret` -100. `fetch`,
`status` and `coverage` list them, and `fetch.run` counts each abandoned race once
(`RunReport.abandoned`) and never asks for it. It reads only
`jurisdiction, race_id, race_date, venue, race_no, post_time_local, status`, never an outcome
column,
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
- `ret` -100 (the integer; `"Parameters error."`: the vendor has no such race, #1137) is a
  permanent no-race: never cached, recorded once with `"permanent": true`, counted in
  `RunReport.no_race` and not as failed, neither part of the five in a row nor resetting them,
  and not asked for again unless a run passes `--retry-permanent`. A `"-100"` as text is an
  ordinary failure.

## The raw cache

Shared with the owner's bridge pull of 2026-12-04, so the layout is fixed:
`raw/teamnave/odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`, the reply's bytes unchanged, zstd
level 19, written atomically (a temp file beside it, then `os.replace`). An entry of
`raw/teamnave/odds/` that is not a date (the bridge's `_errors.jsonl`, a `_quarantine/`) is never
a race day, and nothing under it is a reply. Failures go to `raw/teamnave/_failures.jsonl`, one
JSON line `{opdt, rcs, rno, kind, ret, msg, utc}` each (`msg` the server's message, or the
reply's `code` when it has no `ret`, or the HTTP status or error type of a failed request), and
`"permanent": true` on a `ret` -100 line; a race and kind whose last line there is permanent is a
permanent no-race. The bridge's `odds/_errors.jsonl` is read as a failure record too (never
permanent) and never written.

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
year and kind (`status` over the development races, abandoned races included, so `abandoned` and
`no_race` stand apart from `failed`), and per year the development races with a
Win reply outside the vendor's gaps, the share of them with a Win snapshot stamped exactly at
post - 1, - 2, - 3 and - 4 minutes (the post from the race day and `post_time_local`, JST), and
the races with a Win reply in each kind of gap, kept out of the shares whole. The table is read
through `core.eval.holdout.read_development`, so no holdout day is read or reported.
