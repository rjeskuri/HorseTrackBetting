# The 即PAT placer

Code: `src/horsetrack/countries/japan/bets/pat.py` (#1111). A light placer of Win bets through the
owner's own 即PAT account, built under D19 as amended 2026-12-01 (#1093): paper unless the owner
arms the day, a test bet submitted only on the post - 2 board's green light, every attempt logged
and timed. It is the one module that may log in to the account or submit a bet.

JRA's terms were reviewed before any live placement: the comment "JRA 即PAT terms review: automated
placement (2026-12-04)" on [#1111](https://github.com/rjeskuri/HorseTrackBetting/issues/1111).

**Claude never arms a day, never runs an armed submission and never types a credential.** The
owner does all three.

## The flow of one attempt

`Placer.attempt(selection, post_utc=..., read_board=..., stake_yen=..., test=True)`:

1. **Guardrails** (below), checked from files only. A failure: outcome `refused`, no slip opened.
2. **Pre-fill:** log in on first need (one login a session), open the race's Win slip, enter the
   horse and the stake, press 入力終了, enter the total, reach the confirm screen. The confirm
   screen must show the stake as its total, or the slip is cancelled: `refused`.
3. **Poll:** from T-1:36 (`POLL_FROM`), read the race's public JRA Win odds page at most once a
   second (`jra_win_board`) until a board stamped at or after post - 2 min: the **green light**.
   Every read's start time and page stamp go into the timing record. No read after the green light
   or after T-0:55 (`DEADLINE`).
4. **No green light by T-0:55:** cancel the slip, submit nothing: `cancelled`. An unarmed day
   always cancels here: `paper` (filled, polled and cancelled, never submitted).
5. **Submit:** the guardrails are checked again (files only), then `submit` is the first driver
   call after the green light. The receipt number (受付番号) is read, then the purchase history
   (投票内容照会): `placed` only when exactly one entry under this receipt shows this race, Win,
   this horse and this stake. Entries under other receipts (the owner's own bets) are not read.
6. **A submission the history does not confirm** (the entry missing or different, the history or
   the submit raising): the day's kill switch is written, nothing is retried: `unconfirmed`. Its
   stake counts toward the cap, since money may have moved; the owner checks 投票内容照会 by hand.

A driver failure before the submit (the login, a selector not found) is logged `refused` and stops
the run with its step named; the login's error shows its type only (its message may hold a
credential).

`Placer.run(races, board_for=..., flag_source=...)` logs in once, walks `{race_id: post_utc}` in
post order, and at each race's T-3 reads its board and picks the bet (`select_test_bet`): the
runner `flag_source` flags, else the favourite (lowest Win odds, a tie to the lower number). It
attempts each at the test stake and stops at the kill switch, after `placer_max_tests_per_day`
test bets submitted that day (by any run), or after as many paper attempts on an unarmed day.

The green light, for a favourite test and a flagged runner alike, is the post - 2 board's arrival.
No live watch-and-confirm feed exists yet, so `pat run` flags nothing and every Saturday test bet
is the favourite.

## Guardrails

Checked before the slip is opened and again just before the submit (D19 as amended 2026-12-01):

- **Armed:** `pat arm --day D` wrote `pat-armed-D.json` for that day, and its JST day has not
  ended. Otherwise every attempt is paper. Another day's record, or a file that is not a
  well-formed record of the day, does not arm.
- **Stake:** a test bet stakes `placer_test_stake_yen` (¥100); a played bet stakes the flat
  `flat_stake_yen` (¥1,000). Any other stake is refused.
- **Owner's whitelist:** a played bet (`test=False`) is refused unless its decision is on
  `placer_whitelist` in `betting.yaml`, which ships empty and only the owner edits. Until the owner
  adds an option, the placer submits test bets only.
- **Day cap:** the day's staked total in the bet log (hand-placed bets, placed and unconfirmed
  placer bets) plus this stake is at most `day_cap_yen` (¥30,000).
- **Test bets:** fewer than `placer_max_tests_per_day` (6) test bets submitted that day.
- **One submission per bet:** no earlier submission that day of the same (race, pool,
  combination, decision).
- **Kill switch:** `pat-kill-D` does not exist. The placer writes it on an unconfirmed submission;
  the owner may touch it at any time to stop every later submission that day.

Owner decisions of 2026-12-04 (#1111), in `countries/japan/config/betting.yaml`:
`placer_test_stake_yen: 100`, `placer_max_tests_per_day: 6`; played bets stay at ¥1,000.

## Credentials

The four 即PAT items live in the macOS Keychain only, as generic passwords:

| item | service |
| --- | --- |
| INET-ID | `horsetrack-ipat-inet-id` |
| 加入者番号 | `horsetrack-ipat-subscriber-no` |
| 暗証番号 | `horsetrack-ipat-pin` |
| P-ARS番号 | `horsetrack-ipat-pars` |

`read_credentials()` runs `/usr/bin/security find-generic-password -s <service> -w` once per item
and reads nothing else (no environment variable, no `.env`, no file). The values go to the
driver's login and nowhere else: not a log, the bet log, the timing file, an exception, a
command line or a screenshot (the driver takes none; Playwright tracing and video are off).

## The owner's commands, in order

```
# 1. Store the four items once. Each command prompts for its value; never type it on the line.
security add-generic-password -a "$USER" -s horsetrack-ipat-inet-id -w
security add-generic-password -a "$USER" -s horsetrack-ipat-subscriber-no -w
security add-generic-password -a "$USER" -s horsetrack-ipat-pin -w
security add-generic-password -a "$USER" -s horsetrack-ipat-pars -w

# 2. Paper check against the real 即PAT before arming: log in, fill a ¥100 Win slip of a race on
#    sale to the confirm screen, cancel it, read 投票内容照会. Never submits.
horsetrack japan bets pat check --venue NAK --race 1 --horse 1

# 3. Optional paper rehearsal of the whole flow (unarmed: every attempt is paper).
horsetrack japan bets pat run --day 2026-12-05 --venue NAK

# 4. Arm the day (prompts), then run it. The browser is headed so the owner can watch.
horsetrack japan bets pat arm --day 2026-12-05
caffeinate -i horsetrack japan bets pat run --day 2026-12-05

# 5. The latencies of every attempt.
horsetrack japan bets pat timing --day 2026-12-05

# To stop every later submission that day, at any time:
touch "$HORSETRACK_DATA_DIR/bets/pat-kill-2026-12-05"
```

`pat run --day D [--venue NAK --venue HSN ...] [--headless]`: every venue of the day by default,
the races whose post time is still ahead. If `pat run` stops on an error, fix it and run it again:
the bet log carries the day's test count, the cap and the submitted keys across runs.

## Files, under `$HORSETRACK_DATA_DIR/bets/` (never in the repository)

| file | what |
| --- | --- |
| `japan/<day>.jsonl` | the day's hash-chained bet log (docs/specs/bet-log.md): one line per attempt, `source: placer` |
| `pat-armed-<day>.json` | the arming record: `day`, `expires_utc` (the end of that JST day), `armed_utc` |
| `pat-kill-<day>` | the kill switch, one per day |
| `pat-timing/<day>.jsonl` | one line per attempt, below |

A timing line: `race_id`, `horse_no`, `test`, `outcome`, `reason`, `receipt_no`, `post_utc`,
`login_ok_utc` (the session's login), `slip_ready_utc` (the confirm screen reached), `polls`
(`[{fetched_utc, stamp_utc}]`, every read, with `error` for a failed one), `post2_seen_utc` (the
start of the read that got the post - 2 board), `post2_stamp_utc`, `submit_utc` (the click),
`receipt_utc` (the receipt shown), `history_utc` (the history read); null for a step not reached.
`timing_latencies(record)` and `pat timing` give board stamp to seen, seen to submit, submit to
receipt, and the receipt's margin to the T-1 close (post - 60 s less the receipt time).

## The JRA odds page

`jra_win_board(fetcher, race_date, venue, race_no)` reads through `horsetrack.core.ingest`, as the
odds logger does (`jra/capture.py`, `jra/official_pages.py`): the first read goes through the オッズ
menu and the race list to the 単勝・複勝 page (3 requests), every later read is that page alone
(its cname kept). Every request is a mutable task, so it is never served from the cache, and the
fetcher keeps its per-host rate for www.jra.go.jp. The stamp is the page's clock (HH時MM分) on the
race date. The page updates every 60 s and is published 45 to 110 s after its stamp, so the post -
2 board arrives at about T-1:15 at best; 即PAT closes at about T-1. The odds logger may poll the
same host at the same time: a rate of 2.6 requests a second once gave a block-like page.

## The real 即PAT site: unverified

The browser driver (`PlaywrightDriver`) keeps the site's address, `PAT_BASE_URL`
(`https://www.ipat.jra.go.jp/`), and every selector, `SELECTORS`, in one place in `pat.py`. Each
selector's first alternative is the synthetic site's (`tests/fixtures/synthetic/pat/`, driven by
the `local` test); the rest are **unverified guesses** about the real 即PAT from public write-ups,
until the owner's `pat check` confirms them. The flow they assume:

1. INET-ID, then ログイン; 加入者番号, 暗証番号, P-ARS番号, then the menu (an お知らせ page's OK
   when shown).
2. 通常投票, the venue (a button such as 中山（土）), the race (11R), 式別 単勝, the horse, the
   金額 (in units of ¥100 on the real site, so ¥100 is `1`), セット, 入力終了.
3. The confirm screen: 合計金額 shown in yen, the total entered, 購入する and its OK, then the
   受付番号.
4. The purchase history: 投票内容照会, read as one block per 受付番号 (`parse_history`).

`pat check` fails at the first step whose selector does not match, naming the step: the fix is the
selector in `SELECTORS`. The history reader can be checked only once a bet exists: a hand-placed
¥100 bet before arming lets `pat check` show it read back. Until then the first armed bet checks
it, and a history it cannot read gives `unconfirmed` and the kill switch, never a retry.

## Bet-log lines

Every attempt is a line of the day's bet log with `source: "placer"`, `test`, `attempt` (`paper`,
`refused`, `cancelled`, `placed`, `unconfirmed`), `decision` (`favourite`, `flagged`, or a played
bet's option) and a `note` (the reason, the 受付番号). Only `placed` and `unconfirmed` count toward
the day's staked total; only `placed` settles (docs/specs/bet-log.md).
