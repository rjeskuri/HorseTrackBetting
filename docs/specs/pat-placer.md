# The 即PAT placer

Code: `src/horsetrack/countries/japan/bets/pat.py` (#1111, #1146, #1158, #1372). Automated即PAT placer
through the owner's own 即PAT account, built under D19 as amended 2026-12-01 (#1093) and 2026-12-11
(#1372, authorizing automated placement across all eight JRA bet types: `WIN`, `PLACE`,
`BRACKET_QUINELLA`, `QUINELLA`, `QUINELLA_PLACE` / `WIDE`, `FORECAST`, `TRIO`, `TIERCE`): paper unless
the owner arms the day, a test bet decided on the latest board seen by a cutoff before 即PAT's
close, the selection checked on the confirm screen, the intent durable before the click, every attempt
logged and timed. It is the one module that may log in to the account or submit a bet.

JRA's terms were reviewed before any live placement: the comment "JRA 即PAT terms review: automated
placement (2026-12-04)" on [#1111](https://github.com/rjeskuri/HorseTrackBetting/issues/1111).

**No agent ever arms a day or runs an armed submission autonomously, and never types, reads or
echoes a credential.** Under D19 as amended 2026-12-11 (#1372), the owner may arm (`pat arm --day D
[--yes]`), disarm back to paper mode (`pat disarm --day D`), or stop (`touch .../pat-kill-D`) a race
day either locally at the Mac or remotely from their phone (via remote phone SSH/Tailscale shell or
by explicit per-day instruction from the owner over a remote/mobile session). A running `pat
playbook` process hot-reloads `is_armed(D)` and `betting.yaml` `placer_whitelist` before every race,
so starting `pat playbook` unarmed on the Mac before leaving and arming/disarming remotely from a
phone transitions cleanly between paper and live submissions without restarting Chromium or
re-prompting the macOS Keychain.

## The close C and the cutoff D (#1146)

- **C, 即PAT's close:** post - `placer_close_s` (60 s). JRA's own pages: the 即PAT sales table
  「即PAT会員の発売時間（2026年）」 at
  <https://www.jra.go.jp/dento/soku/instructions/hatsubai/jra.html> reads 「各レース 発走時刻1分前」
  for Saturday, Sunday and Monday races, and the 発売締切時刻 row of
  <https://www.jra.go.jp/dento/comparison.html> agrees (即PAT 「各レース発走時刻の1分前」). WIN5
  closes 5 minutes before its first race, but this placer bets Win only. JRA states no rule for a
  delayed post: the placer keeps the scheduled post time and never assumes a delay buys time.
- **D, the cutoff:** C - `placer_margin_s` (20 s), so T-1:20 by default. No submit click starts
  after D. The margin covers the click to the receipt and the history read; the fills, re-fills
  and confirm-screen checks all run before D, on each board seen.

Both keys are in `countries/japan/config/betting.yaml`, read as `PlacerLimits.close_s` and
`.margin_s`; every timing line carries its `close_utc` and `cutoff_utc`.

- **C against the 締切時刻 shown (#1158):** 即PAT's purchase list shows each slip row's close (the
  owner's real-site session on 2026-12-04: `中山（土）1R … 締切時刻：09:59`). The driver reads it on
  every confirm screen (`ConfirmShown.close_utc`, the JST HH:MM on the race day as an aware
  instant, either colon full-width or ASCII; None when none is shown or two differ), from the
  line's own row on the purchase list (the row #1156 reads the race, 単勝 and the horse from), from
  the screen's text on a screen without that row. The placer compares it with C: further apart
  than `CLOSE_TOLERANCE` (30 s, under a minute so a whole-minute disagreement is refused), or not
  read, and the bet is refused, armed or paper: the slip cancelled, nothing submitted, `refused`
  with the reason naming 締切時刻 and both times. Within the tolerance nothing changes: C stays
  post - `placer_close_s`, D stays C - `placer_margin_s`. `pat check` has no post time, so it
  prints the 締切時刻 it read (or `not read`) and compares nothing.

## The flow of one attempt

`Placer.attempt(selection, post_utc=..., read_board=..., stake_yen=..., test=True)`:

1. **Guardrails** (below), checked from files only. A failure: outcome `refused`, no slip opened.
2. **Pre-fill:** log in on first need (one login a session), open the race's Win slip, enter the
   horse and the stake, press 入力終了, enter the total, reach the confirm screen.
3. **The confirm-screen check:** the driver reads back what the screen shows
   (`ConfirmShown(race_id, pool, horse_no, stake_yen, total_yen, close_utc)`); its race, pool
   (Win), horse, stake and total must be the bet's, and its 締切時刻 C within `CLOSE_TOLERANCE`
   (above). A field that differs, or that the driver could not read, and the slip is cancelled:
   `refused`, nothing submitted, the reason naming what the screen shows and what was meant (a
   horse mismatch names both numbers). It runs after the pre-fill and after every re-fill.
4. **Poll:** from T-1:36 (`POLL_FROM`), read the race's public JRA Win odds page at most once a
   second (`jra_win_board`). No read starts at or after D, nor one not expected to end by D (now
   plus the longest read of this attempt), so one slow read late in the window cannot hold the
   click past D. Every read's start, response end and page stamp go into the timing record; a
   response ending after D is marked `late` and supplies no board.
5. **The decision board:** the newest stamp among the reads whose response ended by D (a read
   without a stamp supplies none). A `favourite` bet is re-picked on each newer board
   (`select_test_bet`); any other decision (`flagged`, a played bet's option) keeps its horse.
   When the pick is not the slip's horse and a re-fill fits before D (now plus the longest fill of
   this attempt, open slip to confirm screen), the slip is cancelled and filled again for the new
   horse, its confirm screen checked again. With no time, the slip is kept; when the decision
   board's pick is still not its horse, nothing is submitted: `cancelled`, the reason naming both
   horses. A decision board that prices no runner, or shows a kept horse scratched: `cancelled`.
6. **No board by D**, or control back only after D (a late response, a re-fill ending after D):
   cancel the slip, submit nothing: `cancelled`. An unarmed day follows the same path up to the
   click (polls, re-fills, the confirm-screen check), records its decision, then cancels: `paper`
   (with the reason when the armed path would have cancelled).
7. **The intent, then the click:** the guardrails again (files only, with the arming's expiry),
   then the day's bet log gets `prepared` and `submitting` for the bet, then the clock is read once
   more: past D, the slip is cancelled and nothing clicked (`rejected`, so the reservation is
   released). Otherwise `submit` is the click. The receipt number (受付番号) is read, then the
   purchase history (投票内容照会): `placed` only when exactly one entry under this receipt shows
   this race, Win, this horse and this stake. Entries under other receipts (the owner's own bets)
   are not read.
8. **即PAT refusing the purchase outright** (`PatRejected` from `submit`: no receipt, no money
   moved): the slip is cancelled, no kill switch: `rejected`.
9. **Any other submission the history does not confirm** (the entry missing or different, the
   history or the submit raising, a `PatError` included): the day's kill switch is written, nothing
   is retried: `unconfirmed`. Its stake counts toward the cap, since money may have moved.

A driver failure before the click (the login, a selector not found) is logged `refused` and stops
the run with its step named. The browser login's error (#1156) names the login step it stopped at
(`INET-ID field`, `INET-ID login button`, `subscriber-number field`, `PIN field`, `P-ARS field`,
`member login button`, `menu or notice after login`, `menu (通常投票)`), the browser's exception
type, and the page's shape: its title, URL path (no query), each input's type and name, each
visible link's or button's text and title, each frame's name or src (no query); never an input's
value, and every credential value masked (`***`) wherever the page echoes one. `pat check`,
`Placer.attempt`, `Placer.run` and the refused line show that message; any other driver
exception at the login shows its type only (its message may hold a credential). Every later
step's error (#1156, the owner's second patch) ends with the page's shape too (`; page: ...`):
each input as `type:name|ng-model`, `(hidden)` when not shown and no `type=hidden` input, the
body's text from 300 characters before its first 合計 to 200 after, the text of each table row
holding 締切時刻 (`rows=`, a purchase list's line: the innermost such row, at most 5 of 300
characters), and the last JavaScript dialog's message (at most 200 characters). A failed fill names its stage (`[at horse]`,
`[at amount]`, `[at set (セット)]`) and ends with the horse's row as HTML (at most 1,200
characters). The driver keeps the login's credentials until it closes, only to mask them: no
credential value reaches an error, a log line, the bet log or the timing file at any step.
`Attempt.horse_no` is the slip's horse at the end (the one submitted).

`Placer.run(races, board_for=..., flag_source=...)` first reconciles the day's open submissions
(below), logs in once, walks `{race_id: post_utc}` in post order, and at each race's T-3 reads its
board and picks the bet (`select_test_bet`): the runner `flag_source` flags, else the favourite
(lowest Win odds, a tie to the lower number). It attempts each at the test stake and stops at the
kill switch, after `placer_max_tests_per_day` test bets submitted that day (by any run), or after
as many paper attempts on an unarmed day.

No live watch-and-confirm feed exists yet, so `pat run` flags nothing and every Saturday test bet
is the favourite, re-picked on the decision board.

## Durable intent and the restart (#1146)

Before the click the bet log holds `prepared` then `submitting` for the bet; `prepared` is written
only once the decision is final and the click about to start. A crash between the click and its
outcome line leaves a bare `submitting`: it reserves the stake (counted once toward the cap) and
blocks another submission of its key, in any process, as an `unconfirmed` does. A `rejected`
submission stakes nothing but still blocks its key for the rest of the day.

`Placer.run` reconciles before it places anything, even while the kill switch is set (a read of
投票内容照会, never a submit; it logs in only when a submission is open): for each open submission (a
`submitting` with no outcome line after it, or an `unconfirmed` not yet reconciled), exactly one
entry of its race, pool, horse and stake that no `placed` line claims, under its 受付番号 when one
was recorded, gives a `placed` line naming that receipt. Otherwise it stays reserved: a bare
`submitting` gets an `unconfirmed` line and the kill switch (nothing more that day); an
`unconfirmed` is left as it is. Nothing is retried, and the run then stops on the kill switch as
before.

## Guardrails

Checked before the slip is opened and again just before the submit (D19 as amended 2026-12-01):

- **Armed:** `pat arm --day D [--yes]` wrote `pat-armed-D.json` for that day (locally or remotely
  from the owner's phone), and its JST day has not ended; `pat disarm --day D` removes
  `pat-armed-D.json` and reverts subsequent races to paper mode without setting the permanent day
  kill switch. Otherwise every attempt is paper. Another day's record, or a file that is not a
  well-formed record of the day, does not arm.
- **Stake:** a test bet stakes `placer_test_stake_yen` (¥100). For a played bet (`test=False`), when
  `flat_stake_yen` is finite it must equal `flat_stake_yen`; when `flat_stake_yen` is `null`
  (2026-12-11 amendment, #1372), it must be a whole multiple of ¥100 within
  `[min_stake_yen, max_stake_yen]` (`¥100–¥10,000`). Any other stake is refused.
- **Owner's whitelist:** a played bet (`test=False`) is refused unless its decision is on
  `placer_whitelist` in `betting.yaml`, which ships empty and only the owner edits. Until the owner
  adds an option, the placer submits test bets only.
- **Day cap:** when `day_cap_yen` is finite, the day's staked total in the bet log (hand-placed
  bets, and each placer submission once: open, placed or unconfirmed) plus this stake must be at
  most `day_cap_yen`; when `day_cap_yen` is `null` (2026-12-11 amendment, #1372), no race-day cap
  refuses a bet.
- **Test bets:** fewer than `placer_max_tests_per_day` (6) test submissions that stake that day
  (a rejected one released).
- **One submission per bet:** no earlier submission that day (a `submitting`, `placed`,
  `unconfirmed` or `rejected` line) of the same (race, pool, combination, decision).
- **Kill switch:** `pat-kill-D` does not exist. The placer writes it (`tripped <utc> by <race_id>:
  ...`) on an unconfirmed submission; the owner may touch it at any time to stop every later
  submission that day. Under D19 as amended 2026-12-12, on an already owner-armed day, when the
  placer (not a manual owner `touch` or `pat disarm`) trips `pat-kill-D`, a supervising agent is
  pre-authorized to diagnose the root cause, reconcile read-only against `投票内容照会` (accounting
  for every open `submitting`/`unconfirmed` ticket with zero unexplained spend or wrong-selection
  submission), apply a verified fix if needed, clear `pat-kill-D`, and automatically restart
  `pat playbook` without waiting for owner re-approval. The prior bet key remains locked in the
  hash-chained bet log and is never retried; any unreconciled submission, unintended bet, or manual
  owner stop remains halted pending the owner.

Owner decisions of 2026-12-04 (#1111) and 2026-12-11 (#1372), in
`countries/japan/config/betting.yaml`: `day_cap_yen: null`, `flat_stake_yen: null`,
`min_stake_yen: 100`, `max_stake_yen: 10000`, `placer_test_stake_yen: 100`,
`placer_max_tests_per_day: 6`, and `placer_pools` covering all eight JRA pools (`WIN`, `PLACE`,
`BRACKET_QUINELLA`, `QUINELLA`, `QUINELLA_PLACE`, `FORECAST`, `TRIO`, `TIERCE`). #1146 adds
`placer_close_s: 60` and `placer_margin_s: 20` (above).
#1372 (#1382) adds paper-only multi-pool/multi-tab cart benchmarking (`horsetrack japan bets pat
bench`, driving `PaperBasketDriver`, which exposes no `submit` method and writes latencies under
`$HORSETRACK_DATA_DIR/bets/pat-bench/<day>.jsonl`) and the 1Hz public JRA sentinel poller
(`jra_multipool_sentinel`).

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
#    sale to the confirm screen, print the race, pool, horse, stake and total it read back and
#    whether they are the bet, and the 締切時刻 it read, cancel it, read 投票内容照会. Never
#    submits. A read-back that is not the bet (a field None, or not the bet's) is an error: it
#    prints the page's shape (its inputs, the line's row), cancels the slip and exits non-zero
#    (#1156).
horsetrack japan bets pat check --venue NAK --race 1 --horse 1
#    The owner's diagnostic: --hold N, when the confirm screen cannot be read or is not the bet,
#    prints the error, leaves the browser to the owner for N seconds, then prints the page's
#    shape and fails. A read-back that is the bet never holds. The command never clicks 購入する,
#    with or without it.
horsetrack japan bets pat check --venue NAK --race 1 --horse 1 --hold 120

# 3. Optional paper rehearsal of the whole flow (unarmed: every attempt is paper).
horsetrack japan bets pat run --day 2026-12-05 --venue NAK

# 4. Arm the day (locally, or remotely from phone with --yes), then run the 5-pool playbook loop
#    (or start `pat playbook` unarmed before leaving and run `pat arm --day ... --yes` /
#    `pat disarm --day ...` remotely from your phone at any point during the card).
horsetrack japan bets pat arm --day 2026-12-12 --yes
caffeinate -dims horsetrack japan bets pat playbook --day 2026-12-12 --decision playbook_v4
horsetrack japan bets pat disarm --day 2026-12-12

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

A timing line (#1146): `race_id`, `horse_no` (the slip's horse at the end), `prefill_horse_no`,
`test`, `outcome`, `reason`, `receipt_no`, `post_utc`, `close_utc` (C), `cutoff_utc` (D),
`login_ok_utc` (the session's login), `prefill_start_utc`, `slip_ready_utc` (the pre-fill's
confirm screen), `refills` (`[{horse_no, start_utc, ready_utc}]`, each re-fill), `polls`
(`[{start_utc, end_utc, stamp_utc, late}]`, every read, with `error` for a failed one),
`decision_stamp_utc` (the decision board's stamp), `decision_seen_utc` (the response end of the
first read that brought it), `decision_age_s` (D less its stamp), `decision_minutes` (2 for the
post - 2 board, 3, ...), `submit_utc` (the click), `receipt_utc` (the receipt shown),
`history_utc` (the history read); null for a step not reached. `timing_latencies(record)` and
`pat timing` give, to one decimal: the decision stamp to seen, seen to the click, the click to the
receipt, the margin left before C (`close_utc` less the receipt) and the board's age at D.

## The JRA odds page

`jra_win_board(fetcher, race_date, venue, race_no)` reads through `horsetrack.core.ingest`, as the
odds logger does (`jra/capture.py`, `jra/official_pages.py`): the first read goes through the オッズ
menu and the race list to the 単勝・複勝 page (3 requests), every later read is that page alone
(its cname kept). Every request is a mutable task, so it is never served from the cache, and the
fetcher keeps its per-host rate for www.jra.go.jp. The stamp is the page's clock (HH時MM分) on the
race date. The page updates every 60 s and is published 45 to 110 s after its stamp, so the post -
2 board is seen by D (T-1:20) only when it is published within 40 s; most races decide on the
post - 3 board (post - 4 when it is published after 100 s). 即PAT closes at T-1 (C, above). The
odds logger may poll the same host at the same time: a rate of 2.6 requests a second once gave a
block-like page.

## The real 即PAT site: unverified

The browser driver (`PlaywrightDriver`) keeps the site's address, `PAT_BASE_URL`
(`https://www.ipat.jra.go.jp/`), and every selector, `SELECTORS`, in one place in `pat.py`. Each
selector's first alternative is the synthetic site's (`tests/fixtures/synthetic/pat/`, driven by
the `local` test); the rest are **unverified guesses** about the real 即PAT from public write-ups,
until the owner's `pat check` confirms them. Verified by the owner's `pat check` on 2026-12-04
(#1156; login ok, 投票内容照会 read): the INET-ID page's ログイン is a text-less link matched by
`a[title="ログイン"]`; the member page's way on by `a[title*="ネット投票メニュー"]` or
`a[title="ログイン"]`; the menu's 通常投票 by its title (`[title*="出馬表から馬を選択"]`) and its
history as 投票履歴 (or a title holding 投票履歴を確認). The menu holds a hidden OK button, so the
waits for the menu or an お知らせ OK see visible elements only (`>> visible=true`).

Verified by the owner's second `pat check` on 2026-12-04 (#1156; NAK 1R horse 1, never
submitted): after 通常投票 an in-page notice (no deposit yet) with このまま進む / 戻る, pressed on
このまま進む when it shows within 4 s (that wait is paid in full when it does not); the selects
`select-course-race-course`, `select-course-race-race` and `bet-basic-type`; the horse as a hidden
`input[name="racer{n}"]` checkbox in its label, which a pointer click cannot reach, so it is
clicked in-page and checked to have stayed checked; セット by its exact text
(`button:text-is("セット")`; `has-text` matches the disabled 展開セット first), an in-page click
the fallback; 入力終了 to the 購入予定リスト, which shows the line's row (`中山（土）1R …
締切時刻：09:59`), its stake as an input in units of ¥100 followed by `00円`, `合計金額： 100円`
with a full-width colon (`TOTAL_SHOWN` takes `：`, `:` or none), `合計金額入力` and 購入する,
whose OK / キャンセル is an in-page modal (an HTML button, not a JavaScript dialog). Pages hold
hidden 購入する, OK, 取消 and メニューへ controls, so submit's 購入する and OK and cancel's clicks
and waits see visible elements only.

Still unverified: the stake input's selector (`LINE_STAKE`: no name or ng-model is known, so it is
the visible input whose next text is `00円` in a table row, its nearest, holding 締切時刻; never
the 合計金額入力 input, nor the card's own `vm.nUnit` stake input when the list shows over the
card), the
horse's place in the row (after 単勝, `LINE_HORSE`), submit's receipt (受付番号) and the cancel
path (取消, then メニューへ). The flow they assume:

1. INET-ID, then ログイン; 加入者番号, 暗証番号, P-ARS番号, then the menu (an お知らせ page's OK
   when shown).
2. 通常投票, the venue (a button such as 中山（土）), the race (11R), 式別 単勝, the horse, the
   金額 (in units of ¥100 on the real site, so ¥100 is `1`), セット, 入力終了.
3. The confirm screen: the venue name, the race (11R), 単勝, the horse, the stake and 合計金額
   in yen (`TOTAL_SHOWN`), the total entered, 購入する and its OK, then the 受付番号. On the
   purchase list the race (the venue name and `{race}R`, never `1R` inside `11R`), 単勝 and the
   horse come from the line's own row's text and the stake from its input (`LINE_STAKE`,
   `LINE_HORSE`), never from the page around it, which may be the card showing every venue and
   race (#1156, the round-2 review); on a screen without that input (the synthetic one) all from
   the text, 馬番 then the horse number and 金額 then the stake in yen (`HORSE_SHOWN`,
   `STAKE_SHOWN`). A field it
   cannot read, or reads twice with different values, is None and never matches the bet: the slip
   is cancelled (`refused`), never submitted; two lines on the list read as None too.
   The row's `締切時刻：HH:MM` (`CLOSE_SHOWN`, seen on the real site on 2026-12-04) is read from
   the same row's text, or from the screen's text on a screen without the row, and checked
   against C (#1158, above).
4. The purchase history: 投票内容照会, read as one block per 受付番号 (`parse_history`).
5. A refusal screen at the click: none is known yet, so the browser driver raises no
   `PatRejected`; any failure at the click reads `unconfirmed` and trips the kill switch.

`pat check` fails at the first step whose selector does not match, naming the step: the fix is the
selector in `SELECTORS`. The history reader can be checked only once a bet exists: a hand-placed
¥100 bet before arming lets `pat check` show it read back. Until then the first armed bet checks
it, and a history it cannot read gives `unconfirmed` and the kill switch, never a retry.

## Bet-log lines

Every attempt ends in a line of the day's bet log with `source: "placer"`, `test`, `attempt`
(`paper`, `refused`, `cancelled`, `placed`, `rejected`, `unconfirmed`), `decision` (`favourite`,
`flagged`, or a played bet's option) and a `note` (the reason, the 受付番号); a clicked one has
`prepared` and `submitting` before it, and a reconciliation adds a `placed` or `unconfirmed` line
later. A submission stakes once toward the day's total, from its `submitting` line (a `placed` or
`unconfirmed` line with no `submitting` before it, #1111's, once), and nothing once `rejected`;
only `placed` settles (docs/specs/bet-log.md).
