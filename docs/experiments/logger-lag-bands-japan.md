# Logger late-tier lag by time to post (#1300)

Template: `docs/experiment-report.md`. Family `japan-logger-lag-v2` (frozen with
`logger_lag.family_spec()` before the run; `japan-logger-lag-v1`, #1257, stays in the record).
Run `3045637a32cf`, 2026-12-07. Ledger: the row "Our odds logger first fetches a JRA board sooner
after its official stamp near post than early" (`docs/ledger.md`, site, rules and pricing).

## Hypothesis

#1257's single lag (210 s: the 75th percentile of first-fetch delays of boards stamped at T-6 or
earlier) overstates how late the logger sees a board stamped near post, where it polls every minute
(hot races from T-20) and in a final burst. With one lag no history race had the T-2 board at BET
(post - 66 s), while 11 of 36 logged races did. Null: the late-tier delay is no shorter than the
early one.

## Variants tried

One statistic, frozen before the run: per pool and time-to-post band (pre_t20 m > 20, t20_t6
6 < m <= 20, t6_t2 2 < m <= 6, t2_close m <= 2; `board.availability.lag_band`), the p75 of the ok
boards' first-fetch delays rounded up to 15 s; a band with fewer than 10 boards takes the nearest
band further out. Data: the development days with fetch times only, 2026-11-28, 2026-11-30 and
2026-12-05 (72 races); the holdout days were never opened (owner decision 2026-12-07).

| pool | pre_t20 | t20_t6 | t6_t2 | t2_close | boards (Win) |
|---|---|---|---|---|---|
| WIN, PLACE | 210 s | 90 s | 90 s | 105 s | 15,708 / 525 / 156 / 98 |

No band was thin, so no fallback. 63 of the 98 late Win boards were first fetched after the post
(stamps at T-1 and later); they stay in the band. Delays are upper bounds (they include the wait for
the next poll). The null is rejected for the bands from T-20 on (p95 about 107 s against p75 207 s
before T-20); a CI is not computed (one run, three days: single-run in the ledger).

Effect on the market concept (rebuilt at BET, T-3 and T-10; counts in the private
`reports/features/market-bet-coverage-1300.json`, D21): at BET a carried board stamped T-2 is out
at post - 15 s, so still no history race reads it; in the Team-Nave era a race now reads the T-3
board where the 210 s lag gave T-5 or older. JRA-VAN-only years are unchanged (its frame blocks
select under the pool's single lag).

## Alternatives rejected and why

- Per carrier lags or a source flag: excluded by the owner's 12-06 rule (one official stream).
- The median instead of p75: #1257's statistic is kept so the bands compare with the single lag.
- Excluding boards fetched after the post from the late band: kept, the conservative choice (a
  board the logger saw only after the post was not available at BET).
- Opening the holdout days for a larger sample: declined by the owner (2026-12-07).

## What this rules out

Applying the early (T-6 or earlier) lag to late boards in history. It does not show that the T-2
board is reachable at BET in history: under the measured 105 s it is not.

## Leaderboard rows

None: a data-availability change. Rows built on the market features change when re-scored.

## Follow-ups filed

- Refresh the bands as new development race days are logged (small sample).
- The frame's JRA-VAN board blocks, `pairs_board`, `tn_late` and `history_checkpoint` still use
  the pool's single lag (proposed follow-up).
