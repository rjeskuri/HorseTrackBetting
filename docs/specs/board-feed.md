# The live-board feed

Code: `src/horsetrack/countries/japan/board/feed.py`. Input: a race day's odds snapshot logs
(docs/specs/odds-log.md), streamed member by member with `odds_log.iter_members`, and the post
times of `snapshot.post_times_for`. The feed never requests anything over the network.

The feed carries the tier-1 pools `WIN`, `PLACE`, `QUINELLA`, `QUINELLA_PLACE` (`BOARD_POOLS`)
with their histories and references, as below, and, since ticket #506, the tier-2 pools
`BRACKET_QUINELLA`, `FORECAST`, `TRIO`, `TIERCE` (`TIER2_POOLS`) as their latest capture only
("Tier-2 pools"). Tier-2 rows put no race on the board (a race with only such rows is not listed)
and do not move `last_capture_utc`: the board over a log, less its tier-2 pools, is exactly the
board over its tier-1 rows. `WIN5` rows are dropped as each member is read.

`build_board(race_date, *, venues=None, now=utc_now, morning_from='07:00') -> dict`

## Shape

```
{race_date, generated_utc,
 venues: [{venue,
           races: [{race_no, race_id, post_utc, last_capture_utc, final_min,
                    pools: {POOL: {investment,
                                   rows: [{combination, odds, odds_hi, status,
                                           morning_odds, move_morning_pct,
                                           t20_odds, move_t20_pct,
                                           t11_odds, t6_odds,
                                           tfinal_odds, move_t20_tfinal_pct}]},
                           TIER2_POOL: {investment, capture_utc,
                                        rows: [{combination, odds, odds_hi, status}]}}}]}]}
```

- The feed is JSON-ready: `race_date` is ISO date text, every timestamp is ISO-8601 UTC text,
  and a missing figure is null.
- `venues`: every `<VENUE>.jsonl.gz` under `odds_snapshots/jra/<date>/`, sorted by name, or only
  those named in `venues`. No log for the day gives an empty list.
- `races`: every race id `jra:<date>:<VENUE>:<NN>` in the venue's log, in race-number order.
  `last_capture_utc` is the latest `snapshot_utc` among the race's rows; `post_utc` the race's
  post time, or null; `final_min` the minutes before the post of the final reference
  (decision.yaml's `primary_min`, 2 as shipped, read on each build).
- `pools`: every pool the race's rows name, sorted by name. `investment` is the `investment` of
  the latest `__pool__` row of that pool that carries one, else null; `__pool__` is never a row.
- `rows`: one per logged `combination` text, in numeric order (`'2'` before `'10'`, `'1,7'` before
  `'3,7'`); the board and shadow pages redraw them favourite first (#498), the feed's order
  stays. `odds` and `odds_hi` are the current row's (`odds_hi` null for single-figure pools),
  `status` its `status_raw` as logged.
- No key names a probability, an expected value, a fair price, a bet or a stake: the feed shows
  prices and their moves only.

## As of now

A row's capture time is its `snapshot_utc`; a row without a readable one is not used. Rows
captured after `now()` are ignored everywhere (current odds, both references and
`last_capture_utc`), so replaying a past day with an earlier `now` gives the board as it stood at
that moment. `generated_utc` is `now()`.

## Current odds and references

- Current: per (race, pool, combination), the row with the latest capture time; at the same
  instant the later row in the log wins. Log order otherwise does not matter.
- Morning reference (`morning_odds`): the earliest priced row of the combination captured on race
  day at or after `morning_from` Japan time (+09:00; 07:00 JST is 22:00 UTC the day before) and
  before midnight Japan time. Rows from before `morning_from` or from another day never count.
  When the only such row is the current one, the reference is that row and the move is 0.0.
- References (ticket #819, the owner's decision 3a: T-11 and T-6 as in the JRA-VAN history;
  they replace #499's `t10_odds`, `t5_odds` and #498's `t2_odds`): `t20_odds`, `t11_odds`,
  `t6_odds` and `tfinal_odds`, at post - 20, 11, 6 and `final_min` min, `final_min` being
  decision.yaml's `primary_min` (2 as shipped), read from the config on each build and carried
  on each race. Each is the latest row of the combination (capture order, at one instant log
  order), among the rows captured by `now`, whose page clock is at or before post - k, when that
  row is priced. The page clock is the row's `source_update_utc` (the time the odds page says it
  shows), else its `snapshot_utc` when the row has none (no key, or null): a row captured before
  post - k showing a page from after it is not the reference, and one captured after post - k
  showing a page from before it is, once captured. Null while `now` is before post - k, without
  a post time, and when the combination has no such row. Ticket #1103: `t11_odds` and `t6_odds`
  are taken by their stamp, as the JRA-VAN history checkpoints are (docs/specs/board-at-t.md,
  `live_checkpoint_by_stamp`): a row's stamp is its page clock floored to the minute, and the
  reference is the latest row of the combination (capture order) stamped at or before S, S the
  stamp of the race's WIN board that `board.availability.board_available` picks at `now`, cutoff
  floor(post - k) (#1141: a row out at its `fetched_utc`, else its `snapshot_utc`): the page
  stamped floor(post - k) once it is out, before that, or when it never appears, the latest older
  page out. Null until a WIN page stamped by floor(post - k) is out. `t20_odds` and `tfinal_odds`
  keep the page-clock rule. The shadow page's odds ladder falls
  back to these four
  references when a row has no shadow ladder, and, as the two feeds refresh apart, shows a
  non-null reference as observed in place of a projected or null ladder point (an observed
  ladder point stays), but only when the plain race's `post_utc` equals the shadow race's: on a
  delayed post one feed may still carry the old post time, its checkpoints are for another
  schedule, and the ladder shows as it is. The race header (post time and minutes to post)
  shows the later of the two feeds' post times. `board-serve` rebuilds `/feed` when any of post - 20,
  11, 6 or `final_min` min passes (`final_min` read from the config at each check), so each
  reference fills at its cutoff without a log write.
- Move: `current / reference - 1`, in percent rounded to one decimal, on `odds` (the low figure
  of a ranged pool such as PLACE or QUINELLA_PLACE). Null when either figure is missing.
- T-20 -> final move (`move_t20_tfinal_pct`, #819, was `move_t20_t2_pct`):
  `tfinal_odds / t20_odds - 1`, rounded the same way; null without both references. The shadow
  page does not show it (#499 replaced its T-20→T-2 column with the odds ladder); the field stays
  for the record.

## Scratches

A row whose current `status_raw` is `SCR` carries status `SCR`, null `odds` and `odds_hi`, and
null moves. Its references still show what the runner was priced at, for the record.

A scratch carries onto every combination containing the runner. When a runner's current WIN or
PLACE row is `SCR`, every row in every pool of that race whose combination contains that runner
number (whole numbers of the comma-separated pair: runner 1 matches `'1,10'`, not `'10,11'`) is
reported the same way: status `SCR`, null `odds`, `odds_hi` and moves, references kept. This
holds whether or not the source still lists the combination: after a scratch it stops listing the
runner's pairs, whose last row would otherwise stand as current. The carry stays within the race
and starts only once the `SCR` row is captured at or before `now()`. In the tier-2 pools it
reaches `FORECAST`, `TRIO` and `TIERCE` rows of the latest capture (status `SCR`, null `odds` and
`odds_hi`), never `BRACKET_QUINELLA`, whose combinations are bracket numbers, not runners.

## Tier-2 pools

Ticket #506 (the shadow page's exotic boards). The logger captures `BRACKET_QUINELLA` (枠連),
`FORECAST` (馬単, exacta), `TRIO` (3連複) and `TIERCE` (3連単, trifecta) at the decision grid's
points, each capture one gzip member of the same log (an 18-runner race: 36 + 306 + 816 + 4,896
prices). For a race on the board:

- `pools[POOL]` is `{investment, capture_utc, rows}`, once the pool has a capture at or before
  `now()`; a pool not yet captured is absent. `capture_utc` is that latest capture's
  `snapshot_utc`; `rows` are the rows sharing it, one per combination (at one instant the later
  row in the log wins), in the numeric order of tier 1 (`'12,3'` sorts as 12 then 3), each with
  `combination`, `odds`, `odds_hi` (null: single-figure pools) and `status` (its `status_raw`) and
  nothing else: no morning or checkpoint references, no moves. A capture holding part of a pool
  shows that part; the earlier capture's other rows are not merged in.
- `investment` is the latest `__pool__` figure of the pool at or before `now()`, as for tier 1.
- Combination texts are the odds log's: `FORECAST` and `TIERCE` in finishing order, `TRIO`
  ascending, `BRACKET_QUINELLA` the two bracket numbers ascending (`'3,3'` when one bracket holds
  both), so they join the shadow feed's `p_model`.
- Memory: the members are streamed and only the latest capture per (race, pool) is kept as they
  are read (an older one is dropped when a newer arrives), never a day's trifecta boards
  (`tests/countries/japan/test_tier2_log_readers.py` bounds the peak).
- The board page (`board.js`) draws the tier-1 pools only; the tier-2 pools are the shadow page's.

## Post times

`snapshot.post_times_for(race_date, venue)` (docs/specs/board-at-t.md): the `<VENUE>.races.json`
sidecar beside the log; else HKTrack's stored card,
`processed/jra/upcoming/jra_<date>_<VENUE>/races.parquet` column `post_time_local` (the copied
HKTrack days, 2026-11-21 and 22 at Kyoto, have no sidecar); else null for the race.

## The shadow feed

Code: `src/horsetrack/countries/japan/board/shadow_feed.py` (ticket #121), served at
`/shadow-feed` beside `/feed` and read by the shadow page at `/shadow` (#122). The plain feed
above is unchanged and stays free of probabilities and values; the shadow values travel only here.

`build_shadow(race_date, *, venues=None, now=utc_now, models, flag_rules, n_draws=400, seed=0,
cache=None, day_dir=None, member_inputs=None, ensemble_inputs=None) -> dict`

```
{race_date, generated_utc,
 models: {win, ordering, nowcast} | null,
 races: [{race_id, venue, race_no, post_utc, minutes_to_post, tau_bucket_min, board_capture_utc,
          pools: {WIN:            {"7":   {value_mean, value_q05, value_q95, flags, ladder}},
                  PLACE:          {"7":   {value_at_low, value_at_high, flags, ladder}},
                  QUINELLA_PLACE: {"3,7": {value_at_low, value_at_high, flags, ladder}}},
          p_model: {POOL: {combination: probability}} | null,
          p_member: {"7": probability} | null,                     (only with a member, #717)
          member: {segment, k, status, marked: ["7"]} | null,      (only with a member, #717)
          p_ensemble: {"7": probability} | null,                   (only with an ensemble, #814)
          ensemble: {fit, provisional, members, status}}],         (only with an ensemble, #814)
 win5: {race_date, capture_utc, investment, carryover, pool_ev} | null}
```

- Input: the same logs as the plain feed, read on with `odds_log.LogTail`, and the post times of
  `post_times_for`. It never reads the shadow log (docs/specs/shadow-log.md), so nothing from a
  sealed holdout record reaches the page.
- `races`: every race with a board as of `now()` (`board_at`: rows available after `now()` are not
  on it), venues sorted by name and races in number order. A race with no row available yet is
  not listed.
- `minutes_to_post`: `(post - now)` in minutes, two decimals. `tau_bucket_min`:
  `bucket_for(minutes_to_post, decision grid)`, the smallest grid horizon at or above the minutes
  to post (the largest for anything earlier) and 0 at or after the post, where the board is the
  latest one. Without a post time both are null, and so are the values.
- Values: `shadow_values(board, tau_min=tau_bucket_min, ...)` with the draws seeded by
  `point_seed(seed, race_id, tau)` as in shadow-day. A value is the gross return per 1 yen at the
  final price (1.0 is break-even). A value that cannot be formed (no models, no post time, no
  ordering fit, or a failed computation) is null; NaN and infinity are null.
- `flags`: the sorted `avoid_flags(board, rules=flag_rules, now_utc=now())` of the key, `[]` when
  none. Every WIN runner, PLACE runner and Wide pair on the board has an entry.
- `models`: the ids of the fits in use, or null when `load_shadow_models` found none; then every
  value is null and the flags still show.
- `win5` (ticket #135): on a WIN5 day, `research.win5.live_pool_ev` over the log's WIN5 `__pool__`
  rows (race_id `jra:<date>:WIN5`, docs/specs/odds-log.md) available as of `now()`: `capture_utc`
  is the latest such row's `snapshot_utc`, `investment` and `carryover` the latest figures any such
  row carries (yen), and `pool_ev` = `(investment * (1 - 0.30) + carryover) / investment`, the
  whole pool's gross return per 1 yen with the carryover (a carryover not printed counts as 0 and
  `carryover` stays null; null without an `investment`). Null on a day without WIN5 rows. WIN5 rows
  never become a race in `races`. The shadow page draws it as one line (`data-win5`) above the
  board; the plain feed and board page stay free of it.
- `p_model` (ticket #506): see "Model probabilities" below.
- `p_member` and `member` (ticket #717): see "The horse member" below.
- `p_ensemble` and `ensemble` (ticket #814): see "The ensemble" below.
- No key names a stake, a bet, Kelly, an amount or a wager.

### Model probabilities

`p_model` (ticket #506): per race, `{pool: {combination: probability}}` of the board as of `now()`,
keyed by the odds log's combination texts, so it joins the plain feed's rows (tier 1 and tier 2).
Display only: it is not in `pools`, whose entries keep exactly their value fields, and it never
reaches a value or a flag. The feed never writes it to the shadow log; shadow-day (#564) logs the
same p_model, formed by the same code (`_p_model`, `_starters`) on its own decision board, with
each shadow record (docs/specs/shadow-log.md, "Shadow-day records").

- WIN: the calibrated Win model on the board's current WIN odds, `q = (1/O_WIN) / sum(1/O_WIN)`
  over the board's runners and `p = models.win.predict(q, board.context())` (not an average over
  nowcast draws).
- Every other pool: `shadow_values.model_probabilities(p, models.ordering, brackets=...,
  starters=...)`, exact sums over the v0 ordering model's ordered first three (discounted Harville,
  P(i, j, k) = p_i * p_j^l2 / sum_{l != i} p_l^l2 * p_k^l3 / sum_{l not in {i, j}} p_l^l3): PLACE
  `"7"` P(in the first `places`, from the jra config for the starters), QUINELLA `"a,b"`
  (a < b) P({first two} = {a, b}), QUINELLA_PLACE `"a,b"` P(both in the first three), FORECAST
  `"a,b"` P(a first, b second), TRIO `"a,b,c"` (ascending) P({first three} = {a, b, c}), TIERCE
  `"a,b,c"` P(a, b, c in that order), BRACKET_QUINELLA `"x,y"` (x <= y) P({bracket of the first,
  bracket of the second} = {x, y}). Totals: WIN, QUINELLA, FORECAST, TRIO, TIERCE and
  BRACKET_QUINELLA 1, PLACE the places paid, Wide 3. Computed per race (an 18-runner race has
  4,896 ordered triples), never per day at once.
- Scratches: a runner with a current SCR WIN or PLACE row is off the board, so it has no key and
  the others renormalise, as the shadow values do.
- Places: JRA fixes the places Place and Wide pay, and whether each is sold, at the start of sales
  (jra config `places_paid`), so a scratch after sales opened leaves them unchanged. The starters
  are read from the race's earliest WIN capture in the logs the feed reads (not the board at t,
  which keeps only the latest row per combination), plus any runner priced on the board (it was
  in the field when sales opened). The open the logger found (`DaySummary.sales_open_utc`, #358)
  is not in the logs, so coverage is read off that capture's time:
  - Covered: it is before logger.yaml's `day_before.probe_until` (Tokyo) on the day before the
    race date, so the logger was running when the day-before sales opened. The runners not SCR
    on it count: a runner priced there and scratched later counts; one already SCR there was
    withdrawn before sales opened and does not.
  - Not covered: it is at or after `probe_until` (a logger first run in the race date's 07:00
    window, or late on the eve), or logger.yaml has no `probe_until`. Every runner the log shows
    counts: those on that capture, SCR ones included, and the board's SCR runners, each scratch
    taken as after the opening.

  Before any WIN capture is read the starters are the board's priced runners. 8 drawn and one out
  after the opening, Place pays three places over the seven left; 8 drawn and one out before it,
  two; 5 drawn and one out after, Place is still sold with two; 5 drawn and one out before, Place
  is not sold; 4 drawn and one out after, Wide is still sold and Place is not. A late start: 8
  drawn, first logged at 07:00 on the race date with one SCR, 8 starters, so Place pays three
  places over the seven left. The ordered finishes are over the runners left. The shadow values
  (`shadow_values()`, the shadow log) keep the board's priced runners (#566).
- The bracket draw: N is the largest horse number on the board, scratched runners included (the
  draw was made before the scratch). N <= 8: no bracket quinella. 9 to 16: brackets 1..16-N take
  one horse each and the rest two, in number order; 17: bracket 8 takes three; 18: brackets 7 and
  8 take three (N // 8 horses per bracket, one more in the last N % 8). A bracket left with two
  runners or more has its `"x,x"` key; a bracket all of whose runners are out has no key.
- Without an ordering fit (or with an ordering model that has no discounts) only WIN; without
  models `p_model` is null; a failed computation is logged and shows null, tried again next build.
- Recompute: cached with the values (`cache`), recomputed only when the board (capture time, WIN
  figures, largest number, starters) or the model ids changed.

### The horse member

`p_member` and `member` (ticket #717): the leaderboard's horse member beside the market's Model p,
which is the v0 calibrated market. The member is #438's debut/maiden combined member
(`studies/debut_members.py`: u = ln q + sum w x over the standardised member columns, softmax
within the race), fitted per segment, DEBUT or MAIDEN, on development days before the fit day
(`models/v0/member.py`, `fit_member`; holdout days are never read). The v0 pointer names one fit
and one k per segment (`"member": {"DEBUT": {"fit": file, "k": number}, "MAIDEN": {...}}`,
models/v0/loader.py); k is the p/q threshold the leaderboard ranks best.

- Keys: present on every race when the models carry a member, absent otherwise (the race keeps
  #506's keys exactly).
- Segment: the race's `race_class` on the meeting's stored card (`snapshot.card_race_classes`).
  A race of another class, with a null class, without a card, or of a segment the pointer does not
  name has `p_member` and `member` null.
- Inputs: `member_inputs(race_id)` gives the race's race-day member inputs, `{horse number:
  {member column: value}}` (#438's `feature_columns` names; a column left out or NaN is missing),
  or None when the day has none for the race; left out, no race has inputs.
- Figures: `p_member` is `{horse: P(win)}` over the runners on the board as of now (scratched
  runners have no key), the fit's prediction at `q = (1/O_WIN) / sum(1/O_WIN)`, summing to 1; it
  is q exactly where the member says nothing (every runner with the same inputs, or none).
  `member` is `{"segment", "k", "status": null, "marked"}`, `marked` the horses (texts) whose
  `p_member / q` is at least k.
- No JRDB data: without that day's JRDB rows (no inputs for the race, or no runner with a
  `workouts_jrdb__*` value) `p_member` is null and `member.status` is `no JRDB data` with
  `marked` empty: no figure. A failed prediction is logged and shows `member failed` the same way.
- Display only: no value, flag, `p_model`, the feed's `models` or the shadow log reads it.
- Recompute: cached per race (`cache`), recomputed when the board (capture time, WIN figures), the
  fit, k or the race's inputs changed.

### The ensemble

`p_ensemble` and `ensemble` (ticket #814, epic #790): the provisional C4 stack of the mined
members (`research/ensemble.py`, #812: the board member `board_flow_v1`, #810, and the form member
`form_ae_v1`, #811) on race day. The live fit is the v0 pointer's "ensemble" entry
(`{"members", "fit", "provisional"}`, written by `ensemble fit-live`, loaded as
`ShadowModels.ensemble`); its file holds the stack's coefficients per checkpoint (T-11, T-6) and
each member's live fit, `member_fits[stem]["11" | "6"]` = `{"features", "mean", "std", "beta",
"era"}` as the mining harness fits a fold (`mining._fit_fold`). Code:
`board/ensemble_live.py`.

- Keys: present on every race when the models carry an ensemble, absent otherwise (the race keeps
  its other keys exactly).
- Inputs: `ensemble_inputs(race_id)` gives the race's member inputs, the frame of
  `ensemble_live.member_inputs_live(race_date, venue, race_no, now=, checkpoint=)`, or None; left
  out, no race has inputs. That frame has one row per runner not scratched on the race's board at
  T-k, `horse_no`, `checkpoint` and every board and form feature, from what was fetched by now
  only, through the history's own functions:
  - the board member's features: `money_flow.flow_features` on the race's capture panel built from
    the day's odds log (`<VENUE>.jsonl.gz`, the post from `post_times_for`, pool totals from the
    `__pool__` rows) under the frame's kept-capture rule (`frame.checkpoints.kept_captures` on
    each capture's stamp: the eve's latest capture, the first at or after 07:00 JST, the
    window from post - 60 min, none within post_close_min of the post), the prices in float64 as
    logged. A logged row's stamp is its page clock floored to the minute (#1103), never its fetch
    time, so the features at T-k are the history's on the boards stamped at or before
    floor(post - k);
  - the form member's features: `market_form.features_at` (prior `market_form_run.PRIOR`) of the
    runners on that board, from the day's card log (`<VENUE>.cards.jsonl.gz`, the latest
    `racecard_runners` row per horse: horse_id, jockey_code, trainer_code, actual_wt_kg) over the
    jravan store's runs from `market_form_run.RUNS_START` to the day before (holdout days dropped
    by the reader). A runner without a card row has NaN form features.
  Until a WIN row of the race stamped at or before floor(post - k) is fetched by now (#1103; since
  #1141 an older page's board once the stamped minute is missing or not yet out,
  `board_available`'s pick), or without a post time, it raises: there is no T-k board. From the
  final
  checkpoint on (post - decision.yaml's `primary_min`) a board never fetched is "board not
  available": the error says so and the skipped decision is logged (INFO, with the race_id).
- Figure: `p_ensemble` is `{horse: P(win)}` over the runners on the board as of now (a scratched
  runner has no key), summing to 1. q is the board's own WIN chance, `(1/O_WIN) / sum(1/O_WIN)`,
  the q p_model and p_member use (the history predicts at the T-k board projected to the final by
  the nowcast; the board as of now is at or after T-k and nearer the final). Each member predicts
  log p_m = log softmax of ln q + sum beta (x - mean) / std, and the stack (`models.meta`, offset
  form) u = ln q + sum coef[m] log p_m (+ coef["ln_q_final^2"] (ln q)^2 when quadratic), p the
  softmax of u. Every `era_pre_reform` term is 0: live days are post-reform (D10 as amended).
- `ensemble`: `{"fit": the live fit's fit_id, "provisional": the entry's flag (true while the
  members cover fewer than epic #790's four input groups), "members": the entry's stems,
  "status"}`. `status` is null with a figure; otherwise `p_ensemble` is null and `status` says
  why: `no member inputs` (no provider, the provider gave None or raised), `no stack fit at T-k`,
  `no live fit for <stem> at T-k` (what every race shows while `fit_live` writes the member fits
  null), `no <stem> input <column>` (the frame lacks a column the member reads), `missing <stem>
  inputs` (a runner on the board without a finite value of a feature the member reads, such as a
  race without a card log), `ensemble: flat only` (the race's latest card capture names the surface
  `jump`, owner 2026-12-01: its inputs are not asked for, the fit head stays; #1051), or
  `ensemble failed` (logged).
- Provisional: the stack is #812's provisional one, and `ensemble.provisional` travels with every
  figure so a reader never takes it for the finished C4. The shadow page does not draw it yet.
- Display only: no value, flag, `p_model`, `p_member`, the feed's `models` or the shadow log reads
  it. Recomputed on every build (the provider's reads are its own to cache).

### The shadow page

`board/web/shadow.js` (#122, #506) draws one race at a time, with one section (`data-pool`) per
bet type whatever the plain feed holds, in this order: Win, Place, Quinella, Wide, Exacta
(`FORECAST`), Trio, Trifecta (`TIERCE`), Bracket quinella.

- Rows: Win, Place, Quinella, Wide and Bracket quinella list every row of the plain feed's pool,
  favourite first (#498). Exacta, Trio and Trifecta list the 15 combinations with the largest
  `p_model` (all of them when fewer exist), most likely first, each joined to the plain feed's
  latest-capture row for its odds (`-` without one); without a shadow feed they list none.
- Scratches first: the two feeds are polled apart, so /feed can show a scratch the shadow feed's
  `p_model` has not caught up with. Before the 15 are taken, Exacta, Trio and Trifecta leave out
  every combination with a runner whose current plain WIN or PLACE row is `SCR` (either is
  enough, with or without a tier-2 row for the combination) and every combination whose own
  tier-2 row is `SCR`; the next most likely eligible combinations move up. An eligible combination
  missing from the capture, or in a race with no tier-2 capture, still shows odds `-`.
- Model p: every row has a `Model p` cell (`data-col="p-model"`), `p_model[pool][combination]` as
  a percent with one decimal, `-` without one.
- Value: Win, Place and Wide keep the shadow values. Quinella, Bracket quinella, Exacta, Trio and
  Trifecta have no price forecast (no nowcast, #400): value = Model p x the plain row's current
  odds (gross return per 1 yen if the odds stood), two decimals, `-` without both, and the section
  says `no price forecast`.
- Capture age: each tier-2 section states its capture's age at now in whole minutes
  (`data-capture-age`), or that nothing is captured yet.
- Horse model % (#717): in a race whose shadow race has a `member`, the Win section adds a
  `Horse model %` column (`data-col="horse-model"`) right after Model p: `p_member[horse]` as a
  percent with one decimal, `-` without one. Each horse in `member.marked` carries one mark (an
  element with `data-member-mark`, drawn as a triangle, its title `p/q ≥ k`), and the section head
  names the segment and k. With `member.status` set the section says it (`no JRDB data`) and the
  column shows no figure and no mark. Races without a member show no such column. The rows keep
  the board's order.
- Never coloured or highlighted by value or probability. The two exceptions are the owner's own
  asks: the p/q mark above (#717) and the best-bets badges, the owner's selection rule ("Best
  bets" below).

### The odds ladder

`ladder` (ticket #499, on #819's rungs, the owner's decision 3a): the entry's odds at the
checkpoints 20, 11, 6 and `final_min` minutes before the post and at the final, keyed `20`, `11`,
`6`, `final_min` (`2` as shipped) and `0` (text once JSON), `final_min` being decision.yaml's
`primary_min`, read from the config on each build; each `{"odds": x, "observed": true}`,
`{"odds": x, "observed": false}` or null. The old keys `10` and `5` are gone. Display only: it
feeds no value, flag, row order, shadow log record or `verify()`. The ladder log (#628,
docs/specs/shadow-log.md) keeps its own checkpoints 20, 10, 5 and 2.

- Observed, k > 0: once `now` is at or after post - k, the latest row of the combination (capture
  order) among the rows available by `now` whose page clock (`source_update_utc`, else
  `snapshot_utc`) is at or before post - k, the plain feed's reference rule; null when that row is
  unpriced or there is none, and always without a post time.
- Observed, the final (0): once the final board exists (`final_board` over the captures that show
  a final price, available by `now`), that board's figure. Until then the final is projected.
- Projected: a checkpoint still ahead, from O_now (the board's current figure) with the nowcast
  the values use (`models.nowcast`, the loader pointer's fit; read, never refitted):
  `ln O_k = ln O_now + mu(tau_now, b) - mu(k, b)`, `b = band_of(O_now, nowcast.bands)` for both
  terms. `mu(pool, tau, b)` is the fitted cell's mean, the expected `ln O_final - ln O_tau`, on the
  nowcast's grid; between neighbouring grid taus (T-20, T-11, T-6, an off-grid tau_now) it is
  linear in tau, below the smallest grid tau linear toward `mu(0) = 0`, and beyond the largest
  (T-60) it is that cell's. mu reads only the cells it needs (the exact grid cell, or the two
  bracketing tau); a checkpoint whose projection needs a cell the fit lacks (for tau_now or for
  k) is null, the others still project. `tau_now` is the board's real age (#819): the minutes from
  the page clock of the row O_now comes from (`source_update_utc`, else `snapshot_utc`) to the
  post, 0 after the post, not from its capture stamp, its fetch or `now`; the row is the latest by
  availability (`fetched_utc`, else `snapshot_utc`; `snapshot._available`, then log order) among
  those available by `now`. A row snapped at post - 12, fetched at post - 11 and showing a page of
  post - 13 projects from tau 13. With staggered captures each pool projects from its own row's
  page clock, not from the race's newest capture of another pool. The figure shown is
  `exp(ln O_k)`, the median odds under the nowcast's
  log-normal drift (the mean would add `sigma^2 / 2`; the median is the forecast a reader can hold
  half above and half below), floored at 1.0 and rounded to two decimals. It is a forecast of the
  crowd's drift, not a value and not a signal.
- Earlier projection (#627): an observed point (k > 0, and the final) also carries `projected`,
  `{"odds": x, "observed": true, "projected": y | null}`: what the previous rung projected for
  it. The previous rung of T-11 is T-20, of T-6 T-11, of T-final_min T-6 and of the final
  T-final_min; T-20's is the board at post - 30. `y = project(pool, O_j, tau_j, k)`, the
  projection above applied to the row of the combination at the previous rung's cutoff
  (post - 30, 20, 11, 6, final_min; the observed-checkpoint rule above, by page clock, among the
  rows available by `now`), `tau_j` the minutes from that row's page clock to the post. Null when there
  is no such row, it is unpriced, there is no post time or models, the pool has no cells, or a
  cell the projection needs is missing. A point still ahead keeps exactly `{odds, observed}`.
  Stateless: formed from the log alone (the cutoff rows are kept as the rows are read), so a
  rebuild after a restart gives the same figures. Display only: no value, flag or shadow log
  record reads it. The page shows it muted in parentheses after the real figure, `5.8 (≈6.4)`;
  the real figure alone when it is null or absent, when the plain feed's reference replaces the
  point, or, on a shadow race with a different schedule from `/feed`, for its observed Final.
- Pools: the low figure throughout (Place and Wide). Projections exist for the nowcast's pools,
  WIN, PLACE and QUINELLA_PLACE; a pool the nowcast has no cells for, a nowcast without cells
  (a fake), no models or no post time gives null for every checkpoint ahead, the observed ones
  staying.

Recompute: `cache` is a mapping the caller keeps between builds (the server keeps one). A race's
values are recomputed only when its board (`board_capture_utc` and its figures) or its bucket
changed; flags read the clock on every build. The same mapping holds the log readers, so a build
parses only the members appended since the last one; a clock that goes back, or a change of the
day's post times, reads the logs again. The ladder is formed on every build (it follows the clock)
from per-checkpoint references kept as the rows are read, so no capture history is held.

Serving: `/shadow-feed` has the headers, gzip, ETag and 304 of `/feed`. It is rebuilt at most
every `min_rebuild_s`, whether or not a log changed (buckets and the stale flag follow the clock),
and its body and ETag change only when something other than `generated_utc` and
`minutes_to_post` did, so the page's poll costs a 304 between captures; the page counts down to
the post from `post_utc`. `board-serve` loads the models once at start with `load_shadow_models`.

## Best bets

Code: `src/horsetrack/countries/japan/board/best_bets.py`, its route in `board/server.py` and its
tab and badges in `board/web/shadow.js`, ticket #714. The owner's selection rule (D19): nothing is
adopted, and nothing here places or sizes a bet.

`/best-bets?venue=<VENUE>` (token-gated like every path; 400 without one venue code) answers
`build_best_bets` of the day for that venue as of the server's clock (`feed.utc_now`), rebuilt at
most every `min_rebuild_s` per venue, gzip when asked, no ETag:
`{race_date, venue, generated_utc, race: {race_id, race_no, post_utc} | null, checkpoint_min,
frozen, measured_at, cells, board_capture_utc, note, best_bets: [...], unmatched: [...],
by_pool: [...], plans: [...]}` (`plans`: see "Plans" below, #820).

- Rows: the private leaderboard JSON (`leaderboard_build.PRIVATE_JSON` under the reports dir,
  read at the first request and again when its size or mtime changes; [] without it). Eligible:
  selection `predicted_final@T-k` at the checkpoint whose rows are read (T-11 or T-6; T-6 at the
  final checkpoint, #818), or `decision_time`; a shrunk return; n >= 100 (whatever its unit) and
  n_meetings >= 20; licensed rows included (the page is token-gated and never in the repository).
  look_ahead, card_only and unknown rows never, nor #713's v1 rows at T-10, T-5 and T-2 (in-sample;
  they stay on the leaderboard).
- The race: the venue's first race whose post time (the post-time sidecar, so a delayed post
  counts) is after now; null once the venue's last race has gone. The checkpoint (#818, owner
  decision 3a) is T-11 while more than 6 min to the post, T-6 while more than `final_min`,
  T-`final_min` from post - `final_min` on; `final_min` is decision.yaml's `primary_min` (2 today),
  read at every build, so another final checkpoint is a config change.
- The board: at T-11 and T-6, `snapshot.live_checkpoint_by_stamp` (#1103; #1141 the one
  availability rule): from the wall clock post - k on, the latest page stamped at or before
  floor(post - k) (its page clock floored to the minute) out by now, whole in every pool (a late
  response carrying an older stamp never rolls it back), the stamped minute's page from its
  first fetch on, an older page's while that one is missing (provisional, `frozen: false`);
  before post - k, and until a page stamped by then is fetched, there is no board, no best bet
  and a `note` saying why, the decision moment "... awaited". The
  payload carries the race's decision moment: `board_stamp_utc` (the stamp),
  `board_ready_utc` (that page's first fetch) and `decision_moment`, "T-6 board (stamped
  10:54) ready at 10:55:45" in Japan time; both instants null and the text "... awaited" while
  the page is not fetched, all three null at the final checkpoint. Every `plans` entry carries
  the same three keys for its own race and checkpoint, and the page shows them
  (`data-decision-moment`). At the final checkpoint, `snapshot.live_checkpoint` (#818): among the
  rows fetched by now, the latest of each price whose page clock (`source_update_utc`) is at or
  before post - `final_min`, `frozen: true`, so a capture whose page clock is after it changes
  nothing. It is projected to the final with `models.nowcast` by
  `predicted_final.project_board`, tau the minutes from the board's page clock (its oldest row's)
  to the post. No capture yet or no nowcast: no best bets, with `note` saying why.
- What was read (#818): `measured_at` is "T-11" at T-11 and "T-6" at T-6 and at the final
  checkpoint, where the T-6 rows' rules are read on the board projected with the live fit's
  logged cells. `cells` is then "logged: <n> days", n the distinct days of the live nowcast fit's
  `logged_meetings` in its manifest (`models/japan/v0/manifest-nowcast-live-<fit_id>.json` under
  the data dir, written by `nowcast_folds.fit_live`; fit_id is `models.ids["nowcast"]`); null
  without that manifest, and at T-11 and T-6.
- Matching: a row whose rule is a `predicted_final.RULES` rule of its family (#713), or of #798's
  re-run of that family (`japan-713-predicted-final-v2-<x>`, the T-11 and T-6 rows), is read with
  that rule's picker on the projected board; every other row (another family, an unknown or an
  unmeasured rule) is listed in `unmatched`, never dropped. A rule that buys nothing on the board
  is in neither list. Each ticket (pool, combination as the feed writes it) appears once, under its
  row of the highest shrunk return per 100 yen, the other rows buying it as `duplicates`
  (shrunk descending); tickets are ranked by that shrunk return (`rank` 1..n). Each carries the
  row's option_id, family_id, rule, `description` (the rule in plain English), shrunk_per_100,
  return_per_100, CI, n, n_meetings and variants_searched, `horses` (number and card name; names
  from the day's card log `<VENUE>.cards.jsonl.gz` when it has them, else null) and `highlight`:
  `strong` at a shrunk return of 100 or more, `muted` below. Model p plays no part.
- By pool (#817): `by_pool` is `[{pool, entries}]`, the same rows grouped by bet type for the
  best-bets page. `pool` is the row's leaderboard pool code, in the shadow page's order (WIN,
  PLACE, QUINELLA, QUINELLA_PLACE, FORECAST, TRIO, TIERCE, BRACKET_QUINELLA), then `"Other"` for a
  row without a pool; a pool with no entry is absent, and `[]` when there is no next race. An
  entry is one rule (one row) with every ticket it buys: option_id, family_id, rule, `description`,
  shrunk_per_100, return_per_100, CI, n, n_meetings, variants_searched, `highlight` as above,
  `tickets` (`[{pool, combination, horses}]`, as in `best_bets`) and `also` (`[{option_id,
  shrunk_per_100}]`, the rows buying the same tickets, shrunk descending). Rows buying the same
  tickets are one entry under the row of the highest shrunk return; entries are ranked by shrunk
  return (option_id on a tie) and each pool is cut at its first 15, independently of the other
  pools. `best_bets` and `unmatched` are unchanged: the race page's badges read `best_bets`.

The page: above the race, the selected venue's tab (`data-best-venue`; it follows the venue tabs,
and the page polls `best-bets?venue=<that venue>` with the other feeds) lists the next race's best
bets from `by_pool`, one section per pool (`data-best-pool`, in the payload's order, no section
for a pool without an entry), each entry (`data-best-group`) with its figures, its tickets' current
odds from /feed and Model p from /shadow-feed (`-` without one), the rule and the rows collapsed
under it, then the unmatched rows. The tab names the checkpoint (`data-best-checkpoint`,
"provisional at T-11", "provisional at T-6" or "frozen at T-<final_min>") and, when `measured_at`
is not that checkpoint, which rows it reads and the `cells` text (`data-best-measured`). A payload
without `by_pool` draws the flat list as before. Nothing is coloured by value
beyond the strong and muted highlight classes. On the race page the race's
top three best bets each carry a rank badge in their row (`data-best-rank`, `data-highlight`
`strong` or `muted`, by class, never an inline style), only for the payload of the race drawn,
and the page states the selection rule beside them (`data-best-rule`).

### Plans

Code: `board/plans_live.py` (`race_plan`), `best_bets.build_best_bets` (`plans`), the section in
`board/web/shadow.js`, ticket #820 (owner, 2026-11-29: one plan per race, ranked, on /best; cover
only when it raises the plan's return). Information only: the flat amount per ticket prices the
plan and sizes nothing; the ¥30,000 race-day cap (D19) is the bet log's, not enforced here.

- Payload: `plans` is one entry per race of the venue whose post time (the sidecar's) is after
  now, `{race_no, race_id, post_utc, checkpoint_min, plan, reason}`, exactly one of `plan` and
  `reason` not null. The races with a plan come first, by the plan row's shrunk return per 100 yen
  descending (race number on a tie), then the races without one by race number. `[]` once the
  venue's last race has gone. `checkpoint_min` is the race's own checkpoint (`checkpoint_for`:
  11, 6 or `final_min`), as for best bets.
- `plan`: `pool`, `cover_n` (int or null), `k` (float), `option_id`, `family_id`, `selection`,
  `shrunk_per_100`, `return_per_100`, `ci_lo`, `ci_hi`, `ci_level`, `n`, `n_unit`, `n_meetings`,
  `variants_searched` (the row's), `provisional` (the pointer's ensemble entry's flag),
  `tickets` (`[{pool, combination, horses}]` as in `best_bets`: combination the feed's text, horses
  `[{no, name}]` from the card log, null for Bracket quinella) and `cost_yen`.
- The board: the race's board at its checkpoint (the stamped board at T-11 and T-6, #1103, else
  `snapshot.live_checkpoint`, as for the next race's best bets; no board: no plan, with its
  reason) projected to the final with `models.nowcast`; the card's class and surface and
  JRA's brackets of the field drawn (none with 8 or fewer runners: no Bracket quinella plan).
- Candidates: the private leaderboard's rows of a `japan-plans-*` family (#816) at the
  checkpoint's selection `predicted_final@T-k` (T-11 at T-11; T-6 at T-6 and at the final
  checkpoint), kind `rule` (the placebo twins are comparators), not descriptive (the
  `/vs-upside-only` pairing rows), with a shrunk return, n >= 100 and n_meetings >= 20. The option
  id's variant `<pool>|cover<n>|k<k>@T-<k>` gives the plan's (pool, cover_n, k).
- Segment rows (#1033): a row whose segment is not `all` (a segment plan family's, e.g.
  `debut_maiden:yes` for `japan-plans-seg-debut-maiden-v1`) is a candidate only for a race whose
  `race_types.segment_labels` (the card's class and surface, the projected board) match every
  `column:value` pair, and only when the pointer's `ensemble_segments` has the entry of those
  pairs; its p is that entry's fit, the stack it was scored on. Every other race never gets it, and
  an `all` row reads the `ensemble` entry.
- The cover rule: a cover + upside variant is a candidate only when its shrunk return is strictly
  above that of the eligible upside-only row of the same segment, pool, k and checkpoint, whether
  or not that row buys on the board.
- The plan: p is `ensemble_live.ensemble_p` on the race's member inputs (`member_inputs_live` at
  the rows' checkpoint, 11 or 6) with the row's entry's fit, at q the projected board's 1/Win odds
  over its Win runners; a candidate whose p raises `MissingInput` is passed over. The
  candidates are read by shrunk return descending (option id on a tie) and the first whose
  `betting.plans.build_plan` buys something is the plan: model chances `plans.model_chances` on p
  with `models.ordering`, crowd chances `plans.crowd_chances` on the projected board, the board's
  Win runners the starters.
- The cost: the plan's tickets x `flat_stake_yen` of `countries/japan/config/betting.yaml`, read at
  every build (`bets.log.load_limits`).
- Reasons (no plan): `no board captured yet`, `no nowcast: no predicted final board`, `no plan row
  eligible at T-<k>`, `flat only (owner 2026-12-01)` (the race is a jump, checked first, #1051), `no
  ensemble in the model pointer`, `no member inputs for this race` (no
  provider, or it gave None), `no member inputs: <text>` (the provider raised a ValueError, e.g.
  before T-k), `member inputs failed: <error>` (logged), `MissingInput`'s own text when no
  candidate bought and one raised it (e.g. `no live fit for <stem> at T-<k>`), or `no eligible
  plan buys on this board at T-<k>`.
- The server passes `member_inputs_live` on the live day folder; with a `day_dir` (a replay) it
  passes none, so every race says `no member inputs for this race`. The server keeps each race's
  inputs per checkpoint until one of the venue's files in the day folder (odds log, card log, post
  times) changes; a race to read again is read by one background thread, outside the build, and
  until it lands the build gets the last inputs, or before any `no member inputs: being read`.
- The page: one element `data-best-plans` above the next race's bet-type sections, one
  `data-best-plan="<race_id>"` per entry in the payload's order, each with its tickets
  (`data-plan-ticket`, `data-plan-pool`, `data-plan-combination`), its cost (`data-plan-cost`), the
  row's figures (`data-col` shrunk, raw, ci, bets, meetings, variants) and, when the plan is
  provisional, a `data-plan-provisional` label; a race without a plan shows its reason. The rank
  badge uses the strong and muted classes only; no inline style. A payload without `plans` draws
  no plan.
- Rulings: a pure-cover variant (no upside, k none) is never a plan: a plan is upside only or
  cover + upside, and the cover rule compares against upside only. A cover + upside variant whose
  same (pool, k, checkpoint) upside-only row is absent or ineligible is not used: the cover must
  be shown to beat upside only.

## Access

Code: `src/horsetrack/countries/japan/board/server.py` (the gate, `write_access_token`) and
`src/horsetrack/countries/japan/board/tunnel.py` (`quick_tunnel`), ticket #505.

- Without `--tunnel`, `board-serve` is as above: bound to 127.0.0.1, no token, no cookie.
- Tunnel: `board-serve --tunnel` serves on 127.0.0.1 only (another `--host` is refused) and starts
  `cloudflared tunnel --url http://127.0.0.1:<port> --no-autoupdate` as a child, cloudflared found
  on PATH (`brew install cloudflared`). It reads the `https://<name>.trycloudflare.com` URL from
  cloudflared's output (never `api.` or `login.trycloudflare.com`), then waits for the first
  `Registered tunnel connection` line (the banner comes before the tunnel can serve), and drains
  the rest unread. cloudflared missing, exiting before the URL is handed over (after a registered
  connection included), or not printing both within 30 s stops board-serve with an error naming
  it. The child is terminated, and killed 5 s later if it still runs, whenever the server stops
  (Ctrl-C, SIGTERM, an error), so no tunnel outlives it; if cloudflared dies first, a warning says
  so.
- Token: a quick-tunnel URL is public, so every path needs an access token, a fresh
  `secrets.token_urlsafe(24)` per run, held in memory until the server is bound and the tunnel is
  up, then written to `$HORSETRACK_DATA_DIR/board/access-token` (mode 0600, never in the
  repository, a symlinked `board/` included). A start that fails (the port taken, cloudflared
  missing or exiting before its URL, a connection or the handoff) exits non-zero and leaves that
  file as it was, so a tunnel still serving keeps its token there. It is printed once, in the
  phone URL line `open on the phone: https://<name>.trycloudflare.com/shadow?t=<token>`; the
  request log blanks query strings and the token.
- Cookie: a request with the right `?t=` is served and gets `Set-Cookie: board_access=<token>;
  Path=/; HttpOnly; SameSite=Strict`, with `Secure` when it came over https (`X-Forwarded-Proto:
  https`), so the page's relative fetches (`feed`, `shadow-feed`, `board.js`, `shadow.js`) carry
  it. Either is compared with `hmac.compare_digest` on bytes.
- 404: a missing or wrong token gets a 404 with an empty body, the same response as an unknown
  path, and before any 503. The check holds for requests from 127.0.0.1 too, since the tunnel
  connects from there.
- Headers: every response, in both modes, carries Cache-Control no-store, X-Robots-Tag noindex
  nofollow, Referrer-Policy no-referrer, X-Content-Type-Options nosniff and X-Frame-Options DENY.
  The pages carry no data beyond the feeds above.

Race day (#124): `horsetrack japan board-serve --date 2026-11-28 --from-vm htb-vm --tunnel`, then
open the printed URL on the phone; `/shadow` without the token is a 404.
