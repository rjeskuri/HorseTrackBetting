# The timed late policy

Code: `src/horsetrack/countries/japan/betting/timed_policy.py` (#1153); its frozen values in
`src/horsetrack/countries/japan/config/timed_policy.yaml`. The policy re-scores each race on every
playable Win board and commits the revision at D. **Replay and shadow only** (owner, 2026-12-05):
nothing here logs in to 即PAT, reads a credential, arms a day, writes the owner's bet log or is
called by `bets/pat.py`.

## Three clocks and D

#1141's protocol: a board's **stamp**, the **decision time**, and **C**, 即PAT's close for the race.

- **C** = post - `placer_close_s` (betting.yaml, 60 s, read through `pat.load_placer_limits`), or a
  close injected per race (`close_utc`, `TimedSession(closes=...)`). #1158's placer checks C
  against the purchase list's 締切時刻 and refuses a bet when they disagree; the timed slip's
  confirm check is `pat._mismatch` alone (race, pool, horse, stake and total), so that check
  applies once committed revisions are connected to the placer (Deferred).
- **D** = C - M, the decision cutoff. M is `margin_s` in `config/timed_policy.yaml` (20 s), never
  below `margin_floor_s` (15 s); `TimedConfig` refuses a margin under its floor or a floor of 0.
  Every value there carries the file's `version`, and every revision and registry record names it.
- **Exactly at D (inclusive, #1141):** a board out exactly at D counts; one out after D is never
  read, whenever its request started.
- **Live availability:** a live board is out when the session receives it from the logger: its
  `available_utc`, as the loop and the simulated slip use it and as the event log records it, is
  the later of its `response_utc` and the clock at the hand-over. A board whose response lands
  before D but which is handed over after D (parse or hand-off latency) decides nothing, live or in
  the replay, so the replay of a forward day's event log equals the live run (review of #1165).
  History boards keep their scenario's simulated availability.

## Boards, the flag and the money path

- Every Win observation goes through #1141's one availability rule,
  `board.availability.board_available` (lag 0, the stamp cutoff the decision time). When the board
  it picks is new, the board extends the race's money path.
- **Playable** boards are those stamped at or after post - 6 min; earlier boards feed the money
  path only. There is no fixed T-11 watch (owner, 2026-12-05; #1045's watch-and-confirm stays a
  comparator).
- On each new playable board the injected forecast (`Forecast`: a callable with a `name`) scores
  every priced runner and returns `(p, q_final)`. A runner is **flagged** when p x the projected
  final dividend clears 1 + `edge_margin`, i.e. **p / q̂_final ≥ (1 + edge_margin) / payout_rate**
  ((1 + 0.05) / 0.8 = 1.3125). The revision's ticket is the flagged runner of the highest ratio (a
  tie: the lower number); none flagged is an abstention.
- **Money velocity and acceleration** (forecast inputs, `ForecastInput.features`): runner i's Win
  money is the pool total x (1/odds_i) / Σ_j 1/odds_j (`money_yen`); its velocity is the change in
  money between the board picked and the one picked before it, per second of stamp
  (`money_velocity`), and its acceleration the velocity's change on the same gap
  (`money_acceleration`). None where either board lacks the runner or the pool total.
- At D the board is picked once more and scored with its age at D: that revision is **committed**
  (`skip` `no_board` without a playable board out by D, `abstain` without a flag).

## Records and the event log

`BoardObservation` (one board as observed: stamp, prices, statuses, pool total, request, response
and availability times, the scenario in a history replay; `board_id` stable across polls),
`BoardSelection`, `DecisionRevision` (board, age, odds, p, q_final, features, flags, ticket,
committed, skip, forecast name, config version), `PlacementIntent` and `DayResult`.

The session appends every record to the day's event log,
`$HORSETRACK_DATA_DIR/timed_policy/japan/<YYYY-MM-DD>.jsonl` (`event_log_path`; the policy's own,
never the owner's bet log), one JSON line per record, `kind` one of `session`, `observation`,
`selection`, `revision`, `fill`, `intent` and `settle`. Intents are written durable (fsync); a torn
line is skipped with a warning on reading.

## The slip actor, intents and skips

Without a driver the session is a shadow and the slip is simulated (`_SimSlip`). With a driver
handed over logged in (a fake in the tests), one serialised actor works one slip:

- it pre-fills the provisional ticket to a checked confirm screen; a screen that is not the bet is
  cancelled and that (race, horse) not filled again;
- a changed ticket is re-filled only when now + `fill_budget_s` ≤ D;
- an abstention or a scratch of the slip's horse clears the slip at once;
- at D it submits only a slip whose confirm screen showed the committed ticket, PREPARED then
  SUBMITTING written durable before the click; the click is never retried.

Intent states (#1146's): `prepared`, `submitting`, `confirmed` (投票内容照会 shows exactly one
entry under the receipt), `rejected` (即PAT refused, or the cutoff passed before the click),
`unknown`. A race whose latest intent under the policy is anything but `rejected` blocks a further
submit of it; open intents (`submitting`, `unknown`) are reconciled against 投票内容照会 before the
day runs.

Skip codes, why a committed race has no submitted (or simulated accepted) ticket: `no_board`,
`abstain`, `no_time` (the slip does not hold the committed ticket), `unchecked` (its confirm screen
did not show it), `blocked`, `late` (the actor reached the race after D), `rejected`, and in a
history replay `no_result` (no final Win dividend) and `cap` (past a passed day cap).

## Replays

- **Event-log replay** (`replay_event_log`): a logged day's observations in their logged
  availability order through the same session code, the slip simulated, the forecast re-scoring
  every board (no logged decision read back), nothing written.
- **History replay** (`replay_history`): history boards under whole-board arrival scenarios
  (`Scenario`: a name, kind `nominal` or `adverse`, a version, every board out `lag_s` after its
  stamp). Each race keeps its fold under every scenario (`ForecastInput.fold`, the fold's
  `test_start`), and boards are never mixed across scenarios. The committed, simulated-accepted
  tickets settle at the final Win dividend x stake / 100, **uncapped** unless `cap_yen` is passed
  (#1162).
- **Registry rows** (`record_history_replay`): one record per scenario in a frozen family, variant
  `<policy>@timed:<scenario>`, read by the leaderboard as `<family>/<policy>@timed:<scenario>`
  (selection `decision_time`, n in bets): the return per ¥100 with one-sided 95% bounds from its
  meeting-clustered SE, the races, bets, stake, return and skips by code, the forecast's name and
  the config.

## Deferred

- Production activation: connecting committed revisions to the placer waits until a rule passes
  the evidence gate (#1160, #1148).
- #1163: the carried #1091 v2 T-6 forecast adapter, the arrival scenarios, the frozen family and
  the history replay as `@timed` registry rows.
- #1164: the logger feed, the `timed-policy shadow` CLI and forward-day event-log parity.
- #1135's pooled forecast replaces #1091's carried v2 T-6 forecast by a follow-up run; until then
  every revision and record names the carried forecast.

## Rulings

- Ruling: r_base belongs to the injected forecast. The carried #1091 v2 T-6 adapter freezes its stack base at T-6 and names it (and its export's provenance) in the forecast's `name`. The loop records that name in every revision and registry record.
- Ruling: outline item 5. nowcast_t6_v2's live path moves onto board_available in #1147, so nowcast_t6_v2.py's live reader is not touched here. ensemble_live's exact-stamp gate stays as is and is labelled display-only: the timed policy reads boards only through board_available.
- Ruling: one ticket per race, the top flagged runner. Every flagged runner is recorded in `flags`.
- Ruling: fill_budget_s 10 s is an assumption until #1146's timing lines measure a real 即PAT fill.
- Ruling: M = 20 s with a 15 s floor (#1146's placer_margin_s); no live timing exists yet.
- Ruling: one slip goes to the open race with the earliest D; it moves to another race only when now + fill_budget_s ≤ that race's D.
- Ruling: the session commits a race after every observation out by its D and before any observation out after it, ties ordered by (D, race_id), so the live run and the replay match.
