# Experiment report: the sub-T-6 late panel and the late forecast of the final Win price (Japan, #1092)

Ticket #1092 (epic #1022). On 2026-12-01 the owner asked for "our new sub t-6 data" to be added to the
modeling as soon as possible. JRA-VAN's history boards are available only at stamp + lag, with nothing inside
`post_close_min`, so history gives no decision board later than about T-6. Our own logs of the public JRA odds
pages (from 2026-11-21; every pool every minute from T-20 since #801 and #803) are the only source of T-5 to T-1
boards. This study builds the late panel from those logs, fits a late forecast of the final Win price on it, and
exports both for #1073, #1068 and the live path. The forecast is a model component, not a betting option:
**nothing is adopted** (D16, D19), and no holdout is opened.

**Figures are kept private.** The forecast's prior (#1050's out-of-fold T-6 forecast), the race cards and the
results are JRA-VAN data (D21). The panel itself comes from public JRA pages, but its figures stay in the private
report as well, for consistency. This report gives the design, the run and the counts of logged days and races,
and no error, gain or sign.

## Owner decisions used

- The owner's request on #1092 (2026-12-01): add the sub-T-6 data to the modeling now, knowing that more days are
  needed.
- D14: holdout days are dropped by name before any of their files is listed, and the holdout is never opened.
- D16 and D19 (rank, not adopt), and D21 (no JRA-VAN or JRDB figure in the repository).

## Method

- **Logs.** `odds_snapshots/jra/<day>/<VENUE>.jsonl.gz`, read raw (the parquet has no page clock), only the Win,
  Place, Quinella and bracket rows. A venue that the Mac does not hold for a day is read from the VM copy,
  `vm/htb-vm/odds_snapshots/jra/<day>/`. Post times come from the `<VENUE>.races.json` sidecar beside the log
  that is read, else the stored card. Every logged development day is read; holdout days are dropped by name
  first.
- **Boards at k.** k runs over 6, 5, 4, 3, 2.5, 2 and 1.5 minutes before the post. Each pool's board at k is
  `late_window.board_at`'s: the latest capture whose rows of that pool were fetched (`fetched_utc`, else
  `snapshot_utc`) at or before post − k, pool by pool. `frame/blocks/logs.py`'s assembled late board is never
  used, because it takes rows fetched up to the post. A capture taken or clocked before post − k but fetched
  after it is not on the board at k; the tests pin this.
- **Panel row** (one per race × runner priced on the Win board at k):
  - the Win price and the page age ((post − k) less the page clock);
  - the moves since T-11 and since T-6. Each is ln q_k − ln q_ref, where q = 1/O is normalised over its own
    board's priced Win runners. A move is NaN unless the board at k carries a later page clock than the
    reference. So a capture with no update is a missing move, never a zero one, and `updated_t11`/`updated_t6`
    flag the difference;
  - the Place, Quinella and bracket boards' marginals at k, less the marginals Harville gives from the Win
    shares at k, over the same priced runners or pairs:
    - Place: m (1/low figure) normalised, with m = 3 when 8 or more runners are priced on Win and 2 with 5 to 7;
    - Quinella: each runner's share of the priced pairs;
    - bracket: each bracket's share, split to its runners by Win share. The brackets are JRA's draw of the
      drawn field;
  - each of those pools' page age;
  - the card's class group, surface and field band (#1050's `race_labels`).
- **Target.** y = ln O_final − ln O_k on the logs' final Win board. A runner without a final price keeps its row:
  it is predicted, but never trained or scored on.
- **Results.** `won` comes from the store's runners table when the store has the race. A race without results
  keeps its rows, because its y comes from our logs' final board.
- **Late forecast** (`nowcast_late`, per k):
  - The offset is the T-6 forecast carried forward, ln O_T6 + ŷ_T6 − ln O_k. Here ŷ_T6 is #1050's out-of-fold
    `hgb-d5-lr0.1` y_hat where it exists (#1091 names it #1050's best variant), else 0. The offset is the random
    walk at k for a runner with no T-6 price.
  - A ridge is fitted on top of the offset: an unpenalised intercept, and a penalty of 100 on the training rows'
    standardised move and cross-pool columns, with a missing value taken as 0.
  - The forecast is cross-fitted leaving one logged day out: a day's rows are predicted by a fit on the other
    days' rows that have a y.
- **Scores.** Per k, the RMSE of y over the rows with a y and a forecast, for three forecasts: the late
  forecast, the random walk at k (ŷ = 0) and the carried T-6 forecast (the offset). Each score is given with its
  days, races and rows.
- **Exports.** `features/japan/late_panel/late_panel.parquet` holds every panel row with y, ŷ, the offset, `won`,
  the labels and the features. Its provenance is in `manifest.json` beside it. Each build refits the forecast over
  every exported day.
- **Live.** `late_inputs_live(day_logs, race, k)` computes the same features from a day's logs, reading no row
  fetched after post − k. The tests pin it against the panel, both on the whole log and on a log cut 30 s after
  post − k.

## Hypothesis

The late boards carry information about the remaining move to the final price beyond the T-6 forecast carried
forward. The late forecast should then have a lower RMSE than both the random walk at k and the carried T-6
forecast. It would be shown wrong if, at the k a bettor can act on (T-3 to T-2: online sales close a minute
before the post), it were no better than the random walk at k on the logged days. With four days this is
descriptive, not a test.

## Variants tried

One frozen variant, `ridge-lodo`, at seven values of k, with its two comparators at each k (the random walk at k
and the carried T-6 forecast). There are no intervals: four days support no D7 bootstrap. The scores are in the
private report; the registry record holds them as withheld.

## Run

- Family `japan-late-panel-v1`, spec sha256 `c9b4657413bf3c4abc873d4a239030143e396038d1b6024621e636b03e50cedf`,
  frozen by `uv run horsetrack japan late-panel freeze` before any scored read.
- The build ran `uv run horsetrack japan late-panel build` at git `cc2e59e` and recorded run
  `9d878f7d3fefde8f05840409b50c76e2dcc18f8300b45209504a5949d174996d`.
- Days read: 2026-11-21 and 2026-11-22 (Kyoto), 2026-11-28 (Tokyo and Kyoto) from the Mac's logs, and 2026-11-30
  (Tokyo) from the VM copy. One logged day was a holdout day and was dropped by name; none of its files was
  listed or opened.
- Races: 60 races read, all with a post time. 57 of them have a Win board at some k (9, 12, 24 and 12 by day).
- Private outputs (outside the repository, through `write_report`):
  - the running report `$HORSETRACK_DATA_DIR/reports/late-panel-japan.md`, appended by every build;
  - the exports `$HORSETRACK_DATA_DIR/features/japan/late_panel/`.
- The registry summary is `docs/experiments/registry/japan/japan-late-panel-v1.md`, where the run shows as
  withheld.
- The weekly refresh is `uv run horsetrack japan late-panel build --days new` after each race weekend. It reads
  only the logged days that are not exported yet, refits over every day, and appends to the running report.

## Alternatives rejected and why

- **`frame/blocks/logs.py`'s late board.** It takes rows fetched up to the post, so a capture fetched after
  post − k would leak onto the board at k.
- **JRA-VAN's history boards.** Nothing later than about T-6 is available at decision time.
- **The Harville fits of `cross_pool_mining`.** These fit each pool's implied win shares by iteration. Here, the
  board's marginal is compared with the forward Harville marginal from the Win shares instead. That needs no
  iterative fit per race and k, and it is the same disagreement for a small ridge.
- **Race-type labels as ridge inputs.** With four days, the label cells would be fitted on a handful of races;
  the labels are exported for later use instead.
- **A live late forecast on /best.** /best does not yet show the T-11 watch or the T-6 confirm that the "final
  check at T-2" column would sit beside. `late_inputs_live` is ready for it; the column is left to a follow-up.

## What this rules out

Nothing yet. Four logged days make the scores a description of those days, not an estimate. Nothing is adopted
or rejected (D19). The forecast is refitted as days accumulate.

## Leaderboard rows

None. The late forecast is a price model, not a betting option. Its exports are inputs for #1073 (confirm at
T-3/T-2) and #1068.

## Follow-ups filed

None by this run. Proposed: the "final check at T-2" column on /best, from `late_inputs_live` and a live fit of
the late forecast, once the T-11 watch and the T-6 confirm are on the page.
