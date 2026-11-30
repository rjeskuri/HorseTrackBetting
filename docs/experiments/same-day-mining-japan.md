# Experiment report: same-day crowd state, mined into the same-day member (Japan, #824)

Ticket #824 (epic #790). The family of the same-day context group: what the race day's results so far say
about the next race, mined by the harness of #807 and #808 (discover on the early years, confirm walk-forward on
the later ones) into the member `same_day_v1`. **Nothing is adopted** (D16, D17): the member and its placebo are
ranked leaderboard rows, no holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The results, prices, boards and dividends are JRA-VAN's. This report says what
was run, where its outputs live and which registry family holds each result; it gives no value, interval,
survivor, sign or count of bets from them.

## Owner decisions used

- Decisions 2 and 4 on epic #790 (2026-11-29): the same-day context input group; the family "same-day crowd
  state"; discover on the early years, confirm walk-forward on the later ones.
- The results rule of `config/availability.yaml` (the owner's answers on #80 and #96): a race's results are known
  from its post + 30 min; a logged result publication time governs where one exists.
- D10 as amended (#804, #805): full era with the era term `era_pre_reform`; D9 (`config/folds.yaml`, scored from
  2020-Q1), D7 (the meeting bootstrap), D14 (holdout days dropped by the readers, refused by the harness), D21.

## Method

- **As of t** (`same_day_mining.same_day_features`, `day_features`): at t = post - k min (k = 11, 6), a race of
  the day is read when its logged `result_published_utc`, else its post_utc + 30 min, is at or before t; the
  target race and every row of a race not readable at t are never read. A readable race needs a winner and a
  priced favourite (win_fav_rank 1, else the lowest final Win price). On a day with no readable race every
  feature is null (no zeros invented). The jravan races carry no logged result time, so every race of the real
  run is read from its post + 30 min.
- **Features** (q = (1/O) / sum(1/O) over a race's priced runners, O the final Win price):
  - over every JRA venue of the day: the favourites' wins, win rate and wins over the sum of their q
    (`fav_wins_today`, `fav_win_rate_today`, `fav_ae_today`); ln((fav wins + 1) / (sum q_fav + 1)) x ln q_t, q_t
    the runner's chance on the T-k Win board (`fav_ae_x_ln_q`); the crowd's response, the T-k favourite's q_t less
    the mean q of today's readable favourites, 0 for the other runners (`fav_q_shift`); the runner's jockey's wins,
    rides and (wins + 1) / (sum q + 1) today (`jockey_wins_today`, `jockey_rides_today`, `jockey_ae_today`);
  - at the target's venue and surface: the readable finishers' score (nf - pos) / (nf - 1) - 0.5 (#138's
    track-bias score) at the runner's draw third (#129's thirds) or at its expected running style, summed over
    (count + 5) (`draw_bias_today`, `style_bias_today`); the market's calibration error by style, (wins + 1) /
    (sum q + 1) of the readable starters of the runner's style (`style_ae_today`). A readable runner's style is
    its first-corner position's (`handicap.factors._style_code`); the target runner's expected style is the most
    frequent of its latest 5 runs within 730 days (ties to the more forward style).
- **Frame** (`same_day_mining.real_frame`, a year at a time): the card, labels and T-11 / T-6 Win boards from the
  master frame (`load_frame`: spine, card, y_price, y_result, board_t11, board_t6); the results from the jravan
  runners and races (`read_store_table`, source jravan, full era); the harness columns through
  `money_flow.harness_frame` (ln_q_final from the final Win prices; ln_q_proj, the T-k board projected by the
  race's fold nowcast, `nowcast_folds.load_folds("full-era")`, null where no fold fit exists).
- **Pre-registration.** The frame's construction (`same_day_mining.frame_spec`) was frozen on
  `japan-mining-same-day-v1-frame` before any row was read; discovery froze its own spec on
  `japan-mining-same-day-v1-discovery` and `-placebo-discovery`; `confirmation_spec` was frozen on
  `japan-mining-same-day-v1-confirmation` before the confirmation read a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31): each feature x checkpoint's conditional logit beside the
  offset ln_q_final, its meeting-clustered p, Benjamini-Hochberg at q 0.10, and the within-race shuffle placebo
  (seed 824).
- **Confirmation** (`mining.confirm`, from 2020-Q1): per walk-forward quarter, the survivors' fit on the fold's
  training rows predicting its test rows at ln_q_proj; Win ¥100 on every horse with p / q_proj >= k for k in 1.1,
  1.25, 1.5 and 2, settled at the final dividend with the meeting bootstrap, beside the log-loss gain over the
  final price; the placebo member beside the real one.

## Hypothesis

The crowd prices the day's results so far fully: no feature's coefficient beside the offset ln_q_final differs
from zero once the false discovery rate is held at 0.10, and the confirmed member's walk-forward Win return per
¥100 at every k has an interval that covers the crowd's own (the null, the starting point). A survivor whose
confirmed return or log-loss gain beats the placebo member's out of sample would show a same-day state the crowd
underprices.

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- Discovery: 11 features x 2 checkpoints, real and placebo (`japan-mining-same-day-v1-discovery`,
  `-placebo-discovery`), a failed fit included as a failed record. The three favourite-record features are
  constant within a race, so the within-race conditional logit cannot identify them alone: the harness records
  them as failed fits (`mining._fit_one` refuses a feature constant within every race, added by this ticket), and
  their interaction `fav_ae_x_ln_q` and the runner-level `fav_q_shift` carry the hypothesis.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-same-day-v1-confirmation`), a
  member that cannot predict being failed records at every k.

## Run

- Commands, on the development days only (no holdout day was read or opened), 2026-11-30 on the 16 GB Mac:
  `uv run horsetrack japan mining same-day discover` (about 13 minutes), `... same-day freeze`, and
  `... same-day confirm --last-year 2026` (about 22 minutes; 1000 bootstrap replicates).
- Discovery ran twice. The first run (git `f0a3901`) fitted the three race-level favourite features as if
  they were identified: the conditional logit returned degenerate fits that passed the screen, identically in
  the placebo, since a within-race shuffle leaves a race-constant column unchanged. The harness then gained the
  within-race check (git `f523628`) and discovery was re-run; the confirmation spec was frozen on the second
  run's discovery only. The first run's records stay in the registry (nothing is deleted) and are superseded.
- Records, sources jravan, ticket 824: 44 in `japan-mining-same-day-v1-discovery` and 44 in
  `-placebo-discovery` (11 features x T-11, T-6, twice: 22 scored at `f0a3901`; 16 scored and the 6
  race-level fits failed at `f523628`), 16 in `-confirmation` (real and placebo x T-11, T-6 x 4 k, all scored,
  `f523628`); `japan-mining-same-day-v1-frame` holds the frozen frame spec and no record.
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-same-day-v1-{discovery.json,discovery-<stamp>.md,
  confirmation-<stamp>.md,experiment.md}`; the members
  `features/japan/members/same_day_v1-{t11,t6,placebo-t11,placebo-t6}.parquet`.
- The committed summaries `docs/experiments/registry/japan/japan-mining-same-day-v1-*.md` list the records
  with every value withheld.

## Alternatives rejected and why

- **#224's fitted track-bias prior** (`handicap/track_bias.py`): its per-cell prior needs a history fit before
  every fold; the within-day score shrunk toward no bias measures the same thing without a fit that could see the
  test quarter.
- **JMA rain:** the weather availability rule exists (`config/jma.yaml`, #925), but rain is a venue-level value,
  constant within a race, so the conditional logit cannot fit it; a going or weather family with runner
  interactions takes it.
- **"Today" as the venue for the favourites and jockeys:** the crowd and most jockeys' days span the JRA day; the
  draw, style and calibration-by-style features, which are track properties, stay at the venue and surface.
- **The results' running style for the target runner:** it is a result; the expected style comes from its earlier
  runs only.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's; the
confirmation records hold, per member and k, the walk-forward return per ¥100 with its one-sided meeting-bootstrap
interval and the log-loss gain over the final price; figures withheld. This is a measurement, not a verdict: a
weak member ranks low, and nothing is adopted.

Limits, stated so the member is not over-read:

- The real run reads every result from its post + 30 min (no logged publication times in the jravan races), a
  conservative rule: on race day results publish sooner, so live features could read a race more.
- Live use needs the earlier races' results on race day; this ticket wires nothing live, and without them the
  member shows its status, not a figure.

## Leaderboard rows

`leaderboard_backfill` reads `japan-mining-same-day-v1-confirmation`: one Win row per run x checkpoint x k, kind
`member` for the real run and `comparator` for the placebo, selection `predicted_final@T-11` or `@T-6`. They are
built on JRA-VAN and listed here by option id only, unranked here (D21):
`japan-mining-same-day-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0 and
checkpoint 11, 6: 16 rows (8 member, 8 comparator). The public `docs/leaderboard/japan.md` is not regenerated by
this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: the live inputs of `same_day_v1` on race day (earlier races' results);
a going and weather family with rain x running style.
