# Experiment report: market-relative jockey and trainer form, mined into the form member (Japan, #811)

Ticket #811 (epic #790). The first family of the card/form group: each runner's jockey, trainer and
jockey x trainer form measured against the crowd, as the shrunk ratio of actual to expected wins at the final
price, mined by the harness of #807 and #808 (discover on the early years, confirm walk-forward on the later ones)
into the member `form_ae_v1`. **Nothing is adopted** (D16, D17): the member and its placebo are ranked
leaderboard rows, no holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The runs, prices and dividends are JRA-VAN's. This report says what was run,
where its outputs live and which registry family holds each result; it gives no value, interval, survivor, sign or
count of bets from them.

## Owner decisions used

- Decisions 2, 4 and 6 on epic #790 (2026-11-29): the card/form group's member; market-relative jockey and trainer
  form is one of the first two families; discover on the early years, confirm walk-forward on the later ones.
- D10 as amended (#804, #805): the runs are read over the full era with the era term `era_pre_reform`; the
  harness adds era_pre_reform x ln_q_final to every fit with pre-2014 rows.
- D9 (`config/folds.yaml`: quarterly, expanding, one-week embargo; scored from 2020-Q1), D7 (the meeting
  bootstrap), D14 (holdout days are dropped by the store reader and by day-file name, and the harness refuses any),
  D21.
- The ticket's context: affiliation comes from the runs, never from the jockey and trainer masters' current values.

## Method

- **Runs** (`market_form.load_runs`): every starter (a runner with final Win odds) of the jravan `runners` joined
  to its `races` row from 1986, through `models.v0.store.read_store_table(..., source="jravan", full_era=True)`.
  q_final is 1/win_odds normalised over the race's starters; won is finish_pos 1.
- **A/E** (`market_form.ae_table`): per subject (jockey, trainer, or the pair), (wins + prior) / (sum of q_final +
  prior) over its development runs with race_date in [day - window, day): a race day's results count from the
  next day. Prior 10 expected wins on both sides; a subject without a run in the window has 1.0.
- **Features** (`market_form.FEATURES`, as of the race day, the card at 00:00 JST): the jockey, trainer and pair A/E
  over 30, 90 and 365 days; whether the jockey changed since the horse's last development run, and the 365-day
  A/E of today's jockey less that of the last run's; the first run for a trainer the horse never ran for; the
  weight carried less the race's most common weight (a tie to the heavier); the trainer's 365-day A/E with runners
  off a layoff of 60 days or more, and with debut runners.
- **Frame** (`market_form_run.build_frame`): one row per starter x checkpoint (T-11, T-6) from 1987-01-01 to the
  last development day. From 2020-01-01, ln_q_proj is the race's T-k Win board in the day file
  (`predicted_final_inputs.race_inputs` under the measured lag file, #791/#792), projected to the final by the
  race's own fold nowcast (`nowcast_folds.load_folds("full-era")`, #794) through `predicted_final.project_board`,
  normalised over the race's starters; win_dividend is the store's WIN dividend. A race with a starter off the
  projected board, no fold fit or an unpaid winner keeps no ln_q_proj and is never predicted. Earlier rows only
  train.
- **Pre-registration.** The frame's construction (`market_form_run.frame_spec`) was frozen on
  `japan-mining-market-form-v1-frame` before any row was read; discovery froze its own spec on
  `japan-mining-market-form-v1-discovery` and `-placebo-discovery`; `confirmation_spec` was frozen on
  `japan-mining-market-form-v1-confirmation` before the confirmation read a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31): each feature x checkpoint's conditional logit beside the
  offset ln_q_final, its meeting-clustered p, Benjamini-Hochberg at q 0.10, and the within-race shuffle placebo
  (seed 811).
- **Confirmation** (`mining.confirm`, from 2020-Q1): per walk-forward quarter, the survivors' fit on the fold's
  training rows predicting its test rows at ln_q_proj; Win ¥100 on every horse with p / q_proj >= k for k in 1.1,
  1.25, 1.5 and 2, settled at the final dividend with the meeting bootstrap, beside the log-loss gain over the
  final price; the placebo member beside the real one.

## Hypothesis

The crowd prices jockey and trainer form fully: no feature's coefficient beside the offset ln_q_final differs
from zero once the false discovery rate is held at 0.10, and the confirmed member's walk-forward Win return per
¥100 at every k has an interval that covers the crowd's own (the null, the starting point). A survivor whose
confirmed return or log-loss gain beats the placebo member's out of sample would show form the crowd underprices.

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- Discovery: 15 features x 2 checkpoints, real and placebo (`japan-mining-market-form-v1-discovery`,
  `-placebo-discovery`), a failed fit included as a failed record.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-market-form-v1-confirmation`), a
  member that cannot predict being failed records at every k.

## Run

- Command: `uv run horsetrack japan market-form run` (defaults: last race day today, 1000 bootstrap replicates)
  at git `b6d0ccc` (2026-11-30), on the development days only (no holdout day was read or opened); about 15
  minutes on the 16 GB Mac.
- Records, sources jravan, ticket 811: 30 in `japan-mining-market-form-v1-discovery` and 30 in
  `-placebo-discovery` (15 features x T-11, T-6), 16 in `-confirmation` (real and placebo x T-11, T-6 x 4 k), all
  scored; `japan-mining-market-form-v1-frame` holds the frozen frame spec and no record (it would hold one failed
  record per run that fails outside the harness).
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/japan-mining-market-form-v1-{frame,discovery-<stamp>,confirmation-<stamp>}.md`;
  the cached frame `features/japan/market_form/frame-<key>.parquet`; the members
  `features/japan/members/japan-mining-market-form-v1-{real,placebo}-t{11,6}.parquet` and the alias
  `features/japan/members/form_ae_v1.parquet` (the real run's rows, members `form_ae_v1-t11`, `form_ae_v1-t6`).
- The committed summaries `docs/experiments/registry/japan/japan-mining-market-form-v1-*.md` list the records
  with every value withheld.

## Alternatives rejected and why

- **The jockey and trainer masters' affiliation:** their current values look ahead (the ticket's context); each
  run's own jockey and trainer are used.
- **Raw win rates:** a strike rate rewards riding favourites; A/E against q_final measures form against the crowd.
- **No shrinkage:** a jockey with two rides and one win would have an extreme ratio; the prior pulls small samples
  to 1.0.
- **Counting the race day's earlier results:** results count from the next day, so no feature depends on the
  order of the day's races or their publication time.
- **ln_q_proj from the T-k board as is:** the board is not the final price the bet is paid at; the fold's
  nowcast projects it to the final as #798 does, never with a fit that saw the test quarter.
- **Projected boards before 2020:** the confirmation predicts only the scored quarters; earlier rows only train
  on ln_q_final, so their boards are not read.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's; the
confirmation records hold, per member and k, the walk-forward return per ¥100 with its one-sided meeting-bootstrap
interval and the log-loss gain over the final price; figures withheld. This is a measurement, not a verdict: a
weak member ranks low, and nothing is adopted.

Limits, stated so the member is not over-read:

- The form features are known at 00:00 JST, so a row is the same at T-11 and T-6; the checkpoints differ only in
  the board the confirmation predicts at.
- The card is the day's starters: a runner scratched on the day is not on it, and the weight standard is taken over
  the starters.
- A horse's first run in the jravan runners counts as its debut, so a horse from NAR or before 1986 has a
  "debut" there; the frame starts in 1987 so every row has a full year of runs behind it.

## Leaderboard rows

`leaderboard_backfill` reads `japan-mining-market-form-v1-confirmation`: one Win row per run x checkpoint x k,
kind `member` for the real run and `comparator` for the placebo, selection `predicted_final@T-11` or `@T-6`.
They are built on JRA-VAN and listed here by option id only, unranked here (D21):
`japan-mining-market-form-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0
and checkpoint 11, 6: 16 rows (8 member, 8 comparator) in the private `reports/leaderboard-japan.md` after
`uv run horsetrack japan leaderboard`. The discovery records reach the leaderboard through the core as rows of
kind `other`. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: #812 stacking `form_ae_v1` with the board member (#810); the class and
surface splits of `ae_table` as features of a v2 family.
