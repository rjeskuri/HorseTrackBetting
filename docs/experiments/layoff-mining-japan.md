# Experiment report: layoff and fitness with the full form, mined into the form member (Japan, #828)

Ticket #828 (epic #790). A family of the card/form group: how long a horse has been off, how many runs it has had
since coming back, its body weight against its own median and its trainer's record with horses off a layoff, read
from the full form (JRA, NAR and overseas runs), mined by the harness of #807 and #808 (discover on the early
years, confirm walk-forward on the later ones) into the member `layoff_v1`. **Nothing is adopted** (D16, D17): the
member and its placebo are ranked leaderboard rows, no holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The runs, weights, workouts, prices and dividends are JRA-VAN's. This report
says what was run, where its outputs live and which registry family holds each result; it gives no value,
interval, survivor, sign or count of bets from them.

## Owner decisions used

- Decisions 2, 4 and 6 on epic #790 (2026-11-29): the card/form group's member; the family "layoff/fitness"
  (decision 4); discover on the early years, confirm walk-forward on the later ones.
- D10 as amended (#804, #805): the full era with the era term `era_pre_reform`.
- D9 (`config/folds.yaml`), D7 (the meeting bootstrap), D14 (holdout days dropped from the form, the workouts and
  the frame; the harness refuses any), D20 (the form tables feed form only), D21.
- availability.yaml: a past run counts from 00:00 JST of the next day (`horse_runs`); the race-day body weight
  from post - 60 min (`runners`); a workout from the end of its training day (#229).
- The external review's caveat in the ticket: absent form is not a debut.

## Method

- **Form** (`layoff_mining.load_form`): the master frame's `runs` block (#907) from 1986, JRA, NAR and overseas
  runs alike; scratched entries and holdout days dropped. The jravan `horse_runs` table (#403) was built as the
  ticket's step 2; the runs block holds the same runs and, unlike `horse_runs`, the JRA Win odds before
  2014-06-07, which the trainer's A/E needs over the full era.
- **Features** (`layoff_mining.FEATURES`, `layoff_features`): days since the latest earlier run of any
  jurisdiction; runs since the latest gap of 60 days or more (0 when today is the first run back); `no_run_found`
  (no earlier run in the form; no feature says debut, and the two above stay null for such a horse); the race-day
  body weight less the median of the horse's earlier weighted runs (NAR and overseas weights included); the
  JRA-VAN hill (坂路) workouts after the last run's day and before the race day; the trainer's 365-day A/E with
  runners off a 60-day layoff (`market_form.features_at`, prior 10), the layoff read from the full form.
- **Private variant:** JRDB's rest reason and days and runs since stabled (`JRDB_FEATURES`, a `jrdb` input) are
  computed by `layoff_features` but not mined here: the harness records its sources as JRA-VAN only.
- **Frame** (`layoff_mining.real_frame`): one row per runner x checkpoint (T-11, T-6) of the master frame's spine
  from 2003-10-04, a year at a time; labels and the board_t11 / board_t6 Win prices through
  `money_flow.labels_and_boards` and `money_flow.harness_frame` (ln_q_proj from the full-era fold nowcasts).
  Each null feature is filled with its race's mean over the runners that have one (0 when none has), so a race
  with a horse without form keeps its whole field; `no_run_found` carries the unknown.
- **Pre-registration.** The frame's construction (`layoff_mining.frame_spec`) is frozen on
  `japan-mining-layoff-v1-frame` before any row is read; discovery freezes its own spec on
  `japan-mining-layoff-v1-discovery` and `-placebo-discovery`; `confirmation_spec` is frozen on
  `japan-mining-layoff-v1-confirmation` before the confirmation reads a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31) and **confirmation** (`mining.confirm`, from 2020-Q1) as
  #810 and #811: BH at q 0.10 with the within-race shuffle placebo (seed 828); per walk-forward quarter the
  survivors' fit predicting the test rows at ln_q_proj, Win ¥100 at p / q_proj >= k for k in 1.1, 1.25, 1.5 and
  2, settled at the final dividend with the meeting bootstrap, beside the placebo member.

## Hypothesis

The crowd prices layoffs and fitness fully: no feature's coefficient beside the offset ln_q_final differs from
zero once the false discovery rate is held at 0.10, and the confirmed member's walk-forward Win return per ¥100 at
every k has an interval that covers the crowd's own (the null, the starting point).

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- Discovery: 6 features x 2 checkpoints, real and placebo (`japan-mining-layoff-v1-discovery`,
  `-placebo-discovery`), a failed fit included as a failed record.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-layoff-v1-confirmation`), a member
  that cannot predict being failed records at every k.

## Run

- Step 2: `uv run horsetrack japan jravan horse-runs` built `processed/jravan/horse_runs.parquet` (absent
  before; about 4 minutes).
- Commands, at git `09bfeb7` (2026-11-30), on the development days only (no holdout day was read or opened), on
  the 16 GB Mac: `uv run horsetrack japan mining layoff discover` (2003 to 2019, about 11 minutes), `uv run
  horsetrack japan mining layoff freeze` (1000 bootstrap replicates) and `uv run horsetrack japan mining layoff
  confirm --last-year 2026` (about 15 minutes).
- Records, sources jravan, ticket 828: 12 in `japan-mining-layoff-v1-discovery` and 12 in `-placebo-discovery`
  (6 features x T-11, T-6), 16 in `-confirmation` (real and placebo x T-11, T-6 x 4 k), all scored;
  `japan-mining-layoff-v1-frame` holds the frozen frame spec and no record (it would hold one failed record per
  run that fails outside the harness).
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-layoff-v1-{discovery.json,discovery-<stamp>.md,
  confirmation-<stamp>.md}`; the members `features/japan/members/layoff_v1-t{11,6}.parquet` (the real run's
  out-of-fold rows) and `layoff_v1-placebo-t{11,6}.parquet`.
- The committed summaries `docs/experiments/registry/japan/japan-mining-layoff-v1-*.md` list the records with every
  value withheld.

## Alternatives rejected and why

- **JRA runs only:** a horse back from a NAR or overseas run looks rested when it is not; the ticket's first
  definition of done is that layoffs count runs outside JRA.
- **Calling a horse without form a debutant:** absent form is unknown (a foreign or NAR horse whose runs the
  tables lack); `no_run_found` says only that.
- **Dropping races with a horse without form:** the harness leaves out a race where any runner lacks a feature,
  which would drop most maiden races; the race-mean fill keeps them, the flag carries the unknown.
- **Wood workouts:** JRA-VAN's wood records start in 2021, inside the confirmation years; hill only keeps one
  series over the whole frame.
- **The JRDB rest columns in this family:** the harness records JRA-VAN as the only source; a JRDB family needs
  its records to name JRDB first.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's; the
confirmation records hold, per member and k, the walk-forward return per ¥100 with its interval and the log-loss
gain over the final price; figures withheld. This is a measurement, not a verdict: a weak member ranks low, and
nothing is adopted.

Limits, stated so the member is not over-read:

- The body weight is announced at post - 60 min, so every feature is the same at T-11 and T-6; the checkpoints
  differ only in the board the confirmation predicts at.
- Hill workouts start in 2003: a row whose last run precedes the table's first workout has a filled value.
- The form starts in 1986: an older horse's earliest runs are not read.

## Leaderboard rows

`leaderboard_backfill` reads `japan-mining-layoff-v1-confirmation`: one Win row per run x checkpoint x k, kind
`member` for the real run and `comparator` for the placebo, by option id only here (D21):
`japan-mining-layoff-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0 and
checkpoint 11, 6: 16 rows. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: a JRDB variant family once the harness records the sources a frame is
built on; stacking `layoff_v1` with `form_ae_v1` and `board_flow_v1` (#812's ensemble).
