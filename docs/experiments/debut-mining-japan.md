# Experiment report: the debut and maiden pack, mined into the form member (Japan, #827)

Ticket #827 (epic #790). A family of the card/form group on the DEBUT and MAIDEN races: what the crowd knows of a
horse that has barely run, from its family's debuts, its connections' debuts, its sale, its age, its workouts and
JV-Data's mining predictions, mined by the harness of #807 and #808 (discover on the early years, confirm
walk-forward on the later ones) into the member `debut_v1`. **Nothing is adopted** (D16, D17): the member and its
placebo are ranked leaderboard rows, no holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The runs, pedigrees, sales, workouts, mining predictions, prices and dividends
are JRA-VAN's. This report says what is run, where its outputs live and which registry family holds each result;
it gives no value, interval, survivor, sign or count of bets from them.

## Owner decisions used

- Decisions 2, 4 and 6 on epic #790: the card/form group's member; the family "debut and maiden pack"
  (decision 4); discover on the early years, confirm walk-forward on the later ones.
- D10 as amended (#804, #805): the full era with the era term `era_pre_reform`.
- D9 (`config/folds.yaml`), D7 (the meeting bootstrap), D14 (holdout days dropped from the form and the frame; the
  harness refuses any), D21.
- availability.yaml: a past run counts from 00:00 JST of the next day; a workout from the end of its training day
  (#229); a sale from 00:00 JST of the day after its last day (#914); the DM/TM predictions by the owner's rule C
  (#406, #826): the latest version created by t.

## Method

- **Debuts** (`debut_mining.prepare`): a horse's debut is its first run in the frame's `runs` block (#907) from
  1954, of any jurisdiction, never a race class: a later run is no debut and a horse that debuted in NAR has no
  JRA debut. Scratched entries and holdout days are dropped. Its A/E terms are market_form's: won and q_final
  (1/win_odds normalised over its race's priced runs); a debut without a price adds nothing.
- **Features** (`debut_mining.FEATURES`, `debut_features`), each read at t:
  - the shrunk debut A/E, (wins + 10) / (sum q_final + 10), of the earlier foals of the runner's sire, dam and dam
    sire in the race's surface and distance band (`debut_members.distance_band`), every debut before race day;
  - a first-crop sire flag (no foal of the sire, raced or not, foaled in an earlier year);
  - age in days; ln of the sale price and a sold flag (the frame's `sale` block);
  - the debut A/E of the owner's and the breeder's earlier horses and of the trainer's runners over 365 days;
  - the hill workouts after the latest earlier run and within 180 days of race day: count, best 3-furlong total,
    days since the latest;
  - JV-Data's DM time and TM score from the latest version created by t (every version, #826).
- **Private variant:** JRDB's IDM (`JRDB_FEATURES`, a `jrdb` input) is computed by `debut_features` but not mined
  here: the harness records its sources as JRA-VAN only.
- **Frame** (`debut_mining.real_frame`): one row per runner x checkpoint (T-11, T-6) of the spine's DEBUT and
  MAIDEN races from 2003-10-04, a year at a time; labels and the board_t11 / board_t6 Win prices through
  `money_flow.labels_and_boards` and `money_flow.harness_frame`. Each null feature is filled with its race's mean
  at the same checkpoint (0 when none has).
- **Pre-registration.** The frame's construction (`debut_mining.frame_spec`) is frozen on
  `japan-mining-debut-v1-frame` before any row is read; discovery freezes its own spec on
  `japan-mining-debut-v1-discovery` and `-placebo-discovery`; `confirmation_spec` is frozen on
  `japan-mining-debut-v1-confirmation` before the confirmation reads a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31) and **confirmation** (`mining.confirm`, from 2020-Q1) as
  #810 and #828: BH at q 0.10 with the within-race shuffle placebo (seed 827); per walk-forward quarter the
  survivors' fit predicting the test rows at ln_q_proj, Win ¥100 at p / q_proj >= k for k in 1.1, 1.25, 1.5 and
  2, settled at the final dividend with the meeting bootstrap, beside the placebo member.

## Hypothesis

The crowd prices debutants and maidens fully: no feature's coefficient beside the offset ln_q_final differs from
zero once the false discovery rate is held at 0.10, and the confirmed member's walk-forward Win return per ¥100 at
every k has an interval that covers the crowd's own (the null, the starting point).

## Variants tried

Every variant is a registry record (run by #1046); the values are in the private records and reports.

- Discovery: 15 features x 2 checkpoints, real and placebo (`japan-mining-debut-v1-discovery`,
  `-placebo-discovery`), a failed fit included as a failed record.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-debut-v1-confirmation`).

## Run

Run by #1046 at git `dc3ffb2` (2026-12-04) on the 16 GB Mac, on the development days only (no holdout day was
read or opened):

- A first `discover` stopped before any row was read: the frame's `sale` block had never been built. It is the
  failed record `run:discovery` in `japan-mining-debut-v1-frame`. `uv run horsetrack japan jravan sales` then
  built `processed/jravan/sales.parquet` from the export's HS records, and `uv run horsetrack japan frame build
  --block sale` built the block for 2003 to 2026.
- `uv run horsetrack japan mining debut discover` (2003 to 2019, about 31 minutes), `uv run horsetrack japan
  mining debut freeze` (1000 bootstrap replicates) and `uv run horsetrack japan mining debut confirm --last-year
  2026` (about 51 minutes, beside two other sessions' JRDB runs). All three exited 0.
- Records, sources jravan, ticket 827: 30 in `japan-mining-debut-v1-discovery` and 30 in `-placebo-discovery`
  (15 features x T-11, T-6): 26 scored and 4 failed in each. The four failed fits are `dm_time_s` and `tm_score`
  at both checkpoints, each constant on the fitted rows. Alternatives rejected foresaw this: rule C leaves a
  stored version created after t null, and the race-mean fill makes the feature constant. `-confirmation` holds
  16 records (real and placebo x T-11, T-6 x 4 k), all scored. `-frame` holds the frozen frame spec and the
  failed run above.
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-debut-v1-{discovery.json,discovery-<stamp>.md,
  confirmation-<stamp>.md}`; the members `features/japan/members/debut_v1-t{11,6}.parquet` (the real run's
  out-of-fold rows) and `debut_v1-placebo-t{11,6}.parquet`, which join through `stacking.join_members`.
- The committed summaries `docs/experiments/registry/japan/japan-mining-debut-v1-*.md` list the records with every
  value withheld.
- The JRDB variant (`jrdb_idm`) was not run.
- `ensemble stack --v2` was not re-run. Under the current join, adding `debut_v1` would shrink the stack to the
  debut and maiden races. The v3 restack (#1027) picks the member up after #1026.

## Alternatives rejected and why

- A pedigree from `horse_pedigree` only: it holds the horses that ran; the first-crop flag counts every foal, so
  the pedigree is jravan `produce` (sire, dam and dam sire from its pedigree ids, which match `horse_pedigree`'s).
- A debut as a DEBUT-class run: a horse can debut in a maiden race, and a NAR debutant is not new to racing.
- Time-windowed parent A/E: a sire's or dam's foals are few a year, so every earlier debut is read.
- The DM/TM of the frame's `mining_dm` / `mining_tm` blocks: they hold the kept version only; the ticket reads
  every version at t. The stored export's versions of past races may carry later creation stamps, in which case
  rule C leaves them null and the harness sees them as constant after the fill; that is the rule, not worked
  around.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's. The
confirmation records hold, per member and k, the walk-forward return per ¥100 with its interval and the log-loss
gain over the final price. Figures are withheld. This is a measurement, not a verdict: a weak member ranks low,
and nothing is adopted. JV-Data's DM and TM predictions are untested here: on the discovery rows no stored version is known by t under
rule C.

## Leaderboard rows

`debut_v1-t11`, `debut_v1-t6` and their placebos `debut_v1-placebo-t11`, `debut_v1-placebo-t6`, read by
`leaderboard_backfill` from `japan-mining-debut-v1-confirmation`: one Win row per run x checkpoint x k, kind
`member` for the real run and `comparator` for the placebo, by option id only (D21):
`japan-mining-debut-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0 and
checkpoint 11, 6: 16 rows. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None yet.
