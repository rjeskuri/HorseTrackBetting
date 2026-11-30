# Experiment report: day-of announcement absorption and race-day scratch times, mined into a board member (Japan, #829)

Ticket #829 (epic #790). A family of the board group: how the Win board absorbs what is announced on the race day
(a late scratch, the body weight, a going change, a field that drops from eight runners to seven), read from the
capture panel as a bettor could see it at T-11 and T-6, mined by the harness of #807 and #808 (discover on the
early years, confirm walk-forward on the later ones) into the member `board_absorption_v1`. **Nothing is adopted**
(D16, D17): the member and its placebo are ranked leaderboard rows, no holdout is opened, and no stake follows
from them.

**Every figure is withheld (D21).** The boards, scratches, goings, prices and dividends are JRA-VAN's. This report
says what was run, where its outputs live and which registry family holds each result; it gives no value,
interval, survivor, sign or count from them.

## Owner decisions used

- Decision 4 on epic #790 (2026-11-29): the family "day-of announcement absorption"; decisions 2 and 6: the board
  group's member, discovered on the early years and confirmed walk-forward on the later ones.
- 2026-12-01 on #829: hold the run for #1020 (the capture panel marking JRA-VAN's scratches), then discover,
  freeze, confirm and export with every feature; v1 was not frozen before the panel was rebuilt.
- D10 as amended (#804, #805): the full era with the era term `era_pre_reform`.
- D9 (`config/folds.yaml`), D7 (the meeting bootstrap), D14 (no holdout day read; the harness refuses any), D21.
- The accepted leak of the card views (`results_derived` in `config/availability.yaml`; docs/specs/as-of.md)
  stays as it is: the scratch-time table is offered to later readers as a measured alternative and nothing here
  changes the views.

## Method

- **Scratch times** (`absorption_mining.scratch_times`): on the master frame's capture panel (`load_captures`,
  #899, rebuilt after #1020 so that JRA-VAN's `****` and `----` status marks set `scratched`), a runner's
  race-day scratch is dated at the first capture of its race on which its Win price is null and the panel marks
  it scratched, after a capture on which it was priced. A runner already null and scratched on its race's first
  capture (scratched before every board held) is undated. Each year's table is written privately to
  `$HORSETRACK_DATA_DIR/features/japan/scratch_times/<year>.parquet`.
- **Features** (`absorption_mining.FEATURES`, `absorption_features`), as known at T-k (captures with
  min_to_post >= k, scratches dated at or before post - k), per runner not scratched on the latest readable
  capture:
  - `late_scratch`: the race has a known scratch dated after post - 60 min;
  - `win_scratch_absorbed`: the share of the latest late scratch's Win money this runner took (the change in its
    Win share from the capture before the scratch to the scratch's capture, over the scratched horses' share
    before);
  - `win_weight_move`: ln Win odds at the latest capture at or before post - 50 min minus at the latest at or
    before post - 70 min, around the body-weight announcement;
  - `field_8_to_7`: the field was eight or more on the race's first capture and is seven or fewer now (Place pays
    two places instead of three);
  - `going_change`: the race's going known by post - k (the frame's `card_going`, gated at post - 60 min) differs
    from that of the meeting's earliest race on the same surface known by then.
- **Frame** (`absorption_mining.real_frame`): one row per runner x checkpoint (T-11, T-6) of the master frame's
  spine from 2003-10-04, a year at a time; labels and the board_t11 / board_t6 Win prices through
  `money_flow.labels_and_boards` and `money_flow.harness_frame` (ln_q_proj from the full-era fold nowcasts). A
  null feature stays null: the harness leaves that race out of that feature's fit.
- **Pre-registration.** The frame's construction (`absorption_mining.frame_spec`) is frozen on
  `japan-mining-absorption-v1-frame` before any row is read; discovery freezes its own spec on
  `japan-mining-absorption-v1-discovery` and `-placebo-discovery`; `confirmation_spec` is frozen on
  `japan-mining-absorption-v1-confirmation` before the confirmation reads a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31) and **confirmation** (`mining.confirm`, from 2020-Q1) as
  #810, #811 and #828: BH at q 0.10 with the within-race shuffle placebo (seed 829); per walk-forward quarter the
  survivors' fit predicting the test rows at ln_q_proj, Win ¥100 at p / q_proj >= k for k in 1.1, 1.25, 1.5 and
  2, settled at the final dividend with the meeting bootstrap, beside the placebo member.

## Hypothesis

The crowd absorbs the day's announcements fully by T-11: no feature's coefficient beside the offset ln_q_final
differs from zero once the false discovery rate is held at 0.10, and the confirmed member's walk-forward Win
return per ¥100 at every k has an interval that covers the crowd's own (the null, the starting point).

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- Discovery: 5 features x 2 checkpoints, real and placebo (`japan-mining-absorption-v1-discovery`,
  `-placebo-discovery`). The three race-level flags (`late_scratch`, `field_8_to_7`, `going_change`) are failed
  records at both checkpoints in both families, by design (see the limits below); `win_scratch_absorbed` and
  `win_weight_move` are scored records.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-absorption-v1-confirmation`), on
  the discovery's survivors as frozen in the confirmation spec.

## Run

- Step 0: after #1020 (#1037), the capture panel was rebuilt a year at a time, 2003 to 2026, with `uv run
  horsetrack japan frame build --block captures --year <y>` (about 75 seconds a year), so that JRA-VAN's scratch
  marks set `scratched`. Before the rebuild no JRA-VAN scratch was dated; after it, scratches are dated in every
  year (counts in the private run log).
- Commands, at git `20a4a31` (2026-12-01), on the development days only (no holdout day was read or opened), on
  the 16 GB Mac: `uv run horsetrack japan mining absorption discover` (2003 to 2019, about 10 minutes), `uv run
  horsetrack japan mining absorption freeze` (1000 bootstrap replicates) and `uv run horsetrack japan mining
  absorption confirm --last-year 2026` (about 14 minutes).
- Records, sources jravan, ticket 829: 10 in `japan-mining-absorption-v1-discovery` and 10 in
  `-placebo-discovery` (5 features x T-11, T-6; 4 scored, 6 failed in each), 16 in `-confirmation` (real and
  placebo x T-11, T-6 x 4 k), all scored; `japan-mining-absorption-v1-frame` holds the frozen frame spec and no
  record (it would hold one failed record per run that fails outside the harness).
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-absorption-v1-{discovery.json,discovery-<stamp>.md,
  confirmation-<stamp>.md}`; the scratch times `features/japan/scratch_times/<year>.parquet` for 2003 to 2026; the
  members `features/japan/members/board_absorption_v1-t{11,6}.parquet` (the real run's out-of-fold rows) and
  `board_absorption_v1-placebo-t{11,6}.parquet`.
- The committed summaries `docs/experiments/registry/japan/japan-mining-absorption-v1-*.md` list the records with
  every value withheld.

## Alternatives rejected and why

- **Freezing v1 before #1020** (the owner's option b on 2026-11-30): the panel then marked only our own logs'
  `SCR`, so no JRA-VAN scratch was dated and three of the five features were constant or empty; the owner chose
  to hold the run.
- **The card views' scratches:** they carry the owner's accepted leak (a scratch known from the results); the
  family reads only the boards a bettor saw.
- **Filling a null feature** (as #828 fills by the race mean): `win_scratch_absorbed` is null exactly where a race
  has no known late scratch, and a fill would make it a race-level flag of that; a null leaves the race out of
  that fit instead.
- **A Place-pool fit of `field_8_to_7`:** the harness fits the Win conditional logit only; the Place rule's effect
  on Place prices needs a Place-pool family.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's; the
confirmation records hold, per member and k, the walk-forward return per ¥100 with its interval and the log-loss
gain over the final price; figures withheld. This is a measurement, not a verdict: a weak member ranks low, and
nothing is adopted.

Limits, stated so the member is not over-read:

- **Race-level flags fail by design.** `late_scratch`, `field_8_to_7` and `going_change` take one value for every
  runner of a race, so they cancel in the Win conditional logit's within-race likelihood; `mining._fit_one`
  refuses such a feature (#824), and their discovery fits are failed records, kept. Only `win_scratch_absorbed`
  and `win_weight_move` can survive discovery. The flags are measured here and left to a family that conditions
  on them (an interaction with a runner-level term, or a race-level pool model).
- **"Late" means after the morning board.** The frame's panel holds an eve capture, one morning capture and the
  window captures from post - 60 min, and nothing between the morning capture and post - 60 min. A scratch made
  in that gap is dated on the window's first capture, so it counts as late; a scratch dated "after post - 60" is
  one announced after the morning board.
- **The weight move's base is the morning board.** With no capture between the morning and post - 60 min, the
  T-70 end of `win_weight_move` is the morning capture, so the move covers the whole morning, not only the
  weight announcement.
- **Undated scratches.** A runner scratched before the race's first capture is undated; the family sees only
  scratches between two boards.

## Leaderboard rows

`leaderboard_backfill` reads `japan-mining-absorption-v1-confirmation`: one Win row per run x checkpoint x k,
kind `member` for the real run and `comparator` for the placebo, by option id only here (D21):
`japan-mining-absorption-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0 and
checkpoint 11, 6: 16 rows. The public
`docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: a family that conditions on the race-level flags (an interaction of
`field_8_to_7` with the runner's Place price, or a Place-pool fit); the board checkpoint blocks
(`frame/blocks/board.py`) still mark a scratch only on `SCR`, as the capture panel did before #1020; stacking
`board_absorption_v1` with the other board members (#812's ensemble).
