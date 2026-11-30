# Experiment report: form's weight within T-2 odds bands and favourite ranks, net of group controls (Japan, #474)

Ticket #474 (epic #73), a follow-up from #218's experiment report (`docs/experiments/form-bands-japan.md`) and the
paired review of PR #473. **Nothing is adopted** (adoption is by rank, owner 2026-11-27), and the holdout is not
opened. **Every figure is withheld (D21).** The odds bands and the favourite ranks are read from the JRA-VAN
time-series Win board at T-2, a licensed source, so every gain, bound, coefficient, count, rate and sign of this
study, and the outcome of its family test, is derived from JRA-VAN data. This report says what was
pre-registered, what ran, where the full report lives and which registry records hold it.

- **Family:** `japan-form-bands-net-t2-win`, spec sha256 `032de09147ccb333ed3e126af8d6c05ebf1a6a8e0a423d03b27278588a4bfdd7`. Pre-registered by Claude under the owner's
  2026-11-27 reframe (D15 to D19) and frozen in the registry before the run read any row.
- **Run of record:** git `1bac997`, run ids `a690c701a052c028` (CB), `fc68d0d49a66c0e6` (FB), `93e105c8e986a176` (ZB), `72f887bb4ee6faac` (CR), `2aec4d534d08813f` (FR), `4c9175986bc3891e` (ZR). Private report: `reports/form-bands-net-japan-032de09147cc-20261130T012655633448Z.md`, with its figures
  as JSON beside it (same stem, `.json`).
- **Variants searched: 6**, in one family. #218's 36 variants in three families are a separate count.
- **Registry summary.** Every record carries the sources `jra` and `jravan`, so
  `docs/experiments/registry/japan/japan-form-bands-net-t2-win.md` shows each record's identity (E id,
  variant) only: its status and values are withheld, by the registry's design (a failed licensed check tells
  its result).
- **Code:** `countries/japan/studies/form_bands_net.py`, tested in
  `tests/countries/japan/test_form_bands_net.py`. It reuses `studies/form_bands.py` (rows, groups, folds,
  scoring, bootstrap, the family-test view) and leaves its frozen builders unchanged. To reproduce, run
  `uv run python -m horsetrack.countries.japan.studies.form_bands_net`. It freezes the family before any row is
  read, reads one day of the time series at a time (WIN rows only) and the store column-scoped, and prints only
  identifiers (family, spec hash, run ids, report path, failed variants), never a figure.
- **Data builds:** `jra_handicap` = `features/jra/handicap@51777b77c4c5c478`, `jra_races` = `processed/jra/races.parquet@9cce511831074b64`, `jra_runners` = `processed/jra/runners.parquet@6f3cec95347e0132`, `jravan_odds_timeseries` = `processed/jravan/odds_timeseries@6f5ac71d1926c803`, `v0_oof` = `models/japan/v0/win_calibration_oof-aac501f927b0.parquet@e61c7078ac0a6e46`.

## Why this family

#218's meld, P(i wins) ∝ exp(a ln p_cal + Σ_g b_g 1[i in g] ln h), could not tell a group's coefficient on form
from a group-specific reshaping of v0's favourite-longshot curve:

- b_g multiplies ln h masked to group g, so when ln h varies little within a group, b_g also acts as a group
  intercept (the paired review of PR #473, high);
- every #218 variant refits v0's market weight a, so its gain over v0 also credits that refit.

This family holds both fixed. Each group gets its own intercept c_g and its own slope a_g on ln p_cal (the
control), and the form term is added on top; the form term's gain is measured against the control, not against v0.

## Owner decisions used

| Decision | What it fixes here | Where it was signed |
| --- | --- | --- |
| Reframe | Claude pre-registers and runs the family without a sign-off; every variant is a member row, ranked, with its CI and the variants-searched count; results are private; adoption is by rank. | owner, 2026-11-27 (D15 to D19, epic #447) |
| #218's design | The T-2 board, the five odds bands and four rank groups, the rows (v3's eligibility), the scoring, the meeting bootstrap (2000 resamples, seed 218) and SPA / StepM at 5% family-wise. | #218, owner comments of 2026-11-25 and 2026-11-27 |
| D2 | T-2 is the primary decision time (`config/decision.yaml`). | `docs/problem-statement.md` §1, #14 |
| D6, D7, D9 | Winner log loss per race; meetings resampled, 95% one-sided; quarter folds, expanding, a 1-week embargo. | §3 and §4, #14; the #69 and #70 answers |
| D14 | Development days only; the A2 holdout from 2026-11-28 is never read; the data end on 2026-11-15. | §5, #14; the #71 answer |
| D21 | No figure derived from JRA-VAN (or JRDB) appears in the repository. No JRDB input is read. | §8, #14; owner, 2026-11-26 |

## Data and method

- **Rows.** #218 v3's rows exactly (`form_bands.read_rows`, described by `form_bands.data_description_v3`): the
  store's races on the development days 2020-01-01 to 2026-11-15, v0's out-of-fold `p_cal` (first-place dead
  heats priced by v0's refitted fold fits, each refit checked against the file), #129's out-of-fold
  `handicap_score` as `h`, the T-2 Win odds, and every race left out counted once by reason. Scoring then drops
  and counts any race with a starter off the T-2 board and any race without a winner. The counts are in the
  private report.
- **Groups.** As #218: odds bands [1, 3), [3, 7), [7, 15), [15, 50), [50, ∞), left-closed; favourite ranks 1,
  2-3, 4-6, 7+ on the T-2 board (a tie shares the better rank; a runner scratched after T-2 still ranks).
- **The design.** Within each race, P(i wins) = softmax of u, fitted by unpenalised conditional-logit maximum
  likelihood (`models.condlogit`):
  - control: u_i = Σ_g 1[i in g] (c_g + a_g ln p_cal_i);
  - F: the control plus Σ_g 1[i in g] b_g ln h_i;
  - Z: the control plus Σ_g 1[i in g] b_g (ln h_i − the mean of ln h over i's race and group), the mean over
    the race's starters in the group, a lone runner centred to 0.

  Every runner is in exactly one group, so only differences of the c_g are identified; the first group's c is 0.
- **Walk-forward.** As #218: fold k is fitted on the starters of the folds before k up to fold k's `train_end`
  and scores fold k's races; 2020-Q1 only trains.
- **Scores.** Per race, ll_v0 − ll_variant for every variant, and ll_control − ll_variant for each F/Z variant on
  the races both score, in nats per race. Per variant: the mean, D7's one-sided 95% lower bound and the
  two-sided 95% interval from the paired meeting bootstrap (2000 resamples, seed 218). Per group: c, a and b by
  fold (median and range), and the group's runners and races.
- **Family test.** Hansen's SPA and Romano-Wolf StepM at 5% family-wise over the scored F/Z variants, each
  against its own control: a rule's per-race loss is ll_variant − ll_control against a zero benchmark, so the
  test's loss differential is the gain over the control. The controls CB and CR are the frozen spec's
  references, not rules. Per-meeting sums in date order, 2000 replicates, seed 218, block size 1.
- **Failures.** A variant whose group holds no runner, whose fit has no finite maximum (a fold whose training
  rows give a group no winner, so c_g has no finite value) or, for F/Z, whose control did not score is a failed
  record, never dropped.

## Hypothesis

Stated in the pre-registration before the run. #218 asked whether #129's negative weight on form holds within
T-2 odds bands and favourite ranks, but each of its gains was the gain of the registered meld over v0, with a
group intercept and a market refit built in. **Question:** net of a group intercept and a group slope on
ln p_cal, does a group coefficient on ln h (F), or on ln h centred within race and group (Z), lower the winner
log loss below the control's? The null, the starting point, is b_g = 0 in every group and no gain over the
control. The result that would show the hypothesis wrong is a one-sided 95% lower bound of the gain over the
control at or below 0 for every F/Z variant, with SPA and StepM finding no rule superior to its control.

The Z form uses only the form differences within a race's group, so a gain of Z over its control cannot come
from a group-level shift; an F gain that Z does not share would point to the group-level part of ln h.

## Variants tried

All six were registered before the run and the run records all six, whatever they show. Every variant is scored
on the same development races and folds (D9 walk-forward, 2020-Q2 to 2026-Q4, 2020-Q1 training only). Each
variant's gain over v0, and each F/Z variant's gain over its control, with its one-sided bound and two-sided 95%
interval, is withheld (D21) and is in the private report, as is each record's status.

| Variant | Design | Measured against | Run id |
| --- | --- | --- | --- |
| CB | control: c_g + a_g ln p_cal per group, five T-2 odds bands | v0 | `a690c701a052c028` |
| FB | CB plus b_g ln h per group, five T-2 odds bands | CB (and v0) | `fc68d0d49a66c0e6` |
| ZB | CB plus b_g (ln h centred within race and group) per group, five T-2 odds bands | CB (and v0) | `93e105c8e986a176` |
| CR | control: c_g + a_g ln p_cal per group, four favourite-rank groups | v0 | `72f887bb4ee6faac` |
| FR | CR plus b_g ln h per group, four favourite-rank groups | CR (and v0) | `2aec4d534d08813f` |
| ZR | CR plus b_g (ln h centred within race and group) per group, four favourite-rank groups | CR (and v0) | `4c9175986bc3891e` |

## Alternatives rejected and why

- **Gains against v0 only, as #218:** they credit the group intercepts and the market refit to the form term,
  the confound this family exists to remove. The gain over v0 is still recorded for every variant, so the
  controls themselves are ranked too.
- **One market slope a with group intercepts only:** it would leave a group-specific reshaping of v0's
  favourite-longshot curve to be absorbed by b_g. The ticket names group slopes on ln p_cal.
- **Both group sets in one model (bands and ranks together):** the two sets overlap heavily on the T-2 board
  and #218 reads them one at a time; a joint model would be a different question.
- **A ridge penalty to keep c_g finite when a fold's group has no winner:** a penalty is a new choice the
  pre-registration does not make; such a fold makes the variant a failed record instead.
- **Our own logged T-2 boards:** too few development days so far; #475 runs #218's design on them as they accrue.

## What this rules out

The figures are withheld (D21); what the result excludes depends on its intervals and on the family test, all
derived from the JRA-VAN board, and the private report gives it variant by variant. Limits that hold whatever
the figures are:

- Each F/Z gain over its control holds the group intercepts and the group slopes on ln p_cal fixed in the sense
  that both models fit them; the control's own gain over v0 is the group-level reshaping of v0, and is not a
  form result.
- It covers the races #218 v3 keeps once the counted drops are made.
- It is a development-day result from one run, searched over six variants in one family; no holdout claim, and
  no adoption by itself.

## Leaderboard rows

Six member rows (`kind` member, pool WIN), each a withheld row (licensed source) shown by option id only, with no
rank or figure. Their measure is a log-loss gain, not a return per ¥100, so each is listed unmeasured on the
leaderboard:

- `japan-form-bands-net-t2-win/CB` (family `japan-form-bands-net-t2-win`)
- `japan-form-bands-net-t2-win/CR` (family `japan-form-bands-net-t2-win`)
- `japan-form-bands-net-t2-win/FB` (family `japan-form-bands-net-t2-win`)
- `japan-form-bands-net-t2-win/FR` (family `japan-form-bands-net-t2-win`)
- `japan-form-bands-net-t2-win/ZB` (family `japan-form-bands-net-t2-win`)
- `japan-form-bands-net-t2-win/ZR` (family `japan-form-bands-net-t2-win`)

`horsetrack japan leaderboard --public` lists these six among the withheld rows; as for #218, this PR does not
rebuild `docs/leaderboard/japan.md` (a rebuild would also carry every other family's newer runs), so they appear
there on its next rebuild.

## Follow-ups filed

None filed by this run. #475, filed from #218, re-runs #218's family on our own logged T-2 boards; the same re-run of this family's six variants on those boards, whose results could be public, is the natural next step and is proposed to the owner rather than filed here. Any holdout read waits on the owner's opening.
