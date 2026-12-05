# Experiment report: the stack's members trained from 2003 with the era term (Japan, #1143)

Ticket #1143 (epic #1136). The owner, 2026-12-04: "yes we want more data if it works." Today's members of the
stack are scored out of fold only from 2020-Q1, their training starting 2014-06-07 with D9's 22-quarter warm-up.
D9 as amended 2026-12-04 (#1142) lets a member's training start at the first JRA-VAN board, 2003-10-04, with the
takeout reform as an era term (D10), run as a counted variant against today's 2014 start and used for the stack
only where it measures at least as well; the stack itself needs 8 quarters of member predictions
(`warmups.stack_min_train`). Nothing is adopted (D16) and no holdout is opened.

**Every figure is withheld (D21).** The members, their nowcasts and the comparisons are built on JRA-VAN prices.
This report says what was run, how, where its outputs live and which registry family holds each result; it gives
no value, interval, count or sign from them. The figures are in the private reports under
`$HORSETRACK_DATA_DIR/reports/member-backfill/` and the private registry.

## Owner decisions used

- D9 as amended 2026-12-04 (#1142): (a) the stack's warm-up of 8 quarters of member predictions; (c) members'
  training may start 2003-10-04 with the era term, a counted variant against the 2014 start, used for the stack
  only where it measures at least as well. Members keep `min_train` 22.
- D10 as amended (the price era from 2014-06-07), D14 (holdout days never read), D21.
- The owner's comment on #1143 (2026-12-05): compare the longer-history members with the current ones on common
  recent folds, so the gain from more history is separable from the gain of more scored quarters.
- The same note: #1045's T-11 watch-and-confirm is a comparator only (the owner starts at the playable boards T-6,
  T-3, T-2); JRDB and debut join the stack in #1160, not here.

## Method

- **Nowcasts from 2009-Q3** (`models.v0.nowcast_folds`, variant `full-era-2003`, family
  `japan-v0-nowcast-folds-2003-v1`, frozen before any day is read). A member trained from 2003 predicts at the
  T-k board projected to the final by its own fold's nowcast. #794's `full-era` fits score from 2020-Q1 only, so the
  same fits are made on every walk-forward fold of the JRA-VAN day files from the first (2003-10-04): a fold with a
  training day on or after 2014-06-07 is full-era's fit (the same days and era offset, so the same fit from
  2020-Q1); a fold trained on pre-2014 days alone fits their moves as they are (no post-reform move to identify an
  era term against). Written to `models/japan/v0/folds/full-era-2003/`; `reform` and `full-era` are untouched.
- **The harness** (`research/member_backfill.py`). A mining family's harness frame (built by the family's own
  `real_frame`, the market-form frame from its `market_form_run` pieces, a year at a time, ln_q_proj from the
  2003 nowcasts) is scored walk-forward from a training start: every row before the start is dropped, the folds
  are `walk_forward`'s under `config/folds.yaml` (quarters, expanding, `min_train` 22, the one-week embargo) on the
  race days from the start, so the first scored quarter is 2009-Q3 from 2003-10-04 and 2020-Q1 from 2014-06-07.
  - Each fold reruns the family's discovery screen (the conditional logit of each standardised candidate beside the
    offset ln_q_final, the era term when a fitted row is pre-reform, meeting-clustered p, Benjamini-Hochberg at the
    family's q over every feature x checkpoint) on its own training starters only. The family's 2003-2019
    discovery is not reused: it saw the 2009-2019 test quarters.
  - The fit is the mining confirmation's: u = ln_q_final + beta . x on the fold's survivors plus
    era_pre_reform x ln_q_final when a fitted row is pre-reform, at the family's ridge; the test rows are predicted
    at ln_q_proj, the era term scaling the price of a pre-reform test row only.
  - A race whose runner lacks a used feature or ln_q_proj is left out of the fit or the prediction, never filled;
    every scored race not predicted is listed with the column it lacks (private report). A fold where no feature
    survives predicts nothing at that checkpoint.
  - The placebo is the fold's survivors shuffled within race (the family's seed), the same fit.
  - Members are new files, `<stem>-from<YYYYMMDD>-t<k>` and `<stem>-from<YYYYMMDD>-placebo-t<k>`, with
    `member_train_start` beside the stack's provenance columns; today's `<stem>-t<k>` files are never written.
  - Each run freezes its spec (naming the start) on `<family>-from<YYYYMMDD>-confirmation` and appends one record
    per run x checkpoint x k: the confirmation's Win ¥100 bets at p / exp(ln_q_proj) >= k under the ¥30,000 day
    cap, the meeting bootstrap, the log-loss gain over the final price as a diagnostic.
- **Today's start on the same harness.** Each family is run from 2003-10-04 and from 2014-06-07 on the same frame,
  so the comparison holds the harness fixed and varies only the training start.
- **The comparison** (`compare_overlap`, family `japan-member-backfill-overlap-v1`, frozen before any scored
  read). The two real members at each checkpoint on exactly the races both predict: the mean per-race winner log
  loss (p renormalised over the starters, a dead heat's co-winners at 1/k each). The 2003 start is used for the
  stack when its mean is at most the 2014 start's, ties included (D9(c)). Per the owner's comment, the same is
  reported per common fold (the quarters from 2020-Q1 where both predict, on the same races), with the mean
  per-race gain and its standard error, so the gain from more history is read apart from the extra quarters
  scored. Today's member file (`<stem>-t<k>`, on the family's 2003-2019 discovery) is compared the same way beside
  it, reported only.
- **The stack's warm-up** (`stack_windows`): per stack fold, the quarters of member predictions from the quarter of
  the first one to the fold's test start, eligible at 8 or more. With members from 2009-Q3 the first eligible stack
  fold is 2011-Q3 (D9's own example: members from 2020-Q1, the stack from 2022-Q1).

## Hypothesis

A member trained from 2003 with the era term predicts the winner on the common recent folds (2020-Q1 on) at least
as well as the same family trained from 2014-06-07: the longer window adds training races, and the era term
absorbs the pre-reform favourite-longshot bend. The null (the starting point) is no difference on the common
folds: the gain's interval covers zero in every fold. A gain below zero would show the pre-reform years hurting the
member even with the era term.

## Variants tried

Status at this commit: the nowcasts are run; the family runs, the stack and the rule are queued behind #1148's
reruns (one heavy fit at a time on the development Mac) and are added to this report as they run.

- **Nowcasts, `full-era-2003`** (family `japan-v0-nowcast-folds-2003-v1`, 70 records, one per quarter from 2009-Q3
  to 2026-Q4, every fold fitted; the D8 diagnostics per fold against the random walk are in the private records).
  The 2020-Q1-on folds train on the same days with the same WIN and PLACE era offsets as #794's `full-era` fits,
  and their WIN cells are the same; the fit ids differ only because these fits also carry #795's Quinella and
  bracket-quinella cells (the current code's pools). The day statistics were rebuilt under the current cache key
  (about 75 minutes on the Mac).
- **Members from 2003-10-04 and from 2014-06-07, per family** (queued): market form (`form_ae_v1`), money flow
  (`board_flow_v1`), cross-pool (`board_crosspool_v1`), absorption (`board_absorption_v1`), draw (`draw_v1`, the
  v2 run), layoff (`layoff_v1`) and same day (`same_day_v1`). Each run is the family
  `<family>-from20031004-confirmation` or `<family>-from20140607-confirmation`; each comparison a record of
  `japan-member-backfill-overlap-v1`. JRDB and debut join the stack in #1160.
- **The stack from about 2011 and the rule's comparator rescore with both nulls** (queued, after the families).

## Alternatives rejected and why

- Reusing each family's 2003-2019 discovery for the 2009-2019 folds: it saw those test quarters (look-ahead).
- Counting the stack's warm-up from the frame's first day or in D9's old 5 seasons: the amended D9 counts quarters
  of member predictions; v1 and v2 keep their frozen 5-season rule.
- Filling a missing source with zero or the crowd's price: a missing source stays missing (D9(c)'s "where it
  measures": a filled race would measure the fill).
- Comparing over every race each member predicts: the 2003 start's extra quarters would mix the gain from more
  history with the gain of more scored quarters (the owner's comment); the comparison pairs the same races.

## What this rules out

Nothing yet: the comparisons are queued. The nowcasts are a model component, not a betting option, and rank
nowhere on the leaderboard.

## Leaderboard rows

None yet. Each family run adds its rows as `<family>-from<YYYYMMDD>-confirmation/<run>@T-<k>|k<k>` (read by
`leaderboard_backfill` as mining rows: the real member, and its placebo as a comparator), by option id only (D21).

## Follow-ups filed

None yet; the split of the remaining work is proposed to the coordinator on #1143.
