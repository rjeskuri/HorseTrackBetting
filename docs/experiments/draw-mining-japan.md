# Experiment report: draw and weight interactions with the board's late moves, mined into the draw member (Japan, #830)

Ticket #830 (epic #790). A family of the card group, the owner's decision 4 ("draw/weights interactions", the lowest
priority of the families): does the crowd correct a draw bias, a weight burden, a sire line's going or a field size
early or late? Each of those four is crossed with the board's late move (the horse's Win share from T-30 to the
checkpoint), and the family is mined by the harness of #807 and #808 (discover on the early years, confirm
walk-forward on the later ones) into the member `draw_v1`. **Nothing is adopted** (D16, D17): the member and its
placebo are ranked leaderboard rows, no holdout is opened, and no stake follows from them.

**Every figure is withheld (D21).** The prices, the capture panel, the draws, weights and results are JRA-VAN's.
This report says what was run, where its outputs live and which registry family holds each result; it gives no
value, interval, survivor, sign or count of bets from them.

## Owner decisions used

- Decisions 2, 4 and 6 on epic #790 (2026-11-29): the card group's member; the family "draw/weights interactions"
  (decision 4); discover on the early years, confirm walk-forward on the later ones.
- D10 as amended (#804, #805): the full era with the era term `era_pre_reform`.
- D9 (`config/folds.yaml`), D7 (the meeting bootstrap), D14 (holdout days dropped from the bias history and the
  frame; the harness refuses any), D21.
- availability.yaml: the card from 00:00 JST of the race day, the same-day going and the horse weights from
  post - 60 min, the captures from `snapshot_utc` plus the board lag (#792, #899); a result counts from the day
  after its race (the history rule of the form families).

## Method

- **Features** (`draw_mining.FEATURES`, `draw_features`): per runner of the field (the card's runners neither
  declared scratched nor scratched on the board now) at the checkpoint k in {11, 6} minutes before post, from the
  captures readable then only:
  - `late_move`: ln(s_now / s_base) with s the Win share (1/O normalised over the field) on the latest readable
    capture and on the latest capture at or before post - 30 min; null without a base, when the base is the now
    capture, or where a price is missing;
  - the draw bias of the race's venue, surface, distance and rail setting, the weight carried against the field's
    mean, the sire line's bias on the day's going and the field size, each alone and multiplied by the late move.
- **Biases** (`draw_mining.History`): per cell, the sum of (won - q_final) over every earlier run of the cell on
  earlier race days, divided by (runs + 20), q_final the race's normalised 1/final Win odds. A positive bias is a
  cell the final price under-rates. The draw cell is (venue, surface, distance_m, rail setting, draw), a null rail
  setting (most dirt courses) its own value; the sire cell is (sire line, going). The sire line is the pedigree
  block's sire lineage where it names one (a handful of large lines), else the sire itself. Scratched entries and
  holdout days are never a run.
- **Frame** (`draw_mining.real_frame`): one row per runner x checkpoint (T-11, T-6) of the master frame's spine
  from 2003-10-04, a year at a time: the card, the capture panel, the labels and the board_t11 / board_t6 Win
  prices through `money_flow.labels_and_boards` and `money_flow.harness_frame` (ln_q_proj from the full-era fold
  nowcasts). Each null feature is filled with its race's mean over the runners that have one (0 when none has), as
  the layoff family.
- **Pre-registration.** The frame's construction (`draw_mining.frame_spec`) is frozen on
  `japan-mining-draw-v1-frame` before any row is read; discovery freezes its own spec on
  `japan-mining-draw-v1-discovery` and `-placebo-discovery`; `confirmation_spec` is frozen on
  `japan-mining-draw-v1-confirmation` before the confirmation reads a row.
- **Discovery** (`mining.discover`, rows to 2019-12-31) and **confirmation** (`mining.confirm`, from 2020-Q1) as
  #810, #811 and #828: BH at q 0.10 with the within-race shuffle placebo (seed 830); per walk-forward quarter the
  survivors' fit predicting the test rows at ln_q_proj, Win ¥100 at p / q_proj >= k for k in 1.1, 1.25, 1.5 and 2,
  settled at the final dividend with the meeting bootstrap, beside the placebo member.

## Hypothesis

The crowd corrects draw, weight, going-by-sire and field-size effects fully, and does so by T-11: no feature's
coefficient beside the offset ln_q_final differs from zero once the false discovery rate is held at 0.10, and the
confirmed member's walk-forward Win return per ¥100 at every k has an interval that covers the crowd's own (the
null, the starting point). The crosses ask the sharper question: whether the correction is early or late, that is
whether a draw or weight effect shows only in the horses the late money has not yet moved.

## Variants tried

Every variant is a registry record; the values are in the private records and reports.

- Discovery: 9 features x 2 checkpoints, real and placebo (`japan-mining-draw-v1-discovery`,
  `-placebo-discovery`), a failed fit included as a failed record.
- Confirmation: real and placebo x T-11 and T-6 x 4 values of k (`japan-mining-draw-v1-confirmation`), a member that
  cannot predict being failed records at every k.

## Run

- Step 0: `uv run horsetrack japan frame build --year <y> --block pedigree` for 2003 to 2026 (the `pedigree` block
  was not yet built under the data directory; about 25 seconds a year).
- Commands, at git `d86b351` (2026-11-30), on the development days only (holdout days dropped from the history and
  the frame, none read or opened), on the 16 GB Mac: `uv run horsetrack japan mining draw discover` (2003 to 2019,
  about 25 minutes), `uv run horsetrack japan mining draw freeze` (1000 bootstrap replicates) and `uv run
  horsetrack japan mining draw confirm --last-year 2026` (about 19 minutes).
- Records, sources jravan, ticket 830: 18 in `japan-mining-draw-v1-discovery` and 18 in `-placebo-discovery`
  (9 features x T-11, T-6), 16 in `-confirmation` (real and placebo x T-11, T-6 x 4 k), all scored;
  `japan-mining-draw-v1-frame` holds the frozen frame spec and no record (it would hold one failed record per run
  that fails outside the harness).
- Private outputs (through `write_report` with the source jravan, or under the data directory):
  `$HORSETRACK_DATA_DIR/reports/mining/japan-mining-draw-v1-{discovery.json,discovery-<stamp>.md,
  confirmation-<stamp>.md}`; the members `features/japan/members/draw_v1-t{11,6}.parquet` (the real run's
  out-of-fold rows) and `draw_v1-placebo-t{11,6}.parquet`.
- The committed summaries `docs/experiments/registry/japan/japan-mining-draw-v1-*.md` list the records with every
  value withheld.

## Alternatives rejected and why

- **A draw bias from finishing position (a mean finish score):** it is not measured against the price that pays;
  the shrunk excess of wins over the final price's q is, and it is the quantity D17's ranking is about.
- **A draw bias by draw alone, or by venue and surface without distance and rail:** a draw's advantage changes with
  the distance (the run to the first turn) and with the rail setting (the course's inside fence moved); the cell
  keeps both, at the cost of thinner cells, which the prior of 20 pseudo-runs shrinks to no bias.
- **Today's going from the day's results (the same-day family's input):** the sire line's going bias uses the
  card_going value known from post - 60 min; the day's own results are #824's.
- **The draw table fitted once on the discovery years:** a table from the whole discovery span would read results
  after most of its rows; the lookup is walk-forward, each race reading only earlier race days.
- **Dropping races with a null feature:** the harness leaves out a race where any runner lacks a feature; the
  race-mean fill keeps the races whose captures lack a T-30 board.

## What this rules out

The discovery records hold which (feature, checkpoint) pairs the BH screen keeps beside the placebo's; the
confirmation records hold, per member and k, the walk-forward return per ¥100 with its interval and the log-loss
gain over the final price; figures withheld. This is a measurement, not a verdict: a weak member ranks low, and
nothing is adopted.

Limits, stated so the member is not over-read:

- The late move needs a capture at or before post - 30 min; a race without one has its move (and the four crosses)
  filled with the race mean, so those crosses carry nothing there.
- The sire line is the lineage where the lineages table names one (a few large sire lines), else the sire alone: a
  mixed level, thin cells shrunk by the prior.
- The bias tables are cumulative over all earlier years, so an early row reads little history and a late one a lot;
  the same feature has a different noise level across the span.
- The draw, weight and field size are known from the card at T-11 and T-6 alike; only `late_move` and the
  scratchings differ between the checkpoints.

## Leaderboard rows

`leaderboard_backfill` reads `japan-mining-draw-v1-confirmation`: one Win row per run x checkpoint x k, kind
`member` for the real run and `comparator` for the placebo, by option id only here (D21):
`japan-mining-draw-v1-confirmation/<run>@T-<k>|k<k>` for run in real, placebo, k in 1.1, 1.25, 1.5, 2.0 and
checkpoint 11, 6: 16 rows. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None yet. Candidates for the orchestrator: stacking `draw_v1` with `layoff_v1`, `same_day_v1` and `board_flow_v1`
(#812's ensemble); a variant with the sire line at its own level (the sire itself or its sire's lineage through the
pedigree's second generation) if the sire-going cells prove too thin.
