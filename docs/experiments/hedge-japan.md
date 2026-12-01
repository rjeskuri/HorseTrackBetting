# Experiment report: the same-race hedge, E15's Place cover plus an upside (Japan, #1029)

Ticket #1029 (epic #1022). The owner's request of 2026-11-30: "...combine it with other bet types and using this
as the hedge for safety." E15, Place on the Win ranks 2 and 3 behind a favourite at or under 1.5 (#83's step 2;
#713 and #798's rule `e15:PLACE:ranks2-3:fav-le1.5`), is the cover; the upside is a Quinella or Wide pair around
the favourite bought only where the stack rates it above the crowd. The family `japan-hedge-same-race-v1` scores
every hedge beside its cover alone, its upside alone and a placebo on the same races, with its return per ¥100 and
how its money moves day by day (spread, drawdown, worst day) under the owner's flat stake and race-day cap.
**Nothing is adopted** (D16, D17, D19): every variant, comparator and placebo is a registry record and a
leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The boards, the stack's members and the dividends are built on JRA-VAN. This
report says what is run, how it is searched and counted, and which registry family and private files hold each
result; it gives no return, interval, drawdown, share, sign or count of races or bets.

**Status: pre-registered, not yet run.** The run needs the local store (#798's day files, the fold nowcasts,
#797's ordering folds and the stack's export) and happens on the owner's Mac: `uv run horsetrack japan hedge
freeze`, then `uv run horsetrack japan hedge run`. The Run section below is filled in when it has run.

## Owner decisions used

- The owner's request of 2026-11-30 and the epic's answers of 2026-11-30: the co-placer is refined first (#1028),
  then used as a hedge (this ticket, the same-race variant (a); #1030 the day-level one); a family runs on the
  stack the live pointer names when it freezes, a later stack is a new family.
- D19: flat stakes only, at most ¥30,000 per race day over all venues, never Kelly. The stake and the cap are
  betting.yaml's (#453: ¥1,000 a ticket, ¥30,000 a day), read at every run and recorded on every record, never in
  the frozen spec; nothing here sizes or places a bet.
- D7 (the meeting bootstrap, one-sided), D9 and #798's walk-forward folds, D10 as amended (the full-era nowcast),
  D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D21.

## Method

- **Pre-registration.** `horsetrack japan hedge freeze` freezes `hedge_run.family_spec(<stack>)` on
  `japan-hedge-same-race-v1` before the run reads a race. `<stack>` is the member of the live fit current.json's
  "ensemble" entry names at freeze; the spec names it and the run reads only `<stack>-t<k>` at T-k, wherever the
  pointer has moved since. The run refuses (`FamilyNotFrozen`) unless the family is frozen with exactly that spec.
- **Flat only (#1065).** Since the owner's 2026-12-01 rule that jump races are out of the ensemble, `ensemble
  stack --v2` and `fit-live --v2` run the family `japan-ensemble-c4-v2-flat` by default. `freeze` fixes in the spec
  whether the live fit it freezes on is flat only (its family's frozen spec has "flat_only": true) and adds
  "flat_only": true only then. The run reads the export with `plans_run.load_stack(flat_only=<that flag>)`, so a
  flat hedge never reads a stack fitted on jump races (`StackExportMismatch`, a failed record 'run'). A flat hedge
  scores no race on surface "jump" and counts them on every record's notes (`ensemble.JUMP_NOTE`); the cover, the
  upside alone and the placebo leave out the same races.
- **The grid** (`betting.hedge.HEDGE_GRID`): the upside pool in {Quinella, Wide, Forecast} x k in {1.1, 1.25,
  1.5, 2.0}: 12 hedges. #815's `PLAN_GRID` and `plans.POOLS` are unchanged, and #816's and #835's plan families
  keep their spec hashes.
- **The hedge** (`betting.hedge.build_hedge`). On the projected Win board, the runners by ascending price (ties to
  the lower horse number). E15 fires when at least three are priced and the favourite is at or under 1.5; no E15,
  no hedge, whatever the chances. The cover is Place on ranks 2 and 3, exactly #798's E15 tickets on the same
  board. The upside is every pair of the spec's pool holding the favourite and another runner priced on the T-k
  board whose model chance is at least k x the crowd's: Quinella and Wide pairs ascending, Forecast pairs in
  finishing order, (fav, x) and (x, fav) each on its own chances. Nothing qualifying: the cover alone.
- **The races.** #798's races (`plans_run.race_inputs`: #798's day files from the first nowcast fold's test start
  with the Quinella and bracket rows, under the board-lag file), each T-k board projected by its own fold's
  full-era nowcast (`predicted_final.project_board`). A race is scored at T-k when its fold has a nowcast and an
  ordering fit, it has a Place dividends row, a T-k board and the stack's p for a runner on that board.
- **The chances.** The model's from the stack's out-of-fold p of the runners on the T-k board: Quinella
  `plans.model_chances`, Wide `hedge.wide_chances` (P(both in the first three) from `shadow_values
  .model_probabilities`), both through #797's per-fold ordering fit and the places for the field at the start of
  sales. The crowd's: Quinella from the projected Quinella board's normalised 1/odds (`plans.crowd_chances`; the
  v0 nowcast has no Quinella cell, so it is the T-k board's), Wide from the same ordering on the projected Win q.
- **Comparators on the same races.** The cover alone (once per checkpoint: it is every hedge's cover, on exactly
  the scored races where E15 fires); each measured hedge's upside alone (a race whose plan has no upside: no bet);
  and its placebo, the hedge with the model's chances from the stack's p permuted among the runners of each race
  (`plans_run._shuffled`, seeded by the race and k), the crowd's unchanged.
- **The Forecast hedges** are recorded unmeasured: there is no projected exacta board until #833, so the crowd's
  exacta chances cannot be read at T-k. Each is a failed record and an unmeasured row naming #833.
- **Stake, cap and settlement.** Every ticket stakes betting.yaml's flat stake. Per record and race day (every
  venue together) the tickets go in post-time order, each race's cover before its upside; a ticket that would take
  the day's stake past the cap is skipped and counted. Each ticket is settled at the final dividends as #713
  settles them (`spread_scan._settle`: the paying row's dividend, the stake back on a refund row, else nothing).
- **The day metrics** (`hedge_run.day_metrics`), per record over its placed tickets: the return per ¥100 with
  D7's one-sided meeting bootstrap; per race day the staked, returned and P&L; the sample SD of the daily P&L; the
  max drawdown of the cumulative daily P&L in date order from its running peak (the peak from 0); the worst day;
  the median and the worst intra-day drawdown (the largest fall of a day's cumulative P&L over its settlement
  steps in post-time order from its running peak, the peak from 0: the placed tickets sharing a post time settle
  together and form one step, their P&L summed, so a race's cover and upside, and two venues' races at one post,
  are one step; a skipped ticket is in none).
- **Bet ledger.** Every placed ticket of every measured record in #1023's columns, privately at
  `$HORSETRACK_DATA_DIR/reports/ledgers/japan-hedge-same-race-v1-<spec_hash[:12]>.parquet`, for the race-type
  search (#1031, #1032) and the day-level hedge (#1030).

## Hypothesis

The crowd's prices already hold what the hedge reads: no hedge returns more than its stake at the final
dividends, none beats its cover alone on the same races, and the upside's filter does no better than the same
filter on a shuffled p (the null, the starting point). The hedge's case for safety is a smaller daily spread and
drawdown than its upside alone; a hedge whose daily P&L SD and drawdowns sit below its upside alone's while its
return per ¥100 does not fall below the cover's would show the cover doing that work. A hedge whose one-sided
lower bound clears 100 would show one that clears the takeout; a placebo whose return does not separate from its
hedge's would show the filter adds nothing.

## Variants tried

`japan-hedge-same-race-v1`, at each of T-11 and T-6: 12 hedges (8 measured, 4 Forecast unmeasured), the cover
alone, 8 upsides alone and 8 placebos: 29 records per checkpoint, 58 in all. A measured variant without a bet is a
failed record and an unmeasured row. Figures withheld; the values are in the private records, report and ledger
once the run is made.

## Run

Not yet run (needs the local store). To be filled in with the git sha, the frozen spec hash, the stack, the
record count and the private report and ledger paths.

## Alternatives rejected and why

- **Sizing the cover against the upside (more on the cover when the upside is long):** D19 allows flat stakes
  only; every ticket stakes the same and the hedge is a choice of tickets, not of stakes.
- **The Exacta upside on a crowd read from the T-k exacta board unprojected:** the other pools' crowd chances are
  read on the predicted final board; a T-k exacta board would mix a board time into one pool alone. The Forecast
  hedges wait for #833's projected exacta board and are pre-registered now, unmeasured.
- **Wide's crowd from the Wide board's price ranges:** the board shows a low-high range per pair, not a chance;
  the crowd's Wide chance comes from the same ordering on the projected Win q, as #815 reads Place.
- **A comparator per hedge for the cover:** every measured hedge at a checkpoint has the same cover on the same
  races, so the cover is one record per checkpoint.
- **Scoring races whose fold has no ordering fit with the cover alone:** the hedge reads the ordering for both
  sides of the upside; a race the hedge cannot read is not scored by any record, so the comparators stay on the
  hedge's races.

## What this rules out

Once run, the records hold, per variant and checkpoint, the return per ¥100 at the final dividends with its
one-sided meeting-bootstrap interval and the day metrics in yen. Figures withheld. This is a measurement, not a
verdict: nothing is adopted or rejected, and a weak variant ranks low.

Limits, stated so the rows are not over-read:

- The upside is read only where the stack has out-of-fold p and the fold has an ordering fit, so the family rests
  on the stack's folds, a shorter window than #798's E15 rows.
- The cap binds per record: each record is its own day's ¥30,000, so the records' day metrics describe each
  option played alone, not several options played together on one day (#1030).
- The hedge and placebo rows span two pools (Place and the upside's), so they carry no pool and are not shrunk
  within one; the cover is a Place row and the upside alone a row of its own pool.

## Leaderboard rows

`leaderboard_backfill` reads every `japan-hedge-same-race-*` record as one row, option `<family>/<variant>`, kind
`rule` for a hedge and `comparator` for the cover, upside and placebo, selection `predicted_final@T-11` or `@T-6`,
n in races; each measured record also gives one descriptive row `<family>/<variant>/<metric>` per day metric
(`pnl_sd_yen`, `max_drawdown_yen`, `worst_day_yen`, `median_intraday_drawdown_yen`,
`worst_intraday_drawdown_yen`), a value in yen, never ranked. The variants:

- `japan-hedge-same-race-v1/hedge|<QUINELLA|QUINELLA_PLACE|FORECAST>|k<1.1|1.25|1.5|2>@T-<11|6>`;
- `japan-hedge-same-race-v1/cover|e15@T-<11|6>`;
- `japan-hedge-same-race-v1/upside|<QUINELLA|QUINELLA_PLACE>|k<k>@T-<11|6>`;
- `japan-hedge-same-race-v1/placebo:hedge|<QUINELLA|QUINELLA_PLACE>|k<k>@T-<11|6>`.

Built on JRA-VAN, they are listed by option id only, unranked here (D21), in the private
`reports/leaderboard-japan.md`. The public `docs/leaderboard/japan.md` is not regenerated by this PR.

## Follow-ups filed

None filed by this PR. Candidates for the orchestrator:

- The Forecast hedges, measured once #833 projects the exacta board, as `japan-hedge-same-race-v2`.
- The day-level hedge (#1030) and the race-type search (#1031, #1032) read this family's ledger.
- A rerun on stack v3 (#1027) once it is the live pointer's stack, as a new family.
