# Experiment report: the JRDB 10am-board proxies for the floor and co-placer rules (Japan, #84)

Ticket #84 (epic #72; 08 §5.4 step 2, §4 E14, E15). 08 §5.4 step 2 selects on the board at the decision time t. On
history there is no logged board at t, so JRDB's record of the 10:00 board stands in for it: a weaker proxy than a
logged board, which is why this run is kept apart from #82 and #83. Two rules are selected on that board and settled
at the final Place dividend: E14, #82's floor on Place, and E15 step 2, #83's ranks 2-3 behind a heavy favourite.
**Nothing is adopted** (D16, D19): no holdout is opened, and every variant is a row of the private leaderboard.

**Every figure is withheld (D21).** The board is JRDB data, so every return, bound, count, n, sign and registry run
id of this study is JRDB-derived (a run id hashes the whole private record, its metrics included, as #103's report
treats them). This report says only what was run, where its outputs live and which registry family and variant hold
each result.

## Runs

Two families, each frozen (`--freeze`) before any store row was read, then run (`--run`) on development data at
`bdc5b71`. Their records are in `$HORSETRACK_DATA_DIR/registry/japan.jsonl` with the sources netkeiba and jrdb and
ticket 84.

- **`japan-jrdb-10am-e14-heavy-favourite-place-v2`** (E14), spec sha256
  `cb23ea2773f877fdaac1f4e3497abb97e249abdce7d309ac589a16bccef6db80`.
- **`japan-jrdb-10am-e15-coplacer-place-v2`** (E15 step 2), spec sha256
  `78dc94de9dbef4b2dac3376d5a3828c92173faeb115665955d0c8fc02bb03c4e`.
- **Superseded and kept: the TYB design's v1.** `japan-jrdb-10am-e14-heavy-favourite-place-v1` (spec sha256
  `82c86d10fb1ca85be0f9d4f4ddb017e3397909c22a32e997e15414c25b69af5f`) and `japan-jrdb-10am-e15-coplacer-place-v1`
  (spec sha256 `32ed2093d671d58853f924ca2ba62f5256197d9e670234839db81c66d6ffab82`) read TYB's board
  (`tyb_win_odds` at `tyb_odds_time`). TYB's odds time is spread over the race day, so that board is #103's
  per-race board, not the 10am one. Both were frozen on 2026-11-29 and never run. Their freeze lines stay in the
  registry as recorded; they have no record and no summary file.

Private outputs, under `$HORSETRACK_DATA_DIR/reports/`, written through `write_report` with the sources netkeiba
and jrdb: the report `jrdb-10am-board-japan.md` (per variant its status, return per ¥100 with D7's bounds, the
counts of races and bets, and the run ids), and the families' private leaderboard `jrdb-10am-board-japan-leaderboard.md`
and `jrdb-10am-board-japan-leaderboard.json`. The committed summaries
`docs/experiments/registry/japan/japan-jrdb-10am-e14-heavy-favourite-place-v2.md` and
`docs/experiments/registry/japan/japan-jrdb-10am-e15-coplacer-place-v2.md` list the records with every value
withheld.

Code: `src/horsetrack/countries/japan/studies/jrdb_board.py` (tested in `tests/countries/japan/test_jrdb_board.py`).
The run choices each spec freezes are read from `src/horsetrack/countries/japan/config/jrdb_board.yaml`. To
reproduce, run `uv run python -m horsetrack.countries.japan.studies.jrdb_board --run`. `--out DIR` must lie under
`$HORSETRACK_DATA_DIR`; a directory inside the repository is refused (`LicensedOutputInRepo`) before anything is
written. A failed read or variant is appended as a failed record with its reason; the command then exits non-zero.

## Hypothesis

- **E14.** Place at the floor, selected on the 10am board at t, beside the same rule selected on the final Place
  figure (look-ahead) of the same races, each as its return per ¥100 at the final Place dividend. The rule is #82's
  floor (L2, E14) on Place: one ¥100 Place ticket on every runner whose 10am Place figure is at the floor
  (`avoidance_price.at_floor`: 1.0 to 1.1 within 1e-9). The null is the starting point: no edge over the market (a
  return at or below the Place payout rate), and no gain from selecting at 10am over selecting at the final. The
  two are read side by side on the leaderboard, not tested against each other here.
- **E15 step 2.** One ¥100 Place ticket on each runner ranked 2 or 3 by Win odds behind a unique favourite at or
  under 1.5 (`coplacer.STEP2_FAV_MAX`). Place must be sold (jra.yaml) for the runners priced on the 10am Win
  board, and the selection is made on that board at t. The null is no edge over the market. #83's odds-matched
  expectation is not computed here: the row ranks by its return per ¥100 (owner reframe 2026-11-27).

## Data and rules

- **The 10am board.** SED's `sed_win_odds_10am` (Win) and `sed_place_odds_10am` (Place) in the store table
  `jrdb_post_race`, read long (one row per runner and pool). The read goes through `core.store.asof.read_asof` under
  a study-local column rule on the release time, and each race keeps only the rows released by its own t. The
  release is race_date 10:00 on the Tokyo clock plus a lag from `release_lags_min: [0, 10]`. The lag is an
  assumption: availability.yaml has no rule for these columns (`jrdb_post_race` is label-only, SED being a
  post-race file holding JRDB's record of the public 10:00 board), and the store keeps no JRDB release log. Each lag
  is a counted variant, as the owner's amendment on #84 asks (ledger row of #103 on the JRDB release lag). Only the
  two 10am columns are read for the board: never TYB's board, KYI's odds, SED's final columns, the store's final Win
  odds or a final-odds table. A null 10am figure gives no row and is never filled.
- **The decision time.** t = `races.post_utc` (availability.yaml's derived post) minus D2's primary minutes
  (`config/decision.yaml`, T-2). A race without a post time has no t and no board.
- **The races.** Development days only, from 2014-06-07 (D10): the store reads drop holdout days in the scan, then
  `split_off`; the dividends rows are read for the development races only, filtered in the scan. Races with status
  'run'. A race enters a lag's variants when its 10am board at t prices at least one runner. The holdout is never
  read or opened (D11-D15).
- **The selection.** `e14_selection` and `e15_selection` read `race_view`'s `avoidance.RaceView` of the 10am board
  alone: never a final price, the dividends or the results.
- **E14's look-ahead comparator.** The same floor rule on SED's final Place low figure (`sed_place_odds_low`) of the
  same races (the 10am variant's universe at the same lag). It is a comparator row, not a bet placeable at t.
- **Settlement.** One 100-yen Place ticket per pick at the final PLACE dividend (the dividends table's row of its
  horse number). It returns 0 when unplaced and the stake back on a refund row or a runner the store marks
  scratched. A pick in a race with no PLACE dividend row (no paid record) is not scored, and is counted.
- **Bounds.** D7's meeting (venue x day) clusters, 95% one-sided: a bootstrap over meetings of the bets
  (`config/scoring.yaml`: 10,000 replicates; seed 84 from `config/jrdb_board.yaml`). Nothing is fitted: every
  development race once (`descriptive:development`).

## Variants tried

One registry record per variant. Each scored record carries its development `return_per_100` (one-sided bounds, n in
bets) and `n_meetings`, under `params['leaderboard']` (docs/specs/leaderboard.md's convention). Figures withheld (D21).

| E | Family | Variant | What |
| --- | --- | --- | --- |
| E14 | `…-e14-heavy-favourite-place-v2` | `place:at_floor:board_10am:lag=0`, `place:at_floor:board_10am:lag=10` | Place at the floor, selected on the 10am board at t |
| E14 | `…-e14-heavy-favourite-place-v2` | `place:at_floor:final_look_ahead:lag=0`, `place:at_floor:final_look_ahead:lag=10` | the same rule on the final Place figure of the same races (look-ahead) |
| E15 | `…-e15-coplacer-place-v2` | `place:ranks_2_3:board_10am:lag=0`, `place:ranks_2_3:board_10am:lag=10` | ranks 2-3 behind a favourite at or under 1.5 on the 10am Win board at t |

The run appended these six records, one per variant, every one status scored; no variant failed. Each lag is
counted in its family's `variants_searched` (four E14 variants, two E15 variants).

## Alternatives rejected and why

- **TYB's board (v1).** TYB's odds time is spread over the race day, so it is #103's per-race pre-race board, not
  the 10am one this ticket names. v1 was frozen on that board and never run. It stays as recorded, superseded.
- **The unique Win favourite at the floor, for E14 (v1's rule).** E14 is #82's floor on Place, judged on the Place
  figure itself: every Place ticket priced at the floor, with no Win-board condition. A Win-favourite condition
  would add a second cut that #82's rule does not have.
- **A paired E14 difference (10am minus final).** The two selections pick different runners in different races, so
  a per-race paired difference is not defined without choosing what an unpicked race contributes. The two are rows
  side by side on the leaderboard instead.
- **#83's odds-matched expectation for E15.** The leaderboard ranks options by their return per ¥100 at the final
  price (owner reframe 2026-11-27). #83's family holds the odds-matched reading at the final price.
- **More lags than 0 and 10.** The store keeps no release log, so no further lag is better grounded than the two
  that bracket the assumption; a measured release time would replace both.
- **The release as a fetched time.** SED is a post-race file, so its fetch time is long after the race: it would
  give no board at t.

## What this rules out

Withheld (D21). The returns per ¥100, their one-sided bounds and the counts of races and bets are in the private
report named above. No reading of them is given here, because a sign, a bound or a count would be a JRDB-derived
figure.

## Leaderboard rows

Six PLACE rows, all withheld (D21), in the families' private leaderboard and in the Japan private leaderboard
(`horsetrack japan leaderboard`). They are listed by option id only, with no rank or figure:

- `japan-jrdb-10am-e14-heavy-favourite-place-v2/place:at_floor:board_10am:lag=0` and `…:lag=10`: rules, selected at
  the decision time.
- `japan-jrdb-10am-e14-heavy-favourite-place-v2/place:at_floor:final_look_ahead:lag=0` and `…:lag=10`: comparators,
  look-ahead.
- `japan-jrdb-10am-e15-coplacer-place-v2/place:ranks_2_3:board_10am:lag=0` and `…:lag=10`: rules, selected at the
  decision time.

## Follow-ups filed

None filed by this PR. Proposed: a measured release time for the 10am board (as #603 does for TYB's), so the lag
can be measured instead of assumed; and E14 and E15 step 2 on the logged board at t once enough logged days exist,
the proxy's own check.
