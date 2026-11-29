# Experiment report: #82's L2, L3 and L7 at t on history, from the JRA-VAN time series (Japan, #464)

Ticket #464 (epic #72), a follow-up of #82 (`docs/experiments/floor-tail-favourite-japan.md`). #82 scores its
board-at-t variants only on the odds logger's days. This study runs the same frozen rules at t on the board of the
JRA-VAN time series (#369, `processed/jravan/odds_timeseries/<day>.parquet`), which has WIN, PLACE, BRACKET_QUINELLA
and QUINELLA boards on every development day from 2014-06-07. **Every result here is JRA-VAN-derived and withheld
(D21)**: the registry records, the full report and its CSV are private, written through `write_report` with the
`jravan` source, outside the repository. This file cites them by record and path only. It holds no return, interval,
count, sign or status of any variant. **Nothing here is adopted.**

- Registry family `japan-family-l-floor-tail-favourite-jravan-at-t-v1` (ticket 464), spec sha256
  `e139675d6c829ba07514f6828bc3103f7867b307f9091627b42db2e1b28c43f3`.
  `run_study(source="jravan")` froze the spec before it read any row. Its `version_of` entry names #82's family
  `japan-family-l-floor-tail-favourite-v5`, whose rules it reuses unchanged: the same owner inputs
  (`config/avoidance_price.yaml`), tail odds and ranks, entropy cut points, comparators, decision time (T-2), runners
  at t, scratch settlement, bootstrap and walk-forward scheme (`config/folds.yaml`). Its `board` entry names the
  series, its builder and its availability. The spec holds the 46 variant names (`family_size` 46).
- One run on 2026-11-29 at git `3261adf` (`countries/japan/studies/avoidance_price.py` and `studies/avoidance.py`;
  the squash merge carries another hash). It appended the family's 46 records to the japan registry, and every
  variant has a record. To reproduce, run
  `uv run python -m horsetrack.countries.japan.studies.avoidance_price --run --source jravan`. Without `--source` the
  command runs #82's v5 family as before, with its spec unchanged.
- Builds: `processed/jra/races.parquet@9cce511831074b64`, `processed/jra/runners.parquet@6f3cec95347e0132`,
  `processed/jra/dividends.parquet@b3d635352bb007df` (the same as #82's run), and the series' development day files
  as one build, `jravan_odds_timeseries` (`processed/jravan/odds_timeseries@5554978a60d2b72e`), named in each record.
- Private report: `$HORSETRACK_DATA_DIR/reports/floor-tail-favourite-japan-jravan-at-t-e139675d6c82.md`, with
  `-dropped.csv` beside it (both JRA-VAN-derived).
- The registry summary `docs/experiments/registry/japan/japan-family-l-floor-tail-favourite-jravan-at-t-v1.md` lists
  each record by E id and variant only, as `withheld (licensed source)`.

## The board at t on the series

- Reader: `studies.avoidance.read_development(..., source="jravan")` reads the series' day files in place of the odds
  log. Days before 2014-06-07 (D10) and holdout days (D14) are skipped by their file name and never opened. The
  default (`source="jra"`) reads the odds log exactly as before.
- Availability: the series is written in the odds logger's schema (`logger.compact.SCHEMA`), with `snapshot_utc` the
  record's 発表 minute and `fetched_utc` null. Under `config/availability.yaml`'s `odds_timeseries` rule
  (`fetched_utc`, fallback `snapshot_utc`), a row is therefore on the board from its announcement minute, t included
  (owner, #376). The board at t is read through the same as-of view (`view_at`, the model boundary
  `feature_boundary.feature_view`), the latest announcement per (pool, combination) at post - 2 min.
- Post time: the series' `post_utc`, the scheduled `post_time_local` of `processed/jravan/races.parquet`. There is no
  other fallback. The odds log's fallback (`board.snapshot.post_times_for`) reads the logger's sidecars or HKTrack's
  card, which history days do not have. A race without a post time has no t, and its variants count it as data
  pending.
- Race ids: the series' ids are the store's (`jra:<day>:<VENUE>:<NN>`, `jravan.keys.race_id`), so the boards join
  the jra races, runners and dividends as they are, with no mapping (checked on a sample day before the run).
- Only the board pools are read (WIN, PLACE; the series has no Wide board), so a day's QUINELLA and BRACKET_QUINELLA
  rows, most of the file, never reach the view.

## Hypothesis

The frozen spec's `hypotheses`, as in #82 except for L2, which keeps its WIN floor only:

- **L2 (E14).** "The return of the base strategy's WIN tickets less those at the floor on the board at t against the
  same tickets."
- **L3 (E12).** "The return of the strategy less its tail tickets against the strategy with the tail."
- **L7 (E3, E7).** "The return with no favourite Place in the flattest-entropy quintile, and no favourite Win, Place
  or box in handicaps, against the same tickets in all races."

The null is the starting point: no difference between a rule and its comparator. #82 measured these rules at the
final price (look-ahead) on history and at t on two logged meetings only. The question here is whether the
decision-time (T-2) selection on history agrees with the look-ahead one. A rule whose difference at t on history
does not exclude 0, where its look-ahead difference does, would suggest that #82's look-ahead result depends on
seeing the closing price.

## Variants tried

There are 46 records from one run: 23 descriptive paired comparisons at t (every development race once), each with its
walk-forward twin (`<variant>:walk_forward`, the test windows of `config/folds.yaml`).

- L2: `L2:WIN:board_at_t`.
- L3: `L3:WIN:above_51:board_at_t`, `L3:PLACE:above_51:board_at_t`, `L3:WIN:above_101:board_at_t` and
  `L3:PLACE:above_101:board_at_t`, plus `L3:<pool>:rank_9_or_worse:board_at_t` and
  `L3:<pool>:rank_13_or_worse:board_at_t` for QUINELLA_PLACE, QUINELLA, FORECAST, TRIO and TIERCE. The ranks are read
  from the Win board at t, and the combinations are settled from the jra dividends.
- L7: `L7:flattest_quintile:PLACE:board_at_t`, `L7:handicap:WIN:board_at_t` and `L7:handicap:PLACE:board_at_t`,
  plus `L7:handicap:<pool>_top3_box:board_at_t` for the five exotic pools.

Each variant's status, returns, paired difference, bounds, n and races changed are in the private report and the
registry records (withheld, D21).

## Alternatives rejected and why

- L2's PLACE floor at t: the series has PLACE boards, but the ticket scopes L2 to WIN. It can be a later family.
- L2's Wide floor: the series has no Wide (QUINELLA_PLACE) board.
- The 100-vs-110 check at t: it needs #82's JRA-VAN votes as well, and it is v5's. It is not repeated here.
- The look-ahead variants: they are #82's v5 records, unchanged. Repeating them in this family would only duplicate
  them.
- New variants within v5's own family: v5 is frozen, and a changed spec is refused. A family of its own keeps v5's
  records and spec as they are.
- The odds log's scheduled-post fallback for series races without a post time: it reads another source that does
  not exist on history.

## What this rules out

Withheld (D21): every return, interval, sign and count of this study is JRA-VAN-derived. They are in the private
report and the private registry records, never in the repository. The ledger row cites them as withheld.

## Leaderboard rows

The 46 records above, by family `japan-family-l-floor-tail-favourite-jravan-at-t-v1` and variant, with no rank or
figure (D21). The leaderboard's builders do not yet read this family. Its rows would be private (licensed source).

## Follow-ups filed

None filed with this report. The candidates are L2's PLACE floor at t on the series as its own family, and a reading
of the series' figures against #82's logged-day rows once more days are logged.
