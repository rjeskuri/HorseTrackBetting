# Leaderboard: every option, ranked by return per ¥100 at the final price

Code: `src/horsetrack/core/eval/leaderboard.py` (rows, shrinkage, ranking and writers, #449; the
registry reader `rows_from_registry`, #450). Governance: the problem statement as amended
2026-11-27 (D15 to D19, epic #447) and D21.

Every option the project has measured or will measure (race type × pool × combination × rule,
and every model and member) is one row on its country's leaderboard. Nothing is deleted or
excluded: a failed run, a null result and a variant with no return yet are rows too. Nothing is
adopted or rejected by the leaderboard; it orders the options.

## The row (`LeaderboardRow`)

| field | meaning |
| --- | --- |
| `option_id` | unique per leaderboard; from the registry `'<family_id>/<variant>'` or `'<family_id>/<variant>[<segment>]'` |
| `family_id` | the registry family |
| `ticket` | the run's ticket, or None |
| `kind` | one of `rule`, `comparator`, `cell`, `model`, `member`, `other` |
| `pool` | the pari-mutuel pool (e.g. `WIN`, `PLACE`, `EXACTA`), or None |
| `segment` | `all`, or a segment label such as `class:maiden` |
| `rule` | the option in words |
| `selection` | when the selection is known: `decision_time`, `card_only`, `look_ahead`, `unknown`, or `predicted_final@T-11`, `@T-10`, `@T-6`, `@T-5`, `@T-2` (#713: read on the nowcast's projection of the final board from the board at T-k; placeable at T-k, not look-ahead; T-11 and T-6 are #792's checkpoints, named to match the JRA-VAN history, and #713's T-10, T-5 and T-2 stay for the rows on the record) |
| `sources` | the run's data sources |
| `variants_searched` | the family's variants tried (`Registry.family_size`), at least 1 |
| `status` | the run's status (`scored`, `failed`; legacy `rejected` and `adopted` read like `scored`) |
| `return_per_100` | mean return per ¥100 staked at the final dividend (takeout and breakage included), or None when unmeasured |
| `ci_lo`, `ci_hi` | each bound one-sided at `ci_level` (D7 style) |
| `ci_level` | strictly between 0.5 and 1 |
| `se_per_100` | the standard error of the return, when given |
| `n`, `n_unit` | the sample size and its unit: `bets`, `races` or `days` |
| `n_meetings` | the number of race meetings behind the return, when given |
| `payout_rate` | the pool's payout rate (1 - takeout) |
| `shrunk_per_100` | set by `shrink`, never by a reader |
| `shrunk_lo_per_100` | the shrunk value's one-sided lower bound at `ci_level`, set by `shrink` (#1161) |
| `family_spa_p` | the family's selection-adjusted SPA p-value against break-even, in [0, 1], or None (#1161) |
| `protocol` | the evaluation protocol the run records in `params['protocol']` (#1141), or None (protocol 1) |
| `licensed` | the run is built on a licensed source (D21) |
| `note` | free text, e.g. why a registry block was refused |
| `descriptive` | a bool, default False: the row is a measurement shown on the board but given no D16 rank (below) |
| `class_group`, `odds_band` | the row's stake-capacity cell beside its `pool`, or None (#491) |
| `capacity` | the cell's capacity stake: (edge, quantile, yen) triples, yen +inf where own money never eats that share of the edge; `capacity_at(edge, quantile=0.5)` reads one |
| `capacity_note` | why the row carries no capacity, or None |
| `outcome_conditional` | a bool, default False: the row's run exists only because a licensed outcome cleared a bar (`registry.is_outcome_conditional`, #1336); no public output shows it |
| `public_variants_searched` | the variants searched the public text shows, at the family size without its outcome-conditional runs, or None when that equals `variants_searched` (#1336) |

A row is checked on construction (`RowRefused`). A row is *measured* when `return_per_100` is set
and *withheld* when it is marked licensed or its sources name JRDB or JRA-VAN in any spelling
(`core.eval.reports.is_withheld`).

### Descriptive rows

A *descriptive* row holds a measured value that is not a return per ¥100 staked on a defined
ticket, so it cannot be compared with one under D16. The case today is #135's WIN5 carryover
cells (`docs/experiments/win5-carryover-japan.md`, "On the leaderboard"): a cell's value is the
mean share of the day's pool paid back to all its bettors, and the study measured no ticket
strategy, so a cell above 1 must not outrank a ticket rule. A WIN5 row ranks under D16 only on a
walk-forward return per ¥100 staked on a selection rule, a follow-up of epic #447. A descriptive
row keeps its value, bounds and n; `shrink` leaves it out of its pool's estimate and gives it no
shrunk value; `rank` gives it no rank. A row file written before the flag existed reads as not
descriptive.

### Capacity (#491)

Beside each row, whether the flat stake fits its pool before our own money eats half the edge:
the capacity stake of #432's depth table (`docs/specs/pool-depth-prereg.md`) in the row's cell,
pool x class group x odds band, at every edge (5, 10 and 20%) and quantile the table holds.
`countries/japan/research/leaderboard_build.with_capacity` joins the rows to the tables that
`pool-depth run` writes under the reports dir (`pool_depth.read_depth_tables`); a candidate cell
names its cell by its `pool`, `class_group` and `odds_band`. A row with no capacity says why in
`capacity_note`: no depth table yet; no class group or odds band named (a model, a registry rule,
a cell of every class); a co-placer pool (Place, Wide: the table has no single-winner capacity);
no such cell in the table; or a cell with no capacity figure. The capacity never ranks, shrinks
or withholds a row. In the JSON an infinite stake is the string `"inf"`; a row file written
before #491 reads with no capacity.

## Shrinkage and ranking

`shrink` sets `shrunk_per_100` within each pool by DerSimonian-Laird over the measured rows with
a positive standard error that are not descriptive (`se_per_100`, else recovered from the
one-sided bounds at `ci_level`):
each row is pulled toward its pool's own random-effects mean by `tau^2 / (tau^2 + se^2)`. A pool
of one keeps its raw return; a row without a pool or a positive se gets no shrunk value. The
target is the pool's mean, not its payout rate. Rows of one pool overlap (a segment's bets are
also its 'all' row's; variants share races), so the shrinkage is a ranking device, not
inference: no CI, test or claim is built on it. The formulas and their numerically stable form
are in the module docstring.

`pool_heterogeneity(rows)` returns, per pool, the fit `shrink` makes over the same rows
(`PoolFit`: k, Cochran's Q, tau^2, and mu, the pooled mean at that tau^2; a pool of one has Q 0,
tau^2 0 and mu its own return). The same DerSimonian-Laird computation serves both.

Where tau^2 is 0 (Q <= k - 1) the pool pools completely: every row's shrunk value is exactly mu.

The shrunk value's lower bound (#1161). `shrink` also sets `shrunk_lo_per_100 = shrunk - z *
sqrt(V)` at the row's own `ci_level` (`z = norm.ppf(ci_level)`; None without a level or a shrunk
value), with V the shrunk value's variance in Morris's form, which counts the pooled mean's own
uncertainty: `V = se^2 (1 - B) + B^2 var(mu)`, `B = se^2 / (se^2 + tau^2)`, `var(mu) = 1 /
sum(1 / (se_j^2 + tau^2))`. So the bound sits strictly below the shrunk value even under complete
pooling, further below it the larger the row's se within a pool, and a pool of one gives
`return - z * se`. Like the shrunk value it is a ranking aid, not inference.

The ranking gate (#1161; owner, 2026-12-05: "get rid of 1 bets on the leaderboard").
`rank(rows, *, min_bets=MIN_BETS, min_meetings=MIN_MEETINGS)` (1,000 and 100) ranks a measured
row that is not descriptive only when it has a positive se (`LeaderboardRow.se()`) and at least
`min_bets` bets (`n` in `bets` or `races`: every race measured holds a bet; `n` in `days` does
not count) or at least `min_meetings` meetings (`n_meetings`); a size the row does not give
counts as 0. Before #1161 a row without a se ranked on its raw return, so a one-bet row with a
large return could top the board. `unranked_reason(row)` and `RankedRow.unranked_reason` say why
a row has no rank: `UNRANKED_UNMEASURED` (no return), `UNRANKED_DESCRIPTIVE`, `UNRANKED_NO_SE`
(no positive se) or `UNRANKED_UNDER_MINIMUM`; None on a ranked row. No row is dropped (keep
everything).

`rank` orders the rows it ranks by shrunk value (else raw return) descending. Rows with an equal
shrunk value (exact float equality, which complete pooling gives) order by their one-sided lower
bound, highest first: `ci_lo`, else `return - z * se` at the row's own `ci_level` with `z =
norm.ppf(ci_level)`; a row with no bound (no `ci_lo`, and no `ci_level` or no se) sorts after
one that has it. Remaining ties go by raw return descending then option id. Ranks run 1..k;
then, unranked, the other measured rows that are not descriptive in the same order, the
measured descriptive rows by family id then option id, and the unmeasured rows by family id then
option id (an unmeasured descriptive row has no value to show and sorts with them). Option ids
must be unique.

Both Markdown texts (`render_markdown` and `write_leaderboard` take `min_bets` and
`min_meetings`) show the ranked rows alone in the ranked table (value column "Return per ¥100
staked", with "Shrunk" and "Shrunk lower bound" beside it). Every other row that is not
descriptive, unmeasured ones included, follows in `## Listed, not ranked`: one table with its
option, its reason, its return (when measured), CI, n and meetings, and no rank. Every shown
descriptive row follows in its own section, `## Descriptive, not ranked`, in a table whose value
column is "Pool value per ¥100 (descriptive)": in `rank`'s order, with its value, CI and n, no
shrunk value and "—" for rank. Then `## Families` (below). The public text's `## Withheld (D21)`
list stays last. `to_json` and `from_json` carry every field; a file written before a field
existed reads its default.

### Actual stake, not stake back

The ranked table is for returns per ¥100 actually staked on a ticket. A statistic that is not
(a pool-level value, an avoidance or stake-back statistic that counts a skipped race as its
stake returned) belongs on a descriptive row, so it is never ranked beside a ticket return.
The #82 floor, tail and favourite rule rows (`leaderboard_backfill`, "stake back for a skipped
race") predate this rule and stay rule rows; recorded without a se, they are listed unranked
under the gate.

### Family SPA p-value against break-even (#1161)

Each family carries `family_spa_p`, a selection-adjusted p-value for "no variant of the family
returns more than its stake". A study computes it with `snooping.spa_vs_break_even(returns, *,
clusters, order, block_size, n_boot, seed, variants_searched)`: `returns` one column per measured
variant of per-race (or per-bet) returns per ¥100 staked; the losses `100 - return` are summed per
meeting in date order and Hansen's SPA (arch's stationary bootstrap, the consistent p, as
`snooping.spa`) tests them against a benchmark of 0. A bootstrap p of k / n_boot is reported as
(k + 1) / (n_boot + 1), never 0. Inherited variants: `variants_searched` is the family size
counting every variant searched, those inherited from earlier families or runs included; it must
be at least the columns measured (else `ValueError`), and when it is larger the p-value is
raised Šidák-style, `1 - (1 - p)^(variants_searched / measured)`, which equals p when nothing is
inherited, never falls and stays in [0, 1]. The result's `family_size` is `variants_searched`
and `n_rules` the columns measured.

The study records it as a development metric `family_spa_p` (value the p-value) on a scored run
of the family, one that carries `params['leaderboard']`: a run with the metric alone would add an
unmeasured row of its own. `rows_from_registry` sets the latest such value on every row of the
family, measured or not, in every segment. A family that has recorded none (today every legacy
and adapter family) shows "—" until it is scored; the backfill of the existing families is #1168
(owner, 2026-12-05).

`## Families` lists one line per family shown: its variants searched, rows shown and ranked, the
protocols of its runs (`protocol`; a run that records none is protocol 1) and its SPA p (four
decimals, the largest its rows carry). The public text lists only the families of public rows,
and shows "withheld" for the p of a family that has any withheld row.

## From the registry (`rows_from_registry`)

`rows_from_registry(registry, *, adapters=None) -> list[LeaderboardRow]` reads the run registry
(`core/eval/registry.py`, #74) through `Registry.records()` and never writes it. The rows come
back unshrunk.

### The convention for new studies

A study that wants measured rows records, per variant:

- `params['leaderboard']`, a mapping with exactly these fields:
  `kind`, `pool`, `rule`, `selection`, `payout_rate`, `ci_level`, `n_unit`, with the
  vocabularies of the row above (`pool` a non-blank string or None, `rule` non-blank,
  `payout_rate` a finite number or None). `params` is part of a variant's identity
  (`Registry.family_size`), which is right: these fields describe the variant.
- Metrics on the fold `development`:
  - `return_per_100` (segment `all`) or `return_per_100[<segment>]`: `value` the mean return per
    ¥100 staked at the final dividend, `lo` and `hi` one-sided bounds at `ci_level`, `n` in
    `n_unit`;
  - optional `se_per_100[<segment>]` (or `se_per_100` for `all`): the return's standard error;
  - optional `n_meetings[<segment>]` (or `n_meetings`): the race meetings behind it, a whole
    number (stored as a float, read back as an int).

  Each `se_per_100` and `n_meetings` metric belongs to the return of the same segment only;
  none is borrowed across segments. Metrics on other folds are per-fold detail and give no row.
- Optionally, `params['protocol']`, an int, the evaluation protocol (#1141), on any run of the
  family, and a development metric `family_spa_p` (#1161, above) on a scored run, one with
  `params['leaderboard']`, never on a run of its own.

### Rows per run and per variant

- A run with `holdout_open` set gives no row. A variant run only on the holdout has none, and a
  holdout run never replaces an earlier development run.
- A run with a well-formed block gives one measured row per development `return_per_100` metric:
  option id `'<family_id>/<variant>'` for `all`, `'<family_id>/<variant>[<segment>]'` otherwise;
  return, bounds and n from the metric; kind, pool, rule, selection, payout rate, CI level and n
  unit from the block.
- Every row carries the family size as `variants_searched`, the run's `ticket`, `sources` and
  `status`, and `licensed = is_licensed_record(record)`, which is exactly what `write_summary`
  withholds (a withheld name among the sources, the data build names or the components).
- A run that gives no row (a failed run, a legacy family whose metrics are not returns, a block
  with no development return) gives one unmeasured row, the option `'<family_id>/<variant>'`:
  kind from its block if valid, else `other`; pool from its block or None; rule its variant
  text; selection `unknown`; status the run's.
- A malformed block (not a mapping, a missing or unknown field, a value outside its vocabulary)
  gives that unmeasured row with the reason in `note`; the rest of the registry still reads.
- Rows resolve per option id: the latest row of each option in append order over the
  non-holdout runs is its row. A rerun replaces only the options it gives; an option a later run
  does not give (a segment the rerun drops) keeps its earlier row. A later failed, unmeasured or
  malformed run's unmeasured row replaces `'<family_id>/<variant>'` alone, so its segment rows
  keep their earlier measured values.

### Adapters

`adapters` maps a family id to `adapter(record, family_size) -> list[LeaderboardRow]`. For a
family with an adapter, the adapter is called with each non-holdout run of the family and the
family size, its rows replace the convention's, and they resolve by the same per-option rule.
Each adapter row's `licensed` is `row.licensed or is_licensed_record(record)`, so an adapter
cannot publish a run `write_summary` withholds. An adapter returning `[]` gives that run the
default unmeasured row, with the reason in `note` when the run's block is malformed. Adapters exist for legacy families recorded before the
convention (#451 backfills them).

## Outputs

- `render_markdown(rows, title=..., public=..., min_bets=..., min_meetings=...)`, `to_json` and
  `from_json`; `write_leaderboard(path, rows, title=..., public=..., min_bets=...,
  min_meetings=...)` writes through
  `core.eval.reports.write_report`.
- Private: every row, shrunk over all of them, written under `$HORSETRACK_DATA_DIR` (never into
  the repository when any row is withheld).
- Public: `public_view` drops withheld rows and reshrinks the rest over themselves alone, so no
  public shrunk value or rank depends on a licensed row; withheld rows are listed by option id
  and family only. The public variants total still counts withheld families, so the search the
  multiple-testing count discloses is not understated. The public Japan leaderboard is
  `docs/leaderboard/japan.md` (#452).
- Outcome-conditional rows (#1336): a run a study appends only when a scored selection clears a
  bar (its presence, absence or label carries the outcome) is marked `outcome_conditional` in the
  registry, and `rows_from_registry` marks its rows (an adapter's too). The public text and
  `public_view` are what they would be had those runs never been appended
  (`without_conditional`): no such row, not even in the withheld list, and every count (each
  row's variants searched, the family lines, the total, the pools' k), shrunk value and SPA p
  computed without them. The private text lists and counts them. `write_summary` leaves them out
  of the committed registry summary the same way.
- The pooling line: both texts show, outside the table and before it, one line per pool of the
  shown rows (`- TRIO: k 3, Q 0.08, tau² 0; complete pooling: every shrunk value is the pool
  mean`). The sentence appears where tau² is exactly 0 and the pool has more than one row (a
  pool of one says it keeps its raw return). The public text computes the lines from
  `public_view(rows)` alone, so a pool with only withheld rows has no public line and no
  withheld row's k, Q or tau² reaches it.
- The Capacity column: privately the median capacity stake at each edge, or the row's capacity
  note; publicly `withheld (D21)` for every row that carries a capacity (the depth table is
  JRA-VAN), or the note. The flat stake it is read against is `flat_stake_yen` in
  `countries/japan/config/betting.yaml`.

## D21

No JRDB or JRA-VAN figure enters the public repository: no return, bound, se, n, meetings,
payout rate, shrunk value, rule text or note of a withheld row. Licensed metrics stay in the
out-of-repository registry and the private leaderboard. Only an amendment of D21 itself could
change this.
