# Experiment report: the race-type search, discovery and confirmation (Japan, #1031, #1032)

Tickets #1031 (discovery) and #1032 (confirmation, the run of record and the short list), epic #1022, strand 3.
The owner's aim (2026-11-30): "the end goal isn't to try and edge on all races. It is to find the specific types
of races that we can exploit." The search scores every option of the private bet ledgers by the race type known at
its decision time, discovers on each option's early quarters and confirms on its later ones. **Nothing is
adopted** (D16, D17, D19): every tested (option, race type) is a registry record and a private leaderboard row; no
holdout is opened and no stake follows. The short list is what /best (#1034) will read.

**Every figure is withheld (D21).** The ledgers are settled on JRA-VAN boards and dividends, and the labels are
built from the JRA-VAN master frame. This report says what was run, how it was searched and counted, and which
registry families and private files hold each result; it gives no return, interval, gain, share, sign or count of
races, bets, cells or survivors.

## Owner decisions used

- The epic's binding answers of 2026-11-30, second round: **confirmed** means the confirmation return per ¥100
  has its one-sided lower bound above 100; **promising** means the race type beats the same option on its other
  races (paired lower bound above 0) though under 100; a type that passes discovery with too few confirmation races
  is **provisional**. Both bars are frozen before the confirmation quarters are read. When nothing is confirmed,
  /best falls back to #820's ranked plans (#1034, not here).
- The epic's options: the plans on the pointer's stack and on v3, the co-placer variants, the same-race hedges, and
  the Win rows of the pointer's stack and of v3. The day-level hedge spans a day, not a race type, and single
  members' Win rows are combined by the stack, so neither is an option.
- D7 (the meeting bootstrap, one-sided, the level in `config/scoring.yaml`), D14 (a holdout day refuses the run;
  `LockedHoldout` is never opened), D16 and D17 (rank, not adopt; Benjamini-Hochberg is a reported screen), D19,
  D21.

## Hypothesis

Some option beats the final price on a race type known at its decision time (race class, surface, distance band,
field band, the favourite's odds band, going, venue, handicap, debut or maiden, and each pair of them), on races it
was not selected on. The null, the starting point: no race type of any option clears break-even on its
confirmation quarters, and none beats the same option's other races there.

## Method

- **Options.** Each ledger option (`research/bet_ledger.py`, one settled ticket a row) is searched on its own.
  An option's tickets in one race are summed to one stake and one paid. A ledger's within-race placebo twin (its
  rows `placebo` true) is searched beside its real option as its own option.
- **The split.** Per option, its scored quarters (calendar quarters holding one of its bets) in date order: the
  first half (`discovery_share` 0.5, at least one) are discovery, the rest confirmation. Each option splits its own
  quarters.
- **Labels.** `research/race_types.history_labels` at the option's checkpoint (the race type known at T-k, from the
  master frame's card and the T-k Win board); `config/race_types.yaml`'s bands are hashed into the spec.
- **Discovery** (`race-types discover`, #1031). Per option, every cell with a discovery race: each level of each
  column and each pair of levels of two columns, tested when it has at least `min_races` races and
  `min_meetings` meetings. Per tested cell: the return per ¥100, its meeting-clustered SE, the one-sided p against
  100 and against the option's other races in the window, BH at `fdr_q` over every tested (option, cell), each p
  separately. A survivor passes either screen. Two placebos: the labels permuted within each race day (the family
  `<family>-placebo-discovery`), and the ledgers' within-race twins (counted beside the real survivors, never among
  them).
- **Pre-registration of the confirmation** (`race-types freeze`, #1032). `confirmation_spec` freezes
  `<family>-confirmation` from the discovery's records before any confirmation-window read: every tested cell per
  option, the survivors with the screen each passed, the bar and its tiers, the minimums and the bootstrap (unit
  meeting, D7's level, one-sided, n_boot, the spec's seed). `confirm` refuses unless the family is frozen with
  exactly that body.
- **Confirmation** (`race-types confirm`, #1032). Per option, only its confirmation-window bets are read (the tests
  garble the discovery window and see no record change). Per tested cell: the return per ¥100 over the cell's
  confirmation races, its meeting-clustered SE, and from one meeting bootstrap per option (multinomial weights over
  its confirmation meetings, a seed per option derived from the spec's) the return's one-sided bounds and the paired
  bounds of the cell's return less the option's other confirmation races'. A tested cell with no confirmation race
  is kept as an unmeasured row.
- **Status.** Per discovery survivor: `provisional` with fewer confirmation races or meetings than the minimums;
  else `confirmed` when the bar freezes the break-even tier and the lower bound is above 100; else `promising` when
  it freezes the paired tier and the paired lower bound is above 0; else `not_confirmed`. The run of record's bar is
  `both`, the owner's tiered answer: confirmed never means anything weaker than the break-even bound.
- **Live path.** An option that needs no model (a co-placer variant without a stack filter, a hedge's cover alone)
  is live. One reading a stack is live only when that stack is the `member` of the live fit current.json's
  `ensemble` entry names when `confirm` runs (`race_type_search.option_stacks` names each option's stack: a plan
  family's from `plans_run.FAMILIES`, otherwise the `stack` member its family's frozen spec names).
- **The stack's Win rows** (`race-types stack-ledger`, #1032). `stack_win_bets` turns the stack's out-of-fold export
  (`features/japan/members/<stack>-t<k>.parquet`, numbered from the store's runners) joined to #811's mining frame
  into ledger bets: per k and checkpoint one option `japan-<stack>-win/k<k>@T-<checkpoint>`, ¥100 Win on every
  runner with p / exp(ln_q_proj) >= k (`mining.win_bets`), paid the win dividend, the stake back on a runner
  scratched after the decision. The family `japan-<stack>-win` is frozen (the stack, the k grid, the bets) before its
  ledger is written; the k grid is the stacks' own (`ensemble.EnsembleSpec.k_grid`), so these options are the Win
  rows the stack family already ranks over all races.
- **Outputs.** One record per option on `<family>-confirmation` (`return_per_100[<cell>]`, `se_per_100[<cell>]`,
  `n_meetings[<cell>]`, `gain_per_100[<cell>]`), the private short list
  `$HORSETRACK_DATA_DIR/reports/race-types/short-list-<hash12>.json` (one entry per real survivor: the option, the
  cell, its ledger family, checkpoint and pool, status, discovery and confirmation figures, stack and live), the
  private report beside it, and current.json's `race_types` entry {file, spec_hash}, every other entry untouched
  (board-serve's loader reads the pointer as before).

## Placebos and what is counted

- The label permutation within each race day and the within-race twins are run and counted beside the real
  survivors (discovery's private report); a twin is confirmed like any option and is a `comparator` row.
- `variants_searched` on every confirmation row is the discovery family's count, the number of tested (option,
  cell), not the confirmation family's size.
- BH gates nothing (D17): the confirmation bar is the owner's, applied to every survivor on races it was not
  selected on.

## Run of record

**Not run yet (2026-12-04).** The search family `japan-race-type-search-v1` is not frozen: its discovery would
freeze its options for good, and one of the ticket's main option families has no ledger yet.

- Options in, as the ticket lists them:
  - `japan-plans-v2`, the plan family on the pointer's stack (`stack_c4_v2`, the member of the live fit
    current.json's `ensemble` entry names). Its registry records exist, but
    `horsetrack japan plans-run ledger --family japan-plans-v2` (#1023's recompute of #835's frozen family) stops at
    HEAD on a board runner without a bracket (`shadow_values`: "runners [...] have no bracket"). The store's
    runners, races and dividends tables have not changed since the family's run. The code behind the history boards
    has (#1038's scratch marks; #1067's decision-time boards). **Missing until the recompute runs again.**
  - `japan-coplacer-refine-v1`: its ledger exists
    (`reports/ledgers/japan-coplacer-refine-v1-0f5330834501.parquet`); a variant without a stack filter needs no
    model, the others read `stack_c4_v2`, the stack its frozen spec names.
  - The Win rows of the pointer's stack: frozen as `japan-stack_c4_v2-win` (spec sha256 `e28ddd4d1017...`; the
    stack, the k grid {1.1, 1.25, 1.5, 2.0} and the bets) and written to
    `reports/ledgers/japan-stack_c4_v2-win-e28ddd4d1017.parquet` by `race-types stack-ledger --stack stack_c4_v2`,
    git `1e2501c`.
- Options missing, as the ticket expects: `japan-plans-v3` and the Win rows of `stack_c4_v3` (#1027 open), and
  `japan-hedge-same-race-v1` (frozen by #1029's code but never run; its run is #1029's). Each belongs to a later
  search family, since a family's options are frozen with its discovery.
- Options left out: the other ledgers under `reports/ledgers` (`japan-coplacer-refine-10am-v1`, its checkpoint
  has no master-frame board, and the #1045, #1069 and #1072 watch-list families) are not among the ticket's options.
- The commands once the plan ledger exists: `horsetrack japan race-types discover --ledgers <the three ledgers>`
  (family `japan-race-type-search-v1`, bar `both`), `race-types freeze`, `race-types confirm`.

## Alternatives rejected and why

- **A per-cell bootstrap seed and weights.** One set of meeting weights per option serves every cell and both
  bounds, so the paired bound is a true paired difference and the run stays tractable over every tested cell.
- **The per-bet mean (`core.eval.bootstrap.paired_bootstrap` on per-ticket returns).** An option's races carry
  different numbers of tickets; the bootstrap resamples the ratio of summed paid to summed stake per meeting
  (`member_filter.paired_gain`'s form), which is the return per ¥100 itself.
- **Writing a pointer entry only when one exists.** `confirm` sets the entry as `ensemble.fit_live` does (a missing
  pointer gets one holding only this entry, which board-serve's loader treats as no fits).

## What this rules out

Withheld (D21): the confirmation figures of every tested cell are in the private registry and report, and each
survivor's status in the private short list.

## Leaderboard rows

Every tested (option, cell) of the discovery is one private segment row of `japan-race-type-search-v1-confirmation`,
`<family>/<option>/<cell>`, ranked within its pool, with the discovery family's count as variants searched; a cell
without a confirmation race is an unmeasured row with its reason. The discovery families' records are the core's
unmeasured rows. All rows are withheld from the public leaderboard (D21).

## Follow-ups filed

- The `japan-plans-v2` ledger recompute at HEAD (a board runner without a bracket), before the run of record.
- The registry summary of the discovery families: one record per tested (option, cell) is likely to put a
  discovery family's summary file over the public tree's size limit, which `write_summary` cannot split today.
- A second search family once `japan-plans-v3`, `stack_c4_v3` and `japan-hedge-same-race-v1` have ledgers.
