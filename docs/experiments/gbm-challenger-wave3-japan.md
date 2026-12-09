# Experiment report: the LightGBM challenger rerun with wave 3's concepts (Japan, #1338)

Ticket #1338 (epic #1185). Family `japan-gbm-challenger-v2` (hypothesis `E1338`), a later frozen version of #1306's
`japan-gbm-challenger-v1` (`docs/experiments/gbm-challenger-japan.md`), whose spec and records are unchanged.
Modules `studies/gbm_challenger_wave3.py` (the machinery, reusing `studies/gbm_challenger.py`) and
`studies/gbm_challenger_wave3_run.py` (the run on the feature store), command
`horsetrack japan gbm-challenger-v2`. **Nothing is adopted** (D16, D17, D19): every member is a registry record and a
leaderboard row, no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The study reads the feature store (built on JRA-VAN, JRDB and Team-Nave), the
frame's runs and price labels (JRA-VAN), the anchor's exported predictions and #1306's (built on the same), so the
paired log-loss gains against either reference, their intervals, the calibration tables, the rounds picked, the
chosen member, whether it beat the anchor, the money row and its nulls live in the private report and the registry
records named below. This page says what was run, how it was frozen and scored, and where each result is; it gives
no figure, sign, count of a result or ordering.

## Owner decisions used

- The owner's comment of 2026-12-09 on #1338 (binding): the full 13-concept store at BET with T-3 as the
  challenger decision (waves 1, 2 and 3); the native-NaN member kept beside the fold-mean fills; course_draw keeps
  `fold_mean` (#1339); every member's per-quarter out-of-fold f, u and p exported with its persisted fits in
  #1294's layout, for #1307, #1330, #1331 and the multi-pool tickets; paired against #1328's anchor (the same
  rebuilt store) and against #1306's chosen member; the money row through #1294's protocol for the chosen member;
  the run detached from the session (`setsid nohup`).
- #1306's frozen members, rounds grid, selection, win bar and money rule, and through them #1294's protocol and
  the owner's decisions it used (#1292's eligibility, BET as the betting-time decision #1290, D7, D9's 7-day
  embargo, D14, D16, D17, D19 as amended 2026-12-05, D21), and #1336's withholding of outcome-conditional records.

## Hypothesis

Adding wave 3's concepts (#1278: course_draw, going, field_relative) and the declared jrdb_joa and debut families to
#1306's LightGBM members lets them predict the winner better than #1328's ridge anchor (which stays on waves 1+2)
at the betting-time decision. The null, the starting point: they do not. **What would show it wrong** (frozen with
the spec, #1306's rule unchanged): the chosen member's paired per-race winner log-loss gain over the anchor at BET,
over all scored quarters, with its one-sided 95% meeting-bootstrap lower bound above 0; only then is the chosen
member one more row of #1294's money protocol at the board. The comparison against #1306's chosen member, on the
same races, is reported beside it and does not enter the selection: it reads what the added families change for
the same model class.

## Method

- **Pre-registration.** `gbm_challenger_wave3_run.study_spec()` is `gbm_challenger_wave3.build_spec` on #1328's
  anchor spec as `win_return_run.study_spec()` builds it (`japan-win-return-v3`, spec sha256 `7943ca0d4de2...`)
  and #1306's spec as `gbm_challenger_run.study_spec()` builds it (`japan-gbm-challenger-v1`, spec sha256
  `e8f8dcafb0e1...`, its member names). It refuses another anchor family, another previous family, a previous
  spec frozen against another anchor, an added family or column the anchor already has, and an added family
  without a declared fill at a decision. The families are the anchor's (waves 1+2 with #1291's late tier) then
  wave 3's pre-registered handful (`missing_values_wave3.FAMILIES`) and jrdb_joa and debut
  (`missing_values_wave3.CHECKED`), 13 concepts, each at `Concept.fill_at(decision)` (course_draw `fold_mean`).
  Every other key (decisions, quarters, embargo, inner splits, late tier, eligibility, policy, settlement, stake,
  payout rate, bootstrap, odds edges, null seeds) is copied unchanged from the anchor. Frozen as
  `japan-gbm-challenger-v2`, spec sha256 `c19b20885e7b...`, with `freeze_family` before any store file was opened;
  `score_study` refuses (`SpecNotFrozen`) unless the registry holds exactly that spec, the anchor family frozen
  under the spec's anchor hash and #1306's family frozen under the spec's previous hash.
- **Data.** #1294's store read (`win_return_run.load_frames`), which reads every family the spec names: per
  decision the feature store at BET and at T-3, 2003 to 2026, column-scoped, holdout days dropped in the scan, the
  board's displayed odds at d, the runs and price labels for the development races only; #1292's eligibility.
- **The references.** The anchor's out-of-fold p is read only from #1294's export
  (`features/japan/models/condlogit/<decision>/japan-win-return-v3-7943ca0d4de27be5/<quarter>/`); #1306's chosen
  member's only from #1306's export (`features/japan/models/gbm_softmax/<decision>/japan-gbm-challenger-v1-e8f8dcafb0e1be66/<quarter>/`),
  the one member exported there (the spec does not name it, D21). Neither model is refitted; a scored runner
  without a reference p is an error.
- **Members (frozen, #1306's unchanged).** `depth3`, `depth5_leaves15`, `depth5_leaves31` and `depth3_native_nan`
  (the twin of `depth3`, every column left NaN for LightGBM): the same configs, rounds grid (0 to 400 at learning
  rate 0.1) and inner chronological folds as #1306. Members x decisions: 4 x 2 = 8 frozen variants.
- **Comparison.** Per member, decision and reference (`anchor`, `previous`), the paired per-race winner log loss
  on the same kept races, per quarter and overall, with D7's one-sided bounds over whole meetings resampled;
  calibration by odds band for each member and both references, reported only.
- **Selection and the money row.** #1306's frozen rule, read off the anchor rows at BET only; #1294's money
  protocol for the chosen member only when its lower bound is above 0, its record outcome-conditional (#1336).
- **Artifacts.** Every working member's fold models (one JSON per decision and quarter, stamped with the family:
  fills, booster, offset, rounds, cutoff, source versions) and its out-of-fold p, f and u, under
  `$HORSETRACK_DATA_DIR/features/japan/models/gbm_softmax/<decision>/japan-gbm-challenger-v2-c19b20885e7bf5d6/<quarter>/`,
  whether or not it wins.
- **Records.** One registry record per member x decision whatever its status (development `ll_gain_vs_anchor`
  and `ll_gain_vs_previous`, and per-quarter gains, when scored), every one marked with the licensed sources; the
  money row's record when it runs. A crash after the freeze is a failed record per member x decision.

## Variants tried

The frozen 8 variants (4 members x 2 decisions), frozen as `japan-gbm-challenger-v2`, spec sha256
`c19b20885e7bf5d6ed63a0124841d05edbb37874b6aaca6a40b15df4752e8b72`, on 2026-12-09 before any store file was opened.

**Attempts 1 and 2 (git `1e51476`, 2026-12-09): stopped by hand, nothing scored.** Attempt 1 ran six fold
workers and was stopped early by hand; attempt 2 ran three and was stopped at 1 h 04 min with the process at
31.2 GB resident on the 31 GB VM with no swap (out of memory imminent). No fit had failed in either. The stops
left 8 failed registry records, kept (D15), and their logs stay under the data directory
(`logs/gbm-challenger-v2-1338-aborted.log`, `-aborted-2.log`). Neither attempt changed the frozen spec or wrote a
scored record or a report.

**Attempt 3 (git `1e51476`, 2026-12-09, started 06:52Z, exit 0): scored.** Two fold workers (threads, LightGBM
single-threaded in each), `MALLOC_ARENA_MAX=2`, detached with `setsid nohup` as the owner asked. The store read
completed for both decisions at the builds below. Every member fitted every quarter at both decisions: 184 fold
fits (4 members x 23 quarters x 2 decisions), no failed fold, and each of the 8 member x decision records is
scored, none failed. Wall time 2 h 20 min 50 s; measured peak resident memory 21.0 GB (`/usr/bin/time -v`) on the
8-core, 31 GB VM. Every member's fold models (one JSON per quarter: fills, booster, offset, rounds) and its
per-runner out-of-fold f, u and p were exported for both decisions under
`$HORSETRACK_DATA_DIR/features/japan/models/gbm_softmax/{BET,T-3}/japan-gbm-challenger-v2-c19b20885e7bf5d6/`.
Log: `$HORSETRACK_DATA_DIR/logs/gbm-challenger-v2-1338.log` (outside the tree).

Store builds read (all 2003-2026): `runs@a55b9d275df96369`, `y_price@c33695c46a0a025f`,
`attributes/BET+T-3@6d98bb020cec56e3`, `body_weight/BET+T-3@4141cd23e8b97773`,
`connections/BET+T-3@6d9ad180b91f6da9`, `course_draw/BET+T-3@9540a1cce3ea89c3`, `debut/BET@54a5bcd1e7fc9a4f`,
`debut/T-3@2240cee235367f7e`, `field_relative/BET+T-3@509a1af52713c4ce`, `form/BET@154f5bbd88a8b02e`,
`form/T-3@45d8aa7b184b41fb`, `going/BET+T-3@c965551b4446fcff`, `jrdb/BET@fe9931ee6013bb11`,
`jrdb/T-3@007e150c1eda9146`, `jrdb_joa/BET@6d037594a4ca4686`, `jrdb_joa/T-3@76b17218a327681f`,
`market/BET@1d7ff00fb1f609ed`, `market/T-3@0d95ffe47a2636a8`, `pedigree/BET@dad22a090d22a6d4`,
`pedigree/T-3@f446462b11330a7f`, `workouts/BET+T-3@0d00f6e8a0e45780`: #1328's v3 builds for waves 1 and 2,
plus wave 3's and #1287's concepts.

Each member x decision's paired log-loss gain against the anchor and against #1306's chosen member, with its
one-sided 95% interval, per quarter and overall, its calibration by odds band and its rounds per fold are in the
private report `$HORSETRACK_DATA_DIR/reports/gbm-challenger/japan-gbm-challenger-v2-c19b20885e7bf5d6.md` and its
tables beside it; the development gains and their bounds are on each member's registry record. Which member the
frozen rule chose, whether it won and, if it did, the money row's return per ¥100 with its interval against the
matched bettor and cash are there too, withheld here (D21).

## Alternatives rejected and why

- **A rerun of the anchor on the 13-concept store first.** The owner paired this run against #1328's anchor on
  waves 1+2 (the same rebuilt store); the ridge on wave 3's families is #1321's.
- **Changing the members, the rounds grid or the fill handling.** The ticket keeps #1306's members (a later frozen
  version, same members unless a ticket changes them); refitting the fills inside each inner split is #1337's.
- **Selecting against #1306's member instead of the anchor.** #1306's rule reads the anchor rows; the second
  reference is reporting only, so the variants searched and the bar stay those of #1306.
- **Exporting only the chosen member.** The owner asked for every member's f, u and p with its fits.
- **Naming #1306's chosen member in the spec.** It is part of #1306's withheld outcome (D21); the reader takes the
  one member present in #1306's export and refuses a quarter holding two.

## What this rules out

Withheld (D21): the paired gains against either reference, their intervals, the calibration, the selection's
outcome and the money row (if it ran) are in the private report and the family's registry records; this public
report gives none, nor which way any comparison fell. Read against the frozen rule, the chosen member's BET
interval against the anchor decides whether these LightGBM configs on the 13-concept store beat #1328's ridge at
the winner on the development quarters 2021-Q1 to 2026-Q3; the `previous` rows say whether wave 3's families move
the same members against #1306's choice. None of it speaks for other configs, the forecast price (#1330), pools or
decisions, the quarters before 2021-Q1 or the holdout, and it is a single run (ledger).

## Leaderboard rows

One row per member x decision, unmeasured on the return (the comparison is a log-loss gain, recorded as a
development metric; D16 lists it unranked), plus the money row when the chosen member wins. Every row is built on
licensed sources, so it is listed by option id only, with no rank or figure (D21). The public
`docs/leaderboard/japan.md` is not regenerated by this PR.

- `japan-gbm-challenger-v2/depth3:BET`
- `japan-gbm-challenger-v2/depth3:T-3`
- `japan-gbm-challenger-v2/depth5_leaves15:BET`
- `japan-gbm-challenger-v2/depth5_leaves15:T-3`
- `japan-gbm-challenger-v2/depth5_leaves31:BET`
- `japan-gbm-challenger-v2/depth5_leaves31:T-3`
- `japan-gbm-challenger-v2/depth3_native_nan:BET`
- `japan-gbm-challenger-v2/depth3_native_nan:T-3`
- The money row, when it runs: `japan-gbm-challenger-v2/<chosen member>:BET:board_at_d:p_x_odds_ge_1`, an
  outcome-conditional record (#1336); whether it exists is part of the withheld outcome.

No committed registry summary is written for the family (`horsetrack japan gbm-challenger-v2` writes none): it
would show the money row's record or its absence. The records are in the registry under the data directory.

## Follow-ups filed

None new. Readers of this run's export: #1307 (the ridge+GBM blend), #1330, #1331 and the multi-pool tickets.
#1337 (titled "LightGBM challenger v2": fills refitted inside each inner split) would be a later version of this
family; the version number this run took (`-v2`) is pinned by #1338's tests and its frozen spec, so #1337's freeze
must take the next free one (`japan-gbm-challenger-v3`), whatever its title says.
