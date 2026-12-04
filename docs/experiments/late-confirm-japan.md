# Experiment report: does confirming the flag again at T-3 or T-2 on our logged days help? (Japan, #1073)

Ticket #1073 (epic #1022), Astra's test 10 under the shared protocol of #1068 to #1073. Family
`japan-late-confirm-v1`, module `research/late_confirm.py`, command `horsetrack japan late-confirm freeze|run`.
**Nothing is adopted** (D16, D17, D19): every extension, placebo, the incumbent, the selector and the combined C4
is a registry record and a leaderboard row; no holdout is opened and no stake follows.

**Every result figure is withheld (D21).** The incumbent's stack, its decision rows and the dividends are built on
JRA-VAN (and the stack stacks a JRDB member). This report gives the pre-registration, the coverage of our own
odds logs (which carry no licensed figure, as #1092's report gives them) and where each result is held; it gives
no return, interval, gain, sign or count of compared races or bets.

**Status: run, too few to resolve** (single run) on the local store on 2026-12-04 at git `3a8dce5`: the family
was frozen by `horsetrack japan late-confirm freeze` on 2026-12-01 (spec sha256 `2e87f5f8fc18...`, before any
scored read; a second `freeze` was a no-op), then `horsetrack japan late-confirm run`: 7 records, all scored, none
failed, no holdout day read (`LockedHoldout` never opened). By the frozen rule both extensions are unresolved: our
logs hold fewer updated races and meetings than the spec's minimum (Coverage). The private report is
`reports/late-confirm/japan-late-confirm-v1-af0e975d722ea343.md` under `$HORSETRACK_DATA_DIR`.

## Owner decisions used

- The owner's request of 2026-12-01: run Astra's test 10 before any further model training.
- The shared protocol: the frozen incumbent (#1045's watch-confirm on its flat member at ridge 100, no quadratic,
  `stack_c4_v2_flat_r100q0-t<k>`, k_w walk-forward, confirm m > 0.02), flat only (#1065), the decision-time rows
  (#1067), the ¥30,000 race-day cap before settlement (#1066), the 2N + 3 variant count, every variant on the same
  races, the meeting bootstrap, stability by year and fold, payout concentration.
- D7 (the meeting bootstrap, one-sided), D9 (the stack's walk-forward folds), D14 (holdout days dropped by name,
  `LockedHoldout` never opened), D16 and D17 (rank, not adopt), D19 (flat stakes, ¥100 per bet), D21.

## Hypothesis

Late information at T-3 or T-2 (the Win share innovation since T-6, cross-pool disagreement, pool growth and each
pool's age) improves the incumbent's already-flagged T-6 cohort on our own logged races enough to justify the
smaller data window. The null, the starting point: the update adds no return per ¥100 over the T-6 decision on the
same races. **Evidence against** (the ticket): too few distinct updates or meetings to resolve the question, or the
effect disappears under fetch-time eligibility.

## Method

- **Pre-registration.** `late_confirm.family_spec(confirm_spec())` is frozen on `japan-late-confirm-v1` before
  `run` reads a row or a log; `run` refuses (`FamilyNotFrozen`) unless the family is frozen with exactly that
  spec. Every choice below is on the frozen spec.
- **Data.** Our own odds logs, `odds_snapshots/jra/<day>/<VENUE>.jsonl.gz` (the VM copy for a venue the Mac
  lacks), read raw; never the JRA-VAN history boards. The incumbent's rows are #1068's decision-time rows (the
  flat member's out-of-fold p at T-11 and T-6 with ln q_proj, outcomes and dividends). Holdout days are dropped by
  name from both before any read.
- **Boards by fetch time.** Each pool's board at post - k is `late_window.board_at`'s: the latest capture whose
  rows of that pool were fetched (fetched_utc, else snapshot_utc) at or before post - k. `frame/blocks/logs.py`'s
  assembled late board, which takes rows fetched up to the post, is never used.
- **Inputs at an update** (`update_inputs`): `updated` (the Win board at post - k has a later page clock than the
  one at post - 6), `innovation` (ln q_k - ln q_6 on the two Win boards, NaN without an update, so no update is
  never a zero move), the cross-pool disagreement (`late_panel`'s Place, Quinella and bracket marginals less Win's
  Harville ones at k), `pool_growth` (ln of the Win pool total at k over the one at T-6, NaN without an update)
  and each pool's page age.
- **The variants (N = 2 updates, 2N + 3 = 7).** `incumbent|t6`, #1045's T-6 bets. Per update k in {3, 2}:
  `extension|t<k>`, the incumbent's T-6 bets re-confirmed at T-k, a bet with an update kept when m + innovation >
  0.02 (the projected T-11 to T-6 move plus the observed T-6 to T-k innovation), a bet without one standing; and
  `placebo|t<k>`, the same rule with the innovation permuted among the race's runners priced at k. `selector`: per
  stack fold the extension with the best return over its earlier folds' bets (at least n_min), else the T-6
  decision. `c4`: per bet the latest fresh update of all, kept when m + innovation > 0.02 and the mean measured
  cross-pool disagreement is not negative. #1045's 1,253 rule variants and exploratory reads are inherited and
  added to every row's variants searched.
- **Scoring.** Every variant on the same compared races: the logged development races with a T-6 Win board and
  the incumbent's rows at T-11 and T-6. Win ¥100 at the final dividend, a runner scratched after the decision
  refunded, capped at ¥30,000 per race day before settlement. Pairings (variant less against, per ¥100, one
  meeting bootstrap for both sides): each extension, the selector and C4 against the incumbent; each extension
  against its placebo.
- **Coverage, reported apart.** Per k, over the logged development races with a T-6 Win board: races, meetings
  (race day x venue), updated races, their meetings and the operational availability (updated races / races). An
  extension is resolved only with at least 100 updated races in at least 10 meetings; fewer is an outcome.

## Coverage (our own logs; no licensed figure)

Four logged development days: 2026-11-21 and 2026-11-22 (Kyoto), 2026-11-28 (Tokyo and Kyoto), 2026-11-30 (Tokyo,
the VM copy), as in #1092. None of them is a holdout day.

| | races | meetings | races with a Win board updated after T-6 | their meetings | availability |
| --- | --- | --- | --- | --- | --- |
| T-3 | 57 | 5 | 57 | 5 | 1.000 |
| T-2 | 57 | 5 | 57 | 5 | 1.000 |

60 logged races were read, 57 of them with a Win board at post - 6. Every one of those 57 had a fresher Win board
by post - 3 and by post - 2, so the logger's operational availability on these days is complete; what is short is
the number of days. **Both extensions are unresolved by the frozen rule**: 57 updated races in 5 meetings at each
k, against the spec's 100 in 10.

The compared races are a smaller set than these 57: the incumbent's flat member and decision rows end at the last
JRA-VAN build (2026-11-23), so only the Kyoto days of 2026-11-21 and 2026-11-22 enter the comparison, and only the
flat races with the incumbent's rows at both checkpoints. Their count, the incumbent cohort's bets, how many had a
fresh update and how many each extension dropped are in the private report (D21).

## Variants tried

One run, 2026-12-04, git `3a8dce5`, spec sha256 `2e87f5f8fc18...`, development folds only: 7 records in
`japan-late-confirm-v1`, all scored, none failed: `incumbent|t6`, `extension|t3`, `placebo|t3`, `extension|t2`,
`placebo|t2`, `selector`, `c4`. Each one's return per ¥100 with its one-sided meeting-bootstrap interval, the
pairings with their intervals, the selector's picks, the incumbent's k_w by fold, the stability by year and fold
and the payout concentration are in the private report (D21). On a compared set this small, some variants and
pairings are unmeasured (no bet, or no interval); which ones is in the private report and on each row.

## Alternatives rejected and why

- **`frame/blocks/logs.py`'s late board.** It takes rows fetched up to the post, so a board fetched after
  post - k would count as known at T-k.
- **Fitting a stage on the logged races.** Four logged days cannot fit one out of fold; the extensions are fixed
  rules frozen before any read.
- **Mixing the JRA-VAN history into the comparison.** Its boards stop at about T-6 and its availability differs
  from the logger's; logger coverage is never mixed with it.
- **One observed T-11 to T-k move.** The incumbent confirms on the projected T-11 to T-6 move; the extension adds
  the observed T-6 to T-k innovation to it rather than replacing it, so the T-6 decision is the k = 6 limit.
- **Loosening the resolution minimum to get a result.** It is frozen on the spec; too few is an outcome.

## What this rules out

Nothing. Both extensions are unresolved by the frozen rule (57 updated races in 5 meetings at each k, against 100
in 10), which the ticket names as evidence against the hypothesis on today's data: the logged window is too small
to resolve it. The logger's availability at T-3 and T-2 was complete on these days, so the limit is the number of
logged days and the incumbent's coverage of them, not the fetch-time rule. The variants' figures are in the private
report and are a description of a handful of races, not an estimate. Nothing is adopted or rejected (D19).

## Leaderboard rows

`leaderboard_backfill` reads the family as #1068's move-interaction records (selection `predicted_final@T-6` for
the incumbent, `decision_time` for the rest): 7 Win rows `japan-late-confirm-v1/<variant>` and 6 descriptive
pairing rows `japan-late-confirm-v1/<variant>/vs:<against>` (each extension, the selector and C4 against
`incumbent|t6`; each extension against its placebo), never ranked. Each row's variants searched is the family's 7
plus #1045's 1,253. All are withheld (D21) and some are unmeasured. The public `docs/leaderboard/japan.md` is not
regenerated in this change: run on the shared local registry it would also list other tickets' uncommitted
families; the option ids join the public list at the next regeneration.

## Follow-ups filed

- #1110: Re-run the late-confirm family once the logs reach its frozen minimum (and the incumbent covers the
  logged days).
