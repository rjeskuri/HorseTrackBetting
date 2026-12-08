# What failed (Japan), as of 2026-12-05

A reading aid, written under the keep-everything rule: nothing here is deleted or excluded from the record.
Every run stays in the registry (`$HORSETRACK_DATA_DIR/registry/japan.jsonl`) and on the leaderboard, ranked.
Start from [golden.md](golden.md); this file only saves re-testing a dead formulation.

- **Dead** means a decisive negative under a proper test: walk-forward at the final price, or a look-ahead
  ceiling that still loses. "Not significant" alone is never dead.
- **A line kills a formulation, not its inputs.** An input is not rejected because one policy or one member
  built on it failed. Most inputs below were never tried inside a single model on a shared feature layer
  (golden.md, section 5).
- **Figures.** Public-data results (netkeiba, JRA pages) are in the ledger rows of the ticket named. Results
  built on JRDB, JRA-VAN or Team-Nave are withheld (D21) and live in the private reports named, under
  `$HORSETRACK_DATA_DIR/reports/`. Takeout makes "do nothing smart" lose about a fifth of the stake in Win.

## Dead formulations

Market calibration and price rules (public data, ledger rows):

- #77, #275 (`japan-crowd-calibration-final-win`): Shin de-vig as the crowd's probability. Loses to plain
  normalisation out of fold and over-corrects the tail. Reopen: never as the baseline; normalised q with D4's
  spline is the baseline.
- #87 E9, #114 (`japan-calibrated-market-final-win`): calibration as the source of overlays. The calibrated
  market never moves a runner far enough above its price to bet. Reopen: only with a new input beside the price.
- #82 (`japan-family-l-floor-tail-favourite-v5`): floor, tail and favourite-avoidance rules L2, L3, L7. No
  option returns above its stake at the final price, look-ahead included; L3's gain over its comparator is real
  but the filtered strategy still loses (a loss-avoidance row under D18). Reopen: a rule read at decision time
  that a model, not the price alone, selects.

Exotics (all look-ahead ceilings that still lose):

- #131 (`japan-131-exacta-category-v2`, `-b1-v2`, `-b3-v3`): exacta category boxes around the favourite. Every
  box returns close to the payout rate; nothing near cash. Reopen: a decision-time model of the exacta pool.
- #459 (`japan-c5-exotic-dividends`, `-per-ticket`): the C5 exotic model's top combination in every pool.
  Every pool loses; the pools' own dividends beat the model on log loss except Place, whose gain vanishes per
  ticket. Its "Trio and Trifecta gain is a multiple of Win's" claim flips sign with the ordering. Reopen: a
  better Win model first; exotics are derived from it.
- #81 (`japan-family-l-exotic-pool-choice`): pool-choice swaps (quinella to exactas, same-bracket bracket
  quinella, market-order trifecta). Every option still loses to cash; the swaps only change how much.

Form, ability and handicapping members, as stage-2 terms at the final Win price (public data, ledger rows):

- #91 (`japan-c2-rating-final-win`): dynamic horse rating. Negative weight in every fold given the price.
- #93 (`japan-c2-interactions-final-win-v2`): interaction blocks (horse x jockey, trainer x track, aptitude,
  transfer, trainer debut). Every upper bound too small to matter; top-tail bets lose.
- #573 (`japan-debut-prior-segments-final-win`): trainer debut prior by segment. No gain in any segment.
- #347 (`japan-c3-p-speed-final-win`): p_speed with normal errors. No measurable gain (Student-t version
  unresolved, #651).
- #538 (`japan-c2-lineage-e37-netkeiba-v3`): lineage prior. Helps the member alone, adds nothing at the price.
- #219 (`japan-handicap-speed-96-final-win-v2`): handicap and speed score. No gain shown over the price.
- #98 (`japan-c4-meld-final-win`): the public C2 meld. Its gain comes with negative weights; top bands lose.
- #348 (`japan-same-day-bias-final-win`): same-day draw and style bias as a member. No gain over the price.
- #305 is real (the race-time model predicts top-3 time), but no horse-level speed member above beats the price.
  Reopen any of these: only inside one model on a shared feature layer, never as a stand-alone member.

Members and stacks as Win bettors (licensed data, figures withheld):

- #810, #811, #821, #824, #828, #830 (`japan-mining-*-confirmation`): money flow, market form, cross-pool,
  same-day, layoff and draw members betting alone at p / q_proj >= k at T-6. Each loses to cash at its
  bulk-volume threshold with the upper bound below cash; money flow's bets did not separate from its placebo.
  Figures: `reports/mining/*-confirmation-*.md`, market form's at
  `reports/japan-mining-market-form-v1-confirmation-3955421915c7f448.md`. Reopen: these as inputs to one model
  (unresolved below), not as bettors.
- #835, #1160 (`japan-ensemble-c4-v3`, the `stack_c4_v2` comparator rows): the v2 stack on the
  projected-dividend rule. Loses to cash on few scored quarters. The weakest "dead" here (short history), but it
  is what the live pointer still names. Figures: `reports/ensemble/japan-ensemble-c4-v3-8024ec563a2257a8.md`.
- #812, #835: the unadjusted rule p / q >= k as a value test. It ignores takeout, boosts and breakage; #1160's
  p x projected final dividend >= 1 + margin replaces it.

Late board and timing (licensed data, figures withheld):

- #1134 (`japan-flag-timing-v2-flat2`): the stack's flag at every minute T-15 to T-1 on Team-Nave boards. No
  playable row clears cash and both nulls ("Leads: none"); on history many races have no board out in time at
  T-3 or T-2. Figures: `reports/flag-timing/japan-flag-timing-v2-flat2-e980cc1bb4c7bbe2.md`. Reopen: forward
  shadow days of a timed policy (#1153), never a further checkpoint search on history.
- #1135 (`japan-nowcast-tn-v2`; v1 superseded: it trained and bet on repeated boards): a learned final-price
  forecast used as the betting price. Every learned variant bets worse than the random walk (the decision board
  itself); as a forecast it is a separate question, reported apart. Figures:
  `reports/nowcast-tn/japan-nowcast-tn-v2-1dc88ab595a2-20261205T022712Z.md`. Reopen: no; use the board. The
  forecast question is measured by #1293 (`japan-final-odds-forecast-bet-v1`: the whole store's residual on the
  random walk at BET, `docs/experiments/final-odds-forecast-japan.md`, figures in `reports/final-odds/`); the
  betting-price question is #1294's, on that study's exported forecast.
- #792 (owner decision 3a, 2026-11-29): JRA-VAN history captures stamped at T-1 and T-0 are post-close. Any
  result that read them as a pre-off board is look-ahead; history checkpoints are T-11 and T-6 at stamp plus lag.
- #832 (`japan-tyb-lag-v1`): the release-lag study gave JRDB TYB no release rule, so TYB stays a label,
  never an input at t. Reopen: a measured release time per delivery.

## Unresolved, not dead

Do not cite these as failures.

| Idea | Ticket, family | Why unresolved | What resolves it |
|---|---|---|---|
| JRDB indices as a member | #823, #1042, `japan-mining-jrdb-v2-confirmation` | the leading candidate (golden.md, section 1), on few bets and few scored quarters | forward shadow days; #1172, #1143 |
| Stack v3 | #1160, `japan-ensemble-c4-v3` | scored on the last quarters only (the 5-season rule) | #1172 (8-quarter warm-up), #1143 (members from 2003) |
| Mining features as inputs (flow, form, cross-pool, absorption, draw, layoff, same-day, debut) | #810-#830 | measured only as stand-alone bettors and by v3's leave-one-out, which has no interval | one model on a shared feature layer (#1188, then the model discussion) |
| Watch and confirm (flag at T-11, bet at T-6 if money confirms) | #1045, #1148, `japan-watch-confirm-p2(-flat)` | protocol 2 overturned the old leads, but its flat incumbent export held only debut and maiden races | #1180, then #1173 on v3 |
| Board shape | #1072, `japan-board-shape-p2` | same incumbent export as above | #1180 |
| Move x r11 interaction | #1068, `japan-move-interaction-p2` | same export; placebo leg and reform contrast unmeasured | #1180, #1101, #1100 |
| Cross-pool lead, absorption interactions, late innovation | #1071, #1069, #1070 | protocol 1 only (capped, v2 stack, few quarters) | #1099, #1122, protocol-2 reruns on v3 |
| Confirmation again at T-3 or T-2 | #1073, `japan-late-confirm-v1` | fewer logged races than its frozen minimum | #1110 as logs accrue |
| Exacta E2 rules, favourite-first avoidance | #281, #282 | n = 0: no development day with logged exacta boards | logged exotic boards (#833 after 12-12) |
| GBM v2 (the owner's ten packs) | #1025 | coded, never run | #1125 |
| Debut and maiden segment stack, comparables | #1033, #1007, #1013 | never run (no `comparables_v1`) | #1009, #1013 |
| Same-race and day hedges | #1029, #1030 | no run on record | the plan ledger; #833 |
| Co-placer E15 at decision time | #83, #1028 | built on the pre-#1067 stack; steps 2 and 3 never scored | #1087, #1061 on v3 |
| Ability, competition, form bands net, Family P, spread scan, cross-pool v2, JRDB 10am board, board vs final | #92, #531, #474, #462, #503, #562, #84, #103 | figures and signs withheld; no verdict recorded in the repo | read the private leaderboard rows; record a ledger verdict |
| p_speed with Student-t errors | #651 | underpowered | #651 |
