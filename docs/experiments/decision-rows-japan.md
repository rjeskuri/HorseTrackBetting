# Experiment report: the members and the v2 stack re-run on decision-time rows (Japan, #1067)

Ticket #1067 (epic #790). Astra's finding of 2026-12-01 at `4c828e9`: the T-11 and T-6 frames that every mining
member, the gradient-boosting members, the v2 stack and #1045's watch list read normalised `ln_q_proj` and every
board share over the race's eventual starters, a field known only after the decision. A favourite scratched after
T-11 raised every other runner's T-11 share. This PR builds the frames from the runners known at T-k and re-runs
every family that read them, on its already-frozen spec. **Nothing is adopted** (D16, D17, D19): each re-run is a
new set of registry records beside the earlier ones, which stay in the record; no holdout is opened, no stake
follows and the live pointer (`models/japan/v0/current.json`) is not moved.

**Every figure is withheld (D21).** The boards, the frames, the members and the dividends are built on JRA-VAN
(and JRDB for `jrdb_v1`). This report says what changed, what was re-run and which registry records and private
files hold each result; it gives no return, interval, gain, count of races, runners or bets, share or sign. The
incidence of late scratches is in the private reports and the frame's meta file only.

## Owner decisions used

- The owner's instruction of 2026-12-01 ("File and fix the bugs now") on Astra's P1 finding.
- D7 (the meeting bootstrap), D9 (walk-forward folds of `config/folds.yaml`), D10 as amended (the era term, the
  full-era nowcast), D14 (holdout days dropped by name, `LockedHoldout` never opened), D16 and D17 (rank, not
  adopt), D19 (flat ¥100 stakes), D21.

## Method

- **Decision rows** (`37c1b5a`). A row at T-k is a runner of the field as known at T-k: a starter, or a runner
  priced on the T-k Win board. A runner on the T-k board that did not start (scratched after T-k) stays a row
  with `starter` False: won False, `ln_q_final` and `win_dividend` NaN, its features and `ln_q_proj` as at T-k.
  A runner scratched before T-k (on no T-k board) is no row. `ln_q_proj` and every board share are normalised over
  the T-k decision rows; `ln_q_final` over the starters.
  - `money_flow.harness_frame` (read by the board-flow, cross-pool, absorption, layoff, draw, same-day, debut and
    JRDB families) keeps the late-scratched runners and drops the earlier ones, and a race with no starter (no
    result in the store yet), which has no outcome (`b6410c8`).
  - `market_form_run.load_frame` (#811's cached mining frame, read by `form_ae_v1`, the gbm members, the stack and
    #1045) adds, from the first scored fold's start (`PROJ_START`, 2020-01-01), the card rows with no run that are
    priced on a projected T-k board (`market_form.load_entries`), in a race with a run (`b6410c8`). Before
    `PROJ_START` the frame has no board and
    its rows are the starters, unchanged. `FRAME_BUILD` is in the cache key, so the cached frame is rebuilt.
  - The draw and same-day real frames read the card's final `is_scratched` as known at T-k (a runner on the T-k
    board stays in the field).
- **Fit and prediction.** Every fit (discovery, confirmation, the stack, the gbm members, the live fit) uses the
  starters only, its within-race softmax over them; every prediction covers every decision row, normalised over
  the T-k field.
- **Settlement.** A Win bet on a runner scratched after its decision is a refund (its stake returned, never a win
  or a loss), counted as `n_refunds` in every table and record with bets (`mining.win_bets`, `win_payout`; the
  stack, the gbm members and #1045 settle through them).
- **Incidence.** `market_form_run.load_frame` counts, per checkpoint and race year, the races and runners where a
  scratch after T-k changed the T-k field (`late_scratch_races_t<k>_<year>`, `late_scratch_runners_t<k>_<year>`)
  into the frame's private meta file and frame report.
- **Records.** Every re-run record names the fix in its `data_builds` (`{"decision_rows": "#1067"}`,
  `mining.DECISION_ROWS_BUILD`, `b8b063d`). Under the registry's rule an added build is a new variant, so each
  re-run family's registry size counts the pre-fix and the post-fix runs as different variants; each row's
  `variants_searched` on the leaderboard is still its own search (`params['variants_searched']`), unchanged.
- **No re-freeze.** Every spec body is unchanged: the frozen hashes recomputed from the code match the registry
  before any re-run (32 families, 0 mismatches), and each confirmation, the gbm run, the stack and #1045 refuse to
  run on any other spec.

## Hypothesis

The fix changes only the races where a runner priced at T-k did not start: their decision rows gain that runner,
their `ln_q_proj` and shares are renormalised over the T-k field, and a bet on the scratched runner is possible
and settles as a refund. Starting from the null, we expect every re-run member's and the stack's walk-forward rows
to move little and to keep their rank order; a large change in a member's return or log-loss gain would show that
its earlier rows leaned on the starters known only after the decision.

## Variants tried

No variant is new: every re-run repeats its family's frozen grid. Every record is in the private registry; the
committed summaries under `docs/experiments/registry/japan/` show each run's identity and `withheld (licensed
source)`.

- **Members** (each 2 runs, real and placebo, x T-11, T-6 x k {1.1, 1.25, 1.5, 2}: 16 records):
  - `form_ae_v1`: `japan-mining-market-form-v1-confirmation`, 16 scored.
  - `board_flow_v1`: `japan-mining-money-flow-v1-confirmation`, 16 scored.
  - `board_crosspool_v1`: `japan-mining-cross-pool-v1-confirmation`, 16 scored.
  - `board_absorption_v1`: `japan-mining-absorption-v1-confirmation`, 16 scored.
  - `draw_v1`: `japan-mining-draw-v2-confirmation`, 15 scored and 1 failed (`real@T-6|k1.1`: a winning bet with
    no WIN dividend in the store), the same record that failed in the family's first run.
  - `same_day_v1`: `japan-mining-same-day-v1-confirmation`, 16 scored.
  - `layoff_v1`: `japan-mining-layoff-v1-confirmation`, 16 scored.
- **Gradient-boosting members:** `japan-ensemble-gbm-v1`, the 8 `gbm_<variant>_v1` x real and placebo x T-11, T-6
  x 4 k: 128 records, all scored.
- **Stack:** `japan-ensemble-c4-v2`, 48 grid records scored and the 2 missing-member records failed as before
  (`debut_v1`, `jrdb_v1`: no out-of-fold export); `japan-ensemble-c4-v2-loo`, 30 records scored. `stack_c4_v2`
  re-exported; the live fit and `current.json` untouched.
- **#1045's watch list:** `japan-watch-confirm-v1`, 873 records, all scored; its six grid members
  `stack_c4_v2_r<ridge>q<0|1>-t<k>` and its bet ledger rewritten.
- **Repeated discovery:** market-form's `run` is the family's only command and repeats discovery: 30 + 30 records
  in `japan-mining-market-form-v1-discovery` and `-placebo-discovery`, the same variants on the same frame (the
  fix adds no row before `PROJ_START`), and its confirmation body re-frozen as a no-op.
- **Superseded:** a first market-form re-run at `b8b063d` (16 confirmation records and 60 discovery records) read a
  race day whose results were not in the store yet as late scratches; `b6410c8` leaves races with no result out
  and its re-run supersedes it. Both stay in the record.
- **Not re-run:** `debut_v1` (`japan-mining-debut-v1` has never run: no frozen family) and `jrdb_v1` (its
  confirmation spec is frozen but has never been scored: a first run that an earlier session stopped after its
  fits outran the session, not a re-run of a result on the old frame).

## Run

At git `b6410c8` (the source fix `37c1b5a`, the build name `b8b063d`, races with no result `b6410c8`) on
2026-12-01, development days only: no holdout day file or day read, `LockedHoldout` never opened, no
`holdout_log.jsonl` written. The re-runs ran at `b6410c8`, before #1066's race-day cap and #1065's flat-only
default reached this branch: their records carry no `day_cap` params, their returns are uncapped, and
`stack_c4_v2`'s export is the all-race one (what #1065's `--no-flat-only` runs). One heavy job at a time, each a
fresh process:

1. `uv run horsetrack japan market-form run`: rebuilt #811's cached frame (new cache key from `FRAME_BUILD`), the
   frame report with the incidence counts, discovery, the confirmation and `form_ae_v1`; exit 0 in about 14
   minutes, 2.9 GB peak resident.
2. `uv run horsetrack japan mining <family> confirm --last-year 2026` for money-flow, cross-pool, absorption, draw,
   same-day and layoff, in that order: each exit 0 in 10 to 33 minutes, at most 2.6 GB peak.
3. `uv run horsetrack japan ensemble-gbm run`: exit 0 in about 110 minutes, 2.3 GB peak.
4. `uv run horsetrack japan ensemble stack --v2`: exit 0 in about 16 minutes, 1.7 GB peak.
5. `uv run horsetrack japan watch-confirm run`: exit 0 in about 42 minutes.
6. The committed summaries of the thirteen re-run families by `write_summary`
   (`studies.ability.write_committed_summary`, restricted to them), and `uv run horsetrack japan leaderboard
   --public`.

Before any re-run, every spec body was recomputed from the code at `b8b063d` and at `b6410c8`: the 32 frozen
families checked match their registry hashes (0 mismatches), and each command refuses any other spec. The member
files and #1045's ledger as they stood before the re-runs are kept privately (`features/japan/members-pre1067/`,
`reports/1067-reruns/`). Private outputs under `$HORSETRACK_DATA_DIR/reports/`: the comparison of every re-run
with its family's pre-fix run and the incidence by year (`decision-rows-japan-1067.md`), the frame report
(`japan-mining-market-form-v1-frame.md`), each family's confirmation report, the gbm, stack and watch-list
reports, and every re-run's record ids (`1067-reruns/record-ids.txt`).

## Alternatives rejected and why

- **Dropping the races with a late scratch.** It would remove exactly the races where the field changed after the
  decision, so the rule would be scored on races a bettor could not pick out in advance.
- **Settling a late scratch as a loss.** JRA refunds a scratched runner's tickets; a loss would understate every
  rule that backs a runner who later scratches.
- **Re-freezing the families with the new frame text.** The frozen specs hold the modeling choices; the fix
  corrects how the frame is read at the decision time and changes no choice, so each family re-runs on its own
  frozen spec, and the earlier runs stay in the record beside the re-runs.
- **Naming the fix in the discovery records.** Market-form's `run` repeats discovery on a frame the fix leaves
  unchanged before `PROJ_START`; an added build there would double the discovery family's variant count for an
  identical read, so those records keep an empty `data_builds` and are another run of the same variants.

## What this rules out

The re-run records hold, per member, checkpoint, run (real, placebo) and k, the walk-forward return per ¥100 with
its one-sided meeting-bootstrap interval, the log-loss gain and the refund count; figures withheld. Beside the
earlier records they measure how much each row moved once the boards are read at their true times. This is a
measurement, not a verdict: nothing is adopted or rejected.

How the earlier rows leaned on the look-ahead, found after the re-runs by reading the code against the private
comparison (`decision-rows-japan-1067.md`): before #1067, `money_flow.harness_frame` normalised `ln_q_proj` over
the whole T-k board but kept only the starters as rows, so each member's within-race softmax p summed to one over
the starters while their projected chances summed to less in a race with a late scratch. Every starter's ratio
p / q_proj in such a race was raised by one over one less the scratched runner's T-k share, and the Win rule
p / q_proj >= k could pick those races for that reason. The families on that frame (board flow, cross-pool,
absorption, draw, same-day, layoff) are the ones this mechanism reaches; #811's frame normalised both sides over
the starters, so its look-ahead was in the shares. The private report gives, family by family, the bets before
and after, the refunds and the largest changes, and a check of where the earlier bets fell.

## Leaderboard rows

The re-runs add no new option id. `rows_from_registry` keeps each option's latest row in append order, so every
re-run row replaces its option's pre-fix row on the leaderboard, and the earlier records stay in the registry:

- `japan-mining-<family>-v1-confirmation/<real|placebo>@T-<k>|k<k>` for each re-run mining family (members as
  kind `member`, placebos as `comparator`), `japan-mining-draw-v2-confirmation/...` for `draw_v1`;
- `japan-ensemble-gbm-v1/<variant>|<run>@T-<k>|k<k>`;
- `japan-watch-confirm-v1/<variant>` and its `/vs-watch-only` pairings.

Built on JRA-VAN (and JRDB), they are listed by option id only, unranked (D21), in the private
`reports/leaderboard-japan.md` and in the public `docs/leaderboard/japan.md`. The stack's own family
(`japan-ensemble-c4-v2`) still has no leaderboard adapter (#835's follow-up).

## Follow-ups filed

Filed as proposed tickets under epic #790:

- #1087: re-run `japan-plans-v2` (#835) and `japan-coplacer-refine-v1` (#1028) on the decision-time
  `stack_c4_v2`, with its live fit when the owner moves the pointer. They read only the stack's export, not the
  frames, and their rows still rest on the pre-fix stack.
- #1088: the bracket look-ahead in `predicted_final_inputs.py`, which leaves a runner with the final
  `is_scratched` out of its bracket.
- #1089: tests for the draw and same-day `declared_at` reads and for watch-confirm's refund path, and the
  remaining edges below.
- Already open: #1042, `jrdb_v1`'s first confirmation run (`horsetrack japan mining jrdb confirm --last-year
  2026`) on the fixed frame, in a session long enough for its fits.

The remaining edges, and what this PR already pinned:

- `same_day_v1` predicts no race where a runner scratched after T-k has a null same-day feature (the family fills
  no nulls), and the v2 stack, which needs every member, drops those races.
- From the source fix's audit: the layoff, debut and JRDB `fill_unknown` race means include runners scratched
  before T-k; same-day's `expected_styles` gives a scratched past run a style-lag slot; the live
  `weight_vs_standard_kg` in `ensemble_live` is over the T-k board's runners while training uses the starters plus
  any board's runners; `plans_run` and `predicted_final_inputs` leave a runner with the final `is_scratched` out of
  its bracket (a look-ahead); #1024's level-1 member exports are starters-only, so a stack using them with
  `absent="drop"` would drop every race with a late scratch.
- Done in this PR: `c7fa73e`'s `test_a_race_with_no_result_yet_has_no_rows` (`test_market_form_run.py`) and
  `test_a_race_with_no_result_yet_has_no_rows_in_the_harness_frame` (`test_money_flow.py`) pin a race with no
  result yet (no starter) out of the decision rows (`b6410c8`).
