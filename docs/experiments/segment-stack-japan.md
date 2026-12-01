# Experiment report: a debut and maiden segment stack, and its plans against the all-race stack (Japan, #1033)

Ticket #1033 (epic #1022). Owner, 2026-11-30: a race type that earns its own members gets its own stack, debut and
maiden first; other races stay on the all-race stack. The C4 offset stack of #812 and #835, fitted only on the
races labelled debut or maiden at the checkpoint, as `japan-ensemble-c4-seg-debut-maiden-v1` exporting the member
`stack_seg_debut_maiden_v1`, and #816's plan grid on it as `japan-plans-seg-debut-maiden-v1`, each variant paired
with the same plan built from the pointer's all-race stack `stack_c4_v2` on the same races. **Nothing is adopted**
(D16, D17, D19): every stack grid point, every plan, every placebo twin and every pairing is a registry record and,
for the plans, a leaderboard row; no holdout is opened and no stake follows.

**Every figure is withheld (D21).** The members, the frame, the labels' boards and the plans are built on JRA-VAN
boards, prices and dividends. This report says what is pre-registered and what each run records where; it gives no
value, interval, sign or count from them.

**The run of record is pending.** This pull request lands the code, the frozen specs and the commands. The run
happens on the owner's machine, where the member exports, the master frame and the per-fold fits live; its records,
private reports and bet ledger are listed below by family and command, and this report gains a "Run" section when it
has happened.

## Owner decisions used

- 2026-11-30 (#1007, #1022 "Owner answers, second round"): debut and maiden races get their own stack, the
  all-race members plus the debut and maiden members (`debut_v1`, #827; `comparables_v1`, #1013); no other race
  type has its own members, so no other segment stack.
- Epic #790, decisions 2 and 6: one stack of every member, `provisional` until the four input groups are in.
- D9 (walk-forward folds of `config/folds.yaml`, the joined training window's five-season minimum), D7 (the meeting
  bootstrap), D10 as amended (the era term), D14 (holdout days refused), D16 (leave one member out), D19, D21.

## Method

- **Segment labels.** #1023's `research/race_types.py`: a race is in the segment at T-k when `segment_labels`
  labels it `debut_maiden` "yes" at T-k, that is when its card's race_class is a DEBUT or MAIDEN class
  (`config/race_types.yaml`: class groups `debut` and `maiden`). On history the stack reads `history_labels`, the
  master frame masked at post - k, so a class not yet known at T-k labels "unknown" and the race is out there; the
  plans read `segment_labels` of the race's card and its T-k board. The final board is never read for a label.
- **Pre-registration.** `ensemble.spec_body(ensemble_spec(**ensemble.SEGMENTS["debut_maiden"]))` is frozen on
  `japan-ensemble-c4-seg-debut-maiden-v1` by `horsetrack japan ensemble stack --segment debut_maiden` before any
  member row is joined to an outcome. Its body is v2's with the key "segment" ([["debut_maiden", "yes"]]),
  "absent": "zero" (#1026), its own members, ticket and seed (1033); v1's and v2's frozen bodies are byte-for-byte
  unchanged (a spec without a segment has no such key). `plans_run.family_spec(**plans_run.SEGMENTS["debut_maiden"])`
  is frozen on `japan-plans-seg-debut-maiden-v1` by `horsetrack japan plans-run freeze --segment debut_maiden`
  before `run --segment debut_maiden` reads a race; it carries the segment rule, the class bands it reads and the
  pairing against `stack_c4_v2`. v1's and v2's plan specs are unchanged.
- **Members declared** (`ensemble.SEGMENTS["debut_maiden"]`): v2's seventeen (board `board_flow_v1`,
  `board_crosspool_v1`, `board_absorption_v1`, `draw_v1` and the eight `gbm_<variant>_v1`; form `form_ae_v1`,
  `debut_v1`, `layoff_v1`; JRDB `jrdb_v1`; same-day `same_day_v1`) plus `comparables_v1` in the form group. A
  declared member with no out-of-fold export is missing, a failed record of the family with its reason, as in v2.
- **Stack** (v2's, on the segment's rows): per checkpoint T-11 and T-6, the frame's rows of the races in the segment
  at that checkpoint joined to the members under absent "zero" (a race a member does not cover is kept at that
  member's logp 0), the D9-eligible walk-forward folds, the offset C4 meta-model at ln_q_final on each fold's
  training rows and its test rows predicted at ln_q_proj, over ridge {1, 10, 100} x quadratic {no, yes}; the first
  point is exported as `stack_seg_debut_maiden_v1-t<k>`. Rows: Win ¥100 on p / q_proj >= k for k in 1.1, 1.25,
  1.5, 2 at the final dividend with the one-sided meeting bootstrap; D16 per stacked member in `-loo`.
- **Plans.** #816's study on the segment stack's p, at T-k only on the races in the segment at T-k; each grid
  variant is also built from `stack_c4_v2-t<k>`'s p on exactly the races the segment family scored at T-k, and the
  segment variant's return per ¥100 less that plan's, both over their own bets on those races, with one meeting
  bootstrap for both sides (`member_filter.paired_gain`), is recorded on the variant's record as
  `gain_vs_against_per_100`. The bet ledger: `horsetrack japan plans-run ledger --family
  japan-plans-seg-debut-maiden-v1` (#1023).
- **Live.** `horsetrack japan ensemble fit-live --segment debut_maiden` fits the first grid point on every
  development race of the segment; it never touches current.json's "ensemble" entry. It writes the entry
  "ensemble_segments" -> "debut_maiden" only when every member fitted has a live fit at T-11 and T-6; until then
  the fit file is written, no entry is, and the run's records name the members without one (`no_live_fit`).
  `models/v0/loader.py` loads the entry (its absence is harmless) and `board/ensemble_live.entry_for` gives a race
  labelled debut_maiden "yes" the segment's fit and every other race the all-race fit.

## Hypothesis

The all-race stack already carries what a debut and maiden stack would: on debut and maiden races, the segment
stack's walk-forward log-loss gain over the final price is no larger than the all-race stack's, no Win row's
interval excludes the crowd's own return, and no segment plan returns more than the same plan on `stack_c4_v2` on
the same races (the null, the starting point). A segment plan whose paired gain's lower bound is above 0, or a
debut or maiden member whose leave-one-out delta is clearly positive inside the segment, would show that these
races carry information the all-race stack dilutes.

## Variants tried

None yet: the run of record is pending. When it runs, each of these is a registry record, failures included:

- `japan-ensemble-c4-seg-debut-maiden-v1`: 6 grid points x 2 checkpoints x 4 k = 48 rows, plus one failed record
  per declared member without an export (`comparables_v1` until #1013 has run);
- `japan-ensemble-c4-seg-debut-maiden-v1-loo`: one per stacked member x checkpoint;
- `japan-ensemble-c4-seg-debut-maiden-v1-live`: one per checkpoint, naming the members without a live fit;
- `japan-plans-seg-debut-maiden-v1`: 66 plans x 2 checkpoints x real and placebo = 264 records, each real variant
  with its gain over `stack_c4_v2` on the same races and, for cover + upside, over upside only.

## Alternatives rejected and why

- A segment flag inside the all-race stack (one stack, a debut x member interaction): it shares the all-race
  fit's ridge and folds, and the owner asked for a stack per race type with its own members.
- Labelling a race by its final board or its result: a leak; the labels are the decision-time ones of #1023.
- Pairing on every race either stack scored: the comparison the owner asked for is the same races, so the
  all-race plan is built only on the races the segment family scored at that checkpoint.
- Dropping a race the debut member does not cover: absent "zero" (#1026) keeps it, so the segment's race count
  does not depend on member coverage.

## What this rules out

Nothing yet. After the run: the measured rows against the null and their placebo twins, and each pairing against 0,
cited by registry family and private report only (D21). Nothing is adopted or rejected (D19).

## Leaderboard rows

`japan-plans-seg-debut-maiden-v1/<variant>` for every plan variant x checkpoint and its `placebo:` twin, and
`<variant>/vs-upside-only` for each cover + upside pairing, read by `leaderboard_backfill` like every
`japan-plans-*` family, each with segment `debut_maiden:yes` (the records' params['segment']) where v1's and
v2's say `all`; withheld (D21), unranked here. /best (`board/plans_live.py`) offers such a row only for a debut
or maiden race, built on the segment entry's fit, and only while current.json has that entry. The stack's rows
stay in the registry, as v1's and v2's do.

## Follow-ups filed

None filed by this pull request. Left open: the run of record (above), and the shadow feed and `/best`'s
best bets calling `entry_for` in place of the all-race entry (#1074), which needs each race's card labels there
and the segment members' live inputs (`member_inputs_live` gives the board and form members' only).

## Run

Pending. On the owner's machine, in order:

1. `uv run horsetrack japan ensemble stack --segment debut_maiden`
2. `uv run horsetrack japan plans-run freeze --segment debut_maiden`
3. `uv run horsetrack japan plans-run run --segment debut_maiden`
4. `uv run horsetrack japan plans-run ledger --family japan-plans-seg-debut-maiden-v1`
5. `uv run horsetrack japan ensemble fit-live --segment debut_maiden` (no live entry until every member has a
   live fit)
