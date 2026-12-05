# Feature store

Code: `src/horsetrack/countries/japan/features/` (#1211, epic #1185). The rules every feature follows
are the feature spec's, [docs/feature-spec.md](../feature-spec.md): 1.1 (availability), 1.2 (missing
values and their reasons), 1.5 (shared definitions such as the debut) and 3 (the store). The store
sits above the master frame ([frame.md](frame.md)), which stays raw: a concept reads frame blocks or
store tables, and models read only the store. Its values derive from JRA-VAN and JRDB (D21), so
every file lives under the data dir and never in the repository.

## The registry

`registry.py` declares every feature before it is built.

- `Feature(name, concept, formula, inputs, availability, reasons, transform, era_note)` is one
  declaration:
  - `name`: lower_snake_case, never a frame key (`race_id`, `horse_id`), the store's `race_date`
    or a name ending in `__reason`;
  - `formula`: the definition in words;
  - `inputs`: the frame blocks (`frame:<block>`) or store tables (`store:<source>/<table>`) read;
  - `availability`: the rule in words, `board/availability.board_available` for a board (spec 1.1)
    and the block's rule otherwise (the frame's `rules.py`);
  - `reasons`: the `Reason`s that can apply, a non-empty set;
  - `transform`, `era_note`: the transform applied (or `none`) and the era caveat.

  A feature without an availability rule or a reason set, or with any blank field, raises
  ValueError when it is built, so it can never be registered.
- `Concept(name, features, history, live)` is one concept module's entry: its features,
  `history(year, decision, spine)` (the history builder: the year's spine rows in, holdout days
  already dropped, and one row per spine row out) and `live(inputs, decision)` (the live builder, or
  None when the concept has none). A concept owns its features: a feature whose `concept` names
  another concept, a concept without features and a feature name repeated within a concept are
  refused.
- `Registry.register(concept)` refuses a concept or feature name already registered (ValueError,
  and nothing of the concept is registered); `concept(name)` and `feature(name)` raise KeyError for
  an unknown name; `concepts()` lists the names. `default_registry()` holds every concept built.

### Reasons (spec 1.2)

A `<feature>__reason` column and the manifest hold a `Reason`'s `.value`.

| `Reason` | `.value` | Spec 1.2 row |
|---|---|---|
| `STRUCTURALLY_UNDEFINED` | `structurally_undefined` | Structurally undefined (a true debut has no previous run) |
| `HISTORY_ABSENT` | `history_absent` | History absent or incomplete (NAR transfer, unmatched horse, truncated history) |
| `NOT_PUBLISHED` | `not_published` | Not published by the source |
| `SOURCE_NOT_YET_EXISTING` | `source_not_yet_existing` | Source not yet existing |
| `NOT_YET_AVAILABLE` | `not_yet_available` | Not yet available at d |
| `OBSERVED_ABSENCE` | `observed_absence` | Observed absence of an event |
| `BUILD_FAILURE` | `build_failure` | Build or join failure |

The store keeps the missing value and its reason; the fill is chosen per family by the spec's
preliminary study, never in the store.

## Decision times

`store.DECISIONS` is `("T-3", "T-10")` (spec 3): T-3 for the placer, T-10 to measure what the late
minutes add. A row's decision time is its spine `post_utc` minus 3 or 10 minutes
(`store.decision_utc`, NaT without a post time). Any other decision is a ValueError.

## The build

`store.build_concept(concept, decision, year, *, registry=None)` (None: `default_registry()`), or
`horsetrack japan features build --concept <c> --decision T-3|T-10 [--year YYYY ...]` (no `--year`:
every year with a frame spine file; a bad decision or an unknown concept exits 2 before anything is
read or written):

1. The store dir, `$HORSETRACK_DATA_DIR/features/japan/store` (`store_dir()`), is resolved and
   refused inside the repository (`paths.DataDirInsideRepo`, as `frame_dir()`) before anything is
   read or written.
2. The frame spine of `year` (`runners/spine/<YYYY>.parquet`) is read with its holdout days dropped
   in the scan and handed to the concept's history builder.
3. The output is checked: exactly the keys and, per declared feature, its value column and its
   `<feature>__reason` column; exactly the spine's rows; a reason on every missing value and on no
   present value; every reason one the feature declares. Anything else is a ValueError and nothing
   is written for that year.
4. `<store dir>/<concept>/<decision>/<YYYY>.parquet` is written (zstd, through a tmp file and
   `os.replace`, so the same inputs write the same bytes): `race_id`, `horse_id`, `race_date` (the
   spine's rows in its order; `race_date` lets a reader drop holdout days without the frame), then
   per feature its values (missing kept as null, never filled) and its reason column.
5. `<store dir>/<concept>/<decision>/manifest.json` gets the year's entry, keyed by the year as a
   string, every earlier year kept: `code_version` (`frame.build.code_version()`), `file`, `sha256`
   (the file's), `rows`, `reasons` (feature -> declared reason -> rows) and `inputs` (each file read,
   by its data-dir-relative path, with its build id: for a frame file the `sha256` its build record
   `_build/<block>-<YYYY>.json` gives, else the file's own). It holds no wall time.

## The read API

`read.read_features(concept, decision, *, years=None, columns=None, registry=None)` is how models
read features: the store's rows of a registered concept (`years` None: every built year) with
`race_id`, `horse_id` and, per feature asked (`columns`, None: all of the concept's), its value and
its `__reason` column. It reads only the store's files, never the frame or a raw table, and drops
every holdout day in the scan. A name that is not a registered concept (a frame block, a store
table, a stray folder in the store), a feature of another concept and a bad decision are refused
(KeyError or ValueError).

## Holdout days

The holdout rule is looked up at call time (`core.eval.holdout.development_filter`, which asks
`is_holdout_day` for every day), at every read:

- the build drops the spine's holdout days, so a holdout day's rows are never handed to a builder
  nor written;
- a builder that reads another block drops its holdout days in the scan too (`debut` drops a holdout
  day's runs, JRA or form, so they are never a prior run of a later row);
- the read API drops holdout days by `race_date` again, so a day held after the build is never
  returned;
- the parity harness refuses a holdout day.

## The parity harness

`parity.parity(concept, day, inputs, *, decision, registry=None)` runs the concept's live builder
`live(inputs, decision)` on a logged day's inputs (for a board concept, our logs resampled to the
grid) and compares it with the history store's rows of `day` (the built file of its year and
decision). The report's `status` is `parity` when the same rows hold the same value and reason for
every feature (a missing value equal to a missing value), `mismatch` otherwise (a row on one side
only included), and `no_live_builder` when the concept has none. `mismatches` maps each feature to
the `(race_id, horse_id)` where its value or reason differs; `only_live` and `only_history` name the
rows on one side only.

## The reference concept: `debut` (spec 1.5)

`debut.py` declares and builds `is_debut` and `first_jra_run` from the frame's long block `runs`
(JRA-VAN: JRA, NAR and overseas runs from 1954).

- A run is a `runs` row that is not scratched (`is_scratched`, as `research/debut_mining.py`).
  It is prior once known: its `avail_utc` (00:00 JST of the day after its race_date) at or before
  the decision time, so a run on the same day never is. A row without a post time is decided at
  00:00 JST of its race day, which selects the same runs, since a run becomes known on a day
  boundary.
- `is_debut` = 1 when the horse has no prior run in any jurisdiction, else 0.
- `first_jra_run` = 1 when the horse has a prior NAR or overseas run but no prior JRA run, else 0.
  A true debut is 0 (the #1211 ruling: the spec defines it as a NAR or overseas horse's first JRA
  run, a flag separate from `is_debut`, so the two are disjoint).
- A runner under JV-Data's unset horse_id (all zeros, which the runs block drops) has neither value:
  NaN with `history_absent`.
- The history and live builders are one function. The history builder hands it the year's spine;
  the live builder takes `{"card": <the day's runners in the spine's columns>}` and reads the runs
  known at the decision time from the frame. Both read the runs files up to the rows' last year,
  column-scoped and narrowed to the rows' horses in the scan.

## The JRDB concept: `jrdb` (spec 2.7, #1213)

`jrdb.py` builds JRDB's curated features from the frame blocks `jrdb_kyi`, `jrdb_cyb` and
`jrdb_kka` and the built `board_<cp>` blocks (until #1199's grid lands), column-scoped. JOA waits
for #984; CHA (wave 2) and TYB (a label) are checked by the year-pack check only.

- An item counts only where `jrdb_<fam>_avail_utc` is at or before the decision time. Reasons, first
  match: a field the year-pack check excluded `build_failure`; a race day before `COVERAGE[<fam>]`
  `source_not_yet_existing`; not printed `not_published`; printed after the decision
  `not_yet_available`; a blank item `not_published`.
- `INDICES` (numbers) and `CODES` (native categorical strings, 1.0 read as "1", never a number: spec
  1.3) are two explicit, disjoint lists; each feature takes its frame column's name. KYI's seven
  marks (`MARKS`, `jrdb_kyi_mark_*`) are in `INDICES`: numbers per spec 2.7, the mark code read as
  printed (a lower code a stronger mark), with no categorical copy.
- `KKA_GROUPS`: `jrdb_kka_<g>_starts` and the win and top-3 rates (k + M p) / (n + M), M = 10
  pseudo-starts, p the group's pooled rate over the KKA rows of earlier race days (shrunk by 100
  pseudo-starts toward 1/14 and 3/14), so no later day changes an earlier row.
- `jrdb_printed` (1 printed and available, 0 not printed), `jrdb_base_odds_log_ratio` (ln of KYI's
  base odds over the win odds of the board row with the latest avail at or before the decision),
  `jrdb_idm_rank_gap` and `jrdb_total_index_rank_gap` (index rank minus price rank in the race).
- No live builder yet: the frame holds no race-day JRDB rows.

**The year-pack check** (`jrdb/yearpack.py`, `check()`): per family (KYI, CYB, KKA, TYB, CHA, JOA),
each race day held both as a year-pack member and as a day file fetched before 00:00 JST of the race
day is parsed from both archives and compared field by field on (race_key, horse_no); holdout days
are never opened, `raw/jrdb` only read. It writes a private report (`reports/jrdb/
yearpack_check.json`) and the excluded-field list (`jrdb/yearpack_excluded_fields.json`), both
through `write_report`. The concept refuses to build without the list. On 2026-12-05 the overlap is
zero (packs to 2025, day files from 2026), so nothing is verified and nothing excluded.

## Adding a concept

1. Write `countries/japan/features/<concept>.py`: each `Feature` declared in full, a history
   builder returning exactly the keys, the values and the reason columns for the spine rows it is
   handed, and a live builder (or None), each reading its inputs column-scoped with holdout days
   dropped in the scan (`store.development_days`) and recording any frame file it reads with
   `frame.spec.add_input`, so the manifest names its build id.
2. Register it in `registry.default_registry()`.
3. Build it for both decision times (`horsetrack japan features build`), check `parity` on logged
   days, and index the module in [golden.md](../golden.md).
