# Golden document: Japan data, features, models and plan

Start here. As of 2026-12-11 (#1368–#1372 and 2026-12-11 pre-live synthesis, epic #1185). Public: no JRDB, JRA-VAN or Team-Nave figure
appears (D21); figures and the 2026-12-08 to 2026-12-11 empirical synthesis live in private reports under
`$HORSETRACK_DATA_DIR/reports/` (`reports/golden-findings-2026-12-10.md` and each study's folder), named by path. Dead formulations:
[what-failed.md](what-failed.md). Every module: the [module index](#module-index) at the end. Governance:
[problem-statement.md](problem-statement.md), [ledger.md](ledger.md) (grep it, never read it whole). Module
paths in sections 1 to 6 are relative to `src/horsetrack/countries/japan/` unless they start with `core/`. A path
prefixed `a593b4c:` is one of the 81 shelved modules #1227 archived with their commands and tests
([archive-index.md](archive-index.md)): `git show a593b4c:src/horsetrack/countries/japan/<path>`; its members,
records and leaderboard rows are kept.

## 1. Objective and status

The question: at a decision time before the off, does any Win bet (Win first; Place, Wide and exotics later)
return more than its stake at the final price that pays, on walk-forward development folds? The null result is
the starting point. Everything is a ranked leaderboard row; nothing is adopted (D16, D17, D19).

| Level | Today |
|---|---|
| Confirmed betting policy | Walk-forward multi-pool playbook across the locked 4-pool universe (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`): dual-stage + pairwise synergy ordering (`#1368`), closing-share drift residual nowcast (`#1369`), cross-fitted DML gating (`#1359`), 2D monotone `(EV_raw, odds_band)` + fine-regime Empirical-Bayes meta-calibration (`#1370`), and concave own-stake impact + covariance variable staking on the JRA ¥100 grid (`¥100–¥10,000`, `#1371`). Figures withheld per D21: private `reports/regime-meta-calibrator/` and `reports/dynamic-staking-v2/`. |
| Research candidates | Higher-variance exotics (`FORECAST` / Exacta, `TRIO`) upgraded onto `#1368` ordered pair/triple probabilities, exact per-race takeout boosts, conservative pool-depth dilution and marginal concave-covariance wheeling (`#1345`, `#1372` shadow validation). Figures: private `reports/exacta-exotics/`. |
| Deployable model | `bets/playbook_live.py` (`horsetrack japan playbook-live`, `#1372`) reads the private live bundle under `features/japan/models/live/` and logs race-day basket recommendations outside the repo. `config/betting.yaml` (amended 2026-12-11, D19) sets uncapped race-day scaling (`day_cap_yen: null`, `flat_stake_yen: null`) with `min_stake_yen: 100`, `max_stake_yen: 10000`, and `placer_pools` covering all eight JRA pools. The 即PAT placer (`bets/pat.py`, including `pat playbook`, `pat bench`, `pat arm --yes` / `pat disarm` for local or remote phone arming, and 1Hz `jra_multipool_sentinel`) remains paper-by-default unless the owner arms the day locally or remotely. |

The owner's direction (epic #1185, 2026-12-05): the stacked models as built are not the intended ensemble. First
see all the data, build the features from it, then discuss the model.

## 2. Data dictionary

Pipeline: raw cache (`raw/<source>/`) -> store tables (`processed/<source>/`, `docs/specs/store.md`) -> master
frame blocks (`processed/japan/frame/`, section 3). Paths are relative to `$HORSETRACK_DATA_DIR`. All HTTP goes
through `core.ingest`; storage timestamps are UTC. Holdout days are downloaded and flagged, never opened without
`LockedHoldout.open`. **Nothing refreshes on its own on the Mac today**: no horsetrack LaunchAgent is installed
(checked 2026-12-05); every command below is run by hand except the VM logger's timer.

| Source | Raw | Store / output | Builder | Refresh today | Coverage | Known gaps | Available at t |
|---|---|---|---|---|---|---|---|
| JRA official pages, our odds logger | `raw/jra/` page cache and `manifest.sqlite`; day logs `odds_snapshots/jra/<date>/<VENUE>.jsonl.gz`; VM copy `vm/htb-vm/` | `processed/jra/odds_timeseries/<date>.parquet`; `win_sales`, `track_condition` | `japan log-day`, `japan compact`, `japan pull-vm`, `japan fetch-win-sales`, `japan fetch-going`, `japan going-backfill` and `japan going-live` (`jra/going_measurements.py`, #228: cushion and moisture from the archive PDFs since 2018-07-27 and the live fragments, private `reports/jra-going-backfill.json`) | VM: systemd timer every 30 min (`logger/systemd.py`, `scripts/vm_setup.sh`; its state on the VM not checked here). Mac: `logger/launchd.py` exists, not installed; `pull-vm`, `board-serve`, `shadow-day` by hand on race days | logged race days from 2026-11-21 | unlogged days; holdout days logged, never opened | `board/availability.py` `board_available` (#1141): a board stamped by the cutoff and fetched by the decision; 即PAT closes at post - 1 min (`docs/specs/pat-placer.md`) |
| JRA-VAN DataLab (licensed) | `raw/jravan/` (JV-Data export) | `processed/jravan/` tables (below) and `odds_timeseries/<date>.parquet`; unmapped dump `interim/jravan/records/` | `japan jravan <command>` (`docs/specs/jravan.md`) | manual: the owner exports with JV-Link on the Windows VM and copies to `raw/jravan/`; deltas merged (#843); every rebuild by hand | form from 1954 (the `runs` block); time-series odds from 2003-10-04 (FRAME_START); spans in the private `reports/data-coverage.md` | pre-close history boards at stamp plus lag on the checkpoint grid (#1199: open, eve, 09:00 JST morning, T-60 to T-10 every 5 minutes, T-5 to T-1; legacy T-11, T-6); the history's last pre-close board is about T-6 to T-5, so T-5 to T-1 hold it with its age; the T-1 and T-0 captures are post-close (#792, #1103); `stored_shift/` and `_incoming/` redundancy under #1189 | per table in `config/availability.yaml` (`docs/specs/as-of.md`): final odds and votes label only; jockey and trainer masters current value (accepted look-ahead, #376); lag file `reports/jravan-board-lag.json` (#791) |
| JRDB member files (licensed) | `raw/jrdb/`; spec pages `raw/jrdb-docs/` | `processed/jra/jrdb_pre_race`, `jrdb_post_race`, `jrdb_workouts`, `jrdb_races`, `jrdb_meetings`, `jrdb_{quinella,wide,exacta}_odds`, `jrdb_horse_pedigree` | `japan jrdb fetch`, `jrdb backfill`, `jrdb build` (`docs/specs/jrdb-fetch.md`) | by hand; the nightly LaunchAgent (#718) exists, not installed | member files from 1999 (#923) | TYB has no release rule (#832); JOA only from 2003-10-04, by carrier (#984) | KYI, CYB, JOA, KKA at 00:00 JST race day (assumes year packs equal the original pre-race files, not verified); TYB label only |
| Team-Nave GAMBLE-OS (withheld) | `raw/teamnave/odds/<date>/<rcs>-<rno>-<KIND>.json.zst` | `processed/teamnave/teamnave_odds/<KIND>/<YYYY>.parquet` | `japan teamnave fetch`, `build`, `coverage`, `parity`, `grid-parity` (`docs/specs/teamnave.md`) | by hand (`fetch --days new`); `teamnave install-agent` (17:15 and 09:00 JST) exists, not installed | JRA races from 2020-09-26 | vendor gaps (`config/teamnave.yaml`); not every minute kept; SANTAN not pulled (#1131) | Team-Nave's lag calibrated on the overlap with our logs (`reports/teamnave-board-lag.json`, #1147), read through `board_available` |
| netkeiba and JRA history (ported from HKTrack) | `raw/jra/` page cache | `processed/jra/` store tables (below) | `horsetrack store build` (`core/store/build.py`); pages via `horsetrack scrape` | rebuilt from the cache on demand | 2010-01-05 to 2026-11-23 (`docs/data-coverage.md`) | no final odds beyond Win; results-derived card columns (accepted leak, owner 2026-11-25) | `config/availability.yaml` through the as-of views |
| JMA AMeDAS weather | `raw/jma/` station-month pages; etrn 10-minute station-day pages `raw/jma/etrn_10min/` (#1282) | `processed/jra/weather.parquet` (table `weather`); `processed/jra/weather_10min.parquet` (#1282) | `japan weather fetch`, `weather build`; `weather fetch-10min`, `weather build-10min` (`docs/specs/weather.md`) | manual; the 10-minute backfill runs detached and resumes (`reports/jma-etrn-backfill.json`) | station months from 2003-10 (#926); 10-minute race days and their eves from 2008, earlier back to each station's first viewable day (private `reports/jma-etrn-10min-coverage.md`) | none known; frame blocks `wx_*` built to the last race day (#1191) | lags in `config/jma.yaml` (owner decisions: hourly 120 min, 10-minute 20 min) |
| NAR (nar.netkeiba) | `raw/nar/` | NAR odds and race lists for the logger | `countries/japan/nar/` | on demand, slow by rule | partial (`docs/research/nar-data-access.md`) | | form only |
| HKJC (paused) | `raw/hkjc/` | `processed/hkjc/` | `countries/hongkong/hkjc/` | none | | | |
| Our own records | | shadow log `shadow/japan/<date>.jsonl`; bet log `bets/japan/<date>.jsonl` (hash-chained) and `.settled.json`; registry `registry/japan.jsonl` | `shadow-day`, `bets record|settle`, `registry.append` | live on race days | from 2026-11-21 | | |

Store tables (grain and key; full columns in `docs/specs/store.md`, `docs/specs/jravan.md`):

| Table | Where | Grain | Key | Builder |
|---|---|---|---|---|
| `meetings`, `races`, `runners`, `dividends` | `processed/jra/` (no `meetings`), `processed/jravan/` | meeting, race, declared runner, paying combination | `race_date, venue`; `race_id`; `race_id, horse_no, horse_id`; `race_id` | `store build`; `jravan races`, `runners`, `dividends` |
| `horses`, `horse_pedigree`, `horse_runs` | both (jra: `horse_pedigree` only) | horse; horse; run on the form table | `horse_id`; `horse_id, race_date, race_index` | `store build`; `jravan masters`, `horse_runs.py` |
| `sectionals`, `incidents`, `running_comments` | retired for jra (#1198) | runner section, incident text, comment | `race_id, horse_no[, section_no]` | none for jra (`store build` writes them for hkjc) |
| `track_condition`, `win_sales`, `weather`; file `weather_10min` (no as-of rule yet, #1282) | `processed/jra/` | one publication; one station hour; one station 10-minute interval | `race_date, venue, surface, published_utc`; `race_id, published_utc`; `station_id, obs_utc`; `station_id, interval_end_utc` | `going-backfill`, `going-live`, `fetch-going`, `fetch-win-sales`, `weather build`, `weather build-10min` |
| `jrdb_*` (above) | `processed/jra/` | JRDB row matched to a runner, race or meeting | `race_id, horse_no`; `race_id`; `race_date, venue` | `jrdb build` |
| `win5` | `processed/jra/win5.parquet` | WIN5 day | `race_date` | `win5-history` |
| `form_races`, `form_runners` | `processed/jravan/` | NAR and overseas runs (form only, D20) | as `races`, `runners` | `jravan races`, `runners` |
| `final_odds`, `pool_votes` | `processed/jravan/` | combination per pool | `race_id` | `jravan final-odds`, `votes` |
| `jockeys`, `trainers`, `horse_extras`, `owners`, `breeders` | `processed/jravan/` | one master row | code | `jravan masters`, `people` |
| `breeding_horses`, `produce`, `lineages`, `sales` | `processed/jravan/` | bloodline rows; sale | code | `jravan bloodlines`, `sales` |
| `race_extras`, `runner_extras`, `career_counts`, `exclusions`, `mining_predictions`, `workouts` | `processed/jravan/` | race; runner; career version; exclusion; prediction; workout | `race_id[, horse_no]` | `jravan race-extras`, `runner-extras`, `career-counts`, `exclusions`, `mining`, `workouts` |
| `special_registrations`, `schedule`, `course_notes` | `processed/jravan/` | TK, YS, CS records | `race_id` or `race_date, venue` | `jravan notices` |
| `odds_timeseries` | `processed/jravan/`, `processed/jra/` | one board row per day file | `race_id`, stamp | `jravan timeseries`; `compact` |
| `teamnave_odds` | `processed/teamnave/` | race x kind x snapshot x combination | `race_id, kind, seq, combination` | `teamnave build` |

Retired (#1198): `jra/horses`, `jra/horse_runs`, `jra/sectionals`, `jra/incidents` and `jra/running_comments`
held no row and nothing read them (no JRA parser fills them; JRA-VAN supplies horses and runs), so `store build`
no longer writes them (`retired_tables` in `config/jra.yaml`, with each reason); their old files are archived in
the data dir and the raw pages stay. `jra/meetings` is retired too: a full duplicate of `jravan/meetings` that
nothing reads. The other jra tables stay: `races`, `runners` and `dividends` feed settlement, the JRDB join and
the studies and are the only results D21 lets us publish; `horse_pedigree` is the base of the JRDB pedigree merge
and the lineage study; `win5` has no JRA-VAN equivalent (`data_audit.KEPT_TABLES`).

Derived files: member exports `features/japan/members/`, nowcast exports `features/japan/nowcast_t6/`,
`nowcast_t6_v2/`, `nowcast_tn/`, `late_panel/`, `scratch_times/`, `payout_rates/`; fits and the live pointer
`models/japan/v0/` (`current.json`). Sources surveyed but not pulled (#927, 2026-11-30): netkeiba's free pages
(breeder, birthplace, offer price), JBIS (stallion fees and sale results, slow by robots rule), the clubs' offer
lists and gridded weather (ERA5-Land, IMERG); the JRHA forbids scraping; full survey in git history (see
[archive-index.md](archive-index.md)).

## 3. The master frame

One row per JRA runner per development day from 2003-10-04, raw columns only (owner 2026-11-30: no derived
features in the frame), a block per source and a file per year under `processed/japan/frame/{runners,long,pairs}/`.
Read with `frame.load.load_frame(years, columns=...)` and `load_pairs`; mask to a decision time with
`frame.mask.mask_at`; `y_*` columns are labels. Spec `docs/specs/frame.md`; dictionary
`docs/specs/frame-dictionary.md` (generated, large: open the block you need).

**108 blocks declared, 108 built** (checked against `frame.blocks.registry()` and the folders on 2026-12-06,
after #1191, `jrdb_joa` (#984), #1199, whose checkpoint grid added 28 board and pair blocks to the 80, and
#1258, which rebuilt the board, pair and Team-Nave blocks under its selection rule and built the `log_*` blocks).

| Group | Built | Declared, not built (0) |
|---|---|---|
| Spine, card, notices | `spine`, `card`, `card_going`, `card_weights`, `exclusions`, `schedule`, `special_reg`, `course_note`, `race_extra`, `race_extra_going`, `runner_extra`, `horse_static` | |
| People, breeding, sale | `jockey_master`, `trainer_master`, `owner_master`, `breeder_master`, `horse_extra`, `pedigree`, `sale` | |
| Form, careers | `runs` (long), `ck_horse`, `ck_jockey`, `ck_trainer`, `mining_dm`, `mining_tm`, `jv_workouts`, `track_first`, `track_last` (no values until #228 writes `track_condition`) | |
| JRA-VAN boards | `captures` (long), `board_<cp>` and `pairs_<cp>` at every grid checkpoint and the legacy t11 and t6 (`board_open` ... `board_t1`, `board_t11`, `board_t6`, `pairs_open` ... `pairs_t1`, `pairs_t11`, `pairs_t6`: 21 + 21), `pairs_board` (the pairs panel), every year from 2003 | |
| Our logs | `log_t3`, `log_t2`, `log_pairs` (2026, the logs start 2026-11) | |
| Team-Nave boards | `tn_late_t15`, `tn_late_t11` ... `tn_late_t1` (12; the grid's t15, t10, t5 ... t1 and the legacy 11, 9, 8, 7, 6) | |
| JRDB | `jrdb_kyi`, `jrdb_cyb`, `jrdb_joa`, `jrdb_cha`, `jrdb_kka`, `jrdb_bac`, `jrdb_kab`, `jrdb_oz`, `y_jrdb_sed`, `y_jrdb_skb`, `jrdb_tyb`, `jrdb_quinella_odds`, `jrdb_wide_odds`, `jrdb_exacta_odds` (the last four rule `pending`) | |
| Weather | `wx_t180`, `wx_t60`, `wx_t0` | |
| Labels | `y_result`, `y_price`, `y_race_extra`, `y_runner_extra` | |

**The odds checkpoint grid** (#1199, `frame/checkpoints.py`): one set of names for both board sources, `open`
(each pool's first board), `eve` (the latest before 00:00 JST of race day), `morning` (the as-of board at 09:00
JST; the capture panel's 07:00 JST `morning` kind is another thing), `t60` to `t10` every 5 minutes, then `t5`,
`t4`, `t3`, `t2`, `t1`; `t11` and `t6` stay as legacy blocks until nothing reads them. Every checkpoint is the
as-of board, the latest row at or before it under the source's lag, with `stamp_utc` and `age_s` (its age at the
checkpoint): never sparse by construction and nothing invented (JRA-VAN's last pre-close board is about T-6 to
T-5, so its `t5` to `t1` hold that board with its age). JRA-VAN fills `board_<cp>` and `pairs_<cp>` at every grid checkpoint from 2003;
Team-Nave fills `tn_late_<cp>` at the grid's t15, t10, t5 to t1 from 2020-09-26, and
`horsetrack japan teamnave grid-parity` compares the two there (private report).

**Rule for the feature work** (written here, not built): at a checkpoint t, a feature reads the freshest board at
t from either source, JRA-VAN's `board_<t>` or Team-Nave's `tn_late_<t>` (the later `stamp_utc`, each already
the as-of board under its own lag), with a source flag naming which one it took, so the long JRA-VAN history and
Team-Nave's denser late boards feed one column.

The gap that matters most: JRDB's KYI and CYB (the strongest inputs so far) are frame blocks since #1191, but
`jrdb_mining` still reads `jrdb_pre_race` directly, not the frame. The `log_*` blocks are built since #1258.

## 4. Features and their evidence

**What gets built next: [feature-spec.md](feature-spec.md)** (#1209, the owner's feature grill of 2026-12-05): the
ground rules (availability, missing-value taxonomy and study, scaling, era) and one definition per concept for the
rebuilt feature store. Full catalogue of the old families (every feature, formula, availability, missing values):
`docs/feature-catalogue.md` (#1188). Evidence so far comes from three tests: mining discovery (one feature at a time against the
final price, early years), walk-forward confirmation (the survivors together), and stack v3's leave-one-member-out
at T-6 (log loss, no interval). Caveat: a log-loss gain measured at the projected price also rewards a feature
that only predicts the late price move (section 5). Returns at the final price are the real test.

| Pack (member, module, ticket) | What it holds | Status |
|---|---|---|
| JRDB indices (`jrdb_v2`, `a593b4c:research/jrdb_mining.py`, #823, #1042) | KYI IDM and indices, CYB workout and fitness, KKA records, base odds less the board, pace forecast | **Useful, provisional**: the largest leave-one-out gain in v3 and the leading candidate alone; not confirmed |
| Layoff (`layoff_v1`, #828) | days since the last run, workouts since, weight against own median, trainer layoff A/E | Inconclusive, positive: small leave-one-out gain |
| Weight-announcement move (`board_absorption_v1`, #829) | the Win move around the body-weight post | Inconclusive, positive: small leave-one-out gain; the race-level flags cannot enter a within-race model |
| Draw x late move (`draw_v1`, #830) | late move, field size and weight crossed with it, sire going bias | Inconclusive, positive: small gain, possibly a nowcast correction |
| Debut pack (`debut_v1`, #827) | sire, dam, breeder and trainer debut A/E, age, workouts before debut | Inconclusive: covers debut and maiden races only; belongs in a segment model (never run) |
| Money flow (`board_flow_v1`, #810), cross-pool (`board_crosspool_v1`, #821), market form (`form_ae_v1`, #811), same-day (`same_day_v1`, #824) | flow against the stock; implied shares across pools; jockey and trainer A/E; today's results | Weak: no clear leave-one-out gain; their stand-alone bets lost ([what-failed.md](what-failed.md)); untested inside one model |
| GBM v1 on flow and form (#813) | 8 boosting variants | Weak: no leave-one-out gain |
| Public form, ability, speed, lineage members (#91, #93, #347, #538, #219, #573, #98) | ratings, interactions, speed figures, lineage | Rejected as stand-alone stage-2 members at the final price (ledger) |
| Calibrated market (#114, D4) | normalised q with a spline | The baseline, not an edge (#87 E9) |
| Not tested or not wired | price ratios, timing, trajectory and sales (#1025 packs, #1125); d-hat and the unexpected move (#1070, protocol 1 only); weather (blocks built, no family reads them); KYI and CYB from the frame blocks; comparables (#1007); JV-Data DM and TM (no version known by t on discovery rows); TYB (no release rule) | Open |

Figures: `reports/mining/*-confirmation-*.md`, `reports/ensemble/japan-ensemble-c4-v3-8024ec563a2257a8.md`.

## 5. How the models are built today

In plain language, five floors, each handing the next a file. #1227 archived floors 3 and 4, the live fit's command
and every mining family but money flow and market form; their members, fits and records stay in the data folder,
the registry and the leaderboard, and the floors below describe that code as it last stood at `a593b4c`.

1. **Frame** (section 3). No model family calls `mask_at` (only `research/race_types.py` does); each does its
   own timing.
2. **Mining families** (`research/mining.py` and one module per family: `money_flow.py`, `market_form.py`; the
   others archived, e.g. `a593b4c:research/jrdb_mining.py`). Each derives its own features from
   the frame. Discovery (to 2019): one conditional logit per feature, `u = ln q_final + b x`, BH at q 0.10 with a
   placebo. Confirmation (walk-forward quarters from 2020): the survivors together, unpenalised by default
   (`RIDGE = 0.0`; `jrdb_v2` uses ridge 10), fitted at `ln q_final`, predicted at `ln_q_proj` (the fold nowcast,
   `models/japan/v0/folds/full-era/`, #794). The out-of-fold prediction is the **member**
   (`features/japan/members/<stem>-t<k>.parquet`: `logp`, `p`, fold, train end). Fold coefficients are discarded.
3. **GBM members** (`a593b4c:research/ensemble_gbm.py`, #813): 8 boosting variants on the flow and form features
   only.
4. **The C4 stack** (`a593b4c:research/ensemble.py` v2, `a593b4c:research/stack_v3.py` v3): `models/stacking.py` joins the
   members with provenance checks; `models/meta.py` fits `u = ln q + sum a_k m_k`, ridge on the a's, fitted at
   `ln q_final`, predicted at `ln_q_proj`. v3: 17 members, absent members at logp 0, ridge 1, and the rule
   p x projected final dividend >= 1 + margin at the flat stake, uncapped, with both nulls (#1148).
5. **Live**: `japan ensemble fit-live --v2` (archived with `a593b4c:research/ensemble.py`) wrote
   `models/japan/v0/ensemble-<id>.json` and pointed `current.json` at it; `board/ensemble_live.py` recomputes each
   member on race day for the shadow page and /best (`board/plans_live.py`).

What the review of 2026-12-05 found (details: the private
`reports/janitor-review-2026-12-05/model-build-audit.md`):

- **The live fit cannot score.** `fit_live` writes `member_fits` null for every member (its command passes none;
  no code writes a member live fit; #992 proposed), and the pointer moves anyway for the all-race entry.
  `ensemble_p` then raises "no live fit". Even with #992, only flow and form have live inputs
  (`ensemble_live.COLUMNS`), and the GBM models are never saved.
- **The stack's inputs are near-duplicates.** Every member exports `log softmax(ln q_proj + f_k(x))`, so all
  share the term `ln q_proj`; the stack's weights are unstable and their sum acts as a hidden coefficient on the
  projection. Fix: export `f_k(x)`, or one model.
- **No shared feature layer.** Nine frame builders re-derive features per study; features persist only as
  member log-probabilities, so no model sees the union and the live path re-implements each family.
- **Few scored quarters.** The stack scores a fold only after 5 seasons of member predictions; members start in
  2020, so v3 is scored on the last seven quarters. The amended 8-quarter warm-up (#1142,
  `config/folds.yaml` `warmups.stack_min_train`) is read by `core/eval/folds.py` and #1135, not by the stack
  (#1172, #1143).
- **Three missing-value conventions.** Mining drops a race where any runner lacks a survivor; layoff, JRDB and
  others fill the race mean (`fill_unknown`); GBM routes NaN, and the stack keeps an absent member at logp 0 only
  under `absent='zero'`. The frame's NaN plus `has_<block>` rule is not carried into the models.
- **The log-loss diagnostic mixes two things**: predicting the move from T-6 to the off, and beating the final
  price. Score information against the final price, and the price forecast apart (as #1135 does).
- **Rules and caps differ across families** (p / q_proj >= k grids and capped scoring in families frozen before
  #1162; v3's rule uncapped), so leaderboard rows mix rules.

Model register:

| Role | Model | Where | Command |
|---|---|---|---|
| Crowd baseline | normalised q with D4's calibration spline | `models/japan/v0/win_calibration-*.json`, `japan-calibrated-market-final-win` | in `current.json` |
| Betting price at t | the random walk (the decision board itself); learned forecasts bet worse (#1135) | `board/availability.py` | |
| Final-price forecast (as a forecast) | the residual on the random walk on the whole store, ridge and GBM, share and conditional-on-winning targets (#1293, per-fold export for #1294); before it `nowcast-t6-v2` (#1091) and the pooled late model (#1135) | `models/final_odds.py`, `studies/final_odds_run.py`, `features/japan/models/final_odds/<decision>/`; archived `a593b4c:models/v0/nowcast_t6_v2.py`, `a593b4c:models/v0/nowcast_tn.py` | `python -m horsetrack.countries.japan.studies.final_odds_run` |
| `ln_q_proj` of every mining and stack frame | v0 drift nowcast per fold (#794) | `models/japan/v0/folds/full-era/` | `models/v0/nowcast_folds.py` |
| Leading member | `jrdb_v2` | `features/japan/members/jrdb_v2-t{11,6}.parquet` | archived (#1227): `a593b4c:research/jrdb_mining.py`, scored by `a593b4c:research/stack_v3.py` |
| Research stack | `stack_c4_v3` | `a593b4c:research/stack_v3.py`, `japan-ensemble-c4-v3` | archived (#1227) |
| Live pointer | `stack_c4_v2` (cannot score) | `models/japan/v0/ensemble-<id>.json` | archived (#1227): `a593b4c:research/ensemble.py` |
| Shadow decider (C6) | v0 calibration, ordering, drift nowcast: shadow values E[p x O_final] over the nowcast's draws | `models/v0/loader.py` (the fits `current.json` names), `models/v0/shadow_values.py`, run by `shadow/day.py` | `japan shadow-day` |

### 5.1 Rebuilt 13-concept store & multi-pool pipeline (2026-12-08 to 2026-12-10)

After the 13-concept feature store (`#1211`–`#1290`, `BET` and `T-3`) and per-concept missing-value policies
(`#1215`, `#1240`, `#1272`, `#1278`) replaced the per-study frame builders above, modeling moved through four
stages (all empirical figures, confidence intervals, SPA/StepM tests and variant comparisons withheld under D21 in
`reports/golden-findings-2026-12-10.md` and each study's `reports/<study>/` folder):

1. **Full-store outcome & finishing-order models (`#1294/#1328` -> `#1305/#1306/#1338` -> `#1307` -> `#1368`):**
   progressed from penalized conditional logit (`win_return`) to within-race LightGBM softmax over `b * ln q`
   (`gbm_challenger_wave3`) and top-3 Plackett-Luce with strictly prior-quarter (`< k`) ridge + GBM margin
   blending (`gbm_blend_pl`). Post-`#1365` structural review motivated `#1368` (dual-stage full-store ordering,
   planned/in flight) to remove five structural bottlenecks in `#1307`: fitting L-BFGS-B penalized conditional
   logit across the full 600+ column store rather than a 16-column subset, adding depth-4 ExtraTrees interactions
   with explicit fine regime context, separating Stage-2/3 co-finisher utility `(u_2, u_3)` from Stage-1 win
   utility `u_1` (instead of scalar discounting `u_2 = gamma_2 * u_1`), adding pairwise pace-duel and draw synergy
   `psi_ij`, and incorporating causal same-day `(venue, surface)` intraday rail and front-runner track bias.
2. **Pool-by-pool pricing, closing-share drift & capacity (`#1293`, `#1330`, `#1331`, `#1342`–`#1345`, `#1369`):**
   evaluated closing-share residual nowcasts (`final_odds`) and Win selectivity (`win_forecast_price`,
   `race_selectivity`), Place co-placer pricing (`place_model`, `place_money`), Wide and Quinella (`wide_quinella`),
   and single-winner exotics (`exacta_exotics` across `FORECAST`, `TRIO`, and `BRACKET_QUINELLA`) under conservative
   `< k` 25th-percentile pool depth `V_hat` and explicit own-stake price dilution `(1 - tau_k)(V_k + s)/(v_c + s)`.
   Because `#1293` covered Win closing drift only and exotic/pair studies used constant base payout rates, `#1369`
   (pair-pool closing-share drift, planned/in flight) adds dedicated `BRACKET_QUINELLA` and `QUINELLA` closing-share
   residual models (including cross-pool implied-share arbitrage) alongside exact per-race JRA payout-rate boosts
   via `takeout.race_takeout`.
3. **Why the immediate race-day playbook locked four pools and moved from flat either/or picks to 2D calibration and
   covariance staking (`#1346`, `#1358`–`#1360`, `#1364`, `#1365`, `#1370`–`#1372`):**
   - **Multi-pool playbook universe & all-pool automated placement (`#1346` -> `#1372`):** initial race-day scope
     (2026-12-10) focused on the four `20%–22.5%`-takeout pools (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`);
     on 2026-12-11 (`#1372`, amending D19), the owner authorized automated 即PAT placement across **all eight JRA bet
     types** (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`, `QUINELLA_PLACE` / `WIDE`, `FORECAST`, `TRIO`, `TIERCE`)
     so any bet type clearing the causal EV-LCB and 7-pool concave-covariance utility gates (`wide_trio_v4`) may enter
     the live race-day basket.
   - **Causal two-pass (`T-3 -> BET`) multi-pool and within-pool combinations (`#1358`, `#1360`, `#1364`):** rather
     than forcing an either/or single-pool bet per race, two-pass routing commits `T-3`-eligible tickets (`WIN`,
     `BRACKET_QUINELLA` under late-flow/adverse-selection gates) and evaluates `BET` additions (`PLACE`, `QUINELLA`)
     against exact intra-race top-3 Plackett-Luce payoff covariance `Sigma_race`, down-weighting redundant positive
     correlation across overlapping tickets while rewarding mutually exclusive within-pool overlays (`WIN` dutching
     and, in `#1371`, `BRACKET_QUINELLA` wheeling, where off-diagonal covariance is negative).
   - **Continuous 2D `(EV_raw, ln O_d)` + fine-regime Empirical-Bayes meta-calibration (`#1359`, `#1364` -> `#1370`):**
     pooling short-priced runners and longshots into a single 1D isotonic step-PAV curve (`#1359`) compresses
     low-variance short/mid-odds `WIN` overlays toward longshot winner's-curse attenuation, while discrete step
     jumps and hard binary `(pool, coarse_regime)` cell cutoffs (`#1364`) create threshold cliffs and lump
     heterogeneous race structures (handicap vs set/allowance weights, filly/mare vs open sex, graded G1–G3 vs
     listed/open non-graded, race-number cadence, field size, and debut share alongside `Newcomer` vs `Maiden`
     surface splits). `#1370` replaces 1D step-PAV and binary cell masks with continuous 2D odds-band
     calibration and hierarchical Empirical-Bayes lower-confidence-bound shrinkage.
   - **On-the-fly concave-impact covariance staking (`#1365` -> `#1371`) and read-only live scoring (`#1372`):**
     sizing stakes on the JRA `¥100` grid by maximizing concave pool-impact-diluted LCB gain minus quadratic
     payoff-plus-epistemic risk (`Sigma_race + diag(se^2)`) scales ticket size inversely with odds variance and pool
     thinness, avoiding variance-blind conviction ladders that over-allocate into thin or high-odds pools. Anchoring
     the least-confident active bets at `min_stake_yen = ¥100` motivates evaluating both `max_stake_yen = ¥10,000`
     and `¥20,000` in `#1371`, scored read-only on live cards by `#1372` (planned) while keeping
     `config/betting.yaml` and `bets/pat.py` unchanged under D19 unless edited by the owner.

## 6. The plan

This epic's order (#1185):

1. #1186 this sweep: golden.md, what-failed.md, CLAUDE.md as a map, stale docs archived.
2. #1187 data coverage audit: `horsetrack japan data-audit`, every source, table and frame block (section 7).
3. #1188 feature catalogue: `docs/feature-catalogue.md`.
4. #1189 check that `raw/jravan/stored_shift/`, `_incoming/` and `backups/` are redundant before clearing them.
5. #1191 build the frame blocks the owner picks from the audit's not-built list.
6. #1197 JRA-VAN workouts block; #1198 retire the netkeiba duplicates; #1199 the odds checkpoint grid; #984 JRDB
   JOA from 2003-10-04.
7. #1209 the feature spec ([feature-spec.md](feature-spec.md)), then the feature store in three waves; then the
   model discussion with the owner.

Separately: #1190, the 即PAT placer's next pools and receipts. Open threads the model discussion inherits: #992
(member live fits), #1172 and #1143 (longer scored history), #1180 (the flat incumbent export), #1153 (timed
policy), #1125 (GBM v2).

### 6.1 Pre-Saturday chain (2026-12-12) and post-weekend research roadmap

1. **Pre-Saturday (`2026-12-12`) 4-pool modeling & live-scorer chain:** `#1368` (`0a` dual-stage full-store
   ordering) and `#1369` (`0b` pair-pool closing-share drift and takeout boosts) -> `#1370` (`A` continuous 2D
   odds-band and fine-regime Empirical-Bayes meta-calibrator) -> `#1371` (`B` dynamic concave-impact covariance
   staking v2 with `2x BRACKET_QUINELLA` wheeling and `¥10,000` vs `¥20,000` caps) -> `#1372` (`C` read-only
   `playbook-live` 3-venue `T-3`/`BET` scorer CLI and `/best-bets` wiring; Sunday `2026-12-13` locked holdout
   untouched under D14; `betting.yaml` and `pat.py` untouched under D19).
2. **Pre-cancellation Team-Nave Trifecta (`SANTAN` / `3連単`, `#1131`) download assessment:**
   - **Why archive before cancelling:** the live JRA logger captures no Trifecta snapshots (`docs/specs/teamnave.md`
     "Pool coverage near the close"), and JRA-VAN DataLab holds final `3連単` dividends/votes rather than the near-off
     `T-5` to `T-1` trajectory. Once the Team-Nave GAMBLE-OS subscription is cancelled, its `2020-09-26` to present
     pre-close `SANTAN` history (`opt=ALL`) cannot be reconstructed from any other source.
   - **HTTP pace vs disk budget:** `teamnave/fetch.py` sends one `opt=ALL` POST per `(race, kind)` at `2.5`
     requests/s (`config/teamnave.yaml`, pausing `06:00–08:00` JST), so pulling all historical JRA races since
     `2020-09-26` takes roughly two to three hours of wall-clock HTTP time. The binding constraint is storage: an
     `N`-runner field has `N(N - 1)(N - 2)` ordered `SANTAN` triples (`6x` `SANFUKU`'s `N(N - 1)(N - 2) / 6`
     combinations per snapshot), and `teamnave/fetch.py` stops when free disk drops below `MIN_FREE_BYTES` (`40 GB`).
   - **Two-tier storage approach:** (a) pull and preserve the raw zstd-19 replies
     (`raw/teamnave/odds/<date>/<rcs>-<rno>-SANTAN.json.zst`) onto a volume with ample headroom first so every
     vendor snapshot is archived permanently before subscription expiry; (b) materialize checkpoint-projected
     `SANTAN` parquets (`open, morning, t15, t10, t5..t1, LAST-ODDS`) rather than exploding every intraday `seq`
     snapshot row, cutting Parquet size by an order of magnitude while preserving every causal decision checkpoint.
3. **Further Exacta (`馬単`), Trio (`3連複`) and Trifecta (`3連単`) analysis (post-weekend):**
   - **Directional co-finishing & pairwise pace synergy:** replace single-utility scalar discounting
     (`u_2 = gamma_2 * u_1`, which forces relative `2nd`-place odds between two runners to match their `1st`-place
     ratio) with `#1368`'s dedicated Stage-2/3 co-finisher utilities `(u_2, u_3)` and pairwise pace/draw synergy
     `psi_ij`, separating vulnerable front-runners from consistent stalkers/closers (`裏` reversals in `馬単`/`3連単`).
   - **Exotic closing-share drift, cross-pool arbitrage & race-specific takeout boosts:** extend `#1369`'s
     closing-share residual model and `takeout.race_takeout` JRA Plus-5% / Super-Premium lookup (`25%` / `27.5%`
     base takeout reduced on designated boosted races) to `UMATAN`, `SANFUKU` and archived `SANTAN`, conditioning on
     late `WIN`/`QUINELLA` moves to isolate stale exotic prices.
   - **Covariance-sized multi-ticket formations (`ながし` / `フォーメーション`) vs single-ticket picking:** in large
     combination pools, single-ticket `1 / SD` ranking gravitates toward over-bet chalk, whereas mutually exclusive
     multi-ticket formations sum hit probability across disjoint legs (negative off-diagonal payoff covariance in
     `Sigma_race`) while keeping each leg's stake small (`¥100–¥300`) so own-stake dilution
     `(1 - tau_k)(V_k + s)/(v_c + s)` stays small on thin combinations.
4. **Post-weekend extreme hyperparameter & regularizer tuning without overfitting:**
   - **Three-wall anti-overfit protocol:** (a) `D14` locked prospective holdout remains closed
     (`holdout_days_opened = 0`); (b) `D9` outer expanding quarterly test folds are never used to choose
     hyperparameters — every search runs strictly inside `< q` inner chronological splits with a 7-day embargo and
     meeting-clustered proper scoring rules, predicting outer quarter `q` once per frozen inner policy; (c) `D17`
     pre-registered outer family freeze (`freeze_family`) with joint Hansen SPA, Romano-Wolf StepM (`stationary`
     meeting-block bootstrap) and hierarchical Empirical-Bayes shrinkage over all counted outer candidates.
   - **Search axes:** decoupled LightGBM tree geometry (`max_depth` vs `num_leaves`, sample-size-scaled
     `min_data_in_leaf`, `path_smooth` hierarchical leaf shrinkage, `extra_trees`, feature/node subsampling,
     low-learning-rate early-stopped round schedules, Plackett-Luce stage weights), concept-grouped elastic-net
     penalties (`jrdb`, `form`, `market_early`, `market_late`, `connections`, `pedigree_debut`, `course_going`,
     `intraday_bias`) with temporal recency decay across eras, variance-reduced `< q` OOF simplex ensembling across
     a diverse inner anchor portfolio (replacing noisy single-config argmax), and strictly `< q` inner-OOF tuning of
     2D meta-calibration smoothness, Empirical-Bayes prior pseudo-counts, pool-depth quantiles and concave-impact
     risk scales.

## 7. Data coverage

The audit's public summary is [data-audit.md](data-audit.md), produced by `horsetrack japan data-audit
--write-doc` (#1187): every source, store table and frame block, licensed sources withheld (their figures in the
private `reports/data-audit.md`). Its first run: 64 store tables (24 read by no block), 79 frame blocks (28 not
built), 26 pulls not parsed, 1 raw type and 4 tables expected but missing (all licensed, so the summary lists
none). The per-model-input view stays
[data-coverage.md](data-coverage.md), generated by `horsetrack japan coverage --write-doc`
(`research/coverage.py`; licensed figures in the private `reports/data-coverage.md`).

## Module index

Every module CLAUDE.md listed before #1186, one line each. New modules are indexed here, not in CLAUDE.md.
Paths are under `src/horsetrack/`, or under the folder a group's heading names, unless they start with
`docs/`, `tests/`, `scripts/` or a data-dir folder (`raw/`, `reports/`, `features/`, `models/`).

Repository and tooling
- `cli.py`: the CLI root; commands live in their own modules and register on the `japan` group.
- `scripts/verify.sh`: the whole suite plus lint, as CI runs it; `.githooks/`: `pre-commit` (format, lint, no
  commits on main), `pre-push` (no pushes to main, no force pushes).
- `tests/`: the suite; `tests/fixtures/synthetic/`: the only committed fixtures; `tests/test_append_only_docs.py`:
  the union-merge and append-only checks.
- `docs/problem-statement.md`, `docs/ledger.md`, `docs/experiment-report.md`: the signed statement, the
  known-vs-assumed ledger, the report template; `docs/experiments/*.md`: study reports (append-only);
  `docs/modeling.md`: the models in six diagrams; `docs/leaderboard/japan.md`: the public leaderboard (large).
- `docs/feature-catalogue.md`: every Japan family's features (module:line, source, formula, availability, missing
  values, scaling, era, live, duplicates, evidence) and the cross-family comparison; one part per group under
  `docs/feature-catalogue/` (#1188).
- `docs/feature-spec.md`: the rebuilt features' rules and one definition per concept (#1209).

Core (`core/`)
- `core/{env,paths}.py`: settings from the environment or `.env`; `HORSETRACK_DATA_DIR` and the data layout.
- `core/{config,pricing}.py`: configuration; pari-mutuel pricing maths.
- `core/ingest/`: cache-first, rate-limited HTTP with a circuit breaker.
- `core/store/`: the store's tables and readers (`docs/specs/store.md`); as-of views (`docs/specs/as-of.md`).
- `core/eval/`: the evaluation harness. `holdout.py`: the locked final holdout. `registry.py`: the append-only,
  hash-chained run registry (`registry/<country>.jsonl`) and its generated summary
  `docs/experiments/registry/<country>/` (one file per family, `README.md` index). `reports.py`: `write_report`,
  licensed outputs kept out of the tree. `leaderboard.py`: every option ranked by shrunk return per ¥100 with SPA
  p per family (#1161), spec `docs/specs/leaderboard.md`.

Japan config (`countries/<country>/config/`)
- `holdout.yaml` (#71): holdout start and seed; `scoring.yaml` (#69); `folds.yaml` (#70; `warmups:`, #1142);
  `betting.yaml`: flat stake and placer limits; `jma.yaml`: weather lags (hourly 120, 10-minute 20 min) and the
  fetch rates (`http`, the etrn backfill's `etrn_http` and `etrn_step_down`, #1282); `teamnave.yaml`: vendor gaps;
  `decision.yaml`: the decision grid (D2) and `bet_offset_s`, the feature store's BET decision (66 s, #1290).

Japan sources (`countries/japan/{jra,nar,jrdb,jravan,logger}/`)
- `jravan/notices.py` (#915): TK, YS, CS as `special_registrations`, `schedule`, `course_notes`; frame blocks in
  `frame/blocks/notices.py`.
- `jravan/runner_extras.py`, `jravan/runner_extras.yaml` (#912): SE items the runners builder skips.
- `jravan/people.py` (#913): UM static items, owners, breeders. `jravan/sales.py` (#914): HS sale prices.
  `jravan/races.py`: RA races and meetings.
- `jrdb/fetch.py` (#718, `docs/specs/jrdb-fetch.md`): a race day's member files, keychain login, LaunchAgent.
- `jrdb/backfill.py` (#923): member files from 1999. `jrdb/catalogue.py` (#922): JRDB's public index against
  `raw/jrdb`, private `reports/jrdb-catalogue.md`. `jrdb/tables.py` (#924, #752): the JRDB store tables.
- `jrdb/yearpack.py` (#1213): the year-pack check, year-pack members against day files fetched in real time;
  private `reports/jrdb/yearpack_check.json` and the excluded-field list `jrdb/yearpack_excluded_fields.json`.

Japan research (`countries/japan/research/`)
- Leaderboard: `leaderboard_build.py` (#452, `japan leaderboard`), `leaderboard_backfill.py` (#451, legacy
  families into rows).
- Pools: `win5.py`, `win5_backfill.py` (#135); `pool_scan.py` (#429); `pool_depth.py` (#432,
  `docs/specs/pool-depth-prereg.md`); `spread_scan.py` (#503).
- Replays: `predicted_final.py` (#713), `predicted_final_inputs.py` (#798).
- Data audit: `data_audit.py` (#1187, `horsetrack japan data-audit [--write-doc]`): every source, store table
  and frame block (dates, race days and races by year, rows, non-null shares by year, gap days, missing kinds,
  refresh and last run, carrying block; flags: tables no block reads, blocks not built, pulls not parsed), the
  private `reports/data-audit.md` and the public summary `docs/data-audit.md`.
- Board timing: `board_lag.py` (#791, `reports/jravan-board-lag.json`); `logger_lag.py` (#1257,
  `horsetrack japan logger-lag freeze|run`, family `japan-logger-lag-v2` since #1300 (v1 in the
  record): the logger's lag keyed by (race, pool, official stamp), never by price, conflicting
  captures quarantined, per pool and, #1300, per time-to-post band (`board.availability.LAG_BANDS`:
  pre_t20, t20_t6, t6_t2, t2_close, the logger's cadence tiers; a thin band takes the next band out),
  measured on development days only; lag file version 2, its `bands` read by `load_board_lag` into
  `BoardLag.bands`, used by `board_available(lag_s=<bands>, post_utc=)` and the market concept;
  `reports/logger-board-lag.json`, which `board.snapshot.load_board_lag` prefers over #791's file; the
  JRA-VAN and Team-Nave identity check against the logged boards with conflicts by cause, missed boards
  and logger outages in the private `reports/logger-carrier-identity.json`).
- Evaluation helpers: `nulls.py` (#1141, #1148: placebo-full and odds-matched nulls; #1227: holds the full
  placebo `placebo_full` and the settlement `_settle` it took from the archived `watch_confirm.py`);
  `pre_reform_takeout.py` (#805, pre-2014 payout rates).
- Mining harness and families: `mining.py` (#807, #808; members under `features/japan/members/`);
  `market_form.py`, `market_form_run.py` (#811); `money_flow.py` (#810).
- Archived by #1227 ([archive-index.md](archive-index.md), the code at `a593b4c`): the WIN5 study and exacta
  ceiling, joined coverage and the member filter, the board-timing and late-board studies (TYB lag, late window,
  panel, confirm and innovation, flag timing v1 and v2), seven mining families (layoff, absorption, same-day,
  cross-pool, draw, debut, JRDB), the ensembles (v1/v2 stack, stack v3, GBM, rule features, member exports, plans
  run) and every policy on the stack (watch-confirm, board shape, cross-pool lead, absorption interactions, move
  interaction, hedge, race-type search).

Japan models (`countries/japan/models/`)
- `meta.py` (#87): the C4 meta-model; `stacking.py` (#418, #1026): the level-2 join with provenance checks.
- `gbm_softmax.py` (#1305): LightGBM on a within-race softmax objective over the offset b·ln q (b the in-fold
  `condlogit` calibration, ln q also a feature), dead heats at 1/k, floored hessians; `predict` gives p, the
  race-centred margin f and u; save/load; `fit_rounds` picks the rounds on inner chronological folds and refits
  at that count. Native NaN is a flagged variant, off by default. First run by #1306's challenger. #1307 adds
  the top-3 down-weighted Plackett-Luce objective (`PL_STAGE_WEIGHTS` 0.5, 0.25; `pl_top3_loss`,
  `pl_top3_gradients`, `fit_gbm_plackett_luce`, native NaN by default).
- `final_odds.py` (#1293): the final-odds forecast as a residual on the random walk, y = ln q_final - ln q_d:
  `ln_final_share`, `ln_share_at_d` (the board out by d at T-10, T-3 and BET), `after_d` (a `t<k>` grid point
  after d), the Gaussian `log_score` and `fit_residual` ("ridge": the declared fills plus missing flags, value
  columns scaled on their present training rows, the late tier at `late_factor` times the penalty, one-hot codes;
  "gbm": LightGBM L2 regression with native NaN and categoricals; the grid value by inner chronological CV; the
  conditional-on-winning target fitted on winners only, predicting every runner; sigma the refit's training RMS).
- `v0/loader.py` (#120): the fits `current.json` names; `v0/shadow_values.py` (#118): the race-day shadow values
  E[p x O_final] over the nowcast's draws, run by `shadow/day.py` (`japan shadow-day`).
- Archived by #1227 ([archive-index.md](archive-index.md)): the meld (`meld.py`), the late nowcasts
  (`v0/nowcast_t6.py`, `v0/nowcast_t6_v2.py`, `v0/nowcast_tn.py`; their outputs under `features/japan/` kept), the
  C6 decision layer and shadow scoring (`decision.py`, `shadow.py`, `meta_adapter.py`), the C5 exotic layer
  (`exotic.py`) and the C2/C3 interaction, competition, lineage and horse-speed models.
- `studies/training_span.py` and `studies/training_span_run.py` (#1216, `horsetrack japan training-span`,
  `docs/experiments/training-span-japan.md`): a basic within-race conditional logit (ln q offset at 1, six form
  features) trained from 2003 with `era x ln q` against from 2014-06-07, scored on the same D9 test quarters;
  private `reports/training-span/`.
- `studies/missing_values.py` and `studies/missing_values_run.py` (#1215,
  `docs/experiments/missing-values-japan.md`): the missing-value study of feature-spec 1.2, the fill menu
  (`features.registry.Fill`) per wave-1 family (market, jrdb, form) on the feature store at T-10, compared by
  paired race log loss against the as-of market on pre-registered quarters, fills fitted inside the folds; the
  choice is each concept's `Concept.fill`; private `reports/missing-values/`. `drop_ineligible` (#1292) is the
  studies' race eligibility (feature-spec 1.2: (a) under two priced runners, (b) winner unpriced), and
  `load_eligible` returns the frame with its dropped races, listed per quarter and reason in every report.
- `studies/missing_values_wave2.py` (#1240, `docs/experiments/missing-values-wave2-japan.md`): the same frozen
  protocol on the wave-2 families (connections, workouts, body_weight, pedigree, attributes), quarters from
  2013-Q1, one family at a time against the fixed base, then `score_joint`, the assembled policy of all eight
  families (wave 1 with its declared fill) in one conditional logit per quarter; the choice is each wave-2
  concept's `Concept.fill`; private `reports/missing-values/`.
- `studies/missing_values_wave3.py` (#1278, `docs/experiments/missing-values-wave3-japan.md`): feature-spec
  1.2's wave-3 protocol (owner 2026-12-07) on the wave-3 families (course_draw, going, field_relative): each
  family's marginal gain over the base (b x ln q plus the eight wave 1+2 families with their declared
  `Concept.fill_at`), the fill menu under #1215's rule only as a check (also on jrdb_joa and debut, #1287), then
  the joint against the base and the market; #1240's quarters and bootstrap; private `reports/missing-values/`.
- `studies/missing_values_t3.py` (#1272, `docs/experiments/missing-values-t3-japan.md`): both waves' frozen
  protocol at T-3 for the families whose T-3 store differs from T-10 (`store_difference`, `compare_store`):
  stage 1 for those only, then the joint with the rest at their T-10 fill; a different T-3 choice is the
  concept's `fill_by_decision` (`Concept.fill_at(decision)`); private `reports/missing-values/`.
- `studies/final_odds.py` and `studies/final_odds_run.py` (#1293, `docs/experiments/final-odds-forecast-japan.md`,
  `python -m horsetrack.countries.japan.studies.final_odds_run --decision BET`): the final-odds forecast on the
  whole store at a decision (every registered feature not after d, the late tier recent-only and shrunk), ridge and
  GBM residuals on the share and the conditional-on-winning targets, scored per quarter 2021-Q1 to 2026-Q3
  (`study_quarters`, #1294's folds) against the random walk: per-runner squared error of the ln final share, the
  winner's Gaussian log score, D7's meeting bootstrap; one family per decision (BET `japan-final-odds-forecast-bet-v1`);
  each fold's forecast exported to `features/japan/models/final_odds/<decision>/<quarter>.parquet` (`export_folds`,
  `load_fold`) for #1294; private `reports/final-odds/`.
- `studies/win_return.py` and `studies/win_return_run.py` (#1294, `horsetrack japan win-return`,
  `docs/experiments/win-return-japan.md`): the first return study, family `japan-win-return-v3` (#1328, scored on the store rebuilt under #1288 and #1325; v2, scored by run 2
  on 2026-12-08; v1's run failed, kept). One within-race conditional logit per decision
  (BET, T-3) on the wave 1+2 families with their declared fills, u = a ln q_d + c era ln q_d + b'x (a free, the
  #1291 late tier at its own inner-CV ridge), from 2003 and from 2020-09-26; flat ¥100 Win when p x O >= 1 at the
  board at d (and at the final odds, the never-playable ceiling), settled at the actual dividend (refunds, dead
  heats), against the raw and calibrated market, a market-only bettor matched on quarter x odds band and volume,
  and cash; paired winner log loss beside the returns; every complete development quarter from 2021-Q1; #1292's
  eligibility with the (b) races' would-be stake. `WinModel` persists each fold model (fills, standardisation,
  coefficients, cutoff, source versions) and its per-runner p, f, b and u under
  `features/japan/models/condlogit/<decision>/`; private `reports/win-return/`.
  `scripts/compare_win_return.py` (#1328): two runs side by side and paired over the races either bet (private).
- `studies/gbm_challenger.py` and `studies/gbm_challenger_run.py` (#1306, `horsetrack japan gbm-challenger`,
  `docs/experiments/gbm-challenger-japan.md`): the LightGBM challenger to #1294's ridge anchor, family
  `japan-gbm-challenger-v1`. Three frozen `gbm_softmax` configs and the native-NaN twin of the simplest, on #1294's
  store read, decisions (BET, T-3), quarters, folds, declared fills, late tier and eligibility; rounds picked on
  inner chronological folds, then refitted. Each member is paired against the anchor's exported out-of-fold p
  (`japan-win-return-v3`, never refitted) on per-race winner log loss, per quarter and overall with D7's
  bounds, with calibration by odds band. The frozen rule chooses a member (the best BET gain, then the simplest
  within its bound); only if the chosen member's lower bound is above 0 is it one more row of #1294's money
  protocol, called through `win_return`. The chosen member's fold models (`ChallengerModel`: fills, booster,
  offset, rounds) and p, f, u go under `features/japan/models/gbm_softmax/<decision>/`; fold fits run in threads
  (`--workers`); private `reports/gbm-challenger/`.
- `studies/gbm_challenger_wave3.py` and `studies/gbm_challenger_wave3_run.py` (#1338, `horsetrack japan
  gbm-challenger-v2`, `docs/experiments/gbm-challenger-wave3-japan.md`): the later frozen version
  `japan-gbm-challenger-v2` of #1306's family (its members unchanged) on the full 13-concept store (waves 1, 2 and
  3 plus jrdb_joa and debut, each at its declared fill), paired against #1328's anchor (`japan-win-return-v3`)
  and against #1306's chosen member read from its export (comparison column `reference`); the selection and
  the money row read off the anchor rows. Every working member's fold models and p, f, u are exported under
  `features/japan/models/gbm_softmax/<decision>/japan-gbm-challenger-v2-<hash16>/<quarter>/`; private
  `reports/gbm-challenger/`.
- `studies/gbm_blend_pl.py` and `studies/gbm_blend_pl_run.py` (#1307, `horsetrack japan gbm-blend-pl`,
  `docs/experiments/gbm-blend-pl-japan.md`): family `japan-gbm-blend-pl-v1` on #1338's 13-concept store at BET
  and T-3: the 13-concept ridge (with and without debut/low-starts interactions), the linear and the LightGBM
  top-3 Plackett-Luce models, #1338's depth3 and depth3_native_nan to 600 rounds, and the one-weight ridge + GBM
  margin blends (w fitted on earlier quarters' out-of-fold margins only); orderings scored on the top-3
  Plackett-Luce log loss, including the discounted-stage ordering of the chosen Win member (gammas from earlier
  quarters only). Paired against #1328's anchor and #1338's chosen member; every quarter's p, f, u, P(1st),
  P(top 2), P(top 3), pair probabilities and stage parameters exported under
  `features/japan/models/gbm_softmax/<decision>/japan-gbm-blend-pl-v1-<hash16>/<quarter>/`; private
  `reports/gbm-blend-pl/`.
- `studies/win_forecast_price.py` and `studies/win_forecast_price_run.py` (#1330, `horsetrack japan
  win-forecast-price`, `docs/experiments/win-forecast-price-japan.md`): Win money study pairing outcome models with
  #1293's calibrated closing-share forecast; private `reports/win-forecast-price/`.
- `studies/race_selectivity.py` and `studies/race_selectivity_run.py` (#1331, `horsetrack japan race-selectivity`,
  `docs/experiments/race-selectivity-japan.md`): Win race-selectivity diagnostics and skipping family; private
  `reports/race-selectivity/`.
- `studies/place_model.py`, `studies/place_model_run.py` (#1342, `docs/experiments/place-model-japan.md`) and
  `studies/place_money.py`, `studies/place_money_run.py` (#1343, `docs/experiments/place-money-japan.md`): Place
  top-3 co-placer ordering/dividend expectation and walk-forward money evaluation; private `reports/place-model/`
  and `reports/place-money/`.
- `studies/wide_quinella.py` and `studies/wide_quinella_run.py` (#1344, `horsetrack japan wide-quinella`,
  `docs/experiments/wide-quinella-japan.md`): Wide and Quinella pair-probability and board-blended walk-forward
  return study; private `reports/wide-quinella/`.
- `studies/exacta_exotics.py` and `studies/exacta_exotics_run.py` (#1345, `horsetrack japan exacta-exotics`,
  `docs/experiments/exacta-exotics-japan.md`): family `japan-exacta-exotics-v1`, pool-blended ordering, `< k`
  25th-percentile pool depth and own-stake price-impact evaluation across `FORECAST` (Exacta), `TRIO` and
  `BRACKET_QUINELLA`; private `reports/exacta-exotics/`.
- `studies/multipool_router.py` and `studies/multipool_router_run.py` (#1346, `horsetrack japan multipool-router`,
  `docs/experiments/multipool-router-japan.md`): unified multi-pool EV router across Win, Place, Wide and Quinella;
  private `reports/multipool-router/`.
- `studies/late_flow_timing.py` and `studies/late_flow_timing_run.py` (#1358, `horsetrack japan late-flow-timing`,
  `docs/experiments/late-flow-timing-japan.md`): `T-3` vs `BET` adverse-selection and late-flow gate with
  `BRACKET_QUINELLA` OOF candidate export; private `reports/late-flow-timing/`.
- `studies/ev_calibration_dml.py` and `studies/ev_calibration_dml_run.py` (#1359, `horsetrack japan
  ev-calibration-dml`, `docs/experiments/ev-calibration-dml-japan.md`): per-pool `< k` OOF EV post-calibration and
  cross-fitted DML confidence attribution; private `reports/ev-calibration-dml/`.
- `studies/combination_playbook.py` and `studies/combination_playbook_run.py` (#1360, `horsetrack japan
  combination-playbook`, `docs/experiments/combination-playbook-japan.md`): locked 4-pool (`WIN`, `PLACE`,
  `BRACKET_QUINELLA`, `QUINELLA`) multi-pool combination and confidence-stacking router with exact intra-race top-3
  covariance `Sigma_race` on the causal `T-3 -> BET` clock; private `reports/combination-playbook/`.
- `studies/subregime_dutching.py` and `studies/subregime_dutching_run.py` (#1364, `horsetrack japan
  subregime-dutching`, `docs/experiments/subregime-dutching-japan.md`): continuous conviction tiers,
  `Newcomer`/`Maiden`/class-surface sub-regime `< k` Empirical-Bayes gating and within-pool `Sigma_race` dutching;
  private `reports/subregime-dutching/`.
- `studies/dynamic_staking.py` and `studies/dynamic_staking_run.py` (#1365, `horsetrack japan dynamic-staking`,
  `docs/experiments/dynamic-staking-japan.md`): family `japan-dynamic-staking-v1`, on-the-fly `¥100–¥10,000`
  concave-impact LCB covariance staking across the locked 4-pool universe and private live Saturday bundle refresh;
  private `reports/dynamic-staking/`.
- `studies/dual_stage_order.py` and `studies/dual_stage_order_run.py` (#1368, `horsetrack japan dual-stage-order`,
  `docs/experiments/dual-stage-order-japan.md`): family `japan-dual-stage-order-v1`, 3-family Stage-1 Win OOF simplex
  stack (`elastic_condlogit`, `gbm_depth4_et`, `gbm_pl_depth3`), dedicated Stage-2/3 Co-Finisher head
  (`gbm_cofinish_depth4`), 6-term pairwise pace/draw synergy kernel (`psi_{ij}`) and causal intraday `(venue, surface)`
  track bias across `BET` and `T-3`; private `reports/dual-stage-order/`.
- `studies/pair_final_odds.py` and `studies/pair_final_odds_run.py` (#1369, `horsetrack japan pair-final-odds`,
  `docs/experiments/pair-final-odds-japan.md`): family `japan-pair-final-odds-v1`, `BRACKET_QUINELLA` and
  `QUINELLA` closing-share drift residual forecasters (`ridge`, `gbm`, `< q` convex `blend_ridge_gbm`), cross-pool
  implied-share arbitrage, `< q` Empirical-Bayes `sigma_drift` and exact per-race JRA payout-rate boosts
  (`takeout.race_takeout`); private `reports/pair-final-odds/`.
- `studies/regime_meta_calibrator.py` and `studies/regime_meta_calibrator_run.py` (#1370, `horsetrack japan
  regime-meta-calibrator`, `docs/experiments/regime-meta-calibrator-japan.md`): family
  `japan-regime-meta-calibrator-v1`, continuous 2D smooth monotone `(EV_raw, odds_band)` + fine-regime
  Empirical-Bayes ridge EV meta-calibrator with analytical posterior epistemic SE (`se_meta_est`), unified
  `R_lcb > 1.0 & conf_dml > 0` gating across the locked 4-pool universe, SPA/StepM (`FWER = 0.05`) and causal
  OOF parquet export; private `reports/regime-meta-calibrator/`.
- `studies/dynamic_staking_v2.py` and `studies/dynamic_staking_v2_run.py` (#1371, `horsetrack japan
  dynamic-staking-v2`, `docs/experiments/dynamic-staking-v2-japan.md`): family `japan-dynamic-staking-v2`,
  unified `R_lcb > 1.0` concave-impact covariance staking with `2x WIN` dutching, `1x` vs `2x BRACKET_QUINELLA`
  wheeling, joint `S_pool` + exact `payout_rate_race` dilution, `¥10,000` vs `¥20,000` caps, 3-venue race-day
  outlay/drawdown profile, and private live Saturday bundle v2 refresh; private `reports/dynamic-staking-v2/`.
- `bets/playbook_live.py` (#1372, `horsetrack japan playbook-live`): live race-day playbook scorer and hash-chained
  shadow-log writer across all active JRA bet types (4-pool core `WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA` plus
  validated `QUINELLA_PLACE` / `TRIO` overlays under D19's 2026-12-11 all-pool automated placement authorization),
  paired with `bets/pat.py`'s paper-only multi-pool/multi-tab cart benchmark (`horsetrack japan bets pat bench`) and
  1Hz JRA sentinel poller (`jra_multipool_sentinel`).

Japan betting and bets
- `countries/japan/betting/`: `formations.py` (#139), `plans.py` (#815), `day_cap.py` (#1066: which research
  families still cap, D19 as amended 2026-12-05); `hedge.py` (#1029) archived by #1227.
- `countries/japan/bets/`: `log.py` (#453, uncapped race-day scaling `day_cap_yen: null`, `flat_stake_yen: null`,
  `min_stake_yen: 100`, `max_stake_yen: 10000` in `countries/japan/config/betting.yaml` as amended 2026-12-11),
  `settle.py` (#454), `shortlist.py` (#455), `cli.py` (`docs/specs/bet-log.md`), `pat.py` (#1111, #1372, the 即PAT
  placer and paper cart benchmark, `docs/specs/pat-placer.md`), `playbook_live.py` (#1372).

Japan frame (`countries/japan/frame/`, `docs/specs/frame.md`)
- `spec.py` (FRAME_START, `Block`, `read_year`), `rules.py` (availability rules), `checkpoints.py` (#899;
  the checkpoint grid, #1199),
  `build.py` (byte-stable builds), `dictionary.py` and `check.py` (#895), `cli.py` (`frame build`), `load.py`
  (#894), `mask.py` (#894), `ck_backfill.py` (#918, #919), `ck_conditions.yaml` (#904).
- `blocks/`: `spine.py`; `runs.py` (#907); `static.py` (#905); `career.py` (#904); `jrdb.py` (#903, #910,
  #924); `prices.py` (#897); `sale.py` (#914); `track.py` (#921); `mining.py` and `exclusions.py` (#917);
  `race_extra.py` (#911); `runner_extras.py` (#912); `people.py` (#913); `captures.py` (#899); `board.py`
  (#900); `pairs.py` (#901); `logs.py` (#902); `tn_late.py` (#1130, #1147); `blocks/weather.py` (#906);
  `workouts.py` (#1197, `jv_workouts`: the last 3 JRA-VAN workouts before the race, 14/28-day counts;
  #1206: coverage per centre and course, and the reason a runner has none).

Japan features (`countries/japan/features/`, `docs/specs/features.md`, rules in `docs/feature-spec.md`)
- The feature store above the frame (#1211): `registry.py` (`Reason`, the spec's 1.2 taxonomy; `Fill`, the
  missing-value study's fill menu, #1215; `Feature`, `Concept` with its chosen `fill`, `Registry`,
  `default_registry`); `store.py` (`build_concept`, T-3, T-10 and BET (#1290: post - 66 s, `config/decision.yaml`), into
  `features/japan/store/<concept>/<decision>/<YYYY>.parquet` with a `manifest.json`); `read.py`
  (`read_features`, the models' read API, holdout days dropped); `parity.py` (live builder against the history
  build of a logged day); `cli.py` (`japan features build`); `debut.py` (the reference concept: `is_debut`,
  `first_jra_run`, spec 1.5); `jrdb.py` (#1213, spec 2.7: KYI, CYB and KKA indices, codes as strings, KKA
  shrunk rates, `jrdb_printed`, base odds against the board, index rank against price rank); `jrdb_joa.py`
  (#1225, spec 2.7: the concept `jrdb_joa`, JOA's CID and LS indices and BB marks and rates, its codes as
  strings, base odds against the board and index rank against price rank, from 2003-10-04).
- Form and the in-house speed figure (#1214, spec 2.2): `speed_figure.py` (`figures`, one figure per `runs` row,
  s/km faster than the walk-forward decayed par adjusted for going and pace; `SPEC` frozen as
  `japan-speed-figure-v1`); `form.py` (the concept `form`: last 5 runs, decayed form, figure best-of-3 and trend,
  running style and projected pace, market-relative form, layoffs, changes since the last run, mining DM/TM);
  `speed_figure_validation.py` (`run_validation`: Spearman of `figure_best3` against finish order, private
  report, `docs/experiments/speed-figure-japan.md`).
- Market (#1212, spec 2.1): `market.py` (the concept `market` on the odds checkpoint grid from one official-board
  stream of JRA-VAN, Team-Nave and our logs, a logged race from its logs alone: Win and Place ln shares and ranks,
  moves, phases, late share, velocity, acceleration, updates and elapsed minutes on distinct updates, cross-pool
  Harville gaps and gap velocity for Place, Quinella, Bracket, Wide, Exacta and Trio; #1291's late tier (the moves
  from t5 on, `win_move_t5_t3`, `win_rank_change_t5_d`, the windows and `xp_<pool>_gap_change_t5`),
  `source_not_yet_existing` before 2020-09-26; a live builder from our logs; `coverage_report` and
  `emulation_report`, private).
- Connections (#1236, spec 2.3): `connections.py` (the concept `connections`: jockey and trainer decayed win and
  top-3 rates and A/E against the final price, shrunk with exposure, by surface x SMILE band, venue, situation and
  the jockey's price band; the jockey-trainer pair; the trainer by run and campaign index; `SPEC` frozen as
  `japan-connections-v1`, `tune` and `run_tuning` on the rides before 2013, `coverage_report`;
  `docs/experiments/connections-japan.md`).
- Fitness (spec 2.4): `body_weight.py` (#1238, the concept `body_weight`: the announced weight from
  `card_weights`, counting only from its `card_weights_avail_utc` stamp; the change from the newest known past
  weight, the deviation from the horse's decayed normal and its z within the horse, `first_weigh_in` for a true
  debut); `workouts.py` (#1237, the concept `workouts`: JRA-VAN workouts dated before the race counted over 14,
  28 and 56 days, days since the last, the coverage exposure from `jv_workouts`; final-furlong and overall times
  against a walk-forward par per centre, course and season, latest, best and trend; JRDB's CYB training
  evaluation and CHA effort one-hot; workouts in 28 days and the best final furlong against the trainer's decayed
  pattern over his earlier runners; an unobserved window NaN `source_not_yet_existing`, never 0).
- Pedigree and attributes (#1239, spec 2.6): `pedigree.py` (the concept `pedigree`: sire and dam-sire decayed,
  shrunk win and top-3 rates and A/E by surface, distance band and going with exposure and the lineage level
  rule, the sire's and the dam's offspring on debut and in their first 3 runs, the dam's produce record, the
  breeder's record, all leave-one-out; the sale price relative to its sale's median); `attributes.py` (the
  concept `attributes`: age in months, the card's sex, career starts, wins, class reached and log JRA win
  prize, the owner's shrunk win rate, A/E, starts and size, the stable's size, origin).
- Going (#1276, spec 2.5): `going.py` (the concept `going`, fold mean: the announced going at d x the horse's
  decayed, shrunk A/E in its (surface, going group) cell with exposure, and x pedigree's `sire_ae` read from its
  store; the cyclic day of year x attributes' age and sex; no race-level column; weather is #1283's).
- Course and draw (#1275, spec 2.5 and 2.8): `course_draw.py` (the concept `course_draw`, `Fill.FOLD_MEAN`:
  the relative draw and its cross with field size; decayed, shrunk win and top-3 rates and A/E against the
  final price by course cell (venue, surface, distance, layout and rail, the coarse cell without the rail when
  the fine one holds fewer than `THIN_RACES` races) x the runner's draw third, and x third x form's
  `style_class`, with exposure, leave-one-out, only results before d).
- Field-relative (#1277, spec 2.8): `field_relative.py` (the concept `field_relative`, read from the built form,
  jrdb and connections store files at the same decision time: within-race rank, gap to the best and z of the
  main figures over the runners holding a value, scratched runners never counted; class x decayed figure,
  handicap x carried weight, field size x figure rank; `Fill.FOLD_MEAN`).

Weather (`countries/japan/jma/`, `docs/specs/weather.md`)
- `stations.yaml` (#906); `parse.py` and `weather.py` (#925, #831; lag in `config/jma.yaml`); `fetch.py` (#926,
  private `reports/jma-weather-fetch.md`).
- 10-minute table (#1282): `stations.yaml` `points` (etrn and bosai ids, `station_meta`); `etrn.py` (etrn page URL,
  task, parser, backfill station-days); `etrn_fetch.py` (the backfill at 2 requests/s stepping down to 1,
  `etrn_http` and `etrn_step_down` in `config/jma.yaml`, private `reports/jma-etrn-backfill.{json,log}` and
  `reports/jma-etrn-10min-coverage.md`); `weather_10min.py` (`processed/jra/weather_10min.parquet`, the 20-minute
  `ten_minute_lag_min`).
- Live 10-minute poll (#1280): `bosai.py` (bosai URLs, 3-hour blocks, the block parser into #1282's row); `live.py`
  (`japan weather live`: the poll through `core.ingest` into `processed/jra/weather_live/`, raw blocks under
  `raw/jma/bosai/`, `read_live`, `as_of`, the lag log and summary, `compare_with_etrn`, `poll_plan` and the
  LaunchAgent `--print-launchd`/`--install-launchd`).

Team-Nave (`countries/japan/teamnave/`, `docs/specs/teamnave.md`)
- `fetch.py` (#1129, #1137); `cache.py` (`raw/teamnave/odds/<YYYY-MM-DD>/<rcs>-<rno>-<KIND>.json.zst`);
  `parse.py`; `gaps.py` (`config/teamnave.yaml`); `tables.py` (`teamnave_odds`); `coverage.py`
  (`reports/teamnave-coverage.md`); `forward.py` (#1132, `raw/teamnave/_early.json`, install-agent); `parity.py`
  (#1132, #1147: `reports/teamnave-parity.md`, `reports/teamnave-board-lag.json`); `grid_parity.py` (#1199:
  JRA-VAN's `board_<cp>` against `tn_late_<cp>` on the grid's overlap, `reports/teamnave-grid-parity.md`);
  frame blocks in `frame/blocks/tn_late.py`.

Board (`countries/japan/board/`, `docs/specs/board-at-t.md`)
- `availability.py` (#1141): `board_available`, the one availability rule; `snapshot.py`
  (`live_checkpoint_by_stamp`, #1103); `feed.py` (`docs/specs/board-feed.md`); `ensemble_live.py` (#814, #1033);
  `plans_live.py` (#820, #1033).

Elsewhere
- `countries/hongkong/hkjc/`: the Hong Kong source (paused).
- Not indexed one by one: earlier modules under `countries/japan/studies/`, `handicap/`, `shadow/`,
  `logger/`, `jra/`, `nar/`; each module's docstring names its ticket.
