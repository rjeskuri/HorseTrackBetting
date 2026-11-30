# Architecture

How the moving pieces fit, in five views (view 3 has a sub-view of the master frame, 3a). Each diagram is followed by a legend that names the code
behind each box. Paths are relative to `src/horsetrack/` unless they start with `scripts/`, `docs/`
or `.github/`.

Conventions in every diagram:
- A solid box is built: its legend entry names the module or script on `main`.
- A dashed grey box (class `planned`) is not built yet. It carries the ticket that builds it and no
  module path. A dashed arrow is a flow that does not run yet.
- A thick-bordered box (class `owner`) is an owner decision: nothing downstream of it moves without
  the owner's answer on a ticket.

Simplified diagrams of the models themselves, in six views from the decision to the race-day
timeline, are in [docs/modeling.md](modeling.md); view 4 here stays at the level of the evaluation
harness and governance.

When an epic changes one of these flows, its last ticket updates this file.

## 1. System overview

### 1a. Sources and machines

```mermaid
flowchart LR
  subgraph src["Sources"]
    jra["jra.go.jp<br>official odds, cards, results"]
    nar["nar.netkeiba.com<br>NAR odds and race lists"]
    nk["netkeiba<br>race history"]
    jrdb["JRDB files<br>(licensed)"]
    hkjc["HKJC<br>(paused)"]
    jma["JMA weather<br>(#89)"]
    jv["JRA-VAN DataLab<br>(licensed)"]
  end
  subgraph mach["Machines"]
    mac["The Mac<br>harness sessions, log-day,<br>store, board-serve, shadow-day"]
    vm["Ubuntu A1 VM<br>log-day under a systemd timer"]
    win["Windows VM<br>JV-Link export"]
    run["Ephemeral compute<br>remote runner (#288)"]
  end
  jra --> mac
  jra --> vm
  nar --> mac
  nar --> vm
  nk --> mac
  jrdb --> mac
  hkjc --> mac
  jma -.-> mac
  jv --> win
  win -->|"export copied"| mac
  vm -->|"pull-vm"| mac
  mac -.->|"heavy fits"| run
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  class jma,run planned
```

| Box | Code |
| --- | --- |
| jra.go.jp | `countries/japan/jra/capture.py`, `countries/japan/jra/official_pages.py`, `countries/japan/jra/official_card.py`, `countries/japan/jra/exotic_pages.py`, `countries/japan/jra/going.py`; config `countries/japan/config/jra.yaml` |
| nar.netkeiba.com | `countries/japan/nar/capture.py`, `countries/japan/nar/pages.py`; config `countries/japan/config/nar.yaml`; research `docs/research/nar-data-access.md` |
| netkeiba | `countries/japan/jra/netkeiba/` (parsers and `countries/japan/jra/netkeiba/urls.py`), driven by `countries/japan/jra/adapter.py` |
| JRDB files | `countries/japan/jrdb/parse.py`, `countries/japan/jrdb/join.py`, `countries/japan/jrdb/pedigree.py`, `countries/japan/jrdb/tables.py`; field specs and data stay under the data dir |
| HKJC | `countries/hongkong/hkjc/adapter.py` and the parsers beside it; config `countries/hongkong/config/hkjc.yaml` |
| JMA weather | planned, #89 |
| JRA-VAN DataLab, Windows VM | the export is made by JV-Link on the Windows VM (#196; no repository code runs there; research `docs/research/jravan-cloud-windows.md`) and copied to `raw/jravan/` on the Mac; the parsers are `countries/japan/jravan/` (view 3); spec `docs/specs/jravan.md` |
| The Mac | the CLI `cli.py` (`horsetrack ...`); every request goes through `core/ingest/fetcher.py`; the LaunchAgent `countries/japan/logger/launchd.py` |
| Ubuntu A1 VM | set up by `scripts/vm_setup.sh`; units from `countries/japan/logger/systemd.py`; its trial run is #223 |
| pull-vm | `countries/japan/logger/pull_vm.py` (nightly, and live with `--every`, #236) |
| Ephemeral compute | planned, epic #288 (#292, #293, #295) |

### 1b. Stores and outputs

Everything below lives under `$HORSETRACK_DATA_DIR`, outside the repository (`core/paths.py`,
`core/env.py`, `.env.example`). Only the committed registry summary, the public leaderboard and the
reports that carry no licensed-source output are in git. The bet log is the owner's financial
record and never leaves the data dir.

```mermaid
flowchart LR
  logd["log-day"]
  scr["scrape and store build"]
  fits["model fits and studies"]
  shd["shadow-day"]
  raw[("raw/ and interim/<br>page cache, manifest, parse cache")]
  proc[("processed/<br>Parquet tables")]
  odds[("odds_snapshots/ and vm/<br>odds logs, results sidecars")]
  mdl[("models/japan/v0/")]
  shlog[("shadow/japan/<br>sealed shadow log")]
  reg[("registry/ and reports/<br>incl. the private leaderboard")]
  lbd["leaderboard build"]
  pubd["docs/leaderboard/<br>public rows"]
  bets["bets check, record,<br>settle, shortlist"]
  betd[("bets/japan/<br>bet log, settled files")]
  board["board page"]
  spage["shadow page"]
  phone["phone via tunnel (#505)"]
  summ["docs/experiments/<br>registry summary"]
  logd --> odds
  scr --> raw --> proc
  proc --> fits --> mdl
  fits --> reg --> summ
  reg --> lbd
  lbd -->|"private rows"| reg
  lbd --> pubd
  reg -->|"shortlist"| bets
  proc -->|"final dividends"| bets
  bets --> betd
  betd -->|"played per option"| bets
  odds --> board
  odds --> spage
  mdl --> spage
  odds --> shd
  odds -->|"compact"| proc
  odds -->|"results sidecars"| scr
  odds -->|"nowcast fit"| fits
  mdl --> shd --> shlog
  board --> phone
  spage --> phone
```

| Folder or box | Written by | Read by |
| --- | --- | --- |
| `raw/{source}/` (pages, `manifest.sqlite`) | `core/ingest/fetcher.py`, `core/ingest/queue.py`; the one-time HKTrack copy `scripts/port_hktrack_data.py` | `core/store/build.py` |
| `raw/jravan/` (the JV-Data export: `stored/`, `timeseries/`, its `README.md` and `manifest.json`; #196) | copied from the Windows VM; no code in the repository writes it | the `countries/japan/jravan/` parsers; `countries/japan/jravan/check.py` checks it against the workbook |
| `specs/jravan/` (the JV-Data specification workbook) | placed by the owner | `countries/japan/jravan/spec.py`, at run time, so no layout is in the repository |
| `interim/{source}/` (parse cache) | `core/store/cache.py` | `core/store/build.py` |
| `interim/jravan/records/` (the dump: one Parquet file per file of each unmapped JV-Data family, and `_dump.json`) | `countries/japan/jravan/dump.py` (`horsetrack japan jravan dump`) | the coverage audit `countries/japan/research/coverage.py`; no model |
| `processed/{source}/` | `core/store/build.py`, `countries/japan/jrdb/tables.py`, `countries/japan/logger/compact.py` (`odds_timeseries/`); for `jravan`, `countries/japan/jravan/{races,runners,dividends,odds,votes,masters,bloodlines,timeseries}.py` | `core/store/tables.py`, `core/store/asof.py`, the model fits (`countries/japan/models/v0/store.py` takes the source); `countries/japan/jravan/reconcile.py` |
| `odds_snapshots/{source}/{date}/` | `countries/japan/odds_log.py` from log-day | `countries/japan/board/`, `countries/japan/shadow/day.py`; `countries/japan/logger/compact.py` (into `processed/jra/odds_timeseries/`); `countries/japan/jra/adapter.py` (`_logged_results`: the #225 results sidecars, so the store build fills `races.result_published_utc`); `countries/japan/models/v0/nowcast.py` (`training_examples` fits from it); `countries/japan/logger/compare.py` (the HKTrack cutover comparison) |
| `vm/{alias}/` | `countries/japan/logger/pull_vm.py` | `board-serve` and `shadow-day` with `--from-vm` |
| `logs/japan/` | log-day's health lines and block markers (`countries/japan/logger/health.py`, `countries/japan/logger/log_day.py`) | the owner |
| `models/japan/v0/` | `countries/japan/models/v0/calibration.py`, `countries/japan/models/v0/nowcast.py`, `countries/japan/models/v0/ordering.py`, `countries/japan/models/v0/residual.py` | `countries/japan/models/v0/loader.py` |
| `shadow/japan/{date}.jsonl` | `countries/japan/shadow/log.py` (also through `log_decisions` in `countries/japan/models/shadow.py`) | `countries/japan/models/shadow.py` (`read_shadow`, development days only, then `settle_shadow` against the final dividends, #101); the shadow page never reads it |
| `registry/{country}.jsonl` | `core/eval/registry.py`, from the studies and fits | its committed summary `docs/experiments/registry/japan/`; `countries/japan/research/leaderboard_build.py` (the leaderboard rows) |
| `reports/` | `core/eval/reports.py` (`write_report`), `core/store/checks.py` | the owner |
| `reports/candidate-cells/` | the studies, in the candidate-cell schema (#430), e.g. `countries/japan/research/exacta_ceiling.py` | `countries/japan/research/leaderboard_build.py` |
| `reports/leaderboard-japan.{md,json}` (the private leaderboard, withheld figures included) | `countries/japan/research/leaderboard_build.py` (`horsetrack japan leaderboard`), through `core/eval/leaderboard.py` (`write_leaderboard`) | the owner; `countries/japan/bets/shortlist.py` rebuilds the rows itself and writes no file |
| `docs/leaderboard/japan.md` (in git) | `horsetrack japan leaderboard --public`: the public rows, withheld rows listed by id only (D21) | the owner |
| `bets/japan/{date}.jsonl` | `countries/japan/bets/log.py` (`horsetrack japan bets record`), hash-chained, one file per race day; spec `docs/specs/bet-log.md` | `countries/japan/bets/cli.py` (`check`, `settle`, `shortlist`) |
| `bets/japan/{date}.settled.json` | `countries/japan/bets/cli.py` (`bets settle`), from `countries/japan/bets/settle.py` | `countries/japan/bets/shortlist.py` (what was played on each option) |
| `features/`, `jrdb/`, `fixtures/` | `countries/japan/handicap/` feature sets; JRDB specs; real pages for `local` tests | the fits; `countries/japan/jrdb/parse.py`; the `local` tests |
| board page, shadow page | `countries/japan/board/server.py` (`board-serve`, bound to localhost), `countries/japan/board/web/` | the owner's browser |
| phone via tunnel | `countries/japan/board/tunnel.py` (`board-serve --tunnel`: a cloudflared quick tunnel, every path behind a per-run access token in `board/access-token`; docs/specs/board-feed.md) | the owner's phone |

## 2. Race-day data flow

### 2a. Logging the odds

```mermaid
flowchart TD
  ld["launchd agent (Mac)"]
  sd["systemd timer (VM)"]
  logday["log-day<br>every venue, one process"]
  sched["scheduler<br>one request budget per source"]
  fet["fetcher<br>per-host rate, circuit breaker,<br>block policy"]
  capj["JRA capture"]
  capn["NAR capture"]
  resp["results polling (#225)"]
  olog[("odds snapshot log<br>and results sidecar")]
  health["health lines,<br>block markers, alerts"]
  pull["pull-vm --every<br>live pull (#236)"]
  vmdir[("vm/{alias}/ on the Mac")]
  ld --> logday
  sd --> logday
  logday --> sched
  sched --> capj
  sched --> capn
  sched --> resp
  capj --> fet
  capn --> fet
  resp --> fet
  fet --> olog
  logday --> health
  olog -->|"VM only"| pull --> vmdir
```

| Box | Code |
| --- | --- |
| launchd agent, systemd timer | `countries/japan/logger/launchd.py`, `countries/japan/logger/systemd.py` (both start `log-day --unattended` every 30 minutes) |
| log-day | `countries/japan/logger/log_day.py` (lock, per-source sites, block handling, alerts) |
| scheduler | `countries/japan/logger/schedule.py`; config `countries/japan/config/logger.yaml` |
| fetcher | `core/ingest/fetcher.py` (cache-first, per-host rate and breaker, block pages quarantined) |
| JRA capture, NAR capture | `countries/japan/jra/capture.py`, `countries/japan/nar/capture.py` |
| results polling | `countries/japan/logger/schedule.py` with logger.yaml's `results` block, `countries/japan/jra/capture.py` |
| odds snapshot log | `countries/japan/odds_log.py`; spec `docs/specs/odds-log.md` |
| health lines | `countries/japan/logger/health.py` |
| pull-vm | `countries/japan/logger/pull_vm.py` |

### 2b. From the board at t to the phone and the bet log

```mermaid
flowchart TD
  olog[("odds log<br>(Mac or vm/{alias})")]
  bat["board at t,<br>decision grid"]
  feed["live board feed"]
  bpage["board page"]
  fits[("v0 fits, current.json")]
  now["nowcast"]
  sv["shadow values"]
  flags["avoid flags"]
  pick["pick rule (#100)"]
  slog[("sealed shadow log")]
  sfeed["shadow feed"]
  spage["shadow page"]
  tun["tunnel to the phone (#505)"]
  lbp[("private leaderboard<br>(reports/)")]
  short["day's shortlist<br>and cap left"]
  hand["bets placed by hand<br>flat stakes, ¥30,000 day cap"]
  blog[("bet log")]
  settle["settlement against<br>the final dividends"]
  olog --> bat
  olog --> feed --> bpage
  bat --> now --> sv
  fits --> now
  fits --> sv
  bat --> flags
  sv -->|"shadow-day"| slog
  flags --> slog
  sv -.-> pick -.-> slog
  sv -->|"board-serve"| sfeed
  flags --> sfeed
  sfeed --> spage
  bpage --> tun
  spage --> tun
  lbp --> short
  blog -->|"staked so far"| short
  short --> hand
  tun -->|"owner reads"| hand
  hand -->|"bets check, record"| blog
  blog --> settle
  settle -->|"played per option"| short
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  classDef owner stroke-width:3px
  class pick planned
  class hand owner
```

| Box | Code |
| --- | --- |
| board at t, decision grid | `countries/japan/board/snapshot.py`; grid in `countries/japan/config/decision.yaml` (D2); spec `docs/specs/board-at-t.md` |
| live board feed, board page | `countries/japan/board/feed.py`, `countries/japan/board/server.py`, `countries/japan/board/web/board.html`, `countries/japan/board/web/board.js`; spec `docs/specs/board-feed.md` |
| v0 fits | `countries/japan/models/v0/loader.py` reads them |
| nowcast | `countries/japan/models/v0/nowcast.py`; config `countries/japan/config/nowcast_v0.yaml` |
| shadow values | `countries/japan/models/v0/shadow_values.py` (with `countries/japan/models/v0/calibration.py`, `countries/japan/models/v0/ordering.py`, `countries/japan/models/v0/residual.py`) |
| avoid flags | `countries/japan/board/flags.py`; config `countries/japan/config/avoid_flags.yaml` |
| pick rule | shadow EV in `countries/japan/models/decision.py` (#100); settled, staked flat under the cap and scored on paper in `countries/japan/models/shadow.py`, run by `countries/japan/studies/shadow_run.py` (#101) |
| sealed shadow log | `countries/japan/shadow/log.py`, written by `shadow-day` in `countries/japan/shadow/day.py`; spec `docs/specs/shadow-log.md` |
| shadow feed, shadow page | `countries/japan/board/shadow_feed.py`, `countries/japan/board/server.py`, `countries/japan/board/web/shadow.html`, `countries/japan/board/web/shadow.js` |
| tunnel to the phone | `countries/japan/board/tunnel.py`, started by `board-serve --tunnel` (`countries/japan/board/server.py` gates every path with the run's access token); spec `docs/specs/board-feed.md` |
| private leaderboard | `reports/leaderboard-japan.{md,json}` under the data dir, written by `countries/japan/research/leaderboard_build.py` (`horsetrack japan leaderboard`); spec `docs/specs/leaderboard.md` (view 4) |
| day's shortlist and cap left | `countries/japan/bets/shortlist.py`, run as `horsetrack japan bets shortlist --date D` (`countries/japan/bets/cli.py`): the top-ranked, measured options with their CI, the variants searched, a `[look-ahead]` label where the selection reads a later board, the day's staked total and the cap left; terminal only, nothing written (D21) |
| bets placed by hand | the owner, on the betting site; no code logs in to a betting account or places a bet. Flat stake and the ¥30,000 race-day cap are the owner's, set in `countries/japan/config/betting.yaml` |
| bet log | `countries/japan/bets/log.py` (`BetLog`, `bets check` and `bets record`; `bet_log_path`, `load_limits`), `$HORSETRACK_DATA_DIR/bets/japan/{date}.jsonl`; spec `docs/specs/bet-log.md` |
| settlement | `countries/japan/bets/settle.py`, `bets settle --date D`, into `{date}.settled.json`; a holdout day's bets are labelled `holdout` and not settled (`is_holdout_day`, `core/eval/holdout.py`) |

The shortlist is a terminal listing, not a feed: the shadow page and the phone do not show it. The
settled file feeds back only into the shortlist's "played" line; turning settled bets into
leaderboard rows is not built.

Two processes compute shadow values from the same odds log and fits: `shadow-day` seals them into the
shadow log, and `board-serve` recomputes them for the shadow feed, which never reads the log. Both read
the VM's pulled copy with `--from-vm`.

## 3. History and store flow

```mermaid
flowchart TD
  scrape["scrape plan / run"]
  adap["source adapters"]
  fet["fetcher"]
  raw[("raw cache and manifest")]
  pw["parse worker,<br>parse cache"]
  build["store build"]
  jrdbb["JRDB build"]
  jvx[("JRA-VAN export<br>raw/jravan/")]
  jvb["JRA-VAN build"]
  jvt[("jravan odds_timeseries/")]
  recon["reconciliation"]
  comp["compact odds logs"]
  tables[("store tables")]
  checks["store checks,<br>rebuild check"]
  asof["as-of views,<br>availability.yaml"]
  feat["handicap features"]
  fits["model fits"]
  olog[("odds logs,<br>results sidecars")]
  scrape --> adap --> fet --> raw
  olog --> comp
  olog -->|"results sidecars,<br>JRA adapter hook"| build
  raw --> pw --> build --> tables
  jrdbb --> tables
  jvx --> jvb --> tables
  jvb --> jvt
  tables --> recon
  comp --> tables
  tables --> checks
  tables --> asof
  tables --> feat --> fits
  tables --> fits
  asof -.->|"#73"| feat
  asof -.->|"#73"| fits
```

| Box | Code |
| --- | --- |
| scrape plan / run | `core/ingest/cli.py` (`horsetrack scrape ...`), `core/ingest/runner.py`, `core/ingest/queue.py` |
| source adapters | `core/ingest/adapters.py` (contract and registry), `countries/japan/jra/adapter.py`, `countries/hongkong/hkjc/adapter.py` |
| fetcher | `core/ingest/fetcher.py` |
| parse worker, parse cache | `core/store/parse_worker.py`, `core/store/cache.py` |
| store build | `core/store/build.py`, `core/store/cli.py` (`horsetrack store ...`); spec `docs/specs/store.md` |
| JRDB build | `countries/japan/jrdb/tables.py` (`horsetrack japan jrdb build`) |
| JRA-VAN export, JRA-VAN build | `countries/japan/jravan/` (`horsetrack japan jravan ...`): `races.py`, `runners.py`, `dividends.py`, `odds.py` (`final-odds`), `votes.py`, `masters.py`, `bloodlines.py`, `timeseries.py`, with `check.py` and `dump.py`, over `records.py`, `keys.py` and `spec.py`. It reads `raw/jravan/` and writes the `jravan` source's tables under `processed/jravan/`; spec `docs/specs/jravan.md` |
| jravan odds_timeseries/ | `countries/japan/jravan/timeseries.py`, in the odds log's own schema (`countries/japan/logger/compact.py`), into `processed/jravan/odds_timeseries/` |
| reconciliation | `countries/japan/jravan/reconcile.py` (`horsetrack japan jravan reconcile`): the jravan and `jra` (netkeiba) stores compared race by race, runner by runner and dividend by dividend; its detail goes through `write_report` |
| odds logs, results sidecars | `odds_snapshots/{source}/{date}/` from log-day (view 2a); the store build reads the sidecars through `countries/japan/jra/adapter.py` (`result_published_utc()`, `result_unpublished_utc()`) |
| compact odds logs | `countries/japan/logger/compact.py` (`horsetrack japan compact`), into `processed/jra/odds_timeseries/` |
| store tables | `core/store/schemas.py`, `core/store/tables.py`; one set per source key (`jra`, `nar`, `hkjc`, `jravan`; `docs/specs/store.md`) |
| store checks, rebuild check | `core/store/checks.py`, `scripts/check_store_rebuild.py` |
| as-of views | `core/store/asof.py`, `countries/japan/config/availability.yaml` (owner decisions); spec `docs/specs/as-of.md` |
| handicap features | `countries/japan/handicap/pp.py`, `countries/japan/handicap/factors.py`, `countries/japan/handicap/workouts.py`, `countries/japan/handicap/workouts_jravan.py`, `countries/japan/handicap/track_bias.py` |
| model fits | `countries/japan/models/v0/` (scoped reader `countries/japan/models/v0/store.py`), `countries/japan/studies/calibration.py` |

The as-of views exist, but the features and fits do not read through them yet; the dashed arrows are
that wiring, under the model-stack epic #73.

The JRA-VAN build is a second path into the store, under its own source key `jravan`: it reads the
export that is already on the Mac instead of fetching pages, so it has no fetcher, no manifest and
no parse cache. Its tables are read through the same readers, the same availability rules and the
same holdout and D10 guards as the netkeiba (`jra`) store; no model reads them yet. Its JRA races
are reconciled with the netkeiba store (the reconciliation box), and `docs/data-coverage.md` states
per model input which source and table supplies it.

### 3a. The master frame (epic #892)

```mermaid
flowchart TD
  jvt[("jravan tables:<br>races, runners, odds_timeseries,<br>final_odds, pool_votes, dividends,<br>career_counts, race_extras, runner_extras,<br>sales, mining_predictions, ...")]
  jdt[("JRDB tables:<br>jrdb_pre_race, jrdb_workouts,<br>jrdb_post_race, jrdb_races,<br>jrdb_meetings, OZ/OW/OU odds")]
  jrt[("jra tables:<br>our odds logs, track_condition")]
  wxt[("JMA weather table")]
  rules["availability rules<br>(avail, static, pending, label)"]
  build["frame build:<br>spine, then each block, a year at a time"]
  files[("frame files:<br>panel / block / year.parquet,<br>build records")]
  runs[("runs: the form history,<br>long, from 1954")]
  dict["data dictionary,<br>frame check"]
  loaders["loaders: load_frame, load_pairs,<br>load_captures, load_runs"]
  mask["mask_at: the frame as known at t"]
  ff["frame_features: the approved columns"]
  der["derivation scripts"]
  mem["members"]
  pend["JRDB comment block<br>(waits on #715's table)"]
  jvt --> build
  jdt --> build
  jrt --> build
  wxt --> build
  rules --> build
  build --> files
  jvt --> runs
  runs --> files
  files --> dict
  files --> loaders
  loaders --> mask
  dict --> ff
  loaders --> der
  der --> mem
  mask -.-> der
  ff -.-> der
  pend -.-> build
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  class pend planned
```

| Box | Code |
| --- | --- |
| jravan tables, JRDB tables, jra tables, JMA weather table | the store tables of view 3 (`processed/<source>/`): `countries/japan/jravan/`, `countries/japan/jrdb/tables.py`, `countries/japan/logger/compact.py` and `countries/japan/jra/`, and `countries/japan/jma/weather.py` (`processed/jra/weather.parquet`, #925) |
| availability rules | `countries/japan/frame/rules.py`: each block's rule and availability time from `countries/japan/config/availability.yaml` (#916); spec `docs/specs/as-of.md` |
| frame build | `countries/japan/frame/build.py` (`build_year`), `countries/japan/frame/cli.py` (`horsetrack japan frame build`), the spine `countries/japan/frame/blocks/spine.py` (#893); the blocks are the other modules of `countries/japan/frame/blocks/`, found by `blocks.registry()`, and `countries/japan/frame/checkpoints.py` keeps the captures behind the board blocks (#899) |
| frame files | `$HORSETRACK_DATA_DIR/processed/japan/frame/<panel>/<block>/<year>.parquet` and `_build/`, outside the repository (D21); panels `runners`, `pairs` and `long`; spec `docs/specs/frame.md` |
| runs | `countries/japan/frame/blocks/runs.py` (#907): every JRA, NAR and overseas run of the form history, built from its sources alone and before the blocks built from the spine; `countries/japan/frame/ck_backfill.py` reads it to fill the CK counts before 2007-10-06 (#918, #919) |
| data dictionary, frame check | `countries/japan/frame/dictionary.py` and `countries/japan/frame/check.py` (`horsetrack japan frame dictionary` and `frame check`, #895); the committed declarations are `docs/specs/frame-dictionary.md`, the figures stay in the private reports |
| loaders | `countries/japan/frame/load.py` (`load_frame`, `load_pairs`, #894), `countries/japan/frame/blocks/captures.py` (`load_captures`, #899), `countries/japan/frame/blocks/runs.py` (`load_runs`, #907): column-scoped reads a year at a time |
| mask_at | `countries/japan/frame/mask.py` (`mask_at`, `decision_times`, #894): nulls each block's features where its availability is after t, by the block's rule |
| frame_features | `countries/japan/feature_boundary.py` (`frame_features`, #898): approves a column only as a feature or has column of an `avail` or `static` block of the dictionary, never a `y_` label; the inventory entry is `master_frame` in `countries/japan/config/model_inputs.yaml` |
| derivation scripts, members | `countries/japan/research/money_flow.py` (`load_captures` and `load_frame`: the capture panel, and the `y_price`, `y_result`, `board_t11` and `board_t6` columns; member `board_flow_v1`, #810) and `countries/japan/board/ensemble_live.py` (`panel_values` of `captures.py` on race day, #814); `research/market_form.py` and `research/ensemble.py` read the store tables the blocks are built from |
| JRDB comment block | not built: #920 waits on #715's table |

The frame is one row per JRA runner on every development race day from 2003-10-04, a block and a
year at a time, and every block declares its availability rule, so what is known at a decision time
is a property of the file and not of each study. The solid arrows run in code on main. The dashed
arrows are the wiring still to do: no derivation script calls `mask_at` or `frame_features` yet,
and most members read the store tables the blocks are built from rather than the frame. The
track-condition blocks (`track_first`, `track_last`, #921) are built in code, but they hold no
file until #228's backfill writes `processed/jra/track_condition.parquet`.

## 4. Governance and evaluation

```mermaid
flowchart TD
  own["Owner decisions<br>on tickets"]
  ps["problem statement<br>D1-D21"]
  cfg["country configs<br>scoring, folds, holdout,<br>decision, availability"]
  hold["locked holdout (A2),<br>use log"]
  folds["walk-forward folds"]
  study["pre-registered study"]
  score["scoring and<br>paired bootstrap"]
  snoop["SPA / StepM,<br>segment shrinkage,<br>tail-return curve"]
  reg[("run registry")]
  rep["experiment report"]
  ledger["ledger"]
  lb["leaderboard<br>every option a row,<br>ranked (D16, D17)"]
  short["shortlist"]
  hand["bets placed by hand<br>flat stakes, ¥30,000 day cap (D19)"]
  blog["bet log and<br>settlement"]
  card["model card"]
  own --> ps --> cfg
  cfg --> folds
  cfg --> hold
  own -->|"opens (D15)"| hold
  folds --> study
  study --> score --> reg
  study --> snoop --> reg
  reg --> rep
  rep --> ledger
  rep --> card
  reg --> lb
  lb --> short --> hand --> blog
  blog -->|"played per option"| short
  blog -.->|"settled bets as rows"| lb
  lb -->|"ranking checked<br>at the opening (D15)"| hold
  classDef owner stroke-width:3px
  class own,ps,hold,hand owner
```

| Box | Code or document |
| --- | --- |
| Owner decisions | answers on `needs-input` tickets; never a `Ruling:` (see CLAUDE.md, "Modeling governance") |
| problem statement | `docs/problem-statement.md` (D1-D21, signed) |
| country configs | `countries/japan/config/scoring.yaml` (D6, D7), `countries/japan/config/folds.yaml` (D9), `countries/japan/config/holdout.yaml` (D11, D12), `countries/japan/config/decision.yaml` (D2), `countries/japan/config/availability.yaml` (#80); read through `core/config.py` |
| locked holdout | `core/eval/holdout.py` (`LockedHoldout.open`, `split_off`); every use appends a line to the country's `holdout_log.jsonl`, committed with the PR (the first opening creates it) |
| walk-forward folds | `core/eval/folds.py` |
| pre-registered study | e.g. `countries/japan/studies/calibration.py` |
| scoring and paired bootstrap | `core/eval/scoring.py`, `core/eval/bootstrap.py` |
| SPA / StepM, segment shrinkage, tail-return curve | `core/eval/snooping.py`, `core/eval/segment_roi.py` (D17); `core/eval/tail.py` (realised return by claim quantile band, meeting bootstrap, D7) |
| run registry | `core/eval/registry.py`; summary `docs/experiments/registry/japan/` |
| experiment report | template `docs/experiment-report.md`; reports in `docs/experiments/`; licensed-source outputs through `core/eval/reports.py` into the data dir |
| ledger | `docs/ledger.md` |
| leaderboard | `core/eval/leaderboard.py` (rows, shrinkage within a pool, ranking, writers; `rows_from_registry`); `countries/japan/research/leaderboard_build.py` (`horsetrack japan leaderboard`: the registry and the candidate-cell files into the private leaderboard under the data dir and, with `--public`, `docs/leaderboard/japan.md`); `countries/japan/research/leaderboard_backfill.py` (the legacy families); spec `docs/specs/leaderboard.md` |
| shortlist | `countries/japan/bets/shortlist.py` (`horsetrack japan bets shortlist`; view 2b) |
| bets placed by hand | the owner; no code places a bet. Flat stake and cap: `countries/japan/config/betting.yaml`, checked and flagged, never blocked, by `countries/japan/bets/log.py` |
| bet log and settlement | `countries/japan/bets/log.py`, `countries/japan/bets/settle.py`, `countries/japan/bets/cli.py`; spec `docs/specs/bet-log.md` (view 2b). The dashed arrow is not built: settlement feeds only the shortlist's "played" line today |
| model card | `countries/japan/MODEL_CARD.md`, `countries/hongkong/MODEL_CARD.md` |

Nothing is adopted or rejected (D16 as amended 2026-11-27, epic #447): the leaderboard ranks every
option and the top-ranked are played by hand. The owner gates three places: the problem statement
and the configs that encode it, every holdout opening (a check on whether the ranking holds, not a
pass or fail), and staking, which is the flat stakes, the ¥30,000 race-day cap and every bet placed
by hand.

## 5. Harness workflow

```mermaid
flowchart LR
  tkt["ticket on the board"]
  tests["tests first,<br>proved red"]
  code["code"]
  rev["review"]
  pr["pull request"]
  ci["CI: verify"]
  land["land"]
  dep["deploy guard"]
  disp["dispatch next ticket"]
  ask["needs-input<br>to the owner"]
  tkt --> tests --> code --> rev --> pr --> ci --> land --> dep --> disp --> tkt
  rev -->|"findings"| code
  tkt -.-> ask -.-> tkt
```

| Box | Code |
| --- | --- |
| ticket, tests, code, review, land, dispatch | the harness tooling outside this repository (`harness-board`, `harness-red`, `harness-pr`, `/harness:work`); templates `.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md` |
| commit and push guards | `.githooks/pre-commit`, `.githooks/pre-push`, `.githooks/pre-merge-commit` |
| CI: verify | `.github/workflows/ci.yml` runs lint, the plan, four duration-balanced test shards and the `verify` aggregate (the required check) on each PR, on push to main and nightly (view 5a); `scripts/verify.sh` is the same suite plus lint in one local run; the public-tree guard `scripts/check_public_tree.py`; the non-required shadow selection report `scripts/select_tests.py` and the `slow` marker policy (`docs/specs/ci-test-selection.md`) |
| deploy guard | `.github/workflows/deploy.yml` runs `scripts/deploy_guard.py` and the smoke check `scripts/smoke.sh` |

### 5a. CI: the shards behind `verify`

The suite runs in four matrix jobs side by side with lint and the plan (#859). Each shard computes
its own files from the same deterministic plan, so no shard waits for the plan job; only `verify`
does. `verify` runs `if: always()`, so a failed, cancelled or skipped job turns it red instead of
skipping it, and it is the one name branch protection and `harness-pr land` require. Pull
requests, push to main and the nightly run all run these jobs; `select` runs beside them on pull
requests only, and nothing needs it.

```mermaid
flowchart LR
  man[(".test-durations.json")]
  lint["lint"]
  plan["plan<br>collect the suite,<br>check the coverage"]
  s0["shard 0"]
  s1["shard 1"]
  s2["shard 2"]
  s3["shard 3"]
  ver["verify<br>(required check)"]
  sel["select<br>(informational)"]
  man --> plan
  man --> s0
  man --> s1
  man --> s2
  man --> s3
  lint --> ver
  plan -->|"collected total"| ver
  s0 -->|"JUnit XML"| ver
  s1 -->|"JUnit XML"| ver
  s2 -->|"JUnit XML"| ver
  s3 -->|"JUnit XML"| ver
```

| Box | Code |
| --- | --- |
| .test-durations.json | the repo-root manifest of recorded seconds per test file, written from a JUnit XML by `scripts/durations_manifest.py` |
| lint | `ruff check .` and `ruff format --check .` |
| plan | `pytest --collect-only -q`, then `scripts/ci_test_plan.py --check`: every collected file in exactly one shard; the collected count is the job's output |
| shard 0-3 | `scripts/ci_test_plan.py --shard K` (greedy longest-first on the manifest; a file it lacks weighs the mean recorded cost, at least the median; an empty or unknown shard fails the job), then `pytest -n 4 --dist load` on those files; uploads the JUnit XML and the phase timings as `test-timings-shard-K`, on failure too |
| verify | `scripts/ci_aggregate.py`: red on any job not succeeded, a missing shard artifact, a failed or errored test, or shard testcases not adding up to the plan's collected total |
| select | `scripts/select_tests.py`, the shadow selection report (`docs/specs/ci-test-selection.md`) |
