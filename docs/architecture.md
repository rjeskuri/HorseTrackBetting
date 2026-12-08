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
- A box or legend entry naming one of the 81 shelved modules #1227 archived (the list:
  [docs/archive-index.md](archive-index.md)) names code last present at `a593b4c`, not on `main`, and
  its commands are gone; the files it wrote, its records and its leaderboard rows are kept.

Simplified diagrams of the models themselves, in six views from the decision to the race-day
timeline, are in [docs/modeling.md](modeling.md); view 4 here stays at the level of the evaluation
harness and governance.

When an epic changes one of these flows, its last ticket updates this file.

Where this file and [docs/golden.md](golden.md) overlap (the sources and how they refresh, the stores, the
master frame's built blocks, the models as built), golden.md is the current text and these diagrams are the
picture; golden.md also holds the module index.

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
    jma["JMA weather<br>AMeDAS station data"]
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
  jma --> mac
  jv --> win
  win -->|"export copied"| mac
  vm -->|"pull-vm"| mac
  mac -.->|"heavy fits"| run
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  class run planned
```

| Box | Code |
| --- | --- |
| jra.go.jp | `countries/japan/jra/capture.py`, `countries/japan/jra/official_pages.py`, `countries/japan/jra/official_card.py`, `countries/japan/jra/exotic_pages.py`, `countries/japan/jra/going.py`; config `countries/japan/config/jra.yaml` |
| nar.netkeiba.com | `countries/japan/nar/capture.py`, `countries/japan/nar/pages.py`; config `countries/japan/config/nar.yaml`; research `docs/research/nar-data-access.md` |
| netkeiba | `countries/japan/jra/netkeiba/` (parsers and `countries/japan/jra/netkeiba/urls.py`), driven by `countries/japan/jra/adapter.py` |
| JRDB files | `countries/japan/jrdb/parse.py`, `countries/japan/jrdb/join.py`, `countries/japan/jrdb/pedigree.py`, `countries/japan/jrdb/tables.py`; field specs and data stay under the data dir |
| HKJC | `countries/hongkong/hkjc/adapter.py` and the parsers beside it; config `countries/hongkong/config/hkjc.yaml` |
| JMA weather | `countries/japan/jma/fetch.py` (`horsetrack japan weather fetch`, the station-month pages through `core/ingest/`, #926), `countries/japan/jma/parse.py` and `countries/japan/jma/weather.py` (`horsetrack japan weather build`, #925; `read_weather_asof`, #831), the stations in `countries/japan/jma/stations.yaml`; config `countries/japan/config/jma.yaml`; spec `docs/specs/weather.md` |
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
| `models/japan/v0/` | `countries/japan/models/v0/calibration.py`, `countries/japan/models/v0/nowcast.py`, `countries/japan/models/v0/ordering.py`, `countries/japan/models/v0/residual.py`; the per-fold nowcasts `folds/<variant>/` and the live nowcast with its manifest, `countries/japan/models/v0/nowcast_folds.py` (#794, #796); the per-fold ordering (`ordering-fit --folds`, #797); the stack's live fit `ensemble-<id>.json` and current.json's "ensemble" entry, `countries/japan/research/ensemble.py` (#812, #835) | `countries/japan/models/v0/loader.py`; the fold fits by the studies (`nowcast_folds.load_folds`); the ensemble by `countries/japan/board/ensemble_live.py` |
| `shadow/japan/{date}.jsonl` | `countries/japan/shadow/log.py` (also through `log_decisions` in `countries/japan/models/shadow.py`) | `countries/japan/models/shadow.py` (`read_shadow`, development days only, then `settle_shadow` against the final dividends, #101); the shadow page never reads it |
| `registry/{country}.jsonl` | `core/eval/registry.py`, from the studies and fits | its committed summary `docs/experiments/registry/japan/`; `countries/japan/research/leaderboard_build.py` (the leaderboard rows) |
| `reports/` | `core/eval/reports.py` (`write_report`), `core/store/checks.py` | the owner |
| `reports/candidate-cells/` | the studies, in the candidate-cell schema (#430), e.g. `countries/japan/research/exacta_ceiling.py` | `countries/japan/research/leaderboard_build.py` |
| `reports/leaderboard-japan.{md,json}` (the private leaderboard, withheld figures included) | `countries/japan/research/leaderboard_build.py` (`horsetrack japan leaderboard`), through `core/eval/leaderboard.py` (`write_leaderboard`) | the owner; `countries/japan/bets/shortlist.py` rebuilds the rows itself and writes no file |
| `docs/leaderboard/japan.md` (in git) | `horsetrack japan leaderboard --public`: the public rows, withheld rows listed by id only (D21) | the owner |
| `bets/japan/{date}.jsonl` | `countries/japan/bets/log.py` (`horsetrack japan bets record`), hash-chained, one file per race day; spec `docs/specs/bet-log.md` | `countries/japan/bets/cli.py` (`check`, `settle`, `shortlist`) |
| `bets/japan/{date}.settled.json` | `countries/japan/bets/cli.py` (`bets settle`), from `countries/japan/bets/settle.py` | `countries/japan/bets/shortlist.py` (what was played on each option) |
| `features/`, `jrdb/`, `fixtures/` | `countries/japan/handicap/` feature sets; the mining members' and stacks' out-of-fold rows `features/japan/members/` (`countries/japan/research/mining.py`, `ensemble_gbm.py`, `ensemble.py`, #808, #813, #812) and the mining frames' caches; JRDB specs; real pages for `local` tests | the fits; `countries/japan/research/ensemble.py` and `plans_run.py` (the members); `countries/japan/jrdb/parse.py`; the `local` tests |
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
  capj["JRA capture<br>every pool every minute from T-20,<br>each pool's total (#800-#802)"]
  capc["JRA card capture<br>at every card grid point (#801)"]
  capn["NAR capture"]
  resp["results polling (#225)"]
  olog[("odds snapshot log,<br>card log and results sidecar")]
  health["health lines,<br>block markers, alerts"]
  pull["pull-vm --every<br>live pull (#236)"]
  vmdir[("vm/{alias}/ on the Mac")]
  ld --> logday
  sd --> logday
  logday --> sched
  sched --> capj
  sched --> capc
  sched --> capn
  sched --> resp
  capj --> fet
  capc --> fet
  capn --> fet
  resp --> fet
  fet --> olog
  logday --> health
  olog -->|"VM only"| pull --> vmdir
  tnagent["teamnave agent (Mac)<br>17:15 and 09:00 JST (#1132)"]
  tnfetch["teamnave fetch --days new,<br>then build"]
  tnodds[("teamnave_odds")]
  parity["teamnave parity<br>live vs Team-Nave per checkpoint"]
  tnagent --> tnfetch --> tnodds
  olog --> parity
  tnodds --> parity
  wxagent["weather live agent (Mac)<br>every 10 min, 06:00 JST to last post (#1280)"]
  wxlive["weather live<br>bosai blocks of the day's venue stations"]
  wxstore[("live weather store,<br>first-seen times, lag log")]
  olog -->|"post-time sidecars"| wxagent
  wxagent --> wxlive --> fet
  wxlive --> wxstore
```

| Box | Code |
| --- | --- |
| launchd agent, systemd timer | `countries/japan/logger/launchd.py`, `countries/japan/logger/systemd.py` (both start `log-day --unattended` every 30 minutes) |
| log-day | `countries/japan/logger/log_day.py` (lock, per-source sites, block handling, alerts) |
| scheduler | `countries/japan/logger/schedule.py`; config `countries/japan/config/logger.yaml` |
| fetcher | `core/ingest/fetcher.py` (cache-first, per-host rate and breaker, block pages quarantined) |
| JRA capture, NAR capture | `countries/japan/jra/capture.py`, `countries/japan/nar/capture.py`. Tier 1 (Win, Place, Quinella, Wide, bracket quinella) and tier 2 (Exacta, Trio, Trifecta) run at one grain: from post − `hot_races.within_min` (T-20) every pool of a race is due every `hot_races.every_s`, the 5-minute floor before that (#801, owner decision 3c; logger.yaml `tier2.grain`, planned in `countries/japan/logger/schedule.py`); the trifecta rows and the bracket quinella prices are parsed in full (#800, `countries/japan/jra/exotic_pages.py`, `countries/japan/jra/capture.py`), and every capture that prints a pool's total logs it (#802, `countries/japan/jra/official_pages.py`); the health line measures the T-20 gaps (`countries/japan/logger/health.py`) |
| JRA card capture | `countries/japan/logger/schedule.py` with logger.yaml's `cards` block (`within_s`, `reserve_share`, #801): each card grid point captured within its window, ahead of tier 2's refreshes, into `<VENUE>.cards.jsonl.gz` beside the odds log |
| results polling | `countries/japan/logger/schedule.py` with logger.yaml's `results` block, `countries/japan/jra/capture.py` |
| odds snapshot log | `countries/japan/odds_log.py`; spec `docs/specs/odds-log.md`. Each row keeps its page clock (`source_update_utc`), which names the T-11 and T-6 boards on race day (view 2c) |
| health lines | `countries/japan/logger/health.py` |
| pull-vm | `countries/japan/logger/pull_vm.py` |
| teamnave agent, fetch --days new | `countries/japan/teamnave/forward.py` (`teamnave install-agent`; each new race day pulled after the day, today once its last post is 30 minutes past, a day pulled before 09:00 JST the next day pulled again; one Team-Nave fetch at a time by `fetch.py`'s lock), then `teamnave build`; spec `docs/specs/teamnave.md`, Forward capture |
| weather live agent, weather live, live weather store | `countries/japan/jma/live.py` (`horsetrack japan weather live --unattended`, its LaunchAgent from `--install-launchd`; today's meetings and last posts from the logger's `<VENUE>.races.json` sidecars) and `countries/japan/jma/bosai.py` (the bosai block parser); store `processed/jra/weather_live/`, raw blocks `raw/jma/bosai/`; spec `docs/specs/weather.md`, The live poll |
| teamnave parity | `countries/japan/teamnave/parity.py` (the logged boards against Team-Nave's by JRA stamp, the share of races whose latest board at post - k agrees, `stamp_gap_min`, `as_teamnave`; private report, one registry record per run) |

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
| bets placed by hand | the owner, on the betting site. The one exception is the 即PAT placer `countries/japan/bets/pat.py` (#1111, `docs/specs/pat-placer.md`): paper unless the owner arms the day, Win test bets, D19 as amended 2026-12-01; no other code logs in to a betting account or places a bet. Flat stake and the ¥30,000 race-day cap are the owner's, set in `countries/japan/config/betting.yaml` |
| bet log | `countries/japan/bets/log.py` (`BetLog`, `bets check` and `bets record`; `bet_log_path`, `load_limits`), `$HORSETRACK_DATA_DIR/bets/japan/{date}.jsonl`; spec `docs/specs/bet-log.md` |
| settlement | `countries/japan/bets/settle.py`, `bets settle --date D`, into `{date}.settled.json`; a holdout day's bets are labelled `holdout` and not settled (`is_holdout_day`, `core/eval/holdout.py`) |

The shortlist is a terminal listing, not a feed: the shadow page and the phone do not show it. The
settled file feeds back only into the shortlist's "played" line; turning settled bets into
leaderboard rows is not built.

Two processes compute shadow values from the same odds log and fits: `shadow-day` seals them into the
shadow log, and `board-serve` recomputes them for the shadow feed, which never reads the log. Both read
the VM's pulled copy with `--from-vm`.

### 2c. Checkpoints, the ensemble and the plans on /best (epic #790)

Every board is read at the time a bettor could have seen it, and at the same named checkpoints,
T-11 and T-6, in the history (where the nowcast, the members, the stack and the plans are fitted and
measured) and on race day (where /best reads them). A JRA-VAN history row carries only its stamp,
so it is on a board from its stamp plus the measured lag, and a row stamped within
`post_close_min` of the post is on no board (owner decision 3a, `boards.jravan_boards` in
`countries/japan/config/availability.yaml`); a logged row counts by its page clock floored to the
minute: the race-day T-11 and T-6 boards are the pages stamped post - 11 and post - 6, the
history's definition, from their first fetch (#1103; no board, and no decision, until then), and
the logger polls the Win/Place page after each minute mark from T-12 to T-4 to fetch them early.
From post − 1:40 to post − 0:55 its final tier polls each race's Win/Place page every 1.5 s
on the link cached from the race list, overlapping races in turn, writing every new board and
recording every poll in the day's events file (#1107, #1151).
The final checkpoint is decision.yaml's `primary_min` (T-2), where /best reads T-6's rows on the
T-2 board.

```mermaid
flowchart TD
  jvt[("jravan odds_timeseries/")]
  olog[("odds log and card log<br>(every pool every minute from T-20)")]
  lagr["board lag study"]
  lagf[("lag file<br>lag_s, post_close_min")]
  hcp["history checkpoints T-11, T-6<br>stamp + lag, no post-close board"]
  lcp["race-day checkpoints T-11, T-6 by stamp (#1103),<br>final by page clock at or before post − k"]
  folds[("per-fold nowcast and ordering")]
  livenc[("live nowcast<br>current.json nowcast")]
  mine["mining members and<br>gradient-boosting variants"]
  stack["C4 stack, out of fold,<br>and its live fit"]
  ens[("ensemble fit<br>current.json ensemble")]
  plansrun["plan family:<br>cover + upside per fold"]
  lb[("private leaderboard<br>(reports/)")]
  proj["board projected<br>to the final"]
  inputs["member inputs live"]
  pens["p_ensemble"]
  best["/best: best bets by pool,<br>one plan per race"]
  sfeed["shadow feed and ladder<br>(display only)"]
  exn["exotic price nowcast (#833)"]
  jvt --> lagr
  olog --> lagr
  lagr --> lagf
  jvt --> hcp
  lagf --> hcp
  olog --> lcp
  hcp --> folds
  hcp --> livenc
  olog -->|"logged days"| livenc
  hcp --> mine
  folds -->|"ln q_proj"| mine
  mine --> stack --> ens
  folds --> plansrun
  stack --> plansrun --> lb
  mine --> lb
  lcp --> proj
  livenc --> proj
  lcp --> inputs --> pens
  ens --> pens
  proj --> best
  lb --> best
  pens --> best
  pens --> sfeed
  lcp --> sfeed
  hcp -.-> exn
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  class exn planned
```

| Box | Code |
| --- | --- |
| jravan odds_timeseries/ | `countries/japan/jravan/timeseries.py` (view 3); read a day file at a time by `countries/japan/research/predicted_final_inputs.py` (`race_inputs`, #798) |
| odds log and card log | view 2a: the logger's every-pool grain from T-20 and the card captures (#800-#802) |
| board lag study, lag file | `countries/japan/research/board_lag.py` (`horsetrack japan board-lag freeze\|run`, #791): each JRA-VAN WIN board matched to its first sighting in our logs; the lag file `reports/jravan-board-lag.json` under the data dir (D21), read by `load_board_lag` in `countries/japan/board/snapshot.py` |
| history checkpoints | `countries/japan/board/snapshot.py` (`board_at` with `jravan_lag`, `history_checkpoint`, `HISTORY_CHECKPOINTS`, #792); the frame's board blocks `board_t11` and `board_t6` keep the same captures (`countries/japan/frame/checkpoints.py`, #899) |
| race-day checkpoints | `countries/japan/board/snapshot.py` (`live_checkpoint_by_stamp`, #1103: T-11 and T-6, the page stamped post − k from its first fetch; `live_checkpoint`, #792, the final: the latest of each price fetched by now whose page clock is at or before post − k); the final checkpoint is `checkpoint_for` in `countries/japan/board/best_bets.py` (#818) |
| per-fold nowcast and ordering | `countries/japan/models/v0/nowcast_folds.py` (`horsetrack japan nowcast-fit --folds --variant {reform,full-era}`, #794; Quinella and bracket cells, #795), `countries/japan/models/v0/ordering.py` (`horsetrack japan ordering-fit --folds`, #797); under `models/japan/v0/` (view 1b) |
| live nowcast | `countries/japan/models/v0/nowcast_folds.py` (`fit_live`, `nowcast-fit --live`, #796): Win and Place at T-11 and T-6 from the history, every other cell from our logged development days; current.json's "nowcast" names it, the replaced fit kept as "previous_nowcast" |
| mining members and gradient-boosting variants | the mining harness `countries/japan/research/mining.py` (#807, #808; `core/eval/fdr.py`, #806) and its families (`money_flow.py`, `market_form_run.py`, `cross_pool_mining.py`, `same_day_mining.py`, `jrdb_mining.py`, `debut_mining.py`, `layoff_mining.py`, `absorption_mining.py`, `draw_mining.py` under `countries/japan/research/`), `countries/japan/research/ensemble_gbm.py` (#813); their out-of-fold rows under `features/japan/members/` |
| C4 stack, ensemble fit | `countries/japan/research/ensemble.py` (`horsetrack japan ensemble stack\|fit-live [--v2]`, #812, #835; module and command archived by #1227) over `countries/japan/models/meta.py` and `countries/japan/models/stacking.py`; `models/japan/v0/ensemble-<id>.json` and current.json's "ensemble" entry, the earlier entry kept as `previous_ensemble` |
| plan family | `countries/japan/betting/plans.py` (`PLAN_GRID`, `build_plan`, #815), run by `countries/japan/research/plans_run.py` (`horsetrack japan plans-run freeze\|run [--v2]`, #816, #835; module and command archived by #1227); its records become leaderboard rows through `countries/japan/research/leaderboard_backfill.py` |
| private leaderboard | view 2b and view 4 |
| board projected to the final | `countries/japan/research/predicted_final.py` (`project_board`) with the nowcast current.json names, called from `countries/japan/board/best_bets.py` |
| member inputs live, p_ensemble | `countries/japan/board/ensemble_live.py` (`member_inputs_live`: the day's odds log through the frame's `panel_values` and the card log through `market_form`; `ensemble_p`, #814), called by `countries/japan/board/server.py` |
| /best | `countries/japan/board/best_bets.py` (`build_best_bets`; by pool, #817; at T-11, T-6 and the final checkpoint, #818) and `countries/japan/board/plans_live.py` (`race_plan`, #820), served by `countries/japan/board/server.py` (`/best`, `/best-bets`) with `countries/japan/board/web/`; spec `docs/specs/board-feed.md` |
| shadow feed and ladder | `countries/japan/board/shadow_feed.py` (`p_ensemble`, display only, #814; the ladder at T-20, T-11, T-6 and the final checkpoint, #819), `countries/japan/board/feed.py` (the references `t20_odds`, `t11_odds`, `t6_odds`, `tfinal_odds`, #819) |
| exotic price nowcast | planned, #833 (checked on our logged exotic boards, #834) |

/best is information only: it prices a plan at the flat stake and places nothing. The stack is
provisional while its members do not cover the epic's four input groups. Wide, Exacta, Trio and
Trifecta have no projected price until the exotic nowcast, so the plans cover Win, Place, Quinella
and Bracket quinella only.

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
| JRDB build | `countries/japan/jrdb/tables.py` (`horsetrack japan jrdb build`); UKC merged over netkeiba's `horse_pedigree` into its own `processed/jra/jrdb_horse_pedigree.parquet`, never back into `horse_pedigree` (#752) |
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
  gpar["teamnave grid-parity:<br>board_cp against tn_late_cp<br>on the grid's overlap (#1199)"]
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
  files --> gpar
  classDef planned stroke-dasharray: 5 5,fill:#f4f4f4,color:#666
  class pend planned
```

| Box | Code |
| --- | --- |
| jravan tables, JRDB tables, jra tables, JMA weather table | the store tables of view 3 (`processed/<source>/`): `countries/japan/jravan/`, `countries/japan/jrdb/tables.py`, `countries/japan/logger/compact.py` and `countries/japan/jra/`, and `countries/japan/jma/weather.py` (`processed/jra/weather.parquet`, #925) |
| availability rules | `countries/japan/frame/rules.py`: each block's rule and availability time from `countries/japan/config/availability.yaml` (#916); spec `docs/specs/as-of.md` |
| frame build | `countries/japan/frame/build.py` (`build_year`), `countries/japan/frame/cli.py` (`horsetrack japan frame build`), the spine `countries/japan/frame/blocks/spine.py` (#893); the blocks are the other modules of `countries/japan/frame/blocks/`, found by `blocks.registry()`, and `countries/japan/frame/checkpoints.py` keeps the captures behind the board blocks (#899) and the one checkpoint grid the JRA-VAN board and pair blocks and the Team-Nave late-board blocks share (`GRID`, `LEGACY`, `CHECKPOINTS`, #1199) |
| frame files | `$HORSETRACK_DATA_DIR/processed/japan/frame/<panel>/<block>/<year>.parquet` and `_build/`, outside the repository (D21); panels `runners`, `pairs` and `long`; spec `docs/specs/frame.md` |
| runs | `countries/japan/frame/blocks/runs.py` (#907): every JRA, NAR and overseas run of the form history, built from its sources alone and before the blocks built from the spine; `countries/japan/frame/ck_backfill.py` reads it to fill the CK counts before 2007-10-06 (#918, #919) |
| data dictionary, frame check | `countries/japan/frame/dictionary.py` and `countries/japan/frame/check.py` (`horsetrack japan frame dictionary` and `frame check`, #895); the committed declarations are `docs/specs/frame-dictionary.md`, the figures stay in the private reports |
| teamnave grid-parity | `countries/japan/teamnave/grid_parity.py` (#1199): the built `board_<cp>` and `tn_late_<cp>` files compared per grid checkpoint of at most 15 minutes and pool (coverage, equal stamps, the stamp gap, prices agreeing to the tenth); private report, one registry record per run; spec `docs/specs/teamnave.md`, "Grid parity" |
| loaders | `countries/japan/frame/load.py` (`load_frame`, `load_pairs`, #894), `countries/japan/frame/blocks/captures.py` (`load_captures`, #899), `countries/japan/frame/blocks/runs.py` (`load_runs`, #907): column-scoped reads a year at a time |
| mask_at | `countries/japan/frame/mask.py` (`mask_at`, `decision_times`, #894): nulls each block's features where its availability is after t, by the block's rule |
| frame_features | `countries/japan/feature_boundary.py` (`frame_features`, #898): approves a column only as a feature or has column of an `avail` or `static` block of the dictionary, never a `y_` label; the inventory entry is `master_frame` in `countries/japan/config/model_inputs.yaml` |
| derivation scripts, members | the mining families under `countries/japan/research/` (view 2c), through `load_frame`, `load_captures`, `load_pairs` and `load_runs`: `money_flow.py` (the capture panel, and the `y_price`, `y_result`, `board_t11` and `board_t6` columns; member `board_flow_v1`, #810), `cross_pool_mining.py` (the pair panel, #821), `same_day_mining.py` (#824), `debut_mining.py` (the sale block, #827), `layoff_mining.py` (the runs, #828), `absorption_mining.py` (#829), `draw_mining.py` (#830) and `jrdb_mining.py` (the labels, #823), and `ensemble_gbm.py` on their frames (#813); `countries/japan/board/ensemble_live.py` (`panel_values` of `captures.py` on race day, #814). `research/market_form.py` reads the jravan runs, `research/jrdb_mining.py` the store's `jrdb_pre_race`, and `research/ensemble.py` the members' out-of-fold files and #811's cached mining frame |
| JRDB comment block | not built: #920 waits on #715's table |

The frame is one row per JRA runner on every development race day from 2003-10-04, a block and a
year at a time, and every block declares its availability rule, so what is known at a decision time
is a property of the file and not of each study. The solid arrows run in code on main. The dashed
arrows are the wiring still to do: no derivation script calls `mask_at` or `frame_features` yet,
so each mining family applies its own as-of rule to the columns it loads, and the form member
still reads the store tables the blocks are built from rather than the frame. The
track-condition blocks (`track_first`, `track_last`, #921) have a file for every year (#1191), but
they hold no values until #228's backfill writes `processed/jra/track_condition.parquet`.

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
| bets placed by hand | the owner; the only code that may place one is the 即PAT placer `countries/japan/bets/pat.py` (paper unless the owner arms the day). Flat stake and cap: `countries/japan/config/betting.yaml`, checked and flagged, never blocked, by `countries/japan/bets/log.py` |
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
