# Weather: JMA AMeDAS observations per JRA venue

Ticket #925 (epic #892), the parsing part of #89's ingest. Code:
`src/horsetrack/countries/japan/jma/` (`parse.py`, `weather.py`; the venue stations in
`stations.py` and `stations.yaml`, #906) and `countries/japan/config/jma.yaml`. Tests:
`tests/countries/japan/test_jma.py` over the synthetic
`tests/fixtures/synthetic/jma/amedas_hourly_download.csv`; its `local` tests compare real cached
pages and the full rebuild with the table the #89 backfill wrote. The fetch is #926 (`fetch.py`,
the backfill to 2003-10 through `core.ingest`, tests `tests/countries/japan/test_jma_fetch.py`);
#89 keeps its two-term weather study. The separate 10-minute table from JMA's etrn history pages
is #1282 (epic #1185): see The 10-minute table below.

## The table

`$HORSETRACK_DATA_DIR/processed/jra/weather.parquet`, one row per station and hour, sorted by
`station_id, obs_utc`:

| column | arrow type | meaning |
| --- | --- | --- |
| `jurisdiction` | string | the jurisdiction whose venues the station serves (`jra`) |
| `station_id` | string | JMA's block_no (地点番号), from the page's file name: `47412`, `1133`, `0598` |
| `obs_utc` | timestamp[us, UTC] | the observation time: the line's JST clock in UTC (see Time) |
| `temp_c` | float64 | 気温 (℃), at the hour |
| `precip_mm` | float64 | 降水量 (mm) in the hour ending at `obs_utc` |
| `wind_ms` | float64 | 風速 (m/s), the 10-minute mean ending at `obs_utc` |
| `wind_dir_deg` | float64 | 風向, degrees clockwise from north the wind blows from (16 points) |
| `sunshine_h` | float64 | 日照時間 (hours) in the hour ending at `obs_utc` |
| `available_utc` | timestamp[us, UTC] | when the value counts as published: `obs_utc` + the configured lag |
| `ingested_utc` | timestamp[us, UTC] | the page's download time (`ダウンロードした時刻`, JST) in UTC |

A missing value is a parquet null, never NaN and never 0.

## The build (`weather.build_weather_table(*, raw=None, out=None)`, `horsetrack japan weather build`)

Reads every cached page `<raw>/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz` (`raw` defaults
to `paths.raw_dir("jma")`; any other file under it, such as the fetcher's `manifest.sqlite`, is not
read) and writes the whole table at `out` (default `paths.processed_dir("jra") / "weather.parquet"`,
parents created) through a tmp file moved into place, so a failure leaves the earlier table whole.
A page is a gzip'd Shift_JIS (cp932) download CSV despite its `.html.gz` name. Refused
(ValueError, naming the page): a page in another year's folder, a page `parse_amedas_page`
refuses, a page without its download line. Rows are sorted by `station_id, obs_utc`; the table is
written through pyarrow with an explicit schema (no pandas metadata), so the same pages give the
same bytes whatever order or file times they were written with. The command runs the build with
the defaults and prints the rows written.

## The fetch (`fetch.backfill(start, end=None, *, stations=None, today=None)`, `horsetrack japan weather fetch`)

Ticket #926. `horsetrack japan weather fetch --from YYYY-MM [--to YYYY-MM] [--station ID ...]`
fetches every station-month of the span into the cache the build reads; `weather build` then
rebuilds the table. `--to` defaults to the last full month in JST; `--station` (repeatable) to
every station of `stations.yaml`, each venue's `station` and its `alternates`. An unknown station,
a month that does not parse or a start after the end is refused before any request; a month that
has not started in JST is left out.

- **Form.** One POST per station-month to `https://www.data.jma.go.jp/risk/obsdl/show/table`,
  the form #89 used for the cached pages (`fetch.form`): hourly (`aggrgPeriod` 9) 気温, 降水量,
  日照時間, 風向・風速, with 品質情報 / 現象なし情報 / 均質番号 (`rmkFlag` 1), numbers
  (`csvFlag` 1), dates as literals (`ymdLiteral` 1). `stationNumList` names the station as the
  form does: `s` + id for a 5-digit 47xxx official station, `a` + id for an AMeDAS station
  (`s47412`, `a1133`, `a0598`); `ymdList` is `[Y, Y, M, M, "1", last day]`.
- **Cache.** Every request goes through `core.ingest`'s Fetcher (source `jma`), which writes the
  body as served, gzip'd, at `raw/jma/amedas_hourly/<YYYY>/<station>_<YYYY-MM>.html.gz`.
- **Refetch rule.** A cached month that parses and whose last hourly line is the month's 24時
  (the next month's 1st 00:00 JST) is never requested again. A shorter copy (taken before the
  month ended, or the current month) is fetched again and replaced; the Fetcher keeps it aside
  and puts it back if JMA's answer is not a download. A body that is not a download (no
  `年月日時` row, or one the parser refuses) is moved off the cache path (`.blocked`), counted as
  failed, and asked for again on the next run.
- **Gaps.** A month whose download holds no observed value is a gap: cached like any month,
  reported (station and month) on every run, and never filled from another station. A failed
  month is not a gap.
- **First month.** The command writes the private report `$HORSETRACK_DATA_DIR/reports/
  jma-weather-fetch.md` (overwritten each run): the run's span, each station's first month with
  an observed value within it, its gap and failed months, and the attribution. Stations that
  started or moved after 2003 show there; nothing is guessed. A first month equal to the span's
  first may have data before it.
- **Rate.** The `http` block of `config/jma.yaml`, #89's values: 0.2 requests a second (one per
  5 s) with jitter 0.2 to `www.data.jma.go.jp`, 2 retries, a 60 s timeout; a 403 or 429 opens the
  circuit and stops the run (exit 1), and so do 3 failed months in a row. What was fetched stays
  cached, so rerunning the same command resumes.

## Parse rules (`parse.parse_amedas_page(html, *, station_id, year, month)`)

Input: one station-month's hourly download from 過去の気象データ・ダウンロード, decoded from
Shift_JIS by the caller, LF or CRLF. The first line is `ダウンロードした時刻：Y/MM/DD HH:MM:SS`
(JST; `parse.downloaded_utc` reads it), then a blank line, the station-name row, the `年月日時`
item row, the 風向 sub-row and the 品質情報 / 現象なし情報 / 均質番号 row, then one line per hour.
Output columns: station_id (the caller's), obs_utc, temp_c, precip_mm, wind_ms, wind_dir_deg,
sunshine_h; the values float64, NaN where missing.

- **Columns by header, never by position.** The 年月日時 row names each item (気温(℃), 降水量(mm),
  日照時間(時間), 風速(m/s)), matched without its unit; a 風向 sub-row marks the wind direction
  columns under 風速; the last header row labels each item's 品質情報, 現象なし情報 and 均質番号.
  Element order may vary, an AMeDAS-only station has no 現象なし情報 columns, and an element the
  parser does not read (相対湿度) is ignored. An element the file does not hold is NaN on every row.
- **Refused (ValueError)**: no 年月日時 row; several stations in one file; an element without its
  品質情報 column; a body line that is not `Y/M/D H:MM[:SS]`; a line outside the page's month
  (1:00 JST of the 1st to 0:00 JST of the next month's 1st); an hour given twice.
- **Time.** The clock is JST (日本中央標準時, no daylight saving), converted to UTC (−9 h). JMA's
  hours run 1 to 24; with dates as literals it stores 24時 as 0:00 of the next day, so a month's
  last line is the next month's `00:00:00`, and a `24:00:00` label means the same instant.
  Amounts (precipitation, sunshine) are JMA's 前1時間, the hour before the label.
- **Quality (品質情報), each value by its own code.** Kept as printed: 8 正常値 and 5 準正常値
  (some data missing, within tolerance). Missing (NaN), even when the printed value is 0.0:
  4 資料不足値, 2 疑問値, 1 欠測, 0 (not an observed item), blank and anything else.
- **Marks printed in the cell** (symbol mode), judged by the same rules and even when the code
  beside them is 8: a value with `)` (準正常値) is kept; `]` (資料不足値) and `#` (疑問値) attached
  to a value, `×` and `///` (欠測) are NaN.
- **Missing is NaN, never 0.** A blank value with no 現象なし information is NaN, and so is
  anything that is not a number.
- **Genuine zeros.** A printed 0 stays 0.0 (for precipitation, JMA prints 0.0 when rain fell but
  less than the gauge's step). For precipitation and sunshine only, an amount printed `--` (JMA's
  現象なし in symbol mode) is 0.0, and so is a blank or 0 amount whose 現象なし情報 is 1; `--`
  elsewhere is NaN. At an AMeDAS-only station, which has no 現象なし情報, a blank amount is NaN.
- **Wind direction.** The 16 compass names in degrees clockwise from north: 北 0, 北北東 22.5,
  ... 北北西 337.5. 静穏 (calm: mean speed 0.2 m/s or less) has no direction, NaN, and keeps its
  speed. Speed and direction carry their own quality columns: a flagged direction leaves the speed.
- **Sunshine.** Measured at official stations; at AMeDAS stations JMA has given a satellite
  estimate (推計気象分布) since 2021-03-02; airport stations have none (NaN). The CSV does not mark
  estimates; the 均質番号 change is the only trace, and the parser does not read it (it restarts
  from 1 in every download).

## Availability: the 120-minute lag

`available_utc = obs_utc + publication_lag_min` of `config/jma.yaml`: 120 minutes, an owner
decision (the owner's answer (a) on #89, 2026-11-25), kept for 2003-2014 too by the epic's owner
answers (#892). It is the live pages' hourly update padded for their undocumented latency, so a
view at 15:40 JST holds the 13:00 JST row at the latest. The stored values come from the next-day
download and may carry corrections the live page did not show yet; #343 logs the live AMeDAS
values with their fetch times to measure an exact rule. Every rebuild recomputes `available_utc`
from the configured lag, so a changed lag reaches the whole table on the next build. The file is
the store table `weather` (#831), read at a decision time t through the as-of views under Japan's
`column` rule on `available_utc`, no fallback (`docs/specs/as-of.md`);
`jma.weather.read_weather_asof(con, t, venue=...)` keeps that view to the venue's station. What
JMA says about publication (read 2026-11-25):

- 過去の気象データ・ダウンロード: 「前日分のデータまで表示、ダウンロードが可能です。当日のデータは
  利用できません。」 and 「データは、その後の品質管理等により、値が修正になる場合があります。」
  (https://www.data.jma.go.jp/risk/obsdl/top/attention.html).
- 過去の気象データ検索: 「…各データは、概ね下表の時刻までに更新します。」, 10分ごと～日ごとの値:
  「毎日1時頃」 (https://www.data.jma.go.jp/stats/data/mdrr/man/update_k.html).
- 最新の気象データ: 「降水の状況　10分ごとに更新」, 「風の状況／気温の状況…毎時50分頃に更新」,
  「これらは速報値ですので、修正する場合があります。」
  (https://www.data.jma.go.jp/stats/data/mdrr/man/update_n.html).

## The 10-minute table (#1282)

Ticket #1282 (epic #1185). Code: `jma/etrn.py` (the page's URL and task, the parser, the
backfill's station-days), `jma/etrn_fetch.py` (the backfill, `horsetrack japan weather
fetch-10min`), `jma/weather_10min.py` (the build, `horsetrack japan weather build-10min`), the
station ids in `stations.yaml`'s `points` and `config/jma.yaml`. Tests:
`tests/countries/japan/test_jma_etrn.py`, `test_jma_weather_10min.py`,
`test_jma_etrn_backfill.py` and four `Fetcher.set_rate` tests in `tests/core/test_fetcher.py`,
over the synthetic pages of `tests/countries/japan/etrn_pages.py`
(`tests/fixtures/synthetic/jma/etrn_10min_*.html`); the `local` tests read real pages and bosai's
station table under `$HORSETRACK_DATA_DIR/fixtures/jma_etrn/`.

### Stations

Every station of `stations.all_stations()` has `points` in `stations.yaml`, read by
`stations.station_meta(id)`: `page_type` (`s1` for a 5-digit 47xxx official station, `a1` for an
AMeDAS one), `prec_no` (the etrn 府県 number), `block_no` (the station id as written, leading zero
kept), bosai's `amdno` (the key of `bosai/amedas/const/amedastable.json`, matched by place, not by
name: Tokyo's 府中 is 44116, not Hiroshima's 67326; Kokura's 八幡 is Kitakyushu's 82056, not
Shiga's or Hiroshima's) and `lat`/`lon` (that table's degrees and minutes, in decimal degrees).
`prec_no` is the first two digits of `amdno`.

### Pages

One page per station-day: `https://www.data.jma.go.jp/stats/etrn/view/10min_<s1|a1>.php` with
`prec_no`, `block_no`, `year`, `month`, `day` (`etrn.etrn_url`, `etrn.day_task`, page type
`etrn_10min`), cached as served (UTF-8 HTML, gzip'd) at
`raw/jma/etrn_10min/<YYYY>/<station>_<YYYY-MM-DD>.html.gz`. The page's `tablefix1` table holds
144 rows labelled 00:10 to 24:00. For a day before the station's first viewable 10-minute day JMA
answers with a notice instead (「…のページを表示しましたが、現在10分値データの閲覧可能な日は、
2008年6月25日以降です。」 for Sapporo); `etrn.unavailable_from` reads that day. The notice is a
complete answer: cached, never requested again, and it adds no row to the table.

### Parse rules (`etrn.parse_etrn_10min(html, *, station_id, day)`)

- **Columns by header text, never by position.** 時分, 降水量, 気温, 相対湿度, and under
  風向・風速 the 平均 speed and its 風向, the 最大瞬間 speed and its 風向 (a1: three header rows;
  s1: two, with 気圧 現地/海面 first). 気圧 and 日照時間 are not read. A page without one of
  these columns is refused.
- **Refused (ValueError)**: no `tablefix1` table (the notice, a block page); a printed date (the
  page's `<h3>`) that is not the day asked for; a label off the 10-minute grid or outside
  00:10-24:00; a label given twice; a row of another width. A partial day (any subset of the
  labels) parses; whether it has the 24:00 row decides the refetch.
- **Time.** A label is the JST end of its 10-minute interval; 24:00 is the next day's 00:00 JST;
  `interval_end_utc` is that instant in UTC (JST - 9 h, no daylight saving). Precipitation is the
  amount in the interval, wind the 10-minute mean, gust the interval's maximum.
- **Values and quality.** Each value has a `<value>_q` column holding JMA's mark: `ok` for a plain
  number; `)` (準正常値) keeps the value; `]` (資料不足値) and `#` (疑問値) after a value, `×` and
  `///` (欠測) and an empty cell (`blank`) are NaN, never 0; `--` (現象なし) is 0.0 for
  precipitation only, NaN elsewhere; 静穏 (calm) is a NaN direction with quality `calm` beside its
  kept speed. Directions are the 16 compass points in degrees clockwise from north, the same
  marks applying. Any other text is NaN with the text itself (16 characters at most) as quality.

### The table (`weather_10min.build_weather_10min_table(*, raw=None, out=None)`)

`$HORSETRACK_DATA_DIR/processed/jra/weather_10min.parquet`, beside `weather.parquet` and never
written over it: one row per station and 10-minute interval, sorted by
`station_id, interval_end_utc`.

| column | arrow type | meaning |
| --- | --- | --- |
| `station_id` | string | JMA's block_no, from the page's file name |
| `interval_end_utc` | timestamp[us, UTC] | the end of the 10-minute interval (see Time) |
| `precip_mm` | float64 | 降水量 (mm) in the interval |
| `temp_c` | float64 | 気温 (℃) at the label |
| `humidity_pct` | float64 | 相対湿度 (%) at the label |
| `wind_ms`, `wind_dir_deg` | float64 | 10-minute mean wind speed (m/s) and direction (degrees) |
| `gust_ms`, `gust_dir_deg` | float64 | the interval's 最大瞬間 speed (m/s) and direction (degrees) |
| `<value>_q` | string | the value's quality mark (Parse rules) |
| `source` | string | `etrn` |
| `available_utc` | timestamp[us, UTC] | `interval_end_utc` + `ten_minute_lag_min` |
| `availability` | string | `reconstructed` |
| `table_version` | int32 | `weather_10min.TABLE_VERSION` (1) |

The build reads every cached page under `<raw>/etrn_10min/` (`raw` defaults to
`paths.raw_dir("jma")`; quarantined `.blocked` and kept `.prev` copies and anything else are not
read) one at a time, writes row groups of 250 pages through a tmp file moved into place, and
refuses (ValueError, naming the page) a cached page that is neither a 10-minute page nor the
notice. A missing value is a parquet null, never NaN and never 0. The same pages give the same
bytes. `table_version` changes with any change of a column or a rule.

### Availability: the 20-minute rule

`available_utc = interval_end_utc + ten_minute_lag_min` of `config/jma.yaml`: 20 minutes, the
owner's decision of 2026-12-07 (#1282); the hourly table keeps its 120 (`publication_lag_min`),
and neither build reads the other's key. `availability` is `reconstructed`: the rows come from
the history pages, updated 「毎日1時頃」 and possibly corrected after the live 10-minute values
the rule stands for. Every rebuild recomputes `available_utc` from the configured lag. The file is
not yet a store table under `config/availability.yaml` (no as-of reader reads it).

### The backfill (`etrn_fetch.backfill(pairs)`, `horsetrack japan weather fetch-10min`)

`horsetrack japan weather fetch-10min [--from YYYY-MM-DD] [--to YYYY-MM-DD] [--station ID ...]
[--probe]`; `weather build-10min` then rebuilds the table.

- **Station-days** (`etrn.backfill_pairs`). Each venue's station and its alternates on every race
  date and the day before, each pair once (a Saturday-Sunday meeting is Friday, Saturday and
  Sunday), sorted by (day, station), from the meeting calendar
  `processed/jra/jrdb_meetings.parquet` (`race_date, venue` only, read column-scoped). The span
  defaults to 2008-01-01 to yesterday; days that have not ended in JST are left out.
- **Probe** (`--probe`). One page per station for 2003-10-01. A notice names JMA's first viewable
  day D: the station's pairs from D (or `--from`, if later) to 2007-12-31 (or `--to`) are fetched.
  A table: the station has data on or before 2003-10-01, and its pairs from 2003-10-01 (or
  `--from`) to 2007-12-31 are fetched.
- **Cache.** One page per pair through `core.ingest`'s Fetcher (source `jma`), cache-first. A
  cached page with the 24:00 row, or the notice, is never requested again; a shorter copy is
  requested again (kept aside and put back if the answer is not a page). A body that is neither a
  10-minute page nor the notice is moved off the cache path (`.blocked`) and counted failed.
- **Rate.** Owner 2026-12-07 (#1282): 2 requests/s, stepping down to 1 on any error; JMA
  publishes no rate rule. The `etrn_http` block of `config/jma.yaml` (2.0 requests/s with jitter
  0.2 to `www.data.jma.go.jp`, 2 retries, a 60 s timeout, a stop on 403 or 429, three failures in
  a row open the circuit) is read only by this backfill; the hourly fetch keeps `http` (0.2/s).
  The run steps down to `etrn_step_down.requests_per_second` (1.0) for the rest of the run
  (`Fetcher.set_rate`), and logs the step and its reason, the first time it sees an HTTP error, a
  retry (a timeout or a 5xx the Fetcher retried), a body that is not a 10-minute page, a 403 or
  429, or slow responses: the median of the last `recent_responses` (20) response times above
  `slow_factor` (3) times the median of the run's first `early_responses` (50), never while those
  are still coming in (`etrn_fetch.RateStepDown`). It never goes back up. A rerun starts at 1.0
  while the progress file says `stepped_down`; delete `reports/jma-etrn-backfill.json` by hand to
  start at 2.0 again.
- **Stops and exit codes.** A 403 or 429 (the circuit opens), three failed pages in a row or
  Ctrl-C stop the run (exit 1: rerun the same command to resume; what was fetched stays cached).
  An unknown station, a day that is not YYYY-MM-DD, a span with no ended day or a missing calendar
  is refused before any request (exit 2).
- **Progress and log.** `$HORSETRACK_DATA_DIR/reports/jma-etrn-backfill.json` (`total`, `done`,
  `from_cache`, `failed`, `rate`, `stepped_down`, `step_reason`, `stopped`, `requested`,
  `updated_utc`), written every 25 pairs and at the end, and `reports/jma-etrn-backfill.log`
  (timestamped: the start, each failed page, the step and its reason, a line every 500 pairs, the
  stop and its reason, the end). The run is light (one page in memory) and can run detached, e.g.
  `nohup uv run horsetrack japan weather fetch-10min > /dev/null 2>&1 &`.
- **Coverage.** The private report `reports/jma-etrn-10min-coverage.md` (overwritten each run,
  with the attribution): the run's numbers, then from the whole cache for the run's stations
  JMA's first viewable 10-minute day (the notice's day, `on or before 2003-10-01` when the probe
  page has a table, `not probed` otherwise), the first cached day with an observed value, and per
  year the days with a table, with data, notice days and unreadable pages.

## The live poll (#1280)

On race days the venue stations' 10-minute observations are polled from JMA's bosai AMeDAS JSON
(the feed jma.go.jp's own pages read; undocumented, so it may change without notice) into the same
row as the 10-minute table, with the time each value was first seen.

### Feed and parse (`bosai.py`)

- `latest_time.txt` (`bosai.LATEST_URL`): the newest observation instant, the cheap change check.
- `point/<amdno>/<YYYYMMDD>_<HH>.json` (`bosai.block_url`): one station's 3-hour block, HH = 00, 03,
  ... 21 JST holding HH:00 to HH+2:50 (`bosai.block_of`), keyed by observation time
  `YYYYMMDDHHMMSS` (JST), each element `[value, quality]`. The amdno comes from `stations.yaml`'s
  `points` (`station_meta`); rows carry the block_no as `station_id`.
- `bosai.parse_block(body, *, station_id)`: `etrn.COLUMNS`, one row per observation key, sorted.
  An observation time is the JST end of its interval: 00:00 is etrn's 24:00 row of the day
  before. `precipitation10m`, `temp`, `humidity`, `wind`, `windDirection` map to `precip_mm`,
  `temp_c`, `humidity_pct`, `wind_ms`, `wind_dir_deg`. Quality 0 keeps the value (`ok`). Any other
  code drops it (NaN) and the flag keeps the code, `bosai:<code>`: JMA documents no mapping for
  this feed, and the raw payload is kept, so a later mapping can be applied from it. A null value
  is NaN with `null`; a field the observation lacks (the gusts, always) NaN with `absent`. The
  16-point direction k is k x 22.5 degrees from north, wind-from (16 = 0.0); 0 is calm (NaN,
  `calm`, the speed kept). A missing observation adds no row; a body that is not a JSON object of
  observations is refused.

### The poll (`live.poll(stations, *, now_utc, store)`, `horsetrack japan weather live`)

- Through `core.ingest`'s Fetcher (source `jma`) with `config/jma.yaml`'s `http` block (0.2
  requests/s with jitter, 2 retries, a stop on 403 or 429, three failures in a row open the
  circuit): `latest_time.txt` first; then, for each station whose last good poll saw an older
  latest time, every block from that one to the latest's (the latest's alone on a station's first
  poll, at most a day of blocks), so no observation is lost when the latest time crosses into the
  next block. An unchanged latest time asks for no block. Blocks are always requested afresh and
  each payload is kept as received under `raw/jma/bosai/<YYYY>/<station>_<block>_<poll>.html.gz`;
  a body that is not a block is moved aside (`.blocked`).
- A station whose block fails (HTTP error, not a block) is a failure: listed in the report and the
  store, polled again next time; the other stations are still polled. An open circuit fails the
  stations not yet polled.
- The store, `processed/jra/weather_live/` (outside the tree): `values.jsonl` (one line per station,
  interval and field when its value or quality is first seen or changes, `seen_utc` = the poll's
  time), `polls.jsonl` (every poll, failures included), `state.json` (each station's latest time of
  its last good poll).

### Rows, arrival and availability (`live.read_live`, `live.as_of`)

- `read_live(store)`: one row per station and interval, `etrn.COLUMNS` plus `source = bosai`,
  `first_seen_utc` (the first poll that saw the observation, never moved by a later poll),
  `available_utc = interval_end_utc + ten_minute_lag_min` (the history's 20-minute rule) and per
  value `<field>_seen_utc`.
- Values first seen: each field keeps the first value seen (a field that came null and later got a
  value keeps that value, seen when it came). A later change is kept in `values.jsonl` and never
  replaces it, so the live rows are history as seen at the time (#1283's replay parity).
- `as_of(rows, d)`: a row counts once it arrived and is available, `first_seen_utc <= d` and
  `available_utc <= d` (both inclusive); a value whose `<field>_seen_utc` is after d is blanked
  (`unseen`).

### The lag log and the parity check

- `lag_log(store)`: per station, field and interval the first poll that saw the field with a value
  (a number, or calm) and `lag_min` = first seen minus interval end; one row per failure (its poll
  time, the reason as `error`). `lag_summary(log)`: per station and field `n`, `median_min`,
  `p95_min` (linear), `max_min` and the station's `failures`, over the rows not flagged catch-up.
- Catch-up (`catch_up` in the lag log, decided per row at the poll P that first saw it, interval
  end E): when the station's previous good poll (one that read its blocks or found latest_time.txt
  unchanged; a failed poll is not good) is at most `WATCHED_GAP` (20 min, two polls)
  before P, the arrival is bracketed by the two polls and the row counts with its full lag, a late
  row included. Otherwise (a station's first poll, the first after the overnight pause or a
  failure gap) it counts only if E >= floor10(P) - 10 min; older rows are catch-up, still stored
  and read by `read_live`, but not an arrival lag. The lag distribution goes into a
  ledger row after the first logged race day.
- `compare_with_etrn(live_rows, etrn_rows)`: per interval both sides have, one row per value that
  differs (NaN on both sides is equal), over the fields bosai carries: the parity alarm and the
  count of later corrections.

### The schedule (`live.poll_plan`, `live.launch_agent`)

- `poll_plan(now_utc, meetings)`: the venue stations (`venue_stations`) of the meetings on now's
  JST date whose window, 06:00 JST to the last post, holds now. The calendar decides: a Monday
  holiday meeting is polled, a Saturday without one is not.
- `--unattended` reads today's meetings and last posts from the race-day logger's post-time
  sidecars (`odds_snapshots/jra/<date>/<VENUE>.races.json`, written from the evening before); with
  none, or outside every window, it exits 0 and sends nothing. A lock in the store keeps two polls
  apart. Exit 2 when a station failed, 1 on an error.
- The LaunchAgent `horsetrack.japan.weather-live` (`--print-launchd` prints it,
  `--install-launchd` writes it to `~/Library/LaunchAgents` and loads it, on the Mac): `weather
  live --unattended` every 600 s, not kept alive, logs `weather-live.{out,err}.log` under
  `logs_dir('japan')`.

## Attribution and licence

JMA's terms of use (https://www.jma.go.jp/jma/kishou/info/coment.html, read 2026-11-25):

- 「気象庁ホームページで公開している情報（以下「コンテンツ」といいます。）は、権利表記の記載がない限り
  「公共データ利用規約（第1.0版）」に準拠した利用条件の下で、利用することができます。」
- 「コンテンツを利用する際は出典を記載してください。」 The forms given: 「出典：気象庁ホームページ
  （当該ページのURL）」.
- 「コンテンツを編集・加工等して利用する場合は、上記出典とは別に、編集・加工等を行ったことを記載して
  ください。また編集・加工した情報を、あたかも国（又は府省等）が作成したかのような態様で公表・利用
  してはいけません。」

The 公共データ利用規約（第1.0版） (PDL1.0, set 2024-07-05,
https://www.digital.go.jp/resources/open_data/public_data_license_v1.0): 「本利用ルールは、
クリエイティブ・コモンズ・ライセンスの表示4.0 国際ライセンスに規定される著作権利用許諾条件
（以下「CC BY」といいます。）と互換性があります。」 and 「なお、数値データ、簡単な表・グラフ等は
著作権による保護の対象ではありませんので、これらについては本利用ルールの適用はなく、自由に利用
できます。」

What the repository does:

- No downloaded JMA page is committed: the cached pages stay under `$HORSETRACK_DATA_DIR/raw/jma/`
  and the table under `$HORSETRACK_DATA_DIR/processed/jra/`; the committed fixture is synthetic.
- Every report, table or figure built on these observations carries the attribution, and says
  the data were processed:

  > 出典：気象庁ホームページ（https://www.data.jma.go.jp/risk/obsdl/index.php）。
  > 気象庁「過去の気象データ・ダウンロード」の時別値を加工して作成（JST を UTC に換算、
  > 品質情報による欠測処理、風向を度に変換）。
  >
  > Source: Japan Meteorological Agency website (過去の気象データ・ダウンロード), hourly values,
  > processed by this project (JST to UTC, missing values by JMA's quality flags, wind direction
  > in degrees); not published by JMA.

  and, for the 10-minute table (#1282):

  > 出典：気象庁ホームページ（https://www.data.jma.go.jp/stats/etrn/index.php）。
  > 過去の気象データ検索の10分ごとの値を加工して作成。
