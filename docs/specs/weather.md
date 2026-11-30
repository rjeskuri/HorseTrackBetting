# Weather: JMA AMeDAS observations per JRA venue

Ticket #925 (epic #892), the parsing part of #89's ingest. Code:
`src/horsetrack/countries/japan/jma/` (`parse.py`, `weather.py`; the venue stations in
`stations.py` and `stations.yaml`, #906) and `countries/japan/config/jma.yaml`. Tests:
`tests/countries/japan/test_jma.py` over the synthetic
`tests/fixtures/synthetic/jma/amedas_hourly_download.csv`; its `local` tests compare real cached
pages and the full rebuild with the table the #89 backfill wrote. The fetch is #926 (`fetch.py`,
the backfill to 2003-10 through `core.ingest`, tests `tests/countries/japan/test_jma_fetch.py`);
#89 keeps its two-term weather study.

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
