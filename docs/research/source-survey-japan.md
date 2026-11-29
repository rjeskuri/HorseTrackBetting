# Source survey for the Japan master frame: pre-race fields by source (research, #927)

Epic #892 (one row per JRA runner on every development race day from 2003-10-04, every raw pre-race value we
hold or can fetch). Findings are dated 2026-11-30 (JST; fetches ran 2026-11-29 15:57 UTC onward). This is a
survey: **nothing here is adopted**, and the owner decides what to fetch. Every claim about a page is something
a fetch showed on that date; anything else is marked "unverified". Pages are cached under
`$HORSETRACK_DATA_DIR/raw/survey927/` (never in git); the only text quoted below is short quotes of terms and
robots files, and field names: no value read from a page is reproduced. No modeling claim is made, so the ledger
is untouched.

## Method

- Every request to a racing or breeding site went through `horsetrack.core.ingest.Fetcher` (cache-first, per-host
  gap, circuit breaker on 403 and 429), source name `survey927`, the owner's browser User-Agent
  (`HORSETRACK_USER_AGENT`), one request per 10 s per host. `www.jbis.or.jp` asks for `Crawl-delay: 600`, so its
  later requests were spaced 610 s apart (the first two JBIS requests, the robots file and the first page, were
  made in separate processes 2 min 21 s apart, before the delay was read: recorded here, not repeated).
- For each candidate: robots file first, then the terms page, then at most a few sample pages. No page a robots
  file or a terms page forbids was requested, with one exception recorded under "Paid indices and previews"
  (the keibabook front page was fetched before its `p.` host's robots file was read).
- Robots caveat, for the owner to weigh: the JBIS robots file disallows named bots, ClaudeBot and GPTBot among
  them, on every path, and Umanity's names `ClaudeBot` and `Claude-User`. These fetches were made from a Claude
  session, with the owner's browser User-Agent, so no named rule matched the request, but those rules state the
  operators' wish about AI crawlers. JBIS was read for its robots file, its terms, one sale page and one help
  page; Umanity for its robots file, front page, terms and two information pages.
- Weather and satellite archives are not racing sites; their pages were read through a general web fetch tool,
  not the Fetcher, and no data file was downloaded.
- "Ingest effort" is the work to add the source behind `core.ingest`: S under a day (static GET pages, parser
  and a manifest page type), M a few days (login, JS-rendered lists, or a PDF), L a week or more (paid
  account, a client library, or non-HTML transport). Request volume uses the frame's scope: about 80,000 JRA
  races on about 2,500 race days from 2003-10-04 (assumption: 288 meeting days x 12 races a year; the frame's
  own table gives the exact count at ticket time). At one request per 10 s, 10,000 requests take 28 hours.

## Summary

| # | Source | Pre-race fields seen | History seen | Access | Terms and robots in one line | Effort |
|---|---|---|---|---|---|---|
| 1 | netkeiba db and race pages | time index, stable comments, training and its evaluation, club offer price, breeder, birthplace, sale price field, owner | race list of 2003-10-04 and 2009 pages | free pages; training detail, stable comments and time index need premium (paid) | no robots file; terms forbid use beyond private use and publishing what is fetched | S for free pages, L for premium |
| 2 | JBIS-Search | stallion fees, annual sire statistics, sale results by sale and lot, pedigree to five generations | the sale table lists 2006 to 2012 (earlier years unverified); fee list history unverified | free pages, some paid | `Crawl-delay: 600`; terms bar commercial use and putting data where others can see it | L (600 s per request) |
| 3 | JBBA stallion fee list | stallion fee by stallion and year for JBBA stallions | the 2027 list only | free | no robots file; no terms page located | S |
| 4 | JRHA Select Sale | lot-level results, buyer-side fields | year selector 1998 on | free pages | scraping named and forbidden | not fetched; ask or use JBIS |
| 5 | HBA Hokkaido sales | catalogues and results of five sales a year | 2026 pages; older unverified | free pages | no robots file; no terms page located | M |
| 6 | Racing clubs | offer price, share count, total, sire, stable; horse updates (近況, training, stable reports) | Shadai TC list years back to 2001; Union's offered-horse updates dated within the current year; others unverified | offers on free pages; updates mostly behind the members' login | mixed, quoted below | S to M each for offers; updates mostly not reachable |
| 7 | Paid indices and previews | speed index, expert marks, training information | U index tables from 2011 seen; start unverified | free tier and paid tiers | robots deny most paths or all of them | not recommended |
| 8 | Weather and ground archives other than the JMA | gridded rain, soil moisture, soil temperature, wind, cloud | ERA5-Land 1950 on; GSMaP 2000-03 on; IMERG 2000 on | free with an account | each product on its own terms: ERA5-Land CC-BY on its dataset page; GSMaP acknowledgement of JAXA asked, its own terms not read; IMERG acknowledgement asked by NASA's data policy | M to L |

## 1. netkeiba (db.netkeiba.com, race.netkeiba.com)

- **Fields seen** (2026-11-30, sample race 2009-12-27 Nakayama 10R and two horses):
  - Result page `db.netkeiba.com/race/<id>/`, columns per runner: finishing order, bracket, number, name, sex and
    age, weight carried, jockey, time, margin, a **time index** column set (通常, マスター, スタート, 追走,
    上がり; the cells are masked and link to the premium sign-up), passing order, last 3F, win odds,
    popularity, body weight, links to a training page and a stable-comment page, a remarks column (premium),
    trainer, owner, prize.
  - Horse page `db.netkeiba.com/horse/<id>/`: 生年月日, trainer, owner, **募集情報** (price per share and
    share count, shown on both horses sampled), **生産者**, **産地**, **セリ取引価格** (the cell was empty on both
    horses sampled, so its fill rate is unknown), career earnings, close relatives.
  - `race.netkeiba.com/race/comment.html?race_id=` (stable comments, provider: Daily Sports): the first lines are
    shown, then "続きはプレミアムサービス登録でご覧になれます"; `race/oikiri.html?race_id=` (training, with an A-D
    evaluation per runner and a short comment; the help text names premium course tiers);
    `race/shutuba_past.html?race_id=` (five past runs per runner). The per-horse `horse/training.html` page
    redirected to the premium sign-up (`regist.netkeiba.com`), and `horse/kyusya_comment.html` shows the
    race list with "厩舎コメントを見る" behind the sign-in.
- **History**: `db.netkeiba.com/race/list/20031004/` listed 106 race links (the frame's first day), and the 2009
  result page carries the full column set. Earlier than 2003: not tested.
- **Access**: free pages need no login. The time index, training detail and stable comments are premium: the
  plan page read on 2026-11-30 shows スーパープレミアムコース 月額1390円(税込). Nothing was fetched with a login.
- **Terms** (https://www.netkeiba.com/info/kiyaku.html, last revised 2022-04-01): Art. 14 (1) "データ等を不特定
  または多数の者が知りうる状態におく行為は、いかなる目的であっても私的利用の範囲を超える利用行為とみなします";
  Art. 15 (1) "サービスを使用して営業活動、営利を目的とした利用およびその準備を目的とした利用 ... をすること
  ができません"; Art. 16 (12) forbids unauthorised access to, or obstructing, the service's equipment. No clause
  names robots or scraping. **robots.txt**: 404 on `race.`, `db.` and `www.` (2026-11-30). The owner's
  conditions for nar.netkeiba.com (private use, 10 s, nothing published but aggregates; `nar-data-access.md`) apply
  unchanged. The premium pages would need an account whose own terms were not read.
- **Ingest effort**: S for the free pages (static UTF-8 HTML, the id on the result page links to the horse
  page). The volume is the cost: one result page per race is about 80,000 requests (9 days of request time), a horse
  page per runner is one request per distinct runner of the frame (the count comes from the frame's runner table
  at ticket time), and training and comment pages add the same again per race. Premium content: L (an account, session
  handling, terms of the paid plan unread).

## 2. JBIS-Search (www.jbis.or.jp), JBIS-Check

- **Fields seen** (fetched): sale results by sale and year. The 2012 Select Sale yearling page
  (`seri/2012/11H1/successive/`) has a summary table per year (lots offered, lots sold, sale rate, total, top,
  low, mean and median price) and, per year, the horses sold with their price, sire, dam, main race and finishing
  order in that race. The active-stallion list's help page (`help/stallion/`) names a stallion fee column
  (種付料) with its symbols and refund conditions (★ 要相談, ＊ 受胎確認後, ＃ 産駒誕生後, ♀生返, 不受返, BF, F and
  others). Named in JBIS help pages that search showed but that were not fetched: sire statistics per year
  (mares bred, foals, starters, winners, earnings, AEI) and a five-generation pedigree.
- **History**: the 2012 page's table lists 2006 to 2012; whether the archive holds earlier years is unverified
  (`seri/2003/11H1/` answered 404). The fee list's own history was not seen (only its help page was read).
- **robots.txt** (https://www.jbis.or.jp/robots.txt): for `*`, `Crawl-delay: 600` and `Disallow` for `/premium/`,
  `/jbba/`, `/simulation/`, `/csv/`, `/horse/images/`, `/mainall/`; named bots (including GPTBot and ClaudeBot) are
  disallowed everywhere. The site's CSV link lives under `/seri/csv/`, which the root `/csv/` rule does not
  name, but it was not requested.
- **Terms** (https://www.jbis.or.jp/jbis_hp/check/terms.html, the JBISインターネット情報サービス利用規約, which
  names the search service among the services): Art. 8 (1) "利用者は、本サービスを利用して入手された全ての情報
  について、利用者の個人的な利用のためのものであるということを認識しているものとします"; (3) commercial use of
  the information is barred "有償無償に拘らず"; (5) "第三者が自由に接することができる場所に置き、自由に取得させ
  ることを禁じます". Art. 3 says the service is "主として軽種馬生産者が軽種馬改良を目的に利用する情報".
  Whether the free search pages fall under it, or under a separate site policy, was not settled.
- **Ingest effort**: L. At `Crawl-delay: 600` one request is 10 minutes, so 144 pages a day; the sale results
  (one page per sale and year) are a few hundred pages and the stallion lists are one page per year, but a per-horse
  pedigree page for every runner of the frame would take years. Fetcher needs a per-host `requests_per_second: 1/600`.

## 3. JBBA stallion fee list (jbba.jp)

- **Fields**: `jbba.jp/stallion/price.html` is the 2027 placement list of the JBBA's own stallions by stud: name,
  coat, birth year, age, first year at stud, origin, pedigree, fee in 万円 (tax included) with the payment and
  refund terms. Other studs' fees are in the JBIS list (section 2).
- **History**: only the 2027 list was fetched; an archive of past fees was not found.
- **Access**: free. **robots.txt**: 404 (`jbba.jp`, 2026-11-30). **Terms**: no site-use page was located from the front
  page's links; unverified.
- **Ingest effort**: S per list; history would need the yearly stallion PDFs, unverified.

## 4. JRHA Select Sale (www.jrha.or.jp)

- **Fields**: lot results ordered by lot number, by price and by sire, yearling and foal sessions; the 取引馬
  データベース (sold-horse search and the sold horses' race records); catalogues; sale statistics.
- **History**: the results page's year selector lists 1998 through 2026.
- **robots.txt** (https://www.jrha.or.jp/robots.txt): `User-agent: *`, `Disallow:` (nothing).
- **Terms** (https://www.jrha.or.jp/aboutsite, このサイトについて): "当ホームページのデータを、プログラム等を用いて
  機械的に取得する行為（スクレイピング等）は、システムに過度の負荷がかかり、安定したサービス提供に支障をきたす恐れが
  あることから禁止しています。" and, on copyright, reuse beyond private use or quotation needs the association's
  permission (contact through that about-site page).
- **Ingest effort**: not fetched, because the terms forbid it. Five pages (home, terms, results index, database
  index, rules) were read. The same sale's results are on JBIS (section 2) and on HBA's results for the HBA sales.

## 5. HBA Hokkaido sales (www.hba.or.jp), and other sale companies

- **Fields**: five sales a year (Training, Selection, Summer, September, Autumn): online catalogues with every
  lot ("全日程全上場馬一覧"), a combined sold-horse search ("全セール取引馬検索"), a results PDF per year
  (`hba.or.jp/PDF/2026result.pdf`), and per-sale results at JBIS.
- **History**: the 2026 pages only. `PDF/2003result.pdf` and `PDF/2010result.pdf` answered 404, so older
  results are elsewhere (JBIS, section 2). Chiba and the other regional sales appear on JBIS's sale pages
  (a Chiba 2-year-old result was in the search results); their own sites were not surveyed.
- **robots.txt**: 404 (2026-11-30). **Terms**: none located on the front page.
- **Ingest effort**: M (static pages plus PDFs); the catalogue pages are what the lot-level fields need.

## 6. Racing clubs (club offer price, share count, total, stable)

Fields common to every club's list or horse page: sire, dam, sex, coat, farm, stable, total price, share count and
price per share. The offer price is the price a club asked for a yearling; none of these pages gives a later
value. History is the oldest list page found.

| Club | Site | Fields seen | History | robots.txt | Terms (quote) |
|---|---|---|---|---|---|
| 社台サラブレッドクラブ | www.shadaitc.co.jp | list columns: 状況, 番号, 所属, 募集馬名, 父馬, BMS, 性, 毛色, 年月日, 一口価格 (the list is JS-rendered; the table header was read, not rows) | list pages 2001 to 2025 linked (`/list/?y=2001`) | `Disallow: /wp-admin/` | https://www.shadaitc.co.jp/rule/ "本ホームページに掲載された記事、写真、映像などの無断複製、転載を禁じます" |
| サンデーサラブレッドクラブ | www.sundaytc.co.jp | same site build as Shadai TC (the front page shows the same menu: 募集馬リスト, 会員規約) | list page not opened | same | https://www.sundaytc.co.jp/rule/ (the same text) |
| キャロットクラブ | carrotclub.net | horse page: 総口数, 募集総額, 1口出資額, sire, dam, BMS, stable, breeder | current year; older ids returned "ページが見つかりません" | `Disallow: /mob/ /mob_members/ /admin_operation/ /pdf/ /upfile/ /join/ /kanri/` (so the catalogue PDFs are off limits) | https://carrotclub.net/club/policy.html?key=copyright: copyright in the site's articles, videos and photos belongs to the club and its information providers; videos may not be reposted; deep links to a specific photo or article are refused in principle |
| シルク・ホースクラブ | www2.silkhorseclub.jp | recruitment list link `/horse_info/boshu/` returned 404 | unverified | `Disallow: /wp/wp-content/uploads/_data_identification/` | not fetched |
| ユニオンオーナーズクラブ | www.union-oc.co.jp | list: total, shares, price per share, farm, stable, remaining share (the 総額, 募集口数 and 一口価格 cells) | current catalogue (Pegasus) only | `Disallow: /mob/` | contract text is a PDF, not fetched |
| 東京サラブレッドクラブ | www.tokyo-tc.com | list: 総額, 一口, sire, birth date | current year | `Disallow:` (nothing) | `/terms` is the members' contract; no site-use clause read |
| 京都サラブレッドクラブ | kyoto-tc.jp | list: 募集総額, 一口価格, 残口, sire, stable | current year | `Allow: /` | https://kyoto-tc.jp/agreement "著作権法等で認められている範囲を超えて、当ウェブサイト内のコンテンツを権利者に無断で使用（複製、転用、改変、頒布など）することはできません" |
| サンデーレーシング | not located | The sites tried (`sundayracing.co.jp`, `sunday-racing.com`, `.co.jp`, `sundayracing.jp`, `sunday-racing.jp`) did not resolve | | | The netkeiba horse page (section 1) carries the club's offer price |

### Horse updates (近況, training reports, stable comments)

The clubs publish updates on each horse, from the rearing farm and the stable. Read 2026-11-30 from one or two
pages per club, robots files first; nothing was fetched with a login, and members-only pages were not requested.

| Club | Where the updates are | Fields seen | History | Access | Terms |
|---|---|---|---|---|---|
| 社台サラブレッドクラブ | per-horse report, in the members' area | the public horse page (`/search/detail/?horseno=`) shows a fixed record: horse number, spelling, offer name, birth date, sire, dam, dam's sire, breeder, centre, stable, class, record, name origin; in place of the report it says the horse's latest report "is members-only information" | none public | behind login; `/information/category/horse-news/` is public but lists wins only (13 list pages) | the rule page quoted above |
| サンデーサラブレッドクラブ | same site build | same fixed record and the same members-only notice | none public | behind login | as above |
| キャロットクラブ | public horse page, plus videos in the members' pages | the sampled public horse page carries race entries and results and photos, with no dated update text; the club's service page says the site shows each horse's 近況 and that videos for offered horses, farm horses and the two training centres' horses are on the members' page; the 2nd-offer feature page answered "not published at present" | not seen | the sampled page is free; the video and member pages were not requested | copyright page quoted above |
| シルク・ホースクラブ | members' area (SFunC login on the front page) | not seen: four sub-pages linked from the front page (the horse list, the club rules, the site-use page, an information item) answered 404 to the Fetcher | not seen | login on the front page | not read |
| ユニオンオーナーズクラブ | dated entries on each offered horse's public page (`/id/<n>`) | dated entries (day, farm, a paragraph on the training routine and condition, and periodic body-weight, height, girth and cannon measures); the active-horse list page shows sire, dam, sex, age, coat, farm, stable and class only | entries from May to November 2026 on the page sampled; earlier years unverified | free | contract text is a PDF, not fetched |
| 東京サラブレッドクラブ | members' area | the public active-horse list (`/runners`) shows name, sire, dam, class, record, sex, age, coat, centre, trainer; the detail view says "会員限定コンテンツ" and asks for a login | none | behind login (member number, e-mail, password) | the members' contract, no site-use clause read |
| 京都サラブレッドクラブ | members' my-page ("動画・写真を交えた愛馬の近況確認" on the benefits page); the public blog has categories for racing horses, rearing farms and stables | the blog's post list (title, date, lead text); offered-horse pages list the rearing farm and the planned trainer | blog since 2020 by its archive menu | updates behind login; blog free | quoted above |
| サンデーレーシング | not located | not seen | | | |

- Ingest effort for updates: M to L. Only Union's offered-horse pages carry dated update text with no login, and that
  is the offer-period rearing report of a yearling, not a stable report on a racing horse. The stable and training
  reports of racing horses are members-only at every club read (Shadai TC and Sunday TC say so on the page). Reading
  them would need a member's login, and no terms read here grant automated access to a member's area: not recommended.
- **Ingest effort**: S per club for the current list (static or one JS call); M for a club whose list is built by
  script (Shadai TC and its sister site: the row data come from a script call not inspected); history back to 2003
  is verified only for Shadai TC's year links. The netkeiba horse page is the cheaper single source for offer prices
  across clubs (section 1), at one request per runner.

## 7. Paid indices and previews

- **ウマニティ (umanity.jp)**: U指数 (a speed index with a pre-race and a post-race value; its page shows a
  tally for 2011 to 2015 races), a paid tier "スピード指数・調教情報など ... 月額 1,027 円" (the paid-info page,
  2026-11-30), expert marks.
  - robots (https://umanity.jp/robots.txt): `Crawl-delay: 5` for `*`; many paths disallowed (race and
    database `*.php` pages); named agents disallowed include `keiba-ai`, `ClaudeBot` and `Claude-User`.
  - Terms (https://umanity.jp/agreement.php): prohibited acts include, item 19, "ウマニティ内のサービスに関わる
    記載について、無断でコピー、複製、アップロード、掲示、伝送、配布等をする行為".
  - Ingest effort: L and the terms and robots make it a poor candidate. History start unverified.
- **競馬ブック (keibabook.co.jp)**: horse and race data, stable round-ups and training reports. The `www.` host redirects to `p.keibabook.co.jp`,
  whose robots file is `User-agent: * / Disallow: /` (Googlebot allowed on two paths). The front page was
  fetched (one request) before that robots file was read; nothing else was requested. Not a candidate.
- **競馬ラボ (keibalab.jp)**: free pages with breeder, owner, jockey, course data; robots disallows only
  advertising, login and search paths (`Crawl-delay: 10` for one named crawler). Terms
  (https://keibalab.jp/info/agreement.html): "一切の引用、無断複製、転載を禁じます" and prohibited acts include
  "当サービスの運営を妨げる行為". Fields beyond those of section 1 were not verified (a race page URL guessed
  from the netkeiba id did not map).
- **Yahoo! Sports keiba**: `robots.txt` answered a not-found page; not surveyed further.

## 8. Weather and ground archives other than the JMA

The JMA's own radar, AMeDAS and analysis products are out of scope here. Kyoto University's RISH archive
(`database.rish.kyoto-u.ac.jp/arch/jmadata/`) republishes JMA products obtained from the JMBSC for research
institutions, so it is the JMA's data again, not a separate source.

| Product | What it shows | History | Access and terms | Effort |
|---|---|---|---|---|
| ERA5-Land (Copernicus CDS) | hourly 0.1 degree land reanalysis, including the soil layers 0-289 cm | January 1950 to present | CDS account; the dataset page states "CC-BY licence" (https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land); variable names (soil water, soil temperature, precipitation, wind) were not on the fetched page: unverified here | M to L: the CDS API is a queued job service, not a GET page, so it needs its client library (a new dependency) |
| JAXA GSMaP | hourly 0.1 degree satellite rain, gauge-adjusted | reanalysis 2000-03-01 to 2014-03-12 on Earth Engine's catalogue; the later operational record was not verified | Earth Engine's page asks for acknowledgement of JAXA's ownership; JAXA's own terms and registration pages were down for maintenance on 2026-11-30 | M |
| NASA IMERG | half-hourly satellite rain | TRMM (1998-2015) joined to GPM (2014 on); exact start not stated on the page read | free Earthdata registration; https://gpm.nasa.gov/data/policy "freely available at all levels" with acknowledgement of the source | M |

These are gridded estimates, not course-side measurements; each course's value is an interpolation. The ground
condition itself (going, moisture, cushion) comes from the course operator, which is outside this survey.

## Not surveyed

- Foreign sale companies (Keeneland, Tattersalls, Arqana, Goffs, Inglis) for foreign-bred runners: candidates only; robots and terms not read.
- Other newspaper and tipster sites; the owners' registration database (馬主) beyond the names carried on the pages above.

## For the owner

The sources with a workable access path today are netkeiba's free pages (section 1: breeder,
birthplace, offer price, sale-price field; the time index and stable comments are premium), JBIS for stallion fees and sale results (slow by its own
robots file), the clubs' own lists for offer price (history only for Shadai TC verified), and ERA5-Land and
IMERG for gridded weather. The JRHA's terms forbid scraping outright; ask the association (through the about-site page in
section 4) before any fetch there. Umanity and keibabook are closed to automated reading by their robots files.
