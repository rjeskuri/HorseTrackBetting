# Late window: pool and price moves between T-6, T-3, T-2 and the final (Japan, #793)

Family `japan-late-window-v1` (spec hash `de87413617dcac29c40dd63569cdf1a750265b77ec405feeddd03f9ff1d65db5`), registry run `cd8e6d403fd79ce7e316816ce2e181de1054914c1d76128f581909dcecf60a2b`, written by `horsetrack japan late-window run`. Figures come from our own logs of public JRA odds pages; no JRA-VAN or JRDB figure is used (D21).

**This rests on a few logged days only: 3 development days (2026-11-21, 2026-11-22, 2026-11-28), 48 races.** Every figure describes those days; none is a stable estimate. Races logged without a post time, left out: 0. Holdout days are dropped by name before any file is read.

## Hypothesis

Descriptive, no betting rule: the later checkpoint sees more of the final pool and a price closer to the final one. It would be shown wrong if the moves to the final were no smaller from T-2 than from T-3, or the T-2 board were as stale as the T-3 one.

## Variants tried

One frozen variant (checkpoints T-6, T-3, T-2 and the final; a total counts near k when at most 1 min old). No interval: a description of the logged days, not an estimate.

Pool totals, per pool and checkpoint (share of the final pool over the races with a total near k):

- WIN T-6: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- WIN T-3: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- WIN T-2: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- PLACE T-6: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- PLACE T-3: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- PLACE T-2: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA T-6: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA T-3: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA T-2: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA_PLACE T-6: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA_PLACE T-3: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- QUINELLA_PLACE T-2: 3 days, 48 races, 48 races without a pool total; share mean —, median —.
- BRACKET_QUINELLA T-6: 1 days, 20 races, 20 races without a pool total; share mean —, median —.
- BRACKET_QUINELLA T-3: 1 days, 20 races, 20 races without a pool total; share mean —, median —.
- BRACKET_QUINELLA T-2: 1 days, 20 races, 20 races without a pool total; share mean —, median —.
- FORECAST T-6: 1 days, 24 races, 24 races without a pool total; share mean —, median —.
- FORECAST T-3: 1 days, 24 races, 24 races without a pool total; share mean —, median —.
- FORECAST T-2: 1 days, 24 races, 24 races without a pool total; share mean —, median —.
- TRIO T-6: 1 days, 24 races, 24 races without a pool total; share mean —, median —.
- TRIO T-3: 1 days, 24 races, 24 races without a pool total; share mean —, median —.
- TRIO T-2: 1 days, 24 races, 24 races without a pool total; share mean —, median —.

No race has a pool total near any checkpoint on these days: no logged total was available within the window before t, so no share of the final pool is measured.

Boards at k (races with a board, median page-clock age in minutes):

| pool | k | races with a board | median page age |
| --- | --- | --- | --- |
| WIN | T-6 | 45 | 2.00 |
| WIN | T-3 | 45 | 1.00 |
| WIN | T-2 | 45 | 2.00 |
| PLACE | T-6 | 45 | 2.00 |
| PLACE | T-3 | 45 | 1.00 |
| PLACE | T-2 | 45 | 2.00 |
| QUINELLA | T-6 | 45 | 1.00 |
| QUINELLA | T-3 | 45 | 2.00 |
| QUINELLA | T-2 | 45 | 2.00 |
| QUINELLA_PLACE | T-6 | 45 | 2.00 |
| QUINELLA_PLACE | T-3 | 45 | 2.00 |
| QUINELLA_PLACE | T-2 | 45 | 2.00 |
| FORECAST | T-6 | 24 | 9.00 |
| FORECAST | T-3 | 24 | 3.00 |
| FORECAST | T-2 | 24 | 4.00 |
| TRIO | T-6 | 24 | 9.00 |
| TRIO | T-3 | 24 | 3.00 |
| TRIO | T-2 | 24 | 4.00 |

Pairs of boards (races with both boards, and those whose start and end board are one and the same capture: every move between them is zero by construction, a measure of how often the logger captured the pool, not of a stable price):

| pool | move | races with both boards | same capture |
| --- | --- | --- | --- |
| WIN | T-6 -> final | 45 | 0 |
| WIN | T-3 -> final | 45 | 0 |
| WIN | T-2 -> final | 45 | 0 |
| WIN | T-3 -> T-2 | 45 | 0 |
| PLACE | T-6 -> final | 45 | 0 |
| PLACE | T-3 -> final | 45 | 0 |
| PLACE | T-2 -> final | 45 | 0 |
| PLACE | T-3 -> T-2 | 45 | 0 |
| QUINELLA | T-6 -> final | 45 | 0 |
| QUINELLA | T-3 -> final | 45 | 0 |
| QUINELLA | T-2 -> final | 45 | 0 |
| QUINELLA | T-3 -> T-2 | 45 | 0 |
| QUINELLA_PLACE | T-6 -> final | 45 | 0 |
| QUINELLA_PLACE | T-3 -> final | 45 | 0 |
| QUINELLA_PLACE | T-2 -> final | 45 | 0 |
| QUINELLA_PLACE | T-3 -> T-2 | 45 | 0 |
| FORECAST | T-3 -> T-2 | 24 | 23 |
| TRIO | T-3 -> T-2 | 24 | 23 |

Price moves d = ln O_end - ln O_start by the band of the starting price:

| pool | move | band | n | median d | mean abs d |
| --- | --- | --- | --- | --- | --- |
| WIN | T-6 -> final | 1-2 | 15 | 0.000 | 0.063 |
| WIN | T-6 -> final | 2-5 | 70 | -0.041 | 0.112 |
| WIN | T-6 -> final | 5-10 | 88 | 0.006 | 0.147 |
| WIN | T-6 -> final | 10-20 | 95 | 0.049 | 0.175 |
| WIN | T-6 -> final | 20-50 | 148 | 0.157 | 0.202 |
| WIN | T-6 -> final | 50-100 | 93 | 0.264 | 0.329 |
| WIN | T-6 -> final | 100-1000 | 102 | 0.418 | 0.423 |
| WIN | T-3 -> final | 1-2 | 16 | 0.000 | 0.044 |
| WIN | T-3 -> final | 2-5 | 72 | 0.000 | 0.094 |
| WIN | T-3 -> final | 5-10 | 85 | 0.026 | 0.138 |
| WIN | T-3 -> final | 10-20 | 91 | 0.052 | 0.144 |
| WIN | T-3 -> final | 20-50 | 138 | 0.115 | 0.171 |
| WIN | T-3 -> final | 50-100 | 96 | 0.201 | 0.238 |
| WIN | T-3 -> final | 100-1000 | 113 | 0.309 | 0.322 |
| WIN | T-2 -> final | 1-2 | 16 | 0.000 | 0.044 |
| WIN | T-2 -> final | 2-5 | 72 | 0.000 | 0.083 |
| WIN | T-2 -> final | 5-10 | 84 | 0.016 | 0.137 |
| WIN | T-2 -> final | 10-20 | 89 | 0.046 | 0.122 |
| WIN | T-2 -> final | 20-50 | 139 | 0.104 | 0.164 |
| WIN | T-2 -> final | 50-100 | 93 | 0.172 | 0.211 |
| WIN | T-2 -> final | 100-1000 | 118 | 0.272 | 0.286 |
| WIN | T-3 -> T-2 | 1-2 | 16 | 0.000 | 0.016 |
| WIN | T-3 -> T-2 | 2-5 | 72 | 0.000 | 0.017 |
| WIN | T-3 -> T-2 | 5-10 | 86 | 0.000 | 0.019 |
| WIN | T-3 -> T-2 | 10-20 | 91 | 0.005 | 0.027 |
| WIN | T-3 -> T-2 | 20-50 | 138 | 0.015 | 0.029 |
| WIN | T-3 -> T-2 | 50-100 | 96 | 0.026 | 0.038 |
| WIN | T-3 -> T-2 | 100-1000 | 113 | 0.044 | 0.052 |
| PLACE | T-6 -> final | 1-2 | 149 | 0.000 | 0.061 |
| PLACE | T-6 -> final | 2-5 | 213 | 0.024 | 0.134 |
| PLACE | T-6 -> final | 5-10 | 124 | 0.176 | 0.230 |
| PLACE | T-6 -> final | 10-20 | 77 | 0.281 | 0.288 |
| PLACE | T-6 -> final | 20-50 | 44 | 0.452 | 0.454 |
| PLACE | T-6 -> final | 50-100 | 4 | 0.603 | 0.594 |
| PLACE | T-3 -> final | 1-2 | 149 | 0.000 | 0.046 |
| PLACE | T-3 -> final | 2-5 | 208 | 0.024 | 0.103 |
| PLACE | T-3 -> final | 5-10 | 109 | 0.110 | 0.175 |
| PLACE | T-3 -> final | 10-20 | 86 | 0.180 | 0.214 |
| PLACE | T-3 -> final | 20-50 | 53 | 0.306 | 0.314 |
| PLACE | T-3 -> final | 50-100 | 6 | 0.442 | 0.457 |
| PLACE | T-2 -> final | 1-2 | 151 | 0.000 | 0.039 |
| PLACE | T-2 -> final | 2-5 | 205 | 0.027 | 0.097 |
| PLACE | T-2 -> final | 5-10 | 111 | 0.084 | 0.146 |
| PLACE | T-2 -> final | 10-20 | 82 | 0.159 | 0.188 |
| PLACE | T-2 -> final | 20-50 | 56 | 0.246 | 0.277 |
| PLACE | T-2 -> final | 50-100 | 6 | 0.365 | 0.361 |
| PLACE | T-3 -> T-2 | 1-2 | 150 | 0.000 | 0.016 |
| PLACE | T-3 -> T-2 | 2-5 | 208 | 0.000 | 0.025 |
| PLACE | T-3 -> T-2 | 5-10 | 109 | 0.021 | 0.041 |
| PLACE | T-3 -> T-2 | 10-20 | 86 | 0.026 | 0.045 |
| PLACE | T-3 -> T-2 | 20-50 | 53 | 0.039 | 0.050 |
| PLACE | T-3 -> T-2 | 50-100 | 6 | 0.082 | 0.096 |
| QUINELLA | T-6 -> final | 1-2 | 1 | -0.405 | 0.405 |
| QUINELLA | T-6 -> final | 2-5 | 21 | 0.000 | 0.087 |
| QUINELLA | T-6 -> final | 5-10 | 89 | 0.012 | 0.109 |
| QUINELLA | T-6 -> final | 10-20 | 183 | 0.068 | 0.140 |
| QUINELLA | T-6 -> final | 20-50 | 399 | 0.079 | 0.162 |
| QUINELLA | T-6 -> final | 50-100 | 427 | 0.103 | 0.176 |
| QUINELLA | T-6 -> final | 100-1000 | 1961 | 0.164 | 0.237 |
| QUINELLA | T-6 -> final | 1000+ | 986 | 0.292 | 0.328 |
| QUINELLA | T-3 -> final | 1-2 | 1 | -0.348 | 0.348 |
| QUINELLA | T-3 -> final | 2-5 | 23 | 0.025 | 0.092 |
| QUINELLA | T-3 -> final | 5-10 | 86 | 0.033 | 0.107 |
| QUINELLA | T-3 -> final | 10-20 | 183 | 0.065 | 0.134 |
| QUINELLA | T-3 -> final | 20-50 | 395 | 0.079 | 0.156 |
| QUINELLA | T-3 -> final | 50-100 | 417 | 0.102 | 0.168 |
| QUINELLA | T-3 -> final | 100-1000 | 1908 | 0.132 | 0.208 |
| QUINELLA | T-3 -> final | 1000+ | 1054 | 0.224 | 0.255 |
| QUINELLA | T-2 -> final | 1-2 | 1 | 0.000 | 0.000 |
| QUINELLA | T-2 -> final | 2-5 | 26 | 0.035 | 0.083 |
| QUINELLA | T-2 -> final | 5-10 | 82 | 0.043 | 0.104 |
| QUINELLA | T-2 -> final | 10-20 | 184 | 0.065 | 0.131 |
| QUINELLA | T-2 -> final | 20-50 | 393 | 0.078 | 0.151 |
| QUINELLA | T-2 -> final | 50-100 | 411 | 0.094 | 0.165 |
| QUINELLA | T-2 -> final | 100-1000 | 1899 | 0.119 | 0.197 |
| QUINELLA | T-2 -> final | 1000+ | 1071 | 0.201 | 0.233 |
| QUINELLA | T-3 -> T-2 | 1-2 | 1 | -0.348 | 0.348 |
| QUINELLA | T-3 -> T-2 | 2-5 | 23 | 0.000 | 0.012 |
| QUINELLA | T-3 -> T-2 | 5-10 | 86 | 0.000 | 0.021 |
| QUINELLA | T-3 -> T-2 | 10-20 | 183 | 0.000 | 0.015 |
| QUINELLA | T-3 -> T-2 | 20-50 | 395 | 0.004 | 0.014 |
| QUINELLA | T-3 -> T-2 | 50-100 | 417 | 0.008 | 0.017 |
| QUINELLA | T-3 -> T-2 | 100-1000 | 1908 | 0.015 | 0.023 |
| QUINELLA | T-3 -> T-2 | 1000+ | 1054 | 0.024 | 0.032 |
| QUINELLA_PLACE | T-6 -> final | 1-2 | 17 | 0.000 | 0.052 |
| QUINELLA_PLACE | T-6 -> final | 2-5 | 164 | -0.028 | 0.111 |
| QUINELLA_PLACE | T-6 -> final | 5-10 | 314 | 0.025 | 0.112 |
| QUINELLA_PLACE | T-6 -> final | 10-20 | 482 | 0.042 | 0.148 |
| QUINELLA_PLACE | T-6 -> final | 20-50 | 767 | 0.102 | 0.174 |
| QUINELLA_PLACE | T-6 -> final | 50-100 | 705 | 0.160 | 0.224 |
| QUINELLA_PLACE | T-6 -> final | 100-1000 | 1576 | 0.293 | 0.315 |
| QUINELLA_PLACE | T-6 -> final | 1000+ | 42 | 0.484 | 0.449 |
| QUINELLA_PLACE | T-3 -> final | 1-2 | 19 | 0.000 | 0.038 |
| QUINELLA_PLACE | T-3 -> final | 2-5 | 167 | 0.000 | 0.095 |
| QUINELLA_PLACE | T-3 -> final | 5-10 | 319 | 0.038 | 0.099 |
| QUINELLA_PLACE | T-3 -> final | 10-20 | 469 | 0.055 | 0.140 |
| QUINELLA_PLACE | T-3 -> final | 20-50 | 742 | 0.093 | 0.161 |
| QUINELLA_PLACE | T-3 -> final | 50-100 | 684 | 0.130 | 0.196 |
| QUINELLA_PLACE | T-3 -> final | 100-1000 | 1607 | 0.212 | 0.235 |
| QUINELLA_PLACE | T-3 -> final | 1000+ | 60 | 0.354 | 0.335 |
| QUINELLA_PLACE | T-2 -> final | 1-2 | 21 | 0.000 | 0.033 |
| QUINELLA_PLACE | T-2 -> final | 2-5 | 168 | 0.000 | 0.074 |
| QUINELLA_PLACE | T-2 -> final | 5-10 | 324 | 0.040 | 0.098 |
| QUINELLA_PLACE | T-2 -> final | 10-20 | 463 | 0.058 | 0.135 |
| QUINELLA_PLACE | T-2 -> final | 20-50 | 736 | 0.092 | 0.156 |
| QUINELLA_PLACE | T-2 -> final | 50-100 | 675 | 0.116 | 0.191 |
| QUINELLA_PLACE | T-2 -> final | 100-1000 | 1612 | 0.182 | 0.206 |
| QUINELLA_PLACE | T-2 -> final | 1000+ | 68 | 0.289 | 0.280 |
| QUINELLA_PLACE | T-3 -> T-2 | 1-2 | 19 | 0.000 | 0.009 |
| QUINELLA_PLACE | T-3 -> T-2 | 2-5 | 167 | 0.000 | 0.027 |
| QUINELLA_PLACE | T-3 -> T-2 | 5-10 | 319 | 0.000 | 0.016 |
| QUINELLA_PLACE | T-3 -> T-2 | 10-20 | 469 | 0.000 | 0.018 |
| QUINELLA_PLACE | T-3 -> T-2 | 20-50 | 742 | 0.008 | 0.022 |
| QUINELLA_PLACE | T-3 -> T-2 | 50-100 | 684 | 0.016 | 0.027 |
| QUINELLA_PLACE | T-3 -> T-2 | 100-1000 | 1607 | 0.030 | 0.037 |
| QUINELLA_PLACE | T-3 -> T-2 | 1000+ | 60 | 0.038 | 0.056 |
| FORECAST | T-3 -> T-2 | 2-5 | 4 | 0.000 | 0.000 |
| FORECAST | T-3 -> T-2 | 5-10 | 32 | 0.000 | 0.000 |
| FORECAST | T-3 -> T-2 | 10-20 | 98 | 0.000 | 0.011 |
| FORECAST | T-3 -> T-2 | 20-50 | 269 | 0.000 | 0.008 |
| FORECAST | T-3 -> T-2 | 50-100 | 336 | 0.000 | 0.005 |
| FORECAST | T-3 -> T-2 | 100-1000 | 1900 | 0.000 | 0.004 |
| FORECAST | T-3 -> T-2 | 1000+ | 1991 | 0.000 | 0.012 |
| TRIO | T-3 -> T-2 | 2-5 | 2 | 0.000 | 0.000 |
| TRIO | T-3 -> T-2 | 5-10 | 19 | 0.000 | 0.000 |
| TRIO | T-3 -> T-2 | 10-20 | 78 | 0.000 | 0.001 |
| TRIO | T-3 -> T-2 | 20-50 | 273 | 0.000 | 0.002 |
| TRIO | T-3 -> T-2 | 50-100 | 358 | 0.000 | 0.003 |
| TRIO | T-3 -> T-2 | 100-1000 | 2624 | 0.000 | 0.002 |
| TRIO | T-3 -> T-2 | 1000+ | 6933 | 0.000 | 0.006 |

Favourite changes (WIN: the set of lowest-priced runners at k is not the final set, so a tie that forms or breaks counts as a change):

| k | races | changed | share |
| --- | --- | --- | --- |
| T-6 | 45 | 7 | 0.156 |
| T-3 | 45 | 8 | 0.178 |
| T-2 | 45 | 9 | 0.200 |

## Alternatives rejected and why

- The compacted parquet: it has no page clock (source_update_utc), so no page age.
- Imputing a missing pool total: a race without a total near k is counted instead.
- Banding by the final price: the bettor sees the starting price, so the band is its.

## What this rules out

Nothing is adopted or rejected (D19): no return per ¥100 is measured, this is the size of the late moves on the logged days. With so few days no value is excluded with any confidence.

## Leaderboard rows

None: a descriptive measurement, not an option.

## Follow-ups filed

None by this run.

## T-3 or T-2: the measured differences

The choice stays the owner's (D2). Per pool, the mean |d| to the final from T-3 and from T-2, and the mean |d| between them, with the races whose T-3 and T-2 boards are the same capture (n 0 to the final: the logs hold no final capture of that pool):

- WIN: T-3 -> final 0.189 (n 611), T-2 -> final 0.172 (n 611), T-3 -> T-2 0.031 (n 612; same capture in 0 of 45 races).
- PLACE: T-3 -> final 0.139 (n 611), T-2 -> final 0.123 (n 611), T-3 -> T-2 0.032 (n 612; same capture in 0 of 45 races).
- QUINELLA: T-3 -> final 0.205 (n 4067), T-2 -> final 0.193 (n 4067), T-3 -> T-2 0.023 (n 4067; same capture in 0 of 45 races).
- QUINELLA_PLACE: T-3 -> final 0.188 (n 4067), T-2 -> final 0.173 (n 4067), T-3 -> T-2 0.028 (n 4067; same capture in 0 of 45 races).
- FORECAST: T-3 -> final — (n 0), T-2 -> final — (n 0), T-3 -> T-2 0.008 (n 4630; same capture in 23 of 24 races): left out of the T-3 / T-2 comparison, its T-3 -> T-2 figure reflects how often the logger captured the pool, not price stability.
- TRIO: T-3 -> final — (n 0), T-2 -> final — (n 0), T-3 -> T-2 0.004 (n 10287; same capture in 23 of 24 races): left out of the T-3 / T-2 comparison, its T-3 -> T-2 figure reflects how often the logger captured the pool, not price stability.
- No T-3 / T-2 conclusion is drawn for FORECAST, TRIO: in most races the logger made no capture of the pool between T-3 and T-2, so these logs cannot say how its prices move in that minute.
- WIN favourite changes after T-3: 8 of 45.
- WIN favourite changes after T-2: 9 of 45.
- WIN pool at T-3: median share — over 0 of 48 races.
- WIN pool at T-2: median share — over 0 of 48 races.
- PLACE pool at T-3: median share — over 0 of 48 races.
- PLACE pool at T-2: median share — over 0 of 48 races.
- QUINELLA pool at T-3: median share — over 0 of 48 races.
- QUINELLA pool at T-2: median share — over 0 of 48 races.
- QUINELLA_PLACE pool at T-3: median share — over 0 of 48 races.
- QUINELLA_PLACE pool at T-2: median share — over 0 of 48 races.
- BRACKET_QUINELLA pool at T-3: median share — over 0 of 20 races.
- BRACKET_QUINELLA pool at T-2: median share — over 0 of 20 races.
- FORECAST pool at T-3: median share — over 0 of 24 races.
- FORECAST pool at T-2: median share — over 0 of 24 races.
- TRIO pool at T-3: median share — over 0 of 24 races.
- TRIO pool at T-2: median share — over 0 of 24 races.
