"""Synthetic JMA etrn 10-minute pages (#1282): the markup of 過去の気象データ検索's 10分ごとの値
(`10min_a1.php` for an AMeDAS station, `10min_s1.php` for an official one) with invented cells.

Everything here is made up: the station names (架空), the values, the dates. The markup follows
the real pages (table `tablefix1`; a1: 3 header rows 時分 | 降水量 | 気温 | 相対湿度 |
風向・風速 [平均: 風速, 風向 | 最大瞬間: 風速, 風向] | 日照時間; s1: 2 header rows with 気圧
現地/海面 first and 風向・風速(m/s) [平均, 風向, 最大瞬間, 風向]), so a parser that reads these
reads the real ones.

`page(day, rows, ...)` lays out one station-day from cells: `rows` is [(time label, {field: text})]
with the fields of `FIELDS`; a field not given is `day_cells(i)`'s for that row. `day_cells(i)` and
`day_values(i)` are the generic cells of row i (1 = 00:10 ... 144 = 24:00) and the numbers they
print, written out separately so a test's expectation never comes from the code under test.
"""

from __future__ import annotations

from datetime import date

COMPASS = (
    "北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
    "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西",
)  # fmt: skip
# the parser's value columns, in the order of `FIELDS`
FIELDS = ("precip", "temp", "humidity", "wind", "wind_dir", "gust", "gust_dir")
VALUES = (
    "precip_mm",
    "temp_c",
    "humidity_pct",
    "wind_ms",
    "wind_dir_deg",
    "gust_ms",
    "gust_dir_deg",
)
COLUMN = dict(zip(FIELDS, VALUES, strict=True))
DIRECTIONS = frozenset({"wind_dir", "gust_dir"})
ROWS = 144  # 00:10 ... 24:00
A1_ORDER = ("precip", "temp", "humidity", "wind", "sun")
S1_ORDER = ("pressure", "precip", "temp", "humidity", "wind", "sun")

HEAD = """<!-- synthetic: JMA etrn 10-minute observation page, invented station 架空 -->
<!doctype html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<title>気象庁｜過去の気象データ検索</title>
<script language="JavaScript" type="text/JavaScript" src="/com/js/jquery.js"></script>
<script language="JavaScript" type="text/JavaScript" src="../js/jquery.tablefix.js"></script>
</head>
<body>
<div id="main">
"""
TAIL = """<div class="print" style="margin-top:1em"><ul class="pagelink">
<li><a href="../../data/mdrr/man/remark.html">値欄の記号の説明</a></li></ul></div>
</div>
</body>
</html>
"""
BLOCK_PAGE = (
    "<!DOCTYPE html><html><head><title>Service Unavailable</title></head>"
    "<body><h1>Service Unavailable</h1><p>tablefix1 10分ごとの値</p></body></html>"
)


def label(i: int) -> str:
    """Row i's time label: 1 -> 00:10, 6 -> 01:00, 144 -> 24:00."""
    minutes = 10 * i
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def day_cells(i: int, *, offset: float = 0.0) -> dict[str, str]:
    """The generic cells of row i; `offset` shifts the temperature, so pages differ."""
    return {
        "precip": "0.0" if i % 7 else "0.5",
        "temp": f"{(i - 20) / 10 + offset:.1f}",
        "humidity": str(30 + i % 60),
        "wind": f"{(i % 25) / 10 + 0.3:.1f}",
        "wind_dir": COMPASS[i % 16],
        "gust": f"{(i % 25) / 10 + 2.1:.1f}",
        "gust_dir": COMPASS[(i + 5) % 16],
        "sun": "10" if i % 3 == 0 else "",
        "pressure": f"{1000 + i / 10:.1f}",
        "sea": f"{1003 + i / 10:.1f}",
    }


def day_values(i: int, *, offset: float = 0.0) -> dict[str, float]:
    """The numbers `day_cells(i, offset=offset)` prints, by parser column (all quality `ok`)."""
    return {
        "precip_mm": 0.0 if i % 7 else 0.5,
        "temp_c": round((i - 20) / 10 + offset, 1),
        "humidity_pct": float(30 + i % 60),
        "wind_ms": round((i % 25) / 10 + 0.3, 1),
        "wind_dir_deg": 22.5 * (i % 16),
        "gust_ms": round((i % 25) / 10 + 2.1, 1),
        "gust_dir_deg": 22.5 * ((i + 5) % 16),
    }


def _header(layout: str, order: tuple[str, ...]) -> str:
    if layout == "a1":
        top = {
            "precip": '<th rowspan="3">降水量<br>(mm)</th>',
            "temp": '<th rowspan="3">気温<br>(℃)</th>',
            "humidity": '<th rowspan="3">相対湿度<br>(％)</th>',
            "wind": '<th colspan="4" scope="col">風向・風速</th>',
            "sun": '<th rowspan="3">日照<br>時間<br>(min)</th>',
        }
        return (
            '<tr class="mtx">\n<th rowspan="3">時分</th>\n'
            + "\n".join(top[g] for g in order)
            + "\n</tr>\n"
            + '<tr class="mtx">\n<th colspan="2" scope="col">平均</th>'
            + '<th colspan="2" scope="col">最大瞬間</th>\n</tr>\n'
            + '<tr class="mtx">\n<th scope="col">風速(m/s)</th><th scope="col">風向</th>\n'
            + '<th scope="col">風速(m/s)</th><th scope="col">風向</th>\n</tr>\n'
        )
    top = {
        "pressure": '<th colspan="2" scope="colgroup">気圧(hPa)</th>',
        "precip": '<th rowspan="2" scope="col">降水量<br />(mm)</th>',
        "temp": '<th rowspan="2" scope="col">気温<br />(℃)</th>',
        "humidity": '<th rowspan="2" scope="col">相対湿度<br />(％)</th>',
        "wind": '<th colspan="4" scope="colgroup">風向・風速(m/s)</th>',
        "sun": '<th rowspan="2" scope="col">日照<br />時間<br />(分)</th>',
    }
    sub = {
        "pressure": '<th scope="col">現地</th><th scope="col">海面</th>',
        "wind": '<th scope="col">平均</th><th scope="col">風向</th>'
        '<th scope="col">最大瞬間</th><th scope="col">風向</th>',
    }
    return (
        '<tr class="mtx"><th rowspan="2" scope="col">時分</th>'
        + "".join(top[g] for g in order)
        + '</tr>\n<tr class="mtx" scope="col">'
        + "".join(sub[g] for g in order if g in sub)
        + "</tr>\n"
    )


def _cell(field: str, text: str) -> str:
    if field in DIRECTIONS:
        return f'<td class="data_0_0" style="text-align:center">{text}</td>'
    return f'<td class="data_0_0">{text}</td>'


def _body_row(time: str, cells: dict[str, str], order: tuple[str, ...]) -> str:
    groups = {
        "precip": ("precip",),
        "temp": ("temp",),
        "humidity": ("humidity",),
        "wind": ("wind", "wind_dir", "gust", "gust_dir"),
        "sun": ("sun",),
        "pressure": ("pressure", "sea"),
    }
    tds = "".join(_cell(f, cells[f]) for g in order for f in groups[g])
    return (
        '<tr class="mtx" style="text-align:right;">'
        f'<td style="white-space:nowrap">{time}</td>{tds}</tr>\n'
    )


def heading(day: date, name: str) -> str:
    """The station and day as the page's <h3> prints them (no zero padding)."""
    return f"{name}　{day.year}年{day.month}月{day.day}日（１０分ごとの値）"


def page(
    day: date,
    rows: list[tuple[str, dict[str, str]]] | None = None,
    *,
    layout: str = "a1",
    name: str | None = None,
    order: tuple[str, ...] | None = None,
    offset: float = 0.0,
) -> str:
    """One station-day page. `rows` None: the full day, 144 generic rows. Each row's cells are
    `day_cells(i, offset=offset)` (i from its label when it is on the grid, else 1) updated with
    the cells given."""
    if layout not in ("a1", "s1"):
        raise ValueError(layout)
    order = order or (A1_ORDER if layout == "a1" else S1_ORDER)
    name = name or ("架空（試験県)" if layout == "a1" else "架空（試験地方)")
    if rows is None:
        rows = [(label(i), {}) for i in range(1, ROWS + 1)]
    q = '"' if layout == "a1" else "'"
    out = [
        HEAD,
        f"<h3 style={q}padding:0px;margin-bottom:0px{q}>{heading(day, name)}</h3>\n",
        f"<table id={q}tablefix1{q} class={q}data2_s{q}>\n",
        _header(layout, order),
    ]
    index = {label(i): i for i in range(1, ROWS + 1)}
    for time, given in rows:
        cells = {**day_cells(index.get(time, 1), offset=offset), **given}
        out.append(_body_row(time, cells, order))
    out.append("</table>\n")
    out.append(TAIL)
    return "".join(out)


def notice_page(day: date, first: date, *, layout: str = "s1") -> str:
    """JMA's answer for a day before the station's first viewable 10-minute day: no table, the
    navigation links (one of them to `first`) and the notice naming the requested day first."""
    php = f"10min_{layout}.php?prec_no=99&block_no=99999"

    def link(d: date, alt: str) -> str:
        return (
            f'<td><a href="{php}&year={d.year}&month={d.month}&day={d.day}&view=">'
            f'<img src="../../data/icon/true/day2.gif" alt="{alt}"></a></td>'
        )

    later = date(first.year + 1, first.month, 1)
    return (
        HEAD + '<div class="print"><table><tr><td><img src="../../data/icon/false/day1.gif" '
        'alt="前日"></td><td></td>'
        + link(first, "翌日")
        + link(later, "翌年")
        + "</tr></table></div>"
        + f"{day.year}年{day.month}月{day.day}日のページを表示しましたが、<br />"
        + f"現在10分値データの閲覧可能な日は、{first.year}年{first.month}月{first.day}日以降です。"
        + "<br />閲覧可能な日まで戻るか、「メニューに戻る」ボタンをクリックして下さい。"
        + "</div></body></html>\n"
    )


# ------------------------------------------------------------- the committed fixtures
# tests/fixtures/synthetic/jma/etrn_10min_{a1,s1,unavailable}.html are this module's output:
# `uv run python tests/countries/japan/etrn_pages.py` writes them again. The tests state what each
# special row must parse to on their own; these are only the cells.

A1_DAY = date(2031, 1, 5)
A1_SPECIAL: dict[int, dict[str, str]] = {
    6: {"temp": "3.4)"},
    7: {"temp": "3.5]"},
    8: {"humidity": "55#"},
    9: {"precip": "×"},
    10: {"humidity": "///"},
    11: {"wind": "0.1", "wind_dir": "静穏", "gust": "///", "gust_dir": "///", "sun": "///"},
    12: {"temp": ""},
    13: {"precip": "--", "temp": "--"},
    14: {"wind": "2.3)", "wind_dir": "北東)"},
    15: {"precip": "0.5]", "gust": "8.0#"},
    16: {"temp": "-0.3)"},
    18: {"wind": "0", "wind_dir": "静穏"},
    19: {"gust": "×", "gust_dir": "×"},
    20: {"wind_dir": "///"},
    21: {"humidity": "", "precip": ""},
    31: {"humidity": "100)"},
}
S1_DAY = date(2031, 3, 1)
S1_SPECIAL: dict[int, dict[str, str]] = {
    50: {"precip": "0.5"},
    51: {"precip": "1.0)"},
    52: {"precip": "0.0"},
    53: {"precip": "///"},
    60: {"wind": "0.2", "wind_dir": "静穏"},
    61: {"temp": "×"},
    62: {"pressure": "///"},
    63: {"sea": "1010.0)"},
    64: {"sun": "///"},
}
NOTICE_DAY, NOTICE_FIRST = date(2020, 3, 1), date(2021, 7, 14)


def fixtures() -> dict[str, str]:
    """file name -> text of the committed synthetic pages."""
    a1 = [(label(i), A1_SPECIAL.get(i, {})) for i in range(1, ROWS + 1)]
    # the s1 page prints precipitation `--` (現象なし) except on its special rows
    s1 = [(label(i), {"precip": "--", **S1_SPECIAL.get(i, {})}) for i in range(1, ROWS + 1)]
    return {
        "etrn_10min_a1.html": page(A1_DAY, a1, layout="a1"),
        "etrn_10min_s1.html": page(S1_DAY, s1, layout="s1"),
        "etrn_10min_unavailable.html": notice_page(NOTICE_DAY, NOTICE_FIRST),
    }


if __name__ == "__main__":
    from pathlib import Path

    target = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / "jma"
    for file_name, text in fixtures().items():
        (target / file_name).write_text(text, encoding="utf-8")
        print(f"wrote {target / file_name}")
