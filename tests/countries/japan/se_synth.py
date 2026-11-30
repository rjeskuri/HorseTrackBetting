"""A made-up SE (馬毎レース情報) layout under every one of JV-Data's SE item names, and its records,
for the runner_extras tests (#912): tests/countries/japan/test_jravan_runner_extras.py and
tests/countries/japan/frame/test_runner_extras_block.py.

The item names and their order are JV-Data's (the names already appear in the repository's code);
every width and every value is invented (D21: the workbook and the export are licensed and stay
under `$HORSETRACK_DATA_DIR`), so nothing may be sliced by hand. `write_workbook` writes the
section through `jravan_workbook`; `se(over)` builds one cp932 record from `DEFAULTS`, then `over`
keyed by item name (the group 1着馬(相手馬)情報 takes a list of (血統登録番号, 馬名) pairs).

`CARD_ITEMS` and `RESULT_ITEMS` are the items the ticket names with their kind (the
`records.decode` keys: a sub-item of a group is `group/sub`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jravan_workbook as wb

CP = "cp932"
GROUP = "1着馬(相手馬)情報"
RIVAL_ID, RIVAL_NAME = f"{GROUP}/血統登録番号", f"{GROUP}/馬名"
RIVALS = 3

OWNER, OWNER_NAME = "馬主コード", "馬主名(法人格無)"
JOCKEY, JOCKEY_NAME = "騎手コード", "騎手名略称"
PREV_JOCKEY, PREV_JOCKEY_NAME = "変更前騎手コード", "変更前騎手名略称"
TRAINER, TRAINER_NAME = "調教師コード", "調教師名略称"
APPRENTICE, PREV_APPRENTICE = "騎手見習コード", "変更前騎手見習コード"
AFFILIATION = "東西所属コード"


@dataclass(frozen=True)
class Field:
    name: str
    width: int  # one occurrence (a group: the sum of its subs)
    repeat: int = 1
    key: bool = False
    subs: tuple[tuple[str, int], ...] = ()


SE_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("開催年", 4, key=True),
    Field("開催月日", 4, key=True),
    Field("競馬場コード", 2, key=True),
    Field("開催回[第N回]", 2, key=True),
    Field("開催日目[N日目]", 2, key=True),
    Field("レース番号", 2, key=True),
    Field("枠番", 1),
    Field("馬番", 2, key=True),
    Field("血統登録番号", 10, key=True),
    Field("馬名", 24),
    Field("馬記号コード", 2),
    Field("性別コード", 1),
    Field("品種コード", 1),
    Field("毛色コード", 2),
    Field("馬齢", 2),
    Field("東西所属コード", 1),
    Field("調教師コード", 5),
    Field("調教師名略称", 12),
    Field("馬主コード", 6),
    Field("馬主名(法人格無)", 40),
    Field("服色標示", 30),
    Field("予備", 20),
    Field("負担重量", 3),
    Field("変更前負担重量", 3),
    Field("ブリンカー使用区分", 1),
    Field("予備", 1),
    Field("騎手コード", 5),
    Field("変更前騎手コード", 5),
    Field("騎手名略称", 12),
    Field("変更前騎手名略称", 12),
    Field("騎手見習コード", 1),
    Field("変更前騎手見習コード", 1),
    Field("馬体重", 3),
    Field("増減符号", 1),
    Field("増減差", 3),
    Field("異常区分コード", 1),
    Field("入線順位", 2),
    Field("確定着順", 2),
    Field("同着区分", 1),
    Field("同着頭数", 1),
    Field("走破タイム", 4),
    Field("着差コード", 3),
    Field("＋着差コード", 3),
    Field("＋＋着差コード", 3),
    Field("1コーナーでの順位", 2),
    Field("2コーナーでの順位", 2),
    Field("3コーナーでの順位", 2),
    Field("4コーナーでの順位", 2),
    Field("単勝オッズ", 4),
    Field("単勝人気順", 2),
    Field("獲得本賞金", 8),
    Field("獲得付加賞金", 8),
    Field("予備", 3),
    Field("予備", 3),
    Field("後4ハロンタイム", 3),
    Field("後3ハロンタイム", 3),
    Field(GROUP, 34, RIVALS, subs=(("血統登録番号", 10), ("馬名", 24))),
    Field("タイム差", 4),
    Field("レコード更新区分", 1),
    Field("マイニング区分", 1),
    Field("マイニング予想走破タイム", 5),
    Field("マイニング予想誤差(信頼度)＋", 4),
    Field("マイニング予想誤差(信頼度)－", 4),
    Field("マイニング予想順位", 2),
    Field("今回レース脚質判定", 1),
    Field("レコード区切", 2),
)
KEY_ITEMS = (
    "データ区分", "データ作成年月日", "開催年", "開催月日", "競馬場コード", "開催回[第N回]",
    "開催日目[N日目]", "レース番号", "馬番", "血統登録番号",
)  # fmt: skip

# The items the ticket names, by kind (Outline 2)
CARD_ITEMS = (
    OWNER, OWNER_NAME, "服色標示", APPRENTICE, AFFILIATION, JOCKEY_NAME, TRAINER_NAME,
    PREV_JOCKEY, "変更前負担重量", "ブリンカー使用区分",
)  # fmt: skip
RESULT_ITEMS = (
    "異常区分コード", "入線順位", "タイム差", "1コーナーでの順位", "2コーナーでの順位",
    "3コーナーでの順位", "4コーナーでの順位", "後3ハロンタイム", "後4ハロンタイム", "獲得本賞金",
    "獲得付加賞金", RIVAL_ID, RIVAL_NAME, "今回レース脚質判定",
)  # fmt: skip

DEFAULTS: dict[str, Any] = {
    "データ区分": "7",
    "データ作成年月日": "20240610",
    "開催年": "2024",
    "開催月日": "0608",
    "競馬場コード": "05",
    "開催回[第N回]": "03",
    "開催日目[N日目]": "02",
    "レース番号": "11",
    "枠番": 1,
    "馬番": 1,
    "血統登録番号": "2019100001",
    "馬名": "カクウノウマ",
    "馬記号コード": "00",
    "性別コード": "1",
    "品種コード": "1",
    "毛色コード": "03",
    "馬齢": 4,
    "東西所属コード": "1",
    "調教師コード": "01061",
    "調教師名略称": "架空調教",
    "馬主コード": "000123",
    "馬主名(法人格無)": "架空オーナーズ",
    "服色標示": "白，赤襷",
    "負担重量": 570,
    "変更前負担重量": None,
    "ブリンカー使用区分": "0",
    "騎手コード": "01126",
    "変更前騎手コード": None,
    "騎手名略称": "架空一郎",
    "変更前騎手名略称": None,
    "騎手見習コード": "0",
    "変更前騎手見習コード": None,
    "馬体重": 486,
    "増減符号": "+",
    "増減差": 4,
    "異常区分コード": "0",
    "入線順位": 1,
    "確定着順": 1,
    "同着区分": "0",
    "同着頭数": "0",
    "走破タイム": "1345",
    "着差コード": None,
    "＋着差コード": None,
    "＋＋着差コード": None,
    "1コーナーでの順位": 0,
    "2コーナーでの順位": 0,
    "3コーナーでの順位": 3,
    "4コーナーでの順位": 2,
    "単勝オッズ": 123,
    "単勝人気順": 5,
    "獲得本賞金": 18000,
    "獲得付加賞金": 0,
    "後4ハロンタイム": 460,
    "後3ハロンタイム": 338,
    GROUP: [("2019109999", "アイテノウマ")],
    "タイム差": "-002",
    "レコード更新区分": "0",
    "マイニング区分": "1",
    "マイニング予想走破タイム": "13456",
    "マイニング予想誤差(信頼度)＋": "0012",
    "マイニング予想誤差(信頼度)－": "0008",
    "マイニング予想順位": 3,
    "今回レース脚質判定": "2",
}


def section(number: int = 3) -> wb.Section:
    rows: list[wb.Row] = []
    pos = 1
    for no, f in enumerate(SE_LAYOUT, start=1):
        if no == 1:
            rows.append(wb.item(1, f.name, 1, f.width, initial="SE", desc=wb.id_desc("SE")))
        elif f.subs:
            rows.append(wb.group(no, f"<{f.name}>", pos, f.width, f.repeat, desc="（架空）"))
            rel = 1
            for i, (name, length) in enumerate(f.subs):
                rows.append(wb.sub(wb.letter_code(i), name, rel, length, desc="値（架空）"))
                rel += length
        else:
            rows.append(
                wb.item(
                    no,
                    f.name,
                    pos,
                    f.width,
                    repeat=f.repeat if f.repeat > 1 else None,
                    key="○" if f.key else "",
                    desc=f"{f.name}（架空）",
                )
            )
        pos += f.width * f.repeat
    return wb.Section(number, "架空馬毎レース情報", pos - 1, tuple(rows))


def write_workbook(path: Path) -> Path:
    other = wb.simple_section(1, "XQ", "架空その他", [("架空値", 4), ("馬名", 6)])
    return wb.write_workbook(path, [other, section(2)], [])


def _field(value: Any, width: int) -> bytes:
    if value is None:
        out = b" " * width
    elif isinstance(value, bool):
        raise TypeError(value)
    elif isinstance(value, int):
        out = f"{value:0{width}d}".encode("ascii")
    else:
        out = str(value).encode(CP).ljust(width)
    assert len(out) == width, (value, width)
    return out


def se(over: Mapping[str, Any] | None = None) -> bytes:
    """One SE record (CRLF included): DEFAULTS, then `over` by item name."""
    values = {**DEFAULTS, **(over or {})}
    unknown = set(values) - {f.name for f in SE_LAYOUT}
    assert not unknown, unknown
    out = b""
    for f in SE_LAYOUT:
        if f.name == "レコード種別ID":
            out += b"SE"
        elif f.name == "レコード区切":
            out += b"\r\n"
        elif f.name == "予備":
            out += b"0" * (f.width * f.repeat)
        elif f.subs:
            given = list(values[f.name])
            assert len(given) <= f.repeat, (f.name, given)
            given += [(None,) * len(f.subs)] * (f.repeat - len(given))
            for occurrence in given:
                out += b"".join(_field(v, w) for v, (_, w) in zip(occurrence, f.subs, strict=True))
        else:
            out += _field(values[f.name], f.width)
    assert len(out) == sum(f.width * f.repeat for f in SE_LAYOUT)
    return out


def write_se(data: Path, year: int, recs: list[bytes]) -> Path:
    return wb.write_jvd(data / "raw" / "jravan" / "stored" / "RACE" / "SE" / f"{year}.jvd", recs)


def race(year: str, mmdd: str, venue: str, race_no: str, **more: Any) -> dict[str, Any]:
    """The race key items of a record (開催回 and 開催日目 kept at the defaults unless given)."""
    return {"開催年": year, "開催月日": mmdd, "競馬場コード": venue, "レース番号": race_no, **more}
