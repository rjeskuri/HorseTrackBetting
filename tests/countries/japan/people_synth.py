"""Made-up UM (競走馬マスタ), HY (馬名の意味由来), BN (馬主マスタ) and BR (生産者マスタ)
layouts under JV-Data's item names, and their records, for the people tests (#913):
tests/countries/japan/test_jravan_people.py and tests/countries/japan/frame/test_people_blocks.py.

The item names are JV-Data's (the same names `spec.record_spec` returns from the owner's
workbook); every width, the order of the companions, every value and the shortened repeat counts
are invented (D21: the workbook and the export are licensed and stay under
`$HORSETRACK_DATA_DIR`), so nothing may be sliced by hand.

- `write_workbook(path, with_se=False)` writes the four sections (and, with `with_se`, se_synth's
  SE section) through `jravan_workbook`.
- `um(**over)`, `hy(**over)`, `bn(**over)`, `br(**over)` build one cp932 record (CRLF included)
  from the record type's defaults, then `over` by alias (`UM_ALIASES` and the others). A repeated
  plain item takes a list of its occurrences, a group a list of tuples (one value per sub-item).
- `write_um`, `write_hy`, `write_bn`, `write_br` put records at
  `<data>/raw/jravan/stored/DIFN/{UM,BN,BR}/all.jvd` and `<data>/raw/jravan/stored/HOYU/HY/all.jvd`,
  where the export keeps them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jravan_workbook as wb
import se_synth as se

CP = "cp932"


@dataclass(frozen=True)
class Field:
    name: str
    width: int  # one occurrence (a group: the sum of its subs)
    repeat: int = 1
    key: bool = False
    subs: tuple[tuple[str, int], ...] = ()


PEDIGREE = "3代血統情報"
TOTALS = "本年･累計成績情報"

UM_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("血統登録番号", 10, key=True),
    Field("競走馬抹消区分", 1),
    Field("競走馬登録年月日", 8),
    Field("競走馬抹消年月日", 8),
    Field("生年月日", 8),
    Field("馬名", 24),
    Field("馬名半角ｶﾅ", 12),
    Field("馬名欧字", 20),
    Field("JRA施設在きゅうフラグ", 1),
    Field("予備", 3),
    Field("馬記号コード", 2),
    Field("性別コード", 1),
    Field("品種コード", 1),
    Field("毛色コード", 2),
    Field(PEDIGREE, 22, 6, subs=(("繁殖登録番号", 10), ("馬名", 12))),
    Field("東西所属コード", 1),
    Field("調教師コード", 5),
    Field("調教師名略称", 12),
    Field("招待地域名", 8),
    Field("生産者コード", 8),
    Field("生産者名(法人格無)", 30),
    Field("産地名", 14),
    Field("馬主コード", 6),
    Field("馬主名(法人格無)", 30),
    Field("平地本賞金累計", 9),
    Field("障害本賞金累計", 9),
    Field("平地付加賞金累計", 9),
    Field("障害付加賞金累計", 9),
    Field("平地収得賞金累計", 9),
    Field("障害収得賞金累計", 9),
    Field("総合着回数", 3, 6),
    Field("中央合計着回数", 3, 6),
    Field("脚質傾向", 3, 4),
    Field("登録レース数", 3),
    Field("レコード区切", 2),
)
UM_ALIASES = {
    "kubun": "データ区分", "created": "データ作成年月日", "horse_id": "血統登録番号",
    "retired": "競走馬抹消区分", "registered": "競走馬登録年月日",
    "deregistered": "競走馬抹消年月日", "born": "生年月日", "name": "馬名", "kana": "馬名半角ｶﾅ",
    "latin": "馬名欧字", "stabled": "JRA施設在きゅうフラグ", "mark": "馬記号コード",
    "sex": "性別コード", "breed": "品種コード", "colour": "毛色コード", "pedigree": PEDIGREE,
    "east_west": "東西所属コード", "trainer": "調教師コード", "trainer_name": "調教師名略称",
    "invited": "招待地域名", "breeder": "生産者コード", "breeder_name": "生産者名(法人格無)",
    "origin": "産地名", "owner": "馬主コード", "owner_name": "馬主名(法人格無)",
    "flat_prize": "平地本賞金累計", "jump_prize": "障害本賞金累計",
    "flat_added": "平地付加賞金累計", "jump_added": "障害付加賞金累計",
    "flat_earned": "平地収得賞金累計", "jump_earned": "障害収得賞金累計",
    "placings": "総合着回数", "jra_placings": "中央合計着回数", "style": "脚質傾向",
    "races": "登録レース数",
}  # fmt: skip
UM_DEFAULTS: dict[str, Any] = {
    "kubun": "1", "created": "20250602", "horse_id": "2021105001", "retired": "0",
    "registered": "20230401", "deregistered": "00000000", "born": "20210315",
    "name": "カクウノウマ", "kana": "ｶｸｳ", "latin": "KAKUU", "stabled": "0", "mark": "00",
    "sex": "1", "breed": "1", "colour": "03",
    "pedigree": tuple((f"11100000{i:02d}", f"祖先{i:02d}") for i in range(1, 7)),
    "east_west": "1", "trainer": "01061", "trainer_name": "架空調", "invited": "",
    "breeder": "00000101", "breeder_name": "架空牧場", "origin": "架空町", "owner": "000123",
    "owner_name": "架空馬主", "flat_prize": 1234, "jump_prize": 0, "flat_added": 56,
    "jump_added": 0, "flat_earned": 789, "jump_earned": 0, "placings": [1, 2, 0, 0, 0, 3],
    "jra_placings": [1, 2, 0, 0, 0, 3], "style": [0, 1, 2, 0], "races": 6,
}  # fmt: skip

HY_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("血統登録番号", 10, key=True),
    Field("馬名", 24),
    Field("馬名の意味由来", 48),
    Field("レコード区切", 2),
)
HY_ALIASES = {
    "kubun": "データ区分", "created": "データ作成年月日", "horse_id": "血統登録番号",
    "name": "馬名", "meaning": "馬名の意味由来",
}  # fmt: skip
HY_DEFAULTS: dict[str, Any] = {
    "kubun": "1", "created": "20250602", "horse_id": "2021105001", "name": "カクウノウマ",
    "meaning": "架空の由来",
}  # fmt: skip

_TOTAL_SUBS = (("設定年", 4), ("本賞金合計", 10), ("付加賞金合計", 10))
BN_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("馬主コード", 6, key=True),
    Field("馬主名(法人格有)", 40),
    Field("馬主名(法人格無)", 40),
    Field("馬主名半角ｶﾅ", 20),
    Field("馬主名欧字", 30),
    Field("服色標示", 30),
    Field(TOTALS, 24, 2, subs=_TOTAL_SUBS),
    Field("レコード区切", 2),
)
BN_ALIASES = {
    "kubun": "データ区分", "created": "データ作成年月日", "code": "馬主コード",
    "name_full": "馬主名(法人格有)", "name": "馬主名(法人格無)", "kana": "馬主名半角ｶﾅ",
    "latin": "馬主名欧字", "silks": "服色標示", "totals": TOTALS,
}  # fmt: skip
BN_DEFAULTS: dict[str, Any] = {
    "kubun": "1", "created": "20250602", "code": "000123", "name_full": "株式会社架空馬主",
    "name": "架空馬主", "kana": "ｶｸｳ", "latin": "KAKUU", "silks": "白，赤襷",
    "totals": (("2025", 12, 3), ("0000", 345, 6)),
}  # fmt: skip

BR_LAYOUT: tuple[Field, ...] = (
    Field("レコード種別ID", 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("生産者コード", 8, key=True),
    Field("生産者名(法人格有)", 40),
    Field("生産者名(法人格無)", 40),
    Field("生産者名半角ｶﾅ", 20),
    Field("生産者名欧字", 30),
    Field("生産者住所自治省名", 10),
    Field(TOTALS, 24, 2, subs=_TOTAL_SUBS),
    Field("レコード区切", 2),
)
BR_ALIASES = {
    "kubun": "データ区分", "created": "データ作成年月日", "code": "生産者コード",
    "name_full": "生産者名(法人格有)", "name": "生産者名(法人格無)", "kana": "生産者名半角ｶﾅ",
    "latin": "生産者名欧字", "prefecture": "生産者住所自治省名", "totals": TOTALS,
}  # fmt: skip
BR_DEFAULTS: dict[str, Any] = {
    "kubun": "1", "created": "20250602", "code": "00000101", "name_full": "有限会社架空牧場",
    "name": "架空牧場", "kana": "ｶｸｳ", "latin": "KAKUU", "prefecture": "架空県",
    "totals": (("2025", 7, 1), ("0000", 89, 2)),
}  # fmt: skip


def section(number: int, record_type: str, title: str, layout: tuple[Field, ...]) -> wb.Section:
    rows: list[wb.Row] = []
    pos = 1
    for no, f in enumerate(layout, start=1):
        if no == 1:
            rows.append(
                wb.item(1, f.name, 1, f.width, initial=record_type, desc=wb.id_desc(record_type))
            )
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
    return wb.Section(number, title, pos - 1, tuple(rows))


def write_workbook(path: Path, *, with_se: bool = False) -> Path:
    other = wb.simple_section(1, "XQ", "架空その他", [("架空値", 4), ("馬名", 6)])
    sections = [
        other,
        section(2, "UM", "架空競走馬マスタ", UM_LAYOUT),
        section(3, "HY", "架空馬名の意味由来", HY_LAYOUT),
        section(4, "BN", "架空馬主マスタ", BN_LAYOUT),
        section(5, "BR", "架空生産者マスタ", BR_LAYOUT),
    ]
    if with_se:
        sections.append(se.section(6))
    return wb.write_workbook(path, sections, [])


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


def _record(record_type: str, layout: tuple[Field, ...], by_item: dict[str, Any]) -> bytes:
    out = b""
    for f in layout:
        if f.name == "レコード種別ID":
            out += record_type.encode("ascii")
        elif f.name == "レコード区切":
            out += b"\r\n"
        elif f.name == "予備":
            out += b" " * (f.width * f.repeat)
        elif f.subs:
            given = list(by_item[f.name])
            assert len(given) <= f.repeat, (f.name, given)
            given += [(None,) * len(f.subs)] * (f.repeat - len(given))
            for occurrence in given:
                out += b"".join(_field(v, w) for v, (_, w) in zip(occurrence, f.subs, strict=True))
        elif f.repeat > 1:
            given = list(by_item[f.name])
            assert len(given) <= f.repeat, (f.name, given)
            given += [None] * (f.repeat - len(given))
            out += b"".join(_field(v, f.width) for v in given)
        else:
            out += _field(by_item[f.name], f.width)
    assert len(out) == sum(f.width * f.repeat for f in layout)
    return out


def _build(record_type, layout, aliases, defaults, over) -> bytes:
    values = {**defaults, **over}
    unknown = set(values) - set(aliases)
    assert not unknown, unknown
    return _record(record_type, layout, {aliases[k]: v for k, v in values.items()})


def um(**over: Any) -> bytes:
    return _build("UM", UM_LAYOUT, UM_ALIASES, UM_DEFAULTS, over)


def hy(**over: Any) -> bytes:
    return _build("HY", HY_LAYOUT, HY_ALIASES, HY_DEFAULTS, over)


def bn(**over: Any) -> bytes:
    return _build("BN", BN_LAYOUT, BN_ALIASES, BN_DEFAULTS, over)


def br(**over: Any) -> bytes:
    return _build("BR", BR_LAYOUT, BR_ALIASES, BR_DEFAULTS, over)


def _stored(data: Path, dataspec: str, record_type: str) -> Path:
    return data / "raw" / "jravan" / "stored" / dataspec / record_type / "all.jvd"


def write_um(data: Path, recs: list[bytes]) -> Path:
    return wb.write_jvd(_stored(data, "DIFN", "UM"), recs)


def write_hy(data: Path, recs: list[bytes]) -> Path:
    return wb.write_jvd(_stored(data, "HOYU", "HY"), recs)


def write_bn(data: Path, recs: list[bytes]) -> Path:
    return wb.write_jvd(_stored(data, "DIFN", "BN"), recs)


def write_br(data: Path, recs: list[bytes]) -> Path:
    return wb.write_jvd(_stored(data, "DIFN", "BR"), recs)
