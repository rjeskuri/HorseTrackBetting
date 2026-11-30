"""A made-up JV-Data RA (race detail) layout and records for the race_extras tests (#911).

The layout holds every item `jravan/races.py` reads (`races.ITEMS`), the RA items ticket #911
names, and every item the committed mapping `jravan/race_extras.yaml` lists, so whatever the
mapping holds is in the layout (the real workbook is licensed, D21, and stays under
`$HORSETRACK_DATA_DIR/specs/jravan/`). Positions, widths, repeats and order are invented; every
value is made up.

- `CORE`: the fixed items, as `Field(name, width, repeat)` (a group: `subs`). The widths are
  invented, the names are the item names `races.py` and the ticket use.
- `ra_fields(mapping, extra=())` is `CORE`, then each mapping item `CORE` lacks (a plain 4-byte
  item; a `group/sub` key becomes a 2-repeat group of 4-byte sub-items; `name#k` repeats `name`
  k times), then `extra`, then the record separator.
- `write_ra_workbook(path, fields)` writes the synthetic workbook; `ra_record(fields, **values)`
  one RA record (values by item name over `DEFAULTS`; an item without a value is blank).
- `load_mapping()` reads the committed yaml: item name (the `records.decode` key) -> its entry
  (`column`, `kind`, ...). An `items:` wrapper is accepted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jravan_workbook as wb
import yaml

from horsetrack.countries.japan.jravan import races

CP = "cp932"
RECORD_ID = "レコード種別ID"
SEPARATOR = "レコード区切"
RESERVE = "予備"
MAPPING_PATH = Path(races.__file__).with_name("race_extras.yaml")


@dataclass(frozen=True)
class Field:
    name: str
    width: int  # one occurrence's bytes (a group: the sum of its sub-items)
    repeat: int = 1
    key: bool = False
    subs: tuple[tuple[str, int], ...] = ()  # a group's sub-items (name, width)


KEY = True
CORE: tuple[Field, ...] = (
    Field(RECORD_ID, 2),
    Field("データ区分", 1),
    Field("データ作成年月日", 8),
    Field("開催年", 4, key=KEY),
    Field("開催月日", 4, key=KEY),
    Field("競馬場コード", 2, key=KEY),
    Field("開催回[第N回]", 2, key=KEY),
    Field("開催日目[N日目]", 2, key=KEY),
    Field("レース番号", 2, key=KEY),
    Field(RESERVE, 3),
    Field("競走名本題", 30),
    Field("グレードコード", 1),
    Field("競走種別コード", 2),
    Field("競走記号コード", 3),
    Field("重量種別コード", 1),
    Field("競走条件コード最若年条件", 3),
    Field("距離", 4),
    Field("トラックコード", 2),
    Field("コース区分", 2),
    Field("本賞金", 8, 7),
    Field("付加賞金", 8, 5),
    Field("発走時刻", 4),
    Field("登録頭数", 2),
    Field("出走頭数", 2),
    Field("入線頭数", 2),
    Field("天候コード", 1),
    Field("芝馬場状態コード", 1),
    Field("ダート馬場状態コード", 1),
    Field("ラップタイム", 3, 25),
    Field("レコード更新区分", 1),
)
CORE_NAMES = frozenset(f.name for f in CORE)

DEFAULTS: dict[str, Any] = {
    "データ区分": "7",
    "データ作成年月日": "20120601",
    "開催年": "2012",
    "開催月日": "0602",
    "競馬場コード": "05",
    "開催回[第N回]": "03",
    "開催日目[N日目]": "01",
    "レース番号": "01",
    "競走名本題": "架空記念",
    "グレードコード": "C",
    "競走種別コード": "13",
    "競走記号コード": "103",
    "重量種別コード": "3",
    "競走条件コード最若年条件": "005",
    "距離": 1600,
    "トラックコード": "11",
    "コース区分": "A",
    "本賞金": (18000, 7200, 4500, 2700, 1800),
    "付加賞金": (1200, 480, 300),
    "発走時刻": "1540",
    "登録頭数": 16,
    "出走頭数": 16,
    "入線頭数": 16,
    "天候コード": "1",
    "芝馬場状態コード": "1",
    "ダート馬場状態コード": "2",
    "ラップタイム": (123, 110, 115, 118, 120),
    "レコード更新区分": "0",
}


def load_mapping(path: Path = MAPPING_PATH) -> dict[str, dict[str, Any]]:
    """The committed mapping: item name -> its entry (a mapping holding `column` and `kind`)."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(doc, Mapping) and set(doc) == {"items"}:
        doc = doc["items"]
    assert isinstance(doc, Mapping), f"{path.name}: not a mapping of item names"
    return {str(k): dict(v) for k, v in doc.items()}


def ra_fields(
    mapping: Mapping[str, Mapping[str, Any]] | None = None, extra: Sequence[Field] = ()
) -> tuple[Field, ...]:
    """CORE, then each mapping item CORE lacks, then `extra`, then the separator."""
    fields = list(CORE)
    groups: dict[str, list[tuple[str, int]]] = {}
    plain: dict[str, int] = {}  # name -> occurrences wanted
    for key in mapping or {}:
        if key in CORE_NAMES or key == RECORD_ID:
            continue
        if "/" in key:
            group, sub = key.split("/", 1)
            groups.setdefault(group, []).append((sub, 4))
            continue
        name, _, k = key.partition("#")
        plain[name] = max(plain.get(name, 0), int(k) if k.isdigit() else 1)
    for name, times in plain.items():
        have = sum(1 for f in fields if f.name == name)
        fields += [Field(name, 4)] * max(0, times - have)
    for group, subs in groups.items():
        fields.append(Field(group, sum(w for _, w in subs), 2, subs=tuple(subs)))
    fields += list(extra)
    fields.append(Field(SEPARATOR, 2))
    return tuple(fields)


def ra_section(fields: Sequence[Field]) -> wb.Section:
    rows: list[wb.Row] = []
    pos = 1
    for no, f in enumerate(fields, start=1):
        if no == 1:
            rows.append(wb.item(1, f.name, 1, f.width, initial="RA", desc=wb.id_desc("RA")))
        elif f.subs:
            rows.append(wb.group(no, f.name, pos, f.width, f.repeat, desc=f"{f.name}（架空）"))
            rel = 1
            for i, (sub, width) in enumerate(f.subs):
                rows.append(wb.sub(wb.letter_code(i), sub, rel, width, desc=f"{sub}（架空）"))
                rel += width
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
    return wb.Section(2, "架空レース詳細", pos - 1, tuple(rows))


def write_ra_workbook(path: Path, fields: Sequence[Field]) -> Path:
    other = wb.simple_section(1, "XQ", "架空その他", [("架空値", 4), ("競走名本題", 6)])
    return wb.write_workbook(path, [other, ra_section(fields)], [])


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


def ra_record(fields: Sequence[Field], **values: Any) -> bytes:
    """One RA record (CRLF included): DEFAULTS, then `values`, by item name; a repeated item takes
    a sequence (missing occurrences blank), any item without a value is blank."""
    given = {**DEFAULTS, **values}
    out = b""
    for f in fields:
        if f.name == RECORD_ID:
            out += b"RA"
        elif f.name == SEPARATOR:
            out += b"\r\n"
        elif f.name == RESERVE:
            out += b"0" * f.width
        elif f.repeat > 1:
            seq = list(given.get(f.name) or ())
            assert len(seq) <= f.repeat, (f.name, seq)
            seq += [None] * (f.repeat - len(seq))
            out += b"".join(_field(v, f.width) for v in seq)
        else:
            out += _field(given.get(f.name), f.width)
    assert len(out) == ra_section(fields).length, (len(out), ra_section(fields).length)
    return out


def write_year(raw: Path, year: int, recs: Sequence[bytes]) -> Path:
    """`<raw>/stored/RACE/RA/<year>.jvd` (raw: the data dir's `raw/jravan`)."""
    return wb.write_jvd(raw / "stored" / "RACE" / "RA" / f"{year}.jvd", list(recs))
